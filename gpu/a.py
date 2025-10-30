#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
occupy_two_gpus_with_util.py
一次性在指定 GPU 上各占用约 GB_PER_GPU 显存，并保持高计算利用率
"""
import time
import torch

# ------------------- 可修改参数 -------------------
GB_PER_GPU = 20            # 每张卡想占多少显存 (GB)
DEV_IDS    = [6, 7]         # 要占用的 GPU ID；按需修改
MAT_DIM    = 9192          # 矩阵维度；越大 GPU 利用率越高，显存也多
SLEEP_SEC  = 0            # 每轮计算后休眠秒数；设 0 得满载，设 0.05 ≈ 50%
DTYPE      = torch.float16  # 计算 & 占用用的 dtype；float16 占 2 字节
# --------------------------------------------------

def gb_to_numel(gb: float, dtype=torch.float16) -> int:
    bytes_per_elem = torch.tensor([], dtype=dtype).element_size()
    return int(gb * (1024 ** 3) / bytes_per_elem)

def occupy_memory(device_id: int, gb: float):
    """在指定 GPU 分配 gb GB 的空张量并返回"""
    numel = gb_to_numel(gb, DTYPE)
    tensor = torch.empty(numel, dtype=DTYPE, device=f"cuda:{device_id}")
    torch.cuda.synchronize(device_id)
    alloc = torch.cuda.memory_allocated(device_id) / 1024 ** 3
    print(f"[GPU {device_id}] 已占用显存: {alloc:.2f} GB")
    return tensor

def prepare_busy_matrices(device_id: int):
    """在指定 GPU 上创建两块 MAT_DIM 方阵，用于持续计算"""
    a = torch.randn(MAT_DIM, MAT_DIM, dtype=DTYPE, device=f"cuda:{device_id}")
    b = torch.randn(MAT_DIM, MAT_DIM, dtype=DTYPE, device=f"cuda:{device_id}")
    return a, b

if __name__ == "__main__":

    sentinels = [occupy_memory(i, GB_PER_GPU) for i in DEV_IDS]
    busy_pairs = {i: prepare_busy_matrices(i) for i in DEV_IDS}

    print("\n>>> 显存已锁定并开始持续计算，按 Ctrl+C 退出并释放显存…")
    try:
        while True:
            for i in DEV_IDS:
                a, b = busy_pairs[i]
                _ = a @ b                    # 矩阵乘
                torch.cuda.synchronize(i)    # 等待完成，确保真正占用核心
            if SLEEP_SEC > 0:
                time.sleep(SLEEP_SEC)
    except KeyboardInterrupt:
        print("\n检测到 Ctrl+C，正在释放显存…")
    finally:
        del sentinels, busy_pairs
        torch.cuda.empty_cache()
        print("已释放显存。")
