#!/usr/bin/env python3
# test_nyu.py

import os
import random
import numpy as np
import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid
from torch.utils.data import DataLoader
import torchvision.transforms as T
import open3d as o3d
from PIL import Image
from pathlib import Path
import pandas as pd
import cv2
# ===== 把 NYU 类粘贴或 import 进来 =====
# 这里假设与上面文件名保持一致，你可以直接：
# from your_dataset_file import NYU
# 为简洁，此处省略 NYU 源码粘贴

from nyu_chnet import NYU 

# -------- 参数 --------
BASE_DIR = "/mnt/nvme2/share/nyudepthv2"   # 数据根目录
IDX       = random.randint(0, 10)          # 随机抽 1 条

# -------- 数据集实例化 --------
dataset = NYU(mode="val",
              path=BASE_DIR,
              num_sample=500,
              rand_scale=True,      # 关闭随机缩放，输出更可控
              scale_kcam=True)
loader = DataLoader(dataset, batch_size=16, shuffle=False)
data = loader.__iter__().__next__()  # 取第一个 batch
print(f"Dataset size: {len(dataset)} samples")

# -------- 取样本 --------

print("\n--- Tensor shapes & dtypes ---")
print("rgb    :", data['rgb'].shape, data['rgb'].dtype)
print("dep_sp :", data['depth_sp'].shape, data['depth_sp'].dtype)
print("K      :", data['K'].shape, data['K'].dtype)
print("dep    :", data['depth'].shape, data['depth'].dtype)
print("稀疏像素坐标 uv :", data['uv'].shape)   # (500,2)
print("稀疏点云 xyz   :", data['xyz'].shape)  # (500,3)
print("view_mat       :", data['view_mat'].shape)




dense  = data["depth"][0, 0].cpu().numpy()     # (H, W)   ── 完整深度
sparse = data["depth_sp"][0, 0].cpu().numpy()  # (H, W)   ── 稀疏深度

def jet_png(arr: np.ndarray, out_file: str):
    """把深度图保存成 JET 伪彩 PNG（OpenCV）。"""
    # 仅用非零像素做 min‑max，避免 0 拉低对比度
    valid = arr > 0
    vmin, vmax = (arr[valid].min(), arr[valid].max()) if valid.any() else (0., 1.)
    norm = np.clip((arr - vmin) / (vmax - vmin + 1e-8), 0, 1)
    img8 = (norm * 255).astype(np.uint8)
    img_color = cv2.applyColorMap(img8, cv2.COLORMAP_JET)
    cv2.imwrite(out_file, img_color)

out_dir = Path("vis_depth")          # 当前工作目录下
out_dir.mkdir(exist_ok=True)

dense_png  = out_dir / "depth_dense_jet.png"
sparse_png = out_dir / "depth_sparse_jet.png"
jet_png(dense,  dense_png.as_posix())
jet_png(sparse, sparse_png.as_posix())

print(f"√ 伪彩深度已保存到: {dense_png}, {sparse_png}")

# ---------------- 判断 sparse 是否源自 dense ----------------
mask = sparse > 0                    # 稀疏图非零处
same = np.allclose(sparse[mask], dense[mask]) if mask.any() else False
print("depth_sp 是否由 depth 抽样所得？", "✅ 是" if same else "❌ 否")



"""SAVE_DIR = "nyu_vis"
pathlib.Path(SAVE_DIR).mkdir(parents=True, exist_ok=True)
rgb_batch = data['rgb']    # (B, 3, H, W)，值域 0~1
print("rgb 原始值域：",
      f"min={rgb_batch.min().item():.4f}, max={rgb_batch.max().item():.4f}")
depth_batch = data['depth']  # (B, 1, H, W)，单位：米
for i in range(depth_batch.size(0)):
    img = depth_batch[i]
    print(f"  图像 {i}: min={img.min().item():.4f}, max={img.max().item():.4f}")
for i in range(rgb_batch.size(0)):
    rgb = (rgb_batch[i]).clamp(0, 255).byte()      # 0~255
    rgb_np = rgb.permute(1, 2, 0).cpu().numpy()          # (H, W, 3)
    Image.fromarray(rgb_np).save(f"{SAVE_DIR}/rgb_{i}.png")
print("✅ RGB 已保存")
# -------- 保存 xyz -> .pcd（使用 Open3D）--------
xyz_batch = data['xyz']    # (B, 500, 3)  单位：米
for i in range(xyz_batch.size(0)):
    xyz = xyz_batch[i].cpu().numpy()                     # (N, 3)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    o3d.io.write_point_cloud(f"{SAVE_DIR}/points_{i}.pcd", pcd, write_ascii=True)
print("✅ 点云 .pcd 已保存到", SAVE_DIR)"""
"""out_path = pathlib.Path("nyu_depth_hist.xlsx")
depths = data['depth_sp']   # [B,1,H,W]
B, _, H, W = depths.shape
nbins = 10

all_intervals = []
all_counts    = []
all_pcts      = []

for i in range(B):
    di    = depths[i,0]
    pts   = di[di>0]
    total = pts.numel()
    mn, mx = float(pts.min()), float(pts.max())
    w = (mx-mn)/nbins
    intervals = [f"[{mn+w*b:.3f},{mn+w*(b+1):.3f})" for b in range(nbins)]
    hist = torch.histc(pts, bins=nbins, min=mn, max=mx).long().tolist()
    pcts = [round(c/total*100,1) for c in hist]
    all_intervals.append(intervals)
    all_counts.append(hist)
    all_pcts.append(pcts)

# 写 Excel
with pd.ExcelWriter(str(out_path), engine="xlsxwriter") as writer:
    workbook  = writer.book
    worksheet = workbook.add_worksheet("DepthHist")
    writer.sheets["DepthHist"] = worksheet

    # 开始行号
    row = 0
    for i in range(B):
        # 合并样本编号单元格：第 row 行到 row+2 行，第 0 列
        worksheet.merge_range(row, 0, row+2, 0, f"{i:02d}")
        # 写三行内容
        for j in range(nbins):
            worksheet.write(row,   j+1, all_intervals[i][j])
            worksheet.write(row+1, j+1, all_counts   [i][j])
            worksheet.write(row+2, j+1, all_pcts     [i][j])
        row += 3"""

"""def visualize_and_save_depth(depth_tensor,
                             save_path="blur_depth_jet.png",
                             ksize=9, sigma=3.0):

    # ---------- 1. Tensor → numpy ----------
    depth_np = depth_tensor.squeeze().cpu().numpy().astype(np.float32)  # [H,W]

    # ---------- 2. 高斯模糊 ----------
    depth_blur = cv2.GaussianBlur(depth_np, (ksize, ksize), sigmaX=sigma,
                                  borderType=cv2.BORDER_REPLICATE)

    # ---------- 3. 归一化到 0‑255 ----------
    vmin, vmax = np.percentile(depth_blur, [1, 99])  # 稍抗 outlier
    depth_norm = np.clip((depth_blur - vmin) / (vmax - vmin + 1e-6), 0, 1)
    depth_u8   = (depth_norm * 255).astype(np.uint8)

    # ---------- 4. JET 伪彩色 ----------
    depth_jet  = cv2.applyColorMap(depth_u8, cv2.COLORMAP_JET)  # BGR

    # ---------- 5. 保存 + 可视化 ----------
    cv2.imwrite(save_path, depth_jet)       # 保存 PNG
    print(f"Saved to {save_path}")

                       # 明确不需要梯度
visualize_and_save_depth(data["depth"][0],
                             save_path="blur_depth_jet.png",
                             ksize=21, sigma=7)"""