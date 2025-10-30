import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
import open3d as o3d
import cv2
import pandas as pd
import pathlib
from sun_loader import SUNRGBDDataset  # 你的自定义数据集类

class Args:
    data_folder_train_txt = '/home/ray/3DGS/code_backup/dataloaders/sunrgbd_training_images.txt'
    data_folder_test_txt = '/home/ray/3DGS/code_backup/dataloaders/sunrgbd_testing_images.txt'
    jitter = 0.1
    data_folder = '/mnt/nvme2/share'
    num_sample = 500

# 初始化数据集
args = Args()
dataset = SUNRGBDDataset(split='train', args=args)
loader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=16)
data = loader.__iter__().__next__()  # 取第一个 batch
def _fmt(x):
    if torch.is_tensor(x):
        return f"Tensor{tuple(x.shape)}  {x.dtype}"
    return f"ndarray{tuple(x.shape)}  {x.dtype}"

# ---------- 取 3 个样本做检查 -------------------
for i, sample in enumerate(loader):
    rgb = sample['rgb'] 
    print(f"\n── Sample #{i} ─────────────────────────")
    for k, v in sample.items():
        print(f"{k:22s}: {_fmt(v)}")
    print(f"rgb 值域 : min={rgb.min().item():.4f}, max={rgb.max().item():.4f}")
    if i == 2:        # 只看前三条
        break




