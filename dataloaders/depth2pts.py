import numpy as np
import torch
import torch.nn as nn
from PIL import Image

def max_pooling_downsample(img, scale_factor):

    image_tensor = torch.tensor(img.copy(), dtype=torch.float32)

    image_tensor = image_tensor.permute(2, 0, 1).unsqueeze(0)
    pool = nn.MaxPool2d(kernel_size=scale_factor, stride=scale_factor, ceil_mode=True)
    output_tensor = pool(image_tensor)

    output_array = output_tensor.squeeze(0).permute(1, 2, 0).numpy()
    return output_array

def lidar2Pxyz(S, K, xx, yy, scale):
    if scale == 1:
        target_num_points = 25000
    elif scale == 2:
        target_num_points = 23000
    elif scale == 4:
        target_num_points = 14000
    elif scale == 8:
        target_num_points = 5000
    else:
        target_num_points = 1500

    S = S.squeeze(-1)
    fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
    S = torch.from_numpy(S).float()  # 转换为 tensor

    S = S.reshape(-1)      # (H*W,)
    xx = xx.reshape(-1)    # (H*W,)
    yy = yy.reshape(-1)    # (H*W,)

    # 计算 3D 点坐标
    Px = S * (xx - cx) / fx
    Py = S * (yy - cy) / fy
    Pz = S

    # 合并成 (N, 3) 的 3D 点
    Pxyz = torch.stack([Px, Py, Pz], dim=1)
    # 记录对应的像素索引 (N, 2)
    pixel_indices = torch.stack([xx, yy], dim=1)

    # 去除深度为 0 的点
    mask = (Px != 0) & (Py != 0) & (Pz != 0)
    Pxyz_filtered = Pxyz[mask]
    pixel_indices_filtered = pixel_indices[mask]
    # 如果点数不足，随机重复部分点
    current_num_points = Pxyz_filtered.shape[0]
    if current_num_points < target_num_points:
        num_to_add = target_num_points - current_num_points
        indices = torch.randint(0, current_num_points, (num_to_add,))
        Pxyz_filtered = torch.cat([Pxyz_filtered, Pxyz_filtered[indices]], dim=0)
        pixel_indices_filtered = torch.cat([pixel_indices_filtered, pixel_indices_filtered[indices]], dim=0)
    return Pxyz_filtered.numpy(), pixel_indices_filtered.numpy()

def get_xyzrgb(depth, K_cam, scale, rgb):
    """
    根据给定的深度图、相机内参和 RGB 图像生成点云，并返回 (N, 6) 的数组，
    其中前 3 列为 3D 点坐标 (x, y, z)，后 3 列为对应的 RGB 颜色。

    参数:
        depth (np.ndarray): 深度图，形状为 (H, W, C)，通常 C=1
        K_cam (np.ndarray): 相机内参矩阵，形状为 (3, 3)
        scale (int or float): 下采样因子，例如 1, 2, 4, 8
        rgb (np.ndarray): RGB 图像，形状为 (H, W, 3)
    返回:
        xyzrgb (np.ndarray): 点云数组，形状为 (N, 6)，其中前 3 列为 (x,y,z)，后 3 列为 (r,g,b)
    """
    # 根据 scale 对深度图和 RGB 图像进行下采样
    if scale == 1:
        current_depth = depth.copy()
        current_rgb = rgb.copy()
        K_cam_scaled = K_cam.copy()
    else:
        current_depth = max_pooling_downsample(depth, scale)
        current_rgb = max_pooling_downsample(rgb, scale)
        K_cam_scaled = K_cam.copy()
        K_cam_scaled[0, 0] = K_cam_scaled[0, 0]/scale
        K_cam_scaled[1, 1] = K_cam_scaled[1, 1]/scale
        K_cam_scaled[0, 2] = K_cam_scaled[0, 2]/scale
        K_cam_scaled[1, 2] = K_cam_scaled[1, 2]/scale

    # 获取下采样后的图像尺寸
    H, W = current_depth.shape[:2]
    # 生成网格坐标 (注意使用 indexing='xy' 保证横纵坐标正确)
    xx, yy = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy')
    # 生成点云（只计算有效点，结果形状为 (N, 3)）
    xyz, _ = lidar2Pxyz(current_depth, K_cam_scaled, xx, yy, scale)

    # 根据相机内参投影点云到图像平面，获取颜色信息
    fx = K_cam_scaled[0, 0]
    fy = K_cam_scaled[1, 1]
    cx = K_cam_scaled[0, 2]
    cy = K_cam_scaled[1, 2]
    X = xyz[:, 0]
    Y = xyz[:, 1]
    Z = xyz[:, 2]
    # 计算像素坐标 u,v
    u = (fx * X / Z + cx).astype(int)
    v = (fy * Y / Z + cy).astype(int)
    # 裁剪索引，确保在图像有效范围内
    u = np.clip(u, 0, current_rgb.shape[1] - 1)
    v = np.clip(v, 0, current_rgb.shape[0] - 1)
    # 提取颜色值
    colors = current_rgb[v, u, :]  # (N, 3)
    # 合并点云和颜色
    xyzrgb = np.concatenate([xyz, colors], axis=1)  # (N, 6)
    return xyzrgb, K_cam_scaled