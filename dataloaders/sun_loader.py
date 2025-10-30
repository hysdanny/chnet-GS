import os
import os.path
import glob
import fnmatch  # pattern matching
import numpy as np
from numpy import linalg as LA
from random import choice
from PIL import Image
import torch
import torch.utils.data as data
import cv2
from transforms import Compose, HorizontalFlip,CenterCrop,Resize,ColorJitter,ToTensor,RandomErasing
input_options = ['d', 'rgb', 'rgbd', 'g', 'gd']
def rgb_read(filename):
    assert os.path.exists(filename), "file not found: {}".format(filename)
    img_file = Image.open(filename)
    # rgb_png = np.array(img_file, dtype=float) / 255.0 # scale pixels to the range [0,1]
    rgb_png = np.array(img_file, dtype='uint8')  # in the range [0,255]
    img_file.close()
    return rgb_png

def depth_read(filename):
    assert os.path.exists(filename), "file not found: {}".format(filename)
    depth_file = Image.open(filename)
    depth = np.array(depth_file, dtype='float32')/10000.0  # scale to meters
    depth = np.expand_dims(depth, -1)  # add a channel dimension
    depth_file.close()
    return depth

def transform(rgb, depth, depth_bfx, K, view_mat,args,split):

    resize_size = (256,342)
    crop_size = (256,320)
    # crop_size = (240,320)
    orig_h = rgb.shape[0]
    orig_w = rgb.shape[1]
    if split == 'train':
        transforms_list = [Resize(resize_size), 
                       CenterCrop(crop_size)]
        transform_geometric = Compose(transforms_list)
        depth = transform_geometric(depth)
        depth_bfx = transform_geometric(depth_bfx)
        if rgb is not None:
            brightness = np.random.uniform(max(0, 1 - args.jitter),
                                       1 + args.jitter)
            contrast = np.random.uniform(max(0, 1 - args.jitter), 1 + args.jitter)
            saturation = np.random.uniform(max(0, 1 - args.jitter),
                                       1 + args.jitter)
            transform_rgb = Compose([
                    ColorJitter(brightness, contrast, saturation, 0),transform_geometric])
            rgb = transform_rgb(rgb)
    else:
        transforms_list = [Resize(resize_size),
                       CenterCrop(crop_size)]
        transform_geometric = Compose(transforms_list)
        depth = transform_geometric(depth)
        depth_bfx = transform_geometric(depth_bfx)
        rgb = transform_geometric(rgb)

    scale_x = resize_size[1] / orig_w
    scale_y = resize_size[0] / orig_h
    K[0, 0] *= scale_x
    K[1, 1] *= scale_y
    K[0, 2] *= scale_x
    K[1, 2] *= scale_y
    offset_x = (resize_size[1] - crop_size[1]) / 2
    offset_y = (resize_size[0] - crop_size[0]) / 2
    K[0, 2] -= offset_x
    K[1, 2] -= offset_y
    return rgb, depth, depth_bfx, K, view_mat

def lidar2Pxyz(S, K):

    # target_num_points = 76800
    target_num_points = 81920

    S = S.squeeze(-1)
    H,W = S.shape
    xx, yy = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy')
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
    mask = (Pz != 0)
    Pxyz_filtered = Pxyz[mask]
    
    pixel_indices_filtered = pixel_indices[mask]
    # 如果点数不足，随机重复部分点
    
    current_num_points = Pxyz_filtered.shape[0]
    if current_num_points < target_num_points:
        num_to_add = target_num_points - current_num_points
        indices = torch.randint(0, current_num_points, (num_to_add,))
        Pxyz_filtered = torch.cat([Pxyz_filtered, Pxyz_filtered[indices]], dim=0)
        pixel_indices_filtered = torch.cat([pixel_indices_filtered, pixel_indices_filtered[indices]], dim=0)
    
    return Pxyz_filtered.numpy() , pixel_indices_filtered.numpy()
"""
def get_xyzrgb(depth, K, rgb):
    # 获取下采样后的图像尺寸
    H, W = depth.shape[:2]
    xx, yy = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy')
    # 生成点云（只计算有效点，结果形状为 (N, 3)）
    xyz = lidar2Pxyz(depth,K, xx, yy)

    # 根据相机内参投影点云到图像平面，获取颜色信息
    fx = K[0, 0]
    fy = K[1, 1]
    cx = K[0, 2]
    cy = K[1, 2]
    X = xyz[:, 0]
    Y = xyz[:, 1]
    Z = xyz[:, 2]
    # 计算像素坐标 u,v
    u = (fx * X / Z + cx).astype(int)
    v = (fy * Y / Z + cy).astype(int)
    # 裁剪索引，确保在图像有效范围内
    u = np.clip(u, 0, rgb.shape[1] - 1)
    v = np.clip(v, 0, rgb.shape[0] - 1)
    # 提取颜色值
    colors = rgb[v, u, :]  # (N, 3)
    # 合并点云和颜色
    xyzrgb = np.concatenate([xyz, colors], axis=1)  # (N, 6)
    return xyzrgb
"""
def get_sparse_depth(dep, num_sample: int):
    """
    dep : np.ndarray 或 torch.Tensor，形状 (H, W, 1)
    返回 : 与 dep 同形状的稀疏深度，类型同输入
    """
    if num_sample < 1:
        return np.zeros_like(dep) if isinstance(dep, np.ndarray) else torch.zeros_like(dep)

    # 统一为 torch，方便采样；结束后再按原类型返回
    is_numpy = isinstance(dep, np.ndarray)
    if is_numpy:
        dep_t = torch.from_numpy(dep)
    else:
        dep_t = dep

    H, W, C = dep_t.shape
    assert C == 1, "depth 最后一维必须为 1"

    dep_flat = dep_t.reshape(-1)             # (H*W)
    nz_idx   = torch.nonzero(dep_flat > 0.0001, as_tuple=False).squeeze(1)
    if nz_idx.numel() == 0:
        mask = torch.zeros_like(dep_t)
        coords = torch.empty((0, 2), dtype=torch.long, device=dep_t.device)
    else:
        sel = nz_idx[torch.randperm(nz_idx.numel())[:num_sample]]
        mask = torch.zeros_like(dep_flat)
        mask[sel] = 1.
        mask = mask.view(H, W, 1)
        # 记录采样点坐标
        v = sel // W  # 行索引
        u = sel % W   # 列索引
        coords = torch.stack([u, v], dim=1)  # 形状为 (num_sample, 2)

    sparse = dep_t * mask                    # (H, W, 1)

    if is_numpy:
        return sparse.numpy(),coords.cpu().numpy()
    return sparse,coords
def sparse2Pxyz(S, K):
    S = S.squeeze(-1)
    H,W = S.shape
    xx, yy = torch.meshgrid(torch.arange(W), torch.arange(H), indexing='xy')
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

    # 去除深度为 0 的点
    mask = (Pz != 0)
    Pxyz_filtered = Pxyz[mask]
    return Pxyz_filtered.numpy() 

class SUNRGBDDataset(data.Dataset):
    def __init__(self, split, args):
        self.split = split
        self.args = args
        self.samples = []
  
        if self.split == 'train':
            txt_path = self.args.data_folder_train_txt
        elif self.split == 'val':
            txt_path = self.args.data_folder_test_txt
        else:
            raise ValueError(f"unknownone split:{self.split}，应为 'train' 或 'val'")

        with open(txt_path, 'r') as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue

                rgb_path = os.path.join(self.args.data_folder,line)
                image_dir = os.path.dirname(rgb_path)
                base_dir = os.path.dirname(image_dir)

                depth_dir = os.path.join(base_dir, 'depth')
                depth_bfx_dir = os.path.join(base_dir, 'depth_bfx')

                depth_files = [f for f in os.listdir(depth_dir) if f.endswith(('.png', '.jpg'))]
                depth_bfx_files = [f for f in os.listdir(depth_bfx_dir) if f.endswith(('.png', '.jpg'))]

                assert len(depth_files) == 1, f"depth 文件数不为 1：{depth_dir}"
                assert len(depth_bfx_files) == 1, f"depth_bfx 文件数不为 1：{depth_bfx_dir}"

                depth_path = os.path.join(depth_dir, depth_files[0])
                depth_bfx_path = os.path.join(depth_bfx_dir, depth_bfx_files[0])

                intrinsic_path = os.path.join(base_dir, 'intrinsics.txt')
                if not os.path.exists(intrinsic_path):
                    intrinsics_folder = os.path.join(base_dir, 'intrinsics')
                    intrinsic_txts = [f for f in os.listdir(intrinsics_folder) if f.endswith('.txt')]
                    intrinsic_path = os.path.join(intrinsics_folder, intrinsic_txts[0])
                extrinsic_path = os.path.join(base_dir, 'extrinsics.txt')
                if not os.path.exists(extrinsic_path):
                    extrinsics_folder = os.path.join(base_dir, 'extrinsics')
                    extrinsic_txts = [f for f in os.listdir(extrinsics_folder) if f.endswith('.txt')]
                    extrinsic_path = os.path.join(extrinsics_folder, extrinsic_txts[0])

                self.samples.append({
                    'rgb': rgb_path,
                    'depth': depth_path,
                    'depth_bfx': depth_bfx_path,
                    'intrinsics': intrinsic_path,
                    'extrinsics': extrinsic_path
                })

    def __len__(self):
        return len(self.samples)

    def __getraw__(self, idx):
        item = self.samples[idx]

        # 加载图像
        rgb = rgb_read(item['rgb'])
        depth = depth_read(item['depth'])
        depth_bfx = depth_read(item['depth_bfx'])
        
        # 加载相机参数
        K = np.loadtxt(item['intrinsics']).reshape(3, 3).astype(np.float32)
        """
        view_mat_orig = np.loadtxt(item['extrinsics'])
        view_mat = np.eye(4, dtype=np.float32)
        view_mat[:3, :4] = view_mat_orig
        view_mat = np.linalg.inv(view_mat)
        """
        view_mat = np.eye(4, dtype=np.float32)
        return rgb, depth, depth_bfx, K, view_mat

    def __getitem__(self, idx):

        erase = RandomErasing(p=0.9,
                      scale=(0.1, 0.6),
                      value=0,
                      inplace=True)
        rgb, depth, depth_bfx, K, view_mat = self.__getraw__(idx)
        rgb, depth, depth_bfx, K, view_mat = transform(rgb, depth, depth_bfx, K, view_mat,self.args,self.split)
        depth_erase = erase(depth)

        # raw
        Pxyz_raw,pixel_indices_raw = lidar2Pxyz(depth,K)

        # sample
        num_sample = self.args.num_sample
        depth_sample,pixel_indices_sample = get_sparse_depth(depth_bfx, num_sample)
        Pxyz_sample = sparse2Pxyz(depth_sample, K)

        # maga
        mask_depth = (depth_erase<=0.2).astype(np.float32)
        depth_maga = depth_bfx*(1.-mask_depth)
        # sample maga
        mask_sample = (depth_sample<=0.2).astype(np.float32)
        depth_sample_maga = depth_bfx * (1. - mask_sample)
        candidates = {
            'rgb': rgb, 
            'depth_sample': depth_sample,
            'depth_raw': depth,
            'depth_bfx': depth_bfx,
            'K': K,
            'view_mat': view_mat,
            'Pxyz_sample': Pxyz_sample,
            'pixel_indices_sample': pixel_indices_sample,
            'Pxyz_raw': Pxyz_raw,
            'pixel_indices_raw': pixel_indices_raw,

            'depth_maga': depth_maga,
            'depth_sample_maga': depth_sample_maga,
            'mask_depth': mask_depth,
            'mask_sample': mask_sample
        }
        to_tensor = ToTensor()
        items = {
            key: (to_tensor(val).float() if isinstance(val, np.ndarray) else val)
            for key, val in candidates.items() if val is not None
        }

        return items



