import os
import warnings

import numpy as np
import json
import h5py

from PIL import Image
import torch
import torchvision.transforms as T
import torchvision.transforms.functional as TF
from torch.utils.data import Dataset
import glob
from torchvision.transforms import PILToTensor
import math
input_options = ['d', 'rgb', 'rgbd', 'g', 'gd']
__all__ = [
    'NYU',
]


class BaseDataset(Dataset):
    def __init__(self, args, mode):
        self.args = args
        self.mode = mode

    def __len__(self):
        pass

    def __getitem__(self, idx):
        pass

    # A workaround for a pytorch bug
    # https://github.com/pytorch/vision/issues/2194
    class ToNumpy:
        def __call__(self, sample):
            return np.array(sample)


class NYU(BaseDataset):
    def __init__(self, mode, path='../datas/nyudepthv2', num_sample=500, mul_factor=1., num_mask=1, scale_kcam=False,
                 rand_scale=True, *args, **kwargs):
        super(NYU, self).__init__(None, mode)

        self.mode = mode
        self.num_sample = num_sample
        self.num_mask = num_mask
        self.mul_factor = mul_factor
        self.scale_kcam = scale_kcam
        self.rand_scale = rand_scale

        if mode != 'train' and mode != 'val':
            raise NotImplementedError

        height, width = (240, 320)
        crop_size = (228, 304)
        """height,width = (256,342)
        crop_size = (240,320)"""
        """height, width = (228, 304)
        crop_size = (208, 272)"""



        self.height = height
        self.width = width
        self.crop_size = crop_size

        self.Kcam = torch.from_numpy(np.array(
            [
                [5.1885790117450188e+02/2., 0, 3.2558244941119034e+02/2.-8.0],
                [0, 5.1946961112127485e+02/2., 2.5373616633400465e+02/2.-6.0],
                [0, 0, 1.],
            ], dtype=np.float32
        )
        )

        base_dir = path

        self.sample_list = list(sorted(glob.glob(os.path.join(base_dir, mode, "**/**.h5"))))

    def __len__(self):
        if self.mode == 'train':
            return len(self.sample_list)
        elif self.mode == 'val':
            return self.num_mask * len(self.sample_list)
        else:
            raise NotImplementedError

    def __getitem__(self, idx):
        if self.mode == 'train':
            seed = None
            # ★修改：train 模式下真实样本索引 = idx * 6
            real_idx = idx 
        else:  # val
            seed = idx % self.num_mask
            idx  = idx // self.num_mask
            real_idx = idx 

        path_file = self.sample_list[real_idx]

        f = h5py.File(path_file, 'r')
        rgb_h5 = f['rgb'][:].transpose(1, 2, 0)
        dep_h5 = f['depth'][:]

        rgb = Image.fromarray(rgb_h5, mode='RGB')
        dep = Image.fromarray(dep_h5.astype('float32'), mode='F')

        Kcam = self.Kcam.clone()

        if self.mode == 'train':
            if self.rand_scale:
                _scale = np.random.uniform(1.0, 1.5)
            else:
                _scale = 1.0
            scale = int(self.height * _scale)
            degree = np.random.uniform(-5.0, 5.0)
            flip = np.random.uniform(0.0, 1.0)

            if flip > 0.5:
                rgb = TF.hflip(rgb)
                dep = TF.hflip(dep)
                Kcam[0, 2] = rgb.width - 1 - Kcam[0, 2]

            """rgb = TF.rotate(rgb, angle=degree)
            dep = TF.rotate(dep, angle=degree)"""

            # 5.15修改
            """w, h = rgb.size
            cx, cy = Kcam[0,2].item(), Kcam[1,2].item()
            x = cx - w/2
            y = cy - h/2
            theta = math.radians(degree)
            cos_t = math.cos(theta)
            sin_t = math.sin(theta)
            x_rot = x * cos_t - y * sin_t
            y_rot = x * sin_t + y * cos_t
            Kcam[0,2] = x_rot + w/2
            Kcam[1,2] = y_rot + h/2"""
            

            t_rgb = T.Compose([
                T.Resize(scale),
                T.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4),
                T.CenterCrop(self.crop_size),
                # T.ToTensor(),
                # T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
                PILToTensor(),
                lambda x: x.float(), 
            ])

            t_dep = T.Compose([
                T.Resize(scale),
                T.CenterCrop(self.crop_size),
                self.ToNumpy(),
                T.ToTensor()
            ])

            rgb = t_rgb(rgb)
            dep = t_dep(dep)

            if self.scale_kcam:
                Kcam[:2] = Kcam[:2] * _scale

        else:
            t_rgb = T.Compose([
                T.Resize(self.height),
                T.CenterCrop(self.crop_size),
                # T.ToTensor(),
                # T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
                PILToTensor(),
                lambda x: x.float(), 
            ])

            t_dep = T.Compose([
                T.Resize(self.height),
                T.CenterCrop(self.crop_size),
                self.ToNumpy(),
                T.ToTensor()
            ])

            rgb = t_rgb(rgb)
            dep = t_dep(dep)


        if self.mode == 'train':
            dep_sp,uv = self.get_sparse_depth(dep, self.num_sample, self.mode, seed)
            xyz = self.sparse2Pxyz(dep_sp, Kcam)
        elif self.mode == 'val':
            dep_sp, uv = self.get_sparse_depth(dep, self.num_sample, self.mode,seed)
            xyz = self.sparse2Pxyz(dep_sp, Kcam)
        dep_sp *= self.mul_factor
        dep *= self.mul_factor

        view_mat = torch.eye(4)
        data ={'rgb': rgb, 'depth': dep, 'K': Kcam, 'depth_sp': dep_sp, 'xyz': xyz, 'uv': uv,'view_mat': view_mat}
        return data


    def get_sparse_depth(self,dep,num_sample,mode,seed):

        dep_t = torch.as_tensor(dep)       
        C, H, W = dep_t.shape
        assert C == 1, "深度图第一维(通道)必须为 1"

        if num_sample < 1:
            z = torch.zeros_like(dep_t)
            return z, torch.empty((0, 2), dtype=torch.long, device=dep_t.device)

        dep2d    = dep_t[0]                 # (H, W)
        dep_flat = dep2d.reshape(-1)        # (H*W,)

        nz_idx = torch.nonzero(dep_flat > 1e-4,
                           as_tuple=False).squeeze(1)           # (K,)

        if nz_idx.numel() == 0:  
            z = torch.zeros_like(dep_t)
            return z, torch.empty((0, 2), dtype=torch.long, device=dep_t.device)

    # --------- 采样 ----------
        if mode == "val":
             assert seed is not None, "val 模式下必须提供 seed"
             nz_np = nz_idx.cpu().numpy()
             np.random.seed(seed)
             sel_np = np.random.choice(nz_np,
                                  size=min(num_sample, nz_np.size),
                                  replace=False)
             sel = torch.from_numpy(sel_np).long().to(dep_t.device)
        else: 

            perm = torch.randperm(nz_idx.numel(), device=dep_t.device)
            sel  = nz_idx[perm[:num_sample]]

        mask_flat      = torch.zeros_like(dep_flat)
        mask_flat[sel] = 1.
        mask2d = mask_flat.view(H, W)

        sparse2d = dep2d * mask2d
        sparse   = sparse2d.unsqueeze(0)      # (1, H, W)

        v = sel // W
        u = sel % W
        coords = torch.stack([u, v], dim=1).long()  # (N, 2)
        return sparse, coords
    
    def sparse2Pxyz(self,S, K):
        S_t = torch.as_tensor(S).float()      
        if S_t.ndim == 3:                     
            S_t = S_t.squeeze(0)

        H, W = S_t.shape
        xx, yy = torch.meshgrid(
            torch.arange(W, device=S_t.device),
            torch.arange(H, device=S_t.device),
            indexing="xy"
        )

        K_t = torch.as_tensor(K, dtype=torch.float32, device=S_t.device)
        fx, fy, cx, cy = K_t[0, 0], K_t[1, 1], K_t[0, 2], K_t[1, 2]

        S_flat  = S_t.reshape(-1)
        xx_flat = xx.reshape(-1).float()
        yy_flat = yy.reshape(-1).float()

        Px = S_flat * (xx_flat - cx) / fx
        Py = S_flat * (yy_flat - cy) / fy
        Pz = S_flat

        Pxyz = torch.stack([Px, Py, Pz], dim=1)   # (H*W, 3)
        return Pxyz[Pz != 0]   