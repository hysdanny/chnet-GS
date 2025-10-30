import torch
import torch.nn as nn
import os
from PIL import Image
import torch.nn.functional as F
loss_names = ['l1', 'l2']
import cv2
import numpy as np
from pytorch3d.loss import chamfer_distance

def batch_gaussian_blur(depth_batch: torch.Tensor,
                           ksize: int = 15,
                           sigma: float = 5.0) -> torch.Tensor:
    """
    对形状 (B,1,H,W) 的深度张量逐张做 OpenCV 高斯模糊，
    返回同形状的张量（不保留梯度）。

    Parameters
    ----------
    depth_batch : torch.Tensor  # (B,1,H,W)  float32 / float16 / float64
    ksize       : int           # 卷积核大小（奇数）
    sigma       : float         # σ
    """
    if depth_batch.ndim != 4 or depth_batch.size(1) != 1:
        raise ValueError("输入必须是 (B,1,H,W)")

    B, _, H, W = depth_batch.shape
    depth_blur_list = []

    with torch.no_grad():  # 全程不记录梯度
        for i in range(B):
            # 1. tensor -> numpy, float32 是 OpenCV 最友好格式
            d_np = depth_batch[i, 0].cpu().numpy().astype(np.float32)

            # 2. 高斯模糊（BORDER_REPLICATE 防止边界变暗）
            d_blur = cv2.GaussianBlur(d_np,
                                      ksize=(ksize, ksize),
                                      sigmaX=sigma,
                                      borderType=cv2.BORDER_REPLICATE)

            depth_blur_list.append(torch.from_numpy(d_blur))

    # 3. 拼回批次张量，形状保持 (B,1,H,W)
    depth_blur = torch.stack(depth_blur_list, dim=0).unsqueeze(1)

    # 4. 放回原设备 / dtype
    depth_blur = depth_blur.to(depth_batch.device, depth_batch.dtype)
    return depth_blur

class MaskedMSELoss(nn.Module):
    def __init__(self):
        super(MaskedMSELoss, self).__init__()

    def forward(self, pred, target):
        assert pred.dim() == target.dim(), "inconsistent dimensions"
        valid_mask = (target > 0).detach()
        diff = target - pred
        diff = diff[valid_mask]
        self.loss = (diff**2).mean()
        return self.loss

class MaskedL1Loss(nn.Module):
    def __init__(self):
        super(MaskedL1Loss, self).__init__()

    def forward(self, pred, target, weight=None):
        assert pred.dim() == target.dim(), "inconsistent dimensions"
        valid_mask = (target > 0).detach()
        diff = target - pred
        diff = diff[valid_mask]
        self.loss = diff.abs().mean()
        return self.loss

import torch
import torch.nn as nn

class multi_MaskedMSELoss(nn.Module):
    def __init__(self, weights=(100, 1)):
        super().__init__()
        self.weights = weights

    def mse(self, pred, target):
        valid_mask = (target > 0).detach()
        diff = target - pred
        diff = diff[valid_mask]
        return (diff**2).mean()

    def normalize(self, x):
        """将 x 归一化到 (0, 1)，只在有效区域上计算 min/max"""
        valid_mask = (x > 0)
        x_valid = x[valid_mask]
        if x_valid.numel() == 0:
            return x  # 避免空tensor导致错误
        min_val = x_valid.min()
        max_val = x_valid.max()
        scale = max_val - min_val
        if scale == 0:
            return x * 0  # 或者返回全 0
        x_norm = (x - min_val) / scale
        return x_norm
    

    def forward(self, outputs, target):
        losses = []
        for i, (pred, weight) in enumerate(zip(outputs, self.weights)):
            if i == 1:
                pred = self.normalize(pred)
                target_norm = self.normalize(target)
                losses.append(weight * self.mse(pred, target_norm))
            elif i==2:
                losses.append(weight * self.mse(pred, target))

        return losses
class Loss_with_laplace(nn.Module):
    def __init__(self):
        super(Loss_with_laplace, self).__init__()
        self.laplace = torch.tensor([[0, 1, 0],
                                     [1, -4, 1],
                                     [0, 1, 0]], dtype=torch.float32, requires_grad=False).view(1, 1, 3, 3).cuda()

    def forward(self, output, gt, mask=None):
        b_gt = torch.conv2d(gt, self.laplace, stride=1, padding=1)
        b_out = torch.conv2d(output, self.laplace, stride=1, padding=1)
        b_loss = torch.sqrt(torch.mean((b_gt - b_out) ** 2))

        err = output - gt
        if mask is not None:
            mask_g = (mask == 0).detach() & (gt > 1e-5).detach()
        else:
            mask_g = (gt > 1e-5).detach()

        mse_loss = torch.sqrt(torch.mean((err[mask_g]) ** 2))

        return 0.8 * mse_loss + 0.2 * b_loss
class MSMSE(nn.Module):
    """
    Multi-Scale MSE
    """

    def __init__(self, deltas=(2 ** (-5 * 2), 2 ** (-4 * 2), 2 ** (-3 * 2), 2 ** (-2 * 2), 2 ** (-1 * 2), 1)):
        super().__init__()
        self.deltas = deltas

    def mse(self, est, gt):
        valid = (gt > 1e-3).float()
        loss = est * valid - gt * valid
        return (loss ** 2).mean()

    def forward(self, outputs, target):
        loss = [delta * self.mse(ests, target) for ests, delta in zip(outputs, self.deltas)]
        return loss

    
class MultiMaskedMSELoss(nn.Module):
    def __init__(self, weights=(0.3, 100., 1.), delta=0.10):
        super().__init__()
        self.weights = weights
        self.delta   = delta          # 希望 Σα 至少达到 delta

    @staticmethod
    def mse(pred, target):
        valid = (target > 0).detach()
        return ((pred - target)[valid] ** 2).mean()

    @staticmethod
    def normalize(x):
        valid = x[x > 0]
        if valid.numel() == 0:
            return x
        mn, mx = valid.min(), valid.max()
        return (x - mn) / (mx - mn) if mx > mn else x * 0

    def forward(self, outputs, target):
        losses = []
        for idx, (pred, w) in enumerate(zip(outputs, self.weights)):
            if idx == 0:                       # Σα coverage → 仅计算 coverage loss
                deficit = torch.clamp(self.delta - pred, min=0.)
                loss_cov = deficit.mean()
                losses.append(w * loss_cov)

            elif idx == len(outputs) - 1:      # 最后一个输出：直接与 GT 做 MSE
                losses.append(w * self.mse(pred, target))

            else:                              # 中间输出（渲染头）：先归一化再比
                pred_n   = self.normalize(pred)
                target_n = self.normalize(target)
                losses.append(w * self.mse(pred_n, target_n))

        return losses   

"""class MultiMaskedMSELoss(nn.Module):
    def __init__(self, weights=(0.3, 100., 1.), delta=0.10, neigh_ratio=0.5):

        super().__init__()
        self.weights  = weights
        self.delta    = delta
        self.neigh_r  = neigh_ratio

    # ---------- 工具函数 ----------
    @staticmethod
    def mse(pred, target):
        valid = (target > 0).detach()
        return ((pred - target)[valid] ** 2).mean()

    @staticmethod
    def normalize(x):
        valid = x[x > 0]
        if valid.numel() == 0:
            return x
        mn, mx = valid.min(), valid.max()
        return (x - mn) / (mx - mn) if mx > mn else x * 0

    @staticmethod
    def build_neigh_mask(uv, H, W, r):

        B, N, _ = uv.shape
        mask = torch.zeros((B, 1, H, W), device=uv.device)
        yy, xx = torch.meshgrid(
            torch.arange(-r, r + 1, device=uv.device),
            torch.arange(-r, r + 1, device=uv.device),
            indexing='ij'
        )
        disk = ((yy ** 2 + xx ** 2) <= r * r).float()  # (2r+1)^2
        for b in range(B):
            for u, v in uv[b]:
                u, v = int(u), int(v)
                y0, y1 = max(0, v - r), min(H, v + r + 1)
                x0, x1 = max(0, u - r), min(W, u + r + 1)
                ky0, ky1 = y0 - (v - r), y1 - (v - r)
                kx0, kx1 = x0 - (u - r), x1 - (u - r)
                mask[b, 0, y0:y1, x0:x1] = torch.maximum(
                mask[b, 0, y0:y1, x0:x1],
                disk[ky0:ky1, kx0:kx1]
            )
        return mask

    # ---------- 前向 ----------
    def forward(self, outputs, target, batch_data):

        losses = []
        H, W = target.shape[-2:]

        # 预先计算一次邻域掩膜
        uv  = batch_data['uv']                # (B,N,2)
        B, N, _ = uv.shape
        d   = ((H * W) / N) ** 0.5            # 平均点间距
        r   = int(round(self.neigh_r * d))    # 邻域半径
        neigh_mask = self.build_neigh_mask(uv, H, W, r)  # (B,1,H,W)

        for idx, (pred, w) in enumerate(zip(outputs, self.weights)):

            if idx == 0:                       # Σα coverage  (pred == alpha_map)
                deficit = torch.clamp(self.delta - pred, min=0.) * neigh_mask
                # 只在邻域内部平均
                loss_cov = deficit.sum() / neigh_mask.sum().clamp(min=1)
                losses.append(w * loss_cov)

            elif idx == len(outputs) - 1:      # refine 头
                losses.append(w * self.mse(pred, target))

            else:                              # 渲染头
                losses.append(w * self.mse(self.normalize(pred),
                                            self.normalize(target)))

        return losses"""


"""class MultiMaskedMSELoss(nn.Module):
    def __init__(self, weights=(0.3, 10., 1.), delta=0.10, neigh_ratio=0.5):
        super().__init__()
        self.weights   = weights
        self.delta     = delta
        self.neigh_k   = neigh_ratio       # r = k·√(HW/N)

    # ---------- util ----------
    @staticmethod
    def masked_mse(pred, target, mask):
        diff = (pred - target) * mask
        return (diff.pow(2).sum() / mask.sum().clamp(min=1)).float()
    
    @staticmethod
    def mse(pred, target):
        valid = (target > 0).detach()
        return ((pred - target)[valid] ** 2).mean()

    @staticmethod
    def normalize(x):
        valid = x[x > 0]
        if valid.numel() == 0:
            return x
        mn, mx = valid.min(), valid.max()
        return (x - mn) / (mx - mn) if mx > mn else x * 0

    # ---------- build local mask ----------
    def build_neigh_mask(self, uv, H, W):

        B, N, _ = uv.shape
        r = int(round(self.neigh_k * ((H * W / N) ** 0.5)))  # 半个平均间距
        L = 2 * r + 1                                        # 正方形边长

        square = torch.ones((L, L), device=uv.device)        # ← 正方形核

        mask = torch.zeros((B, 1, H, W), device=uv.device)
        for b in range(B):
            for u, v in uv[b]:
                u, v = int(u), int(v)
                y0, y1 = max(0, v - r), min(H, v + r + 1)
                x0, x1 = max(0, u - r), min(W, u + r + 1)
    
                ky0, ky1 = y0 - (v - r), y1 - (v - r)
                kx0, kx1 = x0 - (u - r), x1 - (u - r)

                mask[b, 0, y0:y1, x0:x1] = torch.maximum(
                mask[b, 0, y0:y1, x0:x1],
                square[ky0:ky1, kx0:kx1]               # 正方形片段
            )
        return mask        # 1 in neighbour, 0 elsewhere

    # ---------- forward ----------
    def forward(self, outputs, target, batch_data):
    

        alpha_map, depth_r, depth_f = outputs
        B, _, H, W = alpha_map.shape
        uv = batch_data['uv']                      # (B,N,2)

        # neighbour mask & gt valid mask
        neigh_mask = self.build_neigh_mask(uv, H, W)       # (B,1,H,W)
        gt_mask    = (target > 0).float()                  # (B,1,H,W)
        valid_mask = neigh_mask * gt_mask                  # 仅在局部且有 GT

        losses = []

        # 1) coverage loss (仅邻域)
        deficit = torch.clamp(self.delta - alpha_map, min=0.) * neigh_mask
        loss_cov = deficit.sum() / neigh_mask.sum().clamp(min=1)
        losses.append(self.weights[0] * loss_cov)

        # 2) render depth loss (局部 + norm)
        depth_r_n = self.normalize(depth_r)
        targ_n    = self.normalize(target)
        loss_r    = self.masked_mse(depth_r, target, valid_mask)
        losses.append(self.weights[1] * loss_r)

        # 3) refine depth loss (局部)
        loss_f    = self.mse(depth_f, target)
        losses.append(self.weights[2] * loss_f)

        return losses"""


# import torch
# import torch.nn as nn

# loss_names = ['l1', 'l2']

# def cal_weight(lidar_weight, L1_ratio):
#     # lidar_weight = loss_ori / (loss_extra*L1_ratio + loss_lidar)    
#     extra_weight = lidar_weight * L1_ratio

#     return extra_weight, lidar_weight

# class MaskedMSELoss(nn.Module):
#     def __init__(self):
#         super(MaskedMSELoss, self).__init__()

#     def forward(self, pred, target, lidar_mask):
#         assert pred.dim() == target.dim(), "inconsistent dimensions"
#         lidar_weight = 1
        
#         valid_mask = (target > 0).detach()
#         extra_mask = (valid_mask.int() - (valid_mask * lidar_mask).int()).bool()
#         diff = target - pred
        
#         #############################
#         extra_num = (extra_mask > 0).sum()
#         lidar_num = (valid_mask * lidar_mask > 0).sum()
        
#         extra_diff = (diff[extra_mask]**2).sum()
#         lidar_diff = (diff[valid_mask * lidar_mask]**2).sum()

#         loss_extra = (extra_diff) / (extra_num + lidar_num)
#         loss_lidar = (lidar_diff) / (extra_num + lidar_num)
#         extra_diff_L1 = (diff[extra_mask]).abs().sum()
#         lidar_diff_L1 = (diff[valid_mask * lidar_mask]).abs().sum()
#         loss_extra_L1 = (extra_diff_L1) / (extra_num + lidar_num)
#         loss_lidar_L1 = (lidar_diff_L1) / (extra_num + lidar_num)
#         L1_ratio = (loss_extra_L1 / loss_lidar_L1).detach().item()
#         L2_ratio = (loss_extra / loss_lidar).detach().item()
#         num_ratio = (extra_num / lidar_num).detach().item()
#         #############################

#         diff = diff[valid_mask]
#         self.loss = (diff**2).mean()

#         return self.loss, L1_ratio, L2_ratio, num_ratio, loss_lidar.detach().item()

# class MaskedL1Loss(nn.Module):
#     def __init__(self):
#         super(MaskedL1Loss, self).__init__()

#     def forward(self, pred, target, weight=None):
#         assert pred.dim() == target.dim(), "inconsistent dimensions"
#         valid_mask = (target > 0).detach()
#         diff = target - pred
#         diff = diff[valid_mask]
#         self.loss = diff.abs().mean()
#         return self.loss


import torch
import torch.nn as nn
from pytorch3d.loss import chamfer_distance
from pytorch3d.ops import knn_points


class AuxCDMSE_MainMSE_Loss(nn.Module):
    """
    losses = [
        w_cd_aux * CD(aux→GT) ,
        w_cov    * Coverage(GT→aux) ,
        w_mse_aux  * MSE(aux, depthGT) ,
        w_mse_main * MSE(main, depthGT)
    ]
    """
    def __init__(self, weights=(1.0, 0.3, 10.0, 1.0)):
        super().__init__()
        (self.w_cd_aux,
         self.w_cov,
         self.w_mse_aux,
         self.w_mse_main) = weights

    # ---------- util ----------
    @staticmethod
    def _pixel_mse(pred, target):
        mask = target > 0
        diff = (pred - target)[mask]
        return (diff**2).mean() if diff.numel() else pred.new_tensor(0.)

    @staticmethod
    def _normalize(x):
        """按 valid 区域归一化到 (0,1)"""
        mask = x > 0
        if not mask.any():
            return x
        x_valid = x[mask]
        minv, maxv = x_valid.min(), x_valid.max()
        scale = maxv - minv
        return torch.zeros_like(x) if scale == 0 else (x - minv) / scale

    @staticmethod
    def _depth2pc(depth, K):
        B, _, H, W = depth.shape
        device, dtype = depth.device, depth.dtype

        ys, xs = torch.meshgrid(
            torch.arange(H, device=device, dtype=dtype),
            torch.arange(W, device=device, dtype=dtype),
            indexing='ij'
        )
        xy1 = torch.stack((xs, ys, torch.ones_like(xs)), 0)
        xy1 = xy1.reshape(3, -1).unsqueeze(0).repeat(B, 1, 1)      # (B,3,N)

        pts_cam = torch.bmm(torch.inverse(K).to(dtype), xy1)
        depth_flat = depth.reshape(B, 1, -1)
        pts = pts_cam * depth_flat                                  # (B,3,N)

        mask   = depth_flat.squeeze(1) > 0
        counts = mask.sum(1).tolist()
        Nmax   = max(counts) if counts else 1
        pc_batch = []
        for b, cnt in enumerate(counts):
            pc = pts[b, :, mask[b]].T                               # (Ni,3)
            pad = torch.full((Nmax - cnt, 3), float('nan'),
                             device=device, dtype=dtype)
            pc_batch.append(torch.cat([pc, pad], 0))
        return torch.stack(pc_batch, 0)                             # (B,Nmax,3)

    # ---------- forward ----------
    def forward(self, outputs, target, batch_data):
        assert 'K' in batch_data, "`batch_data` 必须含 'K'"
        K = batch_data['K']                                         # (B,3,3)

        pred_aux, pred_main = outputs                               # aux, main
        pc_aux = self._depth2pc(pred_aux, K)
        pc_gt  = self._depth2pc(target,   K)

        # ---------- 单向 CD：aux → GT ----------
        mask_aux = ~torch.isnan(pc_aux[..., 0])
        mask_gt  = ~torch.isnan(pc_gt[..., 0])
        cd_list, cov_list = [], []
        for p_pc, t_pc, m_p, m_t in zip(pc_aux, pc_gt, mask_aux, mask_gt):
            p_pc = p_pc[m_p];  t_pc = t_pc[m_t]                     # 去 NaN
            if p_pc.numel() == 0 or t_pc.numel() == 0:
                cd_list.append(pred_aux.new_tensor(0.))
                cov_list.append(pred_aux.new_tensor(0.))
                continue
            # aux → GT  (CD)
            if self.w_cd_aux == 0:
                cd_list.append(pred_aux.new_tensor(0.))
            else: 
                d_s2t, _ ,_= knn_points(p_pc.unsqueeze(0), t_pc.unsqueeze(0),
                                   K=1, return_nn=False)
                cd_list.append(d_s2t.mean())          # 单向均值                

            # GT → aux (Coverage)
            d_t2s, _,_ = knn_points(t_pc.unsqueeze(0), p_pc.unsqueeze(0),
                                   K=1, return_nn=False)
            cov_list.append(d_t2s.mean())

        cd_aux  = torch.stack(cd_list).mean()
        cov_loss = torch.stack(cov_list).mean()

        # ---------- 像素级 MSE ----------
        mse_aux  = self._pixel_mse(self._normalize(pred_aux), self._normalize(target)) if self.w_mse_aux  else pred_aux.new_tensor(0.)
        mse_main = self._pixel_mse(pred_main, target)

        # ---------- assemble ----------
        losses = [
            self.w_cd_aux  * cd_aux,
            self.w_cov     * cov_loss,
            self.w_mse_aux * mse_aux,
            self.w_mse_main* mse_main
        ]
        return losses
