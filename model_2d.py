import torch
import torch.nn as nn
from scipy.stats import truncnorm
import math
from pvcnn.pvcnn_unet_2d import *
expansion = 1

import time
import matplotlib.pyplot as plt
import numpy as np
import os
from torchvision.transforms import functional as F
global_save_time = None


def save_render_lidar_colormap(render_lidar, stage, epoch):
    global global_save_time

    if global_save_time is None:
        global_save_time = time.strftime('%Y-%m-%d@%H-%M')

    render_lidar_np = render_lidar[0].detach().cpu().numpy().sum(axis=0)
    render_lidar_np = (render_lidar_np - np.min(render_lidar_np)) / (np.max(render_lidar_np) - np.min(render_lidar_np))

    depth_colored = 255 * plt.cm.jet(render_lidar_np)[:, :, :3]

    folder_name = f"epoch_{epoch}"
    save_dir = os.path.join("imvis", global_save_time, folder_name)
    os.makedirs(save_dir, exist_ok=True)

    filename = os.path.join(save_dir, f"depth_{stage}.png")
    plt.imsave(filename, depth_colored.astype('uint8'))



def Conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


def Conv3x3(in_planes, out_planes, stride=1, groups=1, dilation=1):
    """3x3 convolution with padding"""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride,
                     padding=dilation, groups=groups, bias=False, dilation=dilation)


class Basic2d(nn.Module):
    def __init__(self, in_channels, out_channels, norm_layer=None, kernel_size=3, padding=1):
        super().__init__()
        if norm_layer:
            conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                             stride=1, padding=padding, bias=False)
        else:
            conv = nn.Conv2d(in_channels=in_channels, out_channels=out_channels, kernel_size=kernel_size,
                             stride=1, padding=padding, bias=True)
        self.conv = nn.Sequential(conv, )
        if norm_layer:
            self.conv.add_module('bn', norm_layer(out_channels))
        self.conv.add_module('relu', nn.ReLU(inplace=True))

    def forward(self, x):
        out = self.conv(x)
        return out


class Basic2dTrans(nn.Module):
    def __init__(self, in_channels, out_channels, output_padding,norm_layer=None):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self.conv = nn.ConvTranspose2d(in_channels=in_channels, out_channels=out_channels, kernel_size=3,
                                       stride=2, padding=1, output_padding=output_padding, bias=False)
        self.bn = norm_layer(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv(x)
        out = self.bn(out)
        out = self.relu(out)
        return out


class FastGuide(nn.Module):
    def __init__(self, input_planes, norm_layer=None):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self.expansion_ratio = 3
        self.conv1 = Basic2d(input_planes, input_planes, None)
        self.weight_expansion = Basic2d(input_planes, input_planes * self.expansion_ratio, norm_layer, kernel_size=1, padding=0)

        self.conv2 = Basic2d(input_planes, input_planes, norm_layer, kernel_size=1, padding=0)
        self.conv3 = Basic2d(input_planes, input_planes)

    def forward(self, input, weight):
        weight = self.conv1(weight)
        weight = self.weight_expansion(weight)

        kernels = torch.chunk(weight, self.expansion_ratio, 1)
    
        # kernels = [torch.sigmoid(k) for k in kernels] # 新增一行
        splits = []

        for i in range(self.expansion_ratio):
            splits.append(input*kernels[i])
        out = sum(splits)
        out = self.conv2(out)


        avg_out = torch.mean(weight, dim=1, keepdim=True)
        out = self.conv3(out * avg_out)

        # return input+out # 添加input以保留原始信息
        return out


class BasicBlock(nn.Module):
    __constants__ = ['downsample']

    def __init__(self, inplanes, planes, stride=1, downsample=None, norm_layer=None, act=True):
        super().__init__()
        if norm_layer is None:
            norm_layer = nn.BatchNorm2d
        self.conv1 = Conv3x3(inplanes, planes, stride)
        self.bn1 = norm_layer(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = Conv3x3(planes, planes)
        self.bn2 = norm_layer(planes)
        self.downsample = downsample
        self.stride = stride
        self.act = act

    def forward(self, x):
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        if self.act:
            out = self.relu(out)
        return out


def visualize_attention(w1, w2, save_path="w1_w2_comparison.png"):
    """
    可视化 w1 和 w2 的权重分布，并将它们的响应差异以热图方式展示。
    """
    # 计算通道均值
    w1_mean = w1.mean(dim=1).squeeze(0).cpu().detach().numpy()  # 形状 (H, W)
    w2_mean = w2.mean(dim=1).squeeze(0).cpu().detach().numpy()  # 形状 (H, W)

    # 归一化 (Min-Max 归一化到 0-1)
    w1_norm = (w1_mean - w1_mean.min()) / (w1_mean.max() - w1_mean.min() + 1e-6)
    w2_norm = (w2_mean - w2_mean.min()) / (w2_mean.max() - w2_mean.min() + 1e-6)

    # 计算 w1 - w2 的差异
    diff = w1_norm - w2_norm

    # 创建子图
    fig, axs = plt.subplots(1, 3, figsize=(15, 5))

    # 可视化 w1
    axs[0].imshow(w1_norm, cmap="jet")
    axs[0].set_title("w1 Attention")
    axs[0].axis("off")

    # 可视化 w2
    axs[1].imshow(w2_norm, cmap="jet")
    axs[1].set_title("w2 Attention")
    axs[1].axis("off")

    # 可视化 w1 - w2 的差异
    im = axs[2].imshow(diff, cmap="bwr", vmin=-1, vmax=1)  # bwr 颜色映射：红色 w1 大，蓝色 w2 大
    axs[2].set_title("w1 - w2 Difference")
    axs[2].axis("off")

    # 添加颜色条
    fig.colorbar(im, ax=axs[2], fraction=0.046, pad=0.04)

    # 保存图片
    plt.tight_layout()
    plt.savefig(save_path, dpi=300)
    plt.show()


class SelectFusion(nn.Module):
    def __init__(self, channels):
        super(SelectFusion, self).__init__()
        self.expansion_ratio = 2
        
        self.conv1 = nn.Conv2d(channels, channels, 1, 1, 0)
        self.conv2 = nn.Conv2d(channels, channels, 1, 1, 0)
        
        self.conv3 = nn.Conv2d(channels, channels, 3, 1, 1)
        self.conv4 = nn.Conv2d(channels, channels, 3, 1, 1)
        
        self.conv5 = nn.Conv2d(channels, channels, 1, 1, 0)
        self.conv6 = nn.Conv2d(channels, channels, 1, 1, 0)
        
        self.conv7 = nn.Conv2d(channels, channels, 1, 1, 0)
        
        self.sigmoid = nn.Sigmoid()
    
    def forward(self, feature1, feature2):
        """
        feature1: (B, C, H, W)
        feature2: (B, C, H, W)
        return: (B, C, H, W) 逐像素融合后的特征
        """
        assert feature1.shape == feature2.shape, "Input feature shapes must match."
        
        # 连接输入特征
        combined_features = feature1 - feature2
        
        # 提取融合特征
        fused = self.conv1(combined_features)
        
        # 计算加权注意力
        w1 = self.sigmoid(self.conv3(fused))
        w2 = self.sigmoid(self.conv4(fused))
        # visualize_attention(w1, w2)
        
        # 融合权重后的特征
        merge1 = self.conv5(w1 * feature1)
        merge2 = self.conv6(w2 * feature2)
        
        # 最终融合
        fused_feature = self.conv7(merge1 + merge2)
        
        return fused_feature


class CHNet(nn.Module):
    def __init__(self, block=BasicBlock, bc=16, img_layers=[2, 2, 2, 2, 2],
                 depth_layers=[2, 2, 2, 2, 2], norm_layer=nn.BatchNorm2d):
        super().__init__()
        self._norm_layer = norm_layer
        # self.pvcnn = Regressor(bc, 3)
        self.pvcnn = Regressor2D()

        self.conv_img = Basic2d(3, bc * 2, norm_layer=norm_layer, kernel_size=5, padding=2)
        in_channels = bc * 2
        self.inplanes = in_channels
        self.layer1_img = self._make_layer(block, in_channels * 2, img_layers[0], stride=2)

        self.guide1_1 = FastGuide(in_channels * 2, norm_layer)
        # self.guide1_2 = FastGuide(in_channels * 2, norm_layer)
        self.inplanes = in_channels * 2 * expansion
        self.layer2_img = self._make_layer(block, in_channels * 4, img_layers[1], stride=2)

        self.guide2_1 = FastGuide(in_channels * 4, norm_layer)
        # self.guide2_2 = FastGuide(in_channels * 4, norm_layer)
        self.inplanes = in_channels * 4 * expansion
        self.layer3_img = self._make_layer(block, in_channels * 8, img_layers[2], stride=2)

        self.guide3_1 = FastGuide(in_channels * 8, norm_layer)
        # self.guide3_2 = FastGuide(in_channels * 8, norm_layer)
        self.inplanes = in_channels * 8 * expansion
        self.layer4_img = self._make_layer(block, in_channels * 8, img_layers[3], stride=2)

        self.guide4_1 = FastGuide(in_channels * 8, norm_layer)
        # self.guide4_2 = FastGuide(in_channels * 8, norm_layer)
    
        self.conv_lidar_combine = Basic2d(2, bc, norm_layer=None, kernel_size=3, padding=1)
        self.fuse_weight_head = nn.Sequential(nn.Conv2d(2, bc, 3, 1, 1), nn.ReLU(inplace=True),nn.Conv2d(bc, 1, 1))
        self.conv_lidar_fused = Basic2d(1, bc, norm_layer=None, kernel_size=3, padding=1)

        self.conv_lidar = Basic2d(bc, bc * 2, norm_layer=None, kernel_size=5, padding=2)
        self.inplanes = in_channels
        self.layer1_lidar = self._make_layer(block, in_channels * 2, depth_layers[0], stride=2)
        self.inplanes = in_channels * 2 * expansion
        self.layer2_lidar = self._make_layer(block, in_channels * 4, depth_layers[1], stride=2)
        self.inplanes = in_channels * 4 * expansion
        self.layer3_lidar = self._make_layer(block, in_channels * 8, depth_layers[2], stride=2)
        self.inplanes = in_channels * 8 * expansion
        self.layer4_lidar = self._make_layer(block, in_channels * 8, depth_layers[3], stride=2)

        # self.conv_render_lidar = Basic2d(1, bc * 2, norm_layer=None, kernel_size=5, padding=2)
        # self.inplanes = in_channels
        # self.layer1_render_lidar = self._make_layer(block, in_channels * 2, depth_layers[0], stride=2)
        # self.inplanes = in_channels * 2 * expansion
        # self.layer2_render_lidar = self._make_layer(block, in_channels * 4, depth_layers[1], stride=2)
        # self.inplanes = in_channels * 4 * expansion
        # self.layer3_render_lidar = self._make_layer(block, in_channels * 8, depth_layers[2], stride=2)

        self.conv_render_lidar_aux = Basic2d(1, bc * 2, norm_layer=None, kernel_size=5, padding=2)
        self.inplanes = in_channels
        self.layer1_render_lidar_aux = self._make_layer(block, in_channels * 2, depth_layers[0], stride=2)
        self.inplanes = in_channels * 2 * expansion
        self.layer2_render_lidar_aux = self._make_layer(block, in_channels * 4, depth_layers[1], stride=2)
        self.inplanes = in_channels * 4 * expansion
        self.layer3_render_lidar_aux = self._make_layer(block, in_channels * 8, depth_layers[2], stride=2)
        self.inplanes = in_channels * 8 * expansion
        self.layer4_render_lidar_aux = self._make_layer(block, in_channels * 8, depth_layers[3], stride=2)

        # self.inplanes = in_channels * 2 * expansion
        # self.layer1_render_lidar_trans = self._make_layer(block, in_channels * 2, depth_layers[0], stride=1)
        # self.inplanes = in_channels * 4 * expansion
        # self.layer2_render_lidar_trans = self._make_layer(block, in_channels * 4, depth_layers[1], stride=1)
        # self.inplanes = in_channels * 8 * expansion
        # self.layer3_render_lidar_trans = self._make_layer(block, in_channels * 8, depth_layers[2], stride=1)

        # self.layer1_render_lidar_up1 = Basic2dTrans(in_channels * 2, in_channels, norm_layer)
        # self.layer1_render_lidar_upconv = nn.Sequential(block(bc * 2, bc * 2, norm_layer=norm_layer, act=False),
        #                                nn.Conv2d(bc * 2, 1, kernel_size=3, stride=1, padding=1))

        # self.layer2_render_lidar_up1 = Basic2dTrans(in_channels * 4, in_channels * 2, norm_layer)
        # self.layer2_render_lidar_up2 = Basic2dTrans(in_channels * 2, in_channels, norm_layer)
        # self.layer2_render_lidar_upconv = nn.Sequential(block(bc * 2, bc * 2, norm_layer=norm_layer, act=False),
        #                                nn.Conv2d(bc * 2, 1, kernel_size=3, stride=1, padding=1))
        
        # self.layer3_render_lidar_up1 = Basic2dTrans(in_channels * 8, in_channels * 4, norm_layer)
        # self.layer3_render_lidar_up2 = Basic2dTrans(in_channels * 4, in_channels * 2, norm_layer)
        # self.layer3_render_lidar_up3 = Basic2dTrans(in_channels * 2, in_channels, norm_layer)
        # self.layer3_render_lidar_upconv = nn.Sequential(block(bc * 2, bc * 2, norm_layer=norm_layer, act=False),
        #                                 nn.Conv2d(bc * 2, 1, kernel_size=3, stride=1, padding=1))
        
        # self.guide1_2 = FastGuide(in_channels * 2, norm_layer)
        # self.guide2_2 = FastGuide(in_channels * 4, norm_layer)
        # self.guide3_2 = FastGuide(in_channels * 8, norm_layer)
        # self.guide4_2 = FastGuide(in_channels * 8, norm_layer)


        self.layer1d = Basic2dTrans(in_channels * 2, in_channels, 1,norm_layer)
        self.layer2d = Basic2dTrans(in_channels * 4, in_channels * 2, 1,norm_layer)

        # 228*304分辨率
        self.layer3d = Basic2dTrans(in_channels * 8, in_channels * 4,(0,1), norm_layer)
        self.layer4d = Basic2dTrans(in_channels * 8, in_channels * 8,(0,1), norm_layer)

        """self.layer3d = Basic2dTrans(in_channels * 8, in_channels * 4,1, norm_layer)
        self.layer4d = Basic2dTrans(in_channels * 8, in_channels * 8,1, norm_layer)"""

        self.conv_ob = nn.Sequential(block(bc * 2, bc * 2, norm_layer=norm_layer, act=False),
                                       nn.Conv2d(bc * 2, 1, kernel_size=3, stride=1, padding=1))
        self.conv_unob = nn.Sequential(block(bc * 2, bc * 2, norm_layer=norm_layer, act=False),
                                       nn.Conv2d(bc * 2, 1, kernel_size=3, stride=1, padding=1))
        self.ref = block(bc * 2, bc * 2, norm_layer=norm_layer, act=False)

        self.select1 = SelectFusion(in_channels * 2)
        self.select2 = SelectFusion(in_channels * 4)
        self.select3 = SelectFusion(in_channels * 8)
        self.select4 = SelectFusion(in_channels * 8)

        self._initialize_weights()

    # forward function  
    def forward(self, x, save_img = False, epoch =None): 
        img = x['rgb']
        lidar = x['depth_sp']
        gt = x['depth']
        if save_img and(epoch is not None):
            save_render_lidar_colormap(lidar, 'input', epoch)
            save_render_lidar_colormap(gt, 'gt', epoch)
        K = x['K']
        Pxyzrgb = x['xyz'] # (B,3,H,W)
        view_mat = x['view_mat'] # (B,4,4)

        outputs = []
        # 获取pvcnn的渲染结果
        render_lidar,render_alpha = self.pvcnn(x,K,view_mat,Pxyzrgb,0.1)
        if save_img and(epoch is not None):
            save_render_lidar_colormap(render_lidar, 'render', epoch)
        # outputs.append(render_alpha)
        render_lidar.zero_()
        outputs.append(render_lidar)

        # 获取有效的lidar掩码
        lidar_mask = (lidar > 0).detach()

        # c0_render_lidar = self.conv_render_lidar(render_lidar)# (B,32,H,W)
        # c1_render_lidar = self.layer1_render_lidar(c0_render_lidar)
        # c2_render_lidar = self.layer2_render_lidar(c1_render_lidar)
        # c3_render_lidar = self.layer3_render_lidar(c2_render_lidar)

        
        # c1_render_lidar_trans = self.layer1_render_lidar_trans(c1_render_lidar)
        # c1_render_lidar_up = self.layer1_render_lidar_up1(c1_render_lidar_trans)
        # c1_render_lidar_up = self.layer1_render_lidar_upconv(c1_render_lidar_up)

        # c2_render_lidar_trans = self.layer2_render_lidar_trans(c2_render_lidar)
        # c2_render_lidar_up = self.layer2_render_lidar_up1(c2_render_lidar_trans)
        # c2_render_lidar_up = self.layer2_render_lidar_up2(c2_render_lidar_up)
        # c2_render_lidar_up = self.layer2_render_lidar_upconv(c2_render_lidar_up)

        # c3_render_lidar_trans = self.layer3_render_lidar_trans(c3_render_lidar)
        # c3_render_lidar_up = self.layer3_render_lidar_up1(c3_render_lidar_trans)
        # c3_render_lidar_up = self.layer3_render_lidar_up2(c3_render_lidar_up)
        # c3_render_lidar_up = self.layer3_render_lidar_up3(c3_render_lidar_up)
        # c3_render_lidar_up = self.layer3_render_lidar_upconv(c3_render_lidar_up)

        # if save_img and(epoch is not None):
        #     save_render_lidar_colormap(c0_render_lidar, 'c0_render_lidar', epoch)
        #     save_render_lidar_colormap(c1_render_lidar, 'c1_render_lidar', epoch)
        #     save_render_lidar_colormap(c2_render_lidar, 'c2_render_lidar', epoch)
        #     save_render_lidar_colormap(c3_render_lidar, 'c3_render_lidar', epoch)
        #     save_render_lidar_colormap(c1_render_lidar_trans, 'c1_render_lidar_trans', epoch)
        #     save_render_lidar_colormap(c2_render_lidar_trans, 'c2_render_lidar_trans', epoch)
        #     save_render_lidar_colormap(c3_render_lidar_trans, 'c3_render_lidar_trans', epoch)
        #     save_render_lidar_colormap(c1_render_lidar_up, 'c1_render_lidar_up', epoch)
        #     save_render_lidar_colormap(c2_render_lidar_up, 'c2_render_lidar_up', epoch)
        #     save_render_lidar_colormap(c3_render_lidar_up, 'c3_render_lidar_up', epoch)

        # outputs.append(c1_render_lidar_up)
        # outputs.append(c2_render_lidar_up)
        # outputs.append(c3_render_lidar_up)
        
        # local_mask = self.get_local_mask(lidar_mask).unsqueeze(1)  # (B, 1, H, W)
        # render_lidar_masked = render_lidar * local_mask
        # lidar = self.conv_lidar_combine(torch.cat([lidar, render_lidar], dim=1))
        
        # 融合lidar和渲染结果
        alpha = torch.sigmoid(self.fuse_weight_head(torch.cat([lidar, render_lidar], dim=1)))
        depth_fused = alpha * render_lidar + (1.0 - alpha) * lidar
        lidar = self.conv_lidar_fused(depth_fused)
        
        
        c0_img = self.conv_img(img)# (B,32,H,W)
        c0_lidar = self.conv_lidar(lidar)# (B,32,H,W)
        # c0_render_lidar_aux = self.conv_render_lidar_aux(render_lidar)
        if save_img and(epoch is not None):
            save_render_lidar_colormap(c0_lidar, 'c0_lidar', epoch)

        c1_img = self.layer1_img(c0_img)
        c1_lidar = self.layer1_lidar(c0_lidar)
        c1_lidarbyimg = self.guide1_1(c1_lidar, c1_img)
        # c1_render_lidar_aux = self.layer1_render_lidar_aux(c0_render_lidar_aux)
        # c1_lidar = self.select1(c1_lidarbyimg, c1_render_lidar_aux)
        if save_img and(epoch is not None):
            save_render_lidar_colormap(c1_lidar, 'c1_lidar_ini', epoch)
            save_render_lidar_colormap(c1_lidarbyimg, 'c1_lidarbyimg', epoch)
            # save_render_lidar_colormap(c1_render_lidar_aux, 'c1_render_lidar_aux', epoch)
            # save_render_lidar_colormap(c1_lidar, 'c1_lidar', epoch)

        c2_img = self.layer2_img(c1_img)
        # c2_lidar = self.layer2_lidar(c1_lidar)
        c2_lidar = self.layer2_lidar(c1_lidarbyimg)
        c2_lidarbyimg = self.guide2_1(c2_lidar, c2_img)
        # c2_render_lidar_aux = self.layer2_render_lidar_aux(c1_render_lidar_aux)
        # c2_lidar = self.select2(c2_lidarbyimg, c2_render_lidar_aux)
        if save_img and(epoch is not None):
            save_render_lidar_colormap(c2_lidar, 'c2_lidar_ini', epoch)
            save_render_lidar_colormap(c2_lidarbyimg, 'c2_lidarbyimg', epoch)
            # save_render_lidar_colormap(c2_render_lidar_aux, 'c2_render_lidar_aux', epoch)
            # save_render_lidar_colormap(c2_lidar, 'c2_lidar', epoch)

        c3_img = self.layer3_img(c2_img)
        c3_lidar = self.layer3_lidar(c2_lidarbyimg)
        c3_lidarbyimg = self.guide3_1(c3_lidar, c3_img)
        # c3_render_lidar_aux = self.layer3_render_lidar_aux(c2_render_lidar_aux)
        # c3_lidar = self.select3(c3_lidarbyimg, c3_render_lidar_aux)
        if save_img and(epoch is not None):
            save_render_lidar_colormap(c3_lidar, 'c3_lidar_ini', epoch)
            save_render_lidar_colormap(c3_lidarbyimg, 'c3_lidarbyimg', epoch)
            # save_render_lidar_colormap(c3_render_lidar_aux, 'c3_render_lidar_aux', epoch)
            # save_render_lidar_colormap(c3_lidar, 'c3_lidar', epoch)

        c4_img = self.layer4_img(c3_img)
        c4_lidar = self.layer4_lidar(c3_lidarbyimg)
        c4_lidarbyimg = self.guide4_1(c4_lidar, c4_img)
        # c4_render_lidar_aux = self.layer4_render_lidar_aux(c3_render_lidar_aux)
        # c4_lidar = self.select4(c4_lidarbyimg, c4_render_lidar_aux)
        if save_img and(epoch is not None):
            save_render_lidar_colormap(c4_lidar, 'c4_lidar_ini', epoch)
            save_render_lidar_colormap(c4_lidarbyimg, 'c4_lidarbyimg', epoch)
            # save_render_lidar_colormap(c4_render_lidar_aux, 'c4_render_lidar_aux', epoch)
            # save_render_lidar_colormap(c4_lidar, 'c4_lidar', epoch)

        de2 = self.layer4d(c4_lidar)
        de2 = de2 + c3_lidar
        if save_img and(epoch is not None):
            save_render_lidar_colormap(de2, 'de2', epoch)

        de3 = self.layer3d(de2)
        de3 = de3 + c2_lidar
        if save_img and(epoch is not None):
            save_render_lidar_colormap(de3, 'de3', epoch)

        de4 = self.layer2d(de3)
        de4 = de4 + c1_lidar
        if save_img and(epoch is not None):
            save_render_lidar_colormap(de4, 'de4', epoch)

        de5 = self.layer1d(de4)
        de5 = de5 + c0_lidar
        if save_img and(epoch is not None):
            save_render_lidar_colormap(de5, 'de5', epoch)

        out = self.ref(de5)
        if save_img and(epoch is not None):
            save_render_lidar_colormap(out, 'out', epoch)

        out_ob = self.conv_ob(out)
        if save_img and(epoch is not None):
            save_render_lidar_colormap(out_ob, 'out_ob', epoch)

        out_unob = self.conv_unob(out)
        if save_img and(epoch is not None):
            save_render_lidar_colormap(out_unob, 'out_unob', epoch)

        final_out = lidar_mask * out_ob + ~lidar_mask * out_unob
        if save_img and(epoch is not None):
            save_render_lidar_colormap(final_out,'output',epoch)
        outputs.append(final_out)
        return outputs


    def _make_layer(self, block, planes, blocks, stride=1):
        norm_layer = self._norm_layer
        downsample = None
        if stride != 1 or self.inplanes != planes * expansion:
            downsample = nn.Sequential(
                Conv1x1(self.inplanes, planes * expansion, stride),
                norm_layer(planes * expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample, norm_layer))
        self.inplanes = planes * expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes, norm_layer=norm_layer))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        def truncated_normal_(num, mean=0., std=1.):
            lower = -2 * std
            upper = 2 * std
            X = truncnorm((lower - mean) / std, (upper - mean) / std, loc=mean, scale=std)
            samples = X.rvs(num)
            output = torch.from_numpy(samples)
            return output

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.in_channels
                data = truncated_normal_(m.weight.nelement(), mean=0, std=math.sqrt(1.3 * 2. / n))
                data = data.type_as(m.weight.data)
                m.weight.data = data.view_as(m.weight.data)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)