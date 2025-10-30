import torch
from gsplat import rasterization

def batch_rasterization(depth,K_cam, view_mat, Pxyzrgb, rots, scales, opacities):
    B,_,H,W = depth.shape
    device = Pxyzrgb.device
    Pxyzrgb = Pxyzrgb.to(device)
    rots = rots.to(device)
    scales = scales.to(device)
    K_cam = K_cam.to(device)
    view_mat = view_mat.to(device)
    W = int(W)
    H = int(H)

    render_depth = []
    render_alpha = []
    for i in range(B):
        Pxyzrgb_i = Pxyzrgb[i]
        Pxyz_i = Pxyzrgb_i[:, :3]
        rots_i = rots[i].permute(1, 0)
        scales_i = scales[i].permute(1, 0)
        opacities_i = opacities[i].permute(1, 0).squeeze(1)
        colors_i = Pxyzrgb_i[:, 3:]
        view_mat_i = view_mat[i][None, :, :]
        K_cam_i = K_cam[i][None, :, :]
        render_depth_i, render_alpha_i, _ = rasterization(Pxyz_i, rots_i, scales_i, opacities_i,
                                             colors_i, view_mat_i, K_cam_i, W, H, render_mode='ED')
        render_depth_i = render_depth_i.squeeze(0).permute(2, 0, 1) #(1, H, W)
        render_alpha_i = render_alpha_i.squeeze(0).permute(2, 0, 1)
        render_depth.append(render_depth_i)
        render_alpha.append(render_alpha_i)
    render_depth = torch.stack(render_depth, dim=0)
    render_alpha = torch.stack(render_alpha, dim=0)
    return render_depth,render_alpha