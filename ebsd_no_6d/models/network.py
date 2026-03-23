"""
6通道EBSD超分网络 - 双头版本
两个独立旋转重建头分别负责 BCC 和 HCP

数据流:
  输入  : lr_quat  [B,4,H,W]  四元数 (w,x,y,z)
           hr_phase [B,1,H,W]  真值相图（0=BCC绿色，1=HCP红色）

  内部  : quat → 6D [B,6,H,W]
           → 共享主干网络 → 特征 [B,C,sH,sW]
           → rot_recon_bcc 头 → sr_quat_bcc [B,4,sH,sW]
           → rot_recon_hcp 头 → sr_quat_hcp [B,4,sH,sW]
           → 按 phase_mask 逐像素拼合 → sr_quat [B,4,sH,sW]

  输出  : sr_quat   [B,4,sH,sW]      拼合后的超分辨率四元数
          sr_R_bcc  [B,sH,sW,3,3]    BCC 旋转矩阵（损失用）
          sr_R_hcp  [B,sH,sW,3,3]    HCP 旋转矩阵（损失用）
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# 工具函数
# ======================================================================

def quat_to_6d(q):
    """
    四元数 → 6D 连续旋转表示 (CVPR 2019)
    Args:
        q: [B, 4, H, W]  四元数 (w, x, y, z)
    Returns:
        [B, 6, H, W]
    """
    q = F.normalize(q, dim=1, eps=1e-8)
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]

    c0_r0 = 1.0 - 2.0 * (y ** 2 + z ** 2)
    c0_r1 = 2.0 * (x * y + z * w)
    c0_r2 = 2.0 * (x * z - y * w)

    c1_r0 = 2.0 * (x * y - z * w)
    c1_r1 = 1.0 - 2.0 * (x ** 2 + z ** 2)
    c1_r2 = 2.0 * (y * z + x * w)

    return torch.stack([c0_r0, c0_r1, c0_r2, c1_r0, c1_r1, c1_r2], dim=1)


def rot_mat_to_quat(R):
    """
    旋转矩阵 → 四元数 (w, x, y, z)，可微分实现。
    Args:
        R: [B, H, W, 3, 3]
    Returns:
        [B, 4, H, W]
    """
    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]

    w2 = torch.clamp(1.0 + trace,                                        min=1e-10)
    x2 = torch.clamp(1.0 + R[..., 0, 0] - R[..., 1, 1] - R[..., 2, 2], min=1e-10)
    y2 = torch.clamp(1.0 - R[..., 0, 0] + R[..., 1, 1] - R[..., 2, 2], min=1e-10)
    z2 = torch.clamp(1.0 - R[..., 0, 0] - R[..., 1, 1] + R[..., 2, 2], min=1e-10)

    w = 0.5 * torch.sqrt(w2)
    x = 0.5 * torch.sqrt(x2) * torch.sign(R[..., 2, 1] - R[..., 1, 2] + 1e-10)
    y = 0.5 * torch.sqrt(y2) * torch.sign(R[..., 0, 2] - R[..., 2, 0] + 1e-10)
    z = 0.5 * torch.sqrt(z2) * torch.sign(R[..., 1, 0] - R[..., 0, 1] + 1e-10)

    q = torch.stack([w, x, y, z], dim=-1)
    q = F.normalize(q, dim=-1, eps=1e-8)
    sign = torch.sign(q[..., 0:1] + 1e-10)
    q = q * sign

    return q.permute(0, 3, 1, 2)


def six_d_to_rotmat(sr_6d_raw):
    """
    6D → Gram-Schmidt → 旋转矩阵 R
    Args:
        sr_6d_raw: [B, 6, H, W]
    Returns:
        R: [B, H, W, 3, 3]
    """
    a1 = sr_6d_raw[:, 0:3, :, :]
    a2 = sr_6d_raw[:, 3:6, :, :]

    b1 = F.normalize(a1, dim=1)
    b2 = F.normalize(
        a2 - torch.sum(b1 * a2, dim=1, keepdim=True) * b1, dim=1
    )
    b3 = torch.cross(b1, b2, dim=1)

    R = torch.stack([b1, b2, b3], dim=2)   # [B, 3, 3, H, W]
    R = R.permute(0, 3, 4, 1, 2)           # [B, H, W, 3, 3]
    return R


# ======================================================================
# 注意力模块
# ======================================================================

class CALayer(nn.Module):
    def __init__(self, n_feats, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Conv2d(n_feats, n_feats // reduction, 1),
            nn.ReLU(True),
            nn.Conv2d(n_feats // reduction, n_feats, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return x * self.fc(self.avg_pool(x))


class RCAB(nn.Module):
    def __init__(self, n_feats, reduction=16):
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats, n_feats, 3, padding=1),
            CALayer(n_feats, reduction)
        )

    def forward(self, x):
        return x + self.body(x)


class ResidualGroup(nn.Module):
    def __init__(self, n_resblocks, n_feats, reduction):
        super().__init__()
        blocks = [RCAB(n_feats, reduction) for _ in range(n_resblocks)]
        blocks.append(nn.Conv2d(n_feats, n_feats, 3, padding=1))
        self.body = nn.Sequential(*blocks)

    def forward(self, x):
        return x + self.body(x)


class LAM(nn.Module):
    def __init__(self, n_feats, n_resgroups):
        super().__init__()
        self.n_resgroups = n_resgroups
        self.attn = nn.Sequential(
            nn.Conv2d(n_feats * n_resgroups, n_resgroups, 1),
            nn.Softmax(dim=1)
        )
        self.fuse = nn.Conv2d(n_feats * n_resgroups, n_feats, 1)

    def forward(self, features):
        cat = torch.cat(features, dim=1)
        weights = self.attn(cat)
        weighted = []
        for i, feat in enumerate(features):
            w = weights[:, i:i+1, :, :]
            weighted.append(feat * w)
        out = self.fuse(torch.cat(weighted, dim=1))
        return out


# ======================================================================
# 主网络
# ======================================================================

class MultiModalSRNet(nn.Module):
    """
    双头EBSD超分网络（去掉6D，四元数直接输入）
 
    输入:
        lr_quat  [B, 4, H, W]  低分辨率四元数 (w,x,y,z)  ← dataset.py已重排
        hr_phase [B, 1, H, W]  真值相图（0=BCC，1=HCP）
 
    输出 dict:（与原版完全一致）
        sr_quat     [B, 4, sH, sW]
        sr_quat_bcc [B, 4, sH, sW]
        sr_quat_hcp [B, 4, sH, sW]
        sr_R_bcc    [B, sH, sW, 3, 3]
        sr_R_hcp    [B, sH, sW, 3, 3]
    """
 
    def __init__(self, config):
        super().__init__()
        n_feats = config.n_feats
        scale   = config.scale_factor
 
        # ── 改动1：4通道输入（原版是6通道）──────────────────────
        self.shallow = nn.Conv2d(4, n_feats, 3, padding=1)
 
        # ── 以下原样不动 ──────────────────────────────────────────
        self.res_groups = nn.ModuleList([
            ResidualGroup(config.n_resblocks, n_feats, config.reduction)
            for _ in range(config.n_resgroups)
        ])
        self.lam       = LAM(n_feats, config.n_resgroups)
        self.conv_last = nn.Conv2d(n_feats, n_feats, 3, padding=1)
 
        self.upsample = nn.Sequential(
            nn.Conv2d(n_feats, n_feats * (scale ** 2), 3, padding=1),
            nn.PixelShuffle(scale),
            nn.ReLU(True)
        )
 
        self.rot_recon_bcc = nn.Sequential(
            nn.Conv2d(n_feats, n_feats // 2, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats // 2, 6, 3, padding=1)
        )
 
        self.rot_recon_hcp = nn.Sequential(
            nn.Conv2d(n_feats, n_feats // 2, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats // 2, 6, 3, padding=1)
        )
 
    def forward(self, lr_quat, hr_phase):
        # ── 改动2：去掉 quat_to_6d，lr_quat 直接送入 ─────────────
        # 原版：lr_6d = quat_to_6d(lr_quat); f0 = self.shallow(lr_6d)
        # 四元数重排(x,y,z,w)→(w,x,y,z)已在 dataset.py 中完成
        f0 = self.shallow(lr_quat)                     # [B, C, H, W]
 
        # ── 以下原样不动 ──────────────────────────────────────────
        features = []
        out = f0
        for res_group in self.res_groups:
            out = res_group(out)
            features.append(out)
 
        fdf = self.lam(features)
        fdf = self.conv_last(fdf) + f0                 # [B, C, H, W]
        fup = self.upsample(fdf)                       # [B, C, sH, sW]
        _, _, sH, sW = fup.shape
 
        sr_R_bcc    = six_d_to_rotmat(self.rot_recon_bcc(fup))
        sr_R_hcp    = six_d_to_rotmat(self.rot_recon_hcp(fup))
        sr_quat_bcc = rot_mat_to_quat(sr_R_bcc)
        sr_quat_hcp = rot_mat_to_quat(sr_R_hcp)
 
        phase_up = F.interpolate(
            hr_phase.float(), size=(sH, sW), mode='nearest'
        )
        mask_hcp = (phase_up > 0.5).expand(-1, 4, -1, -1)
        sr_quat  = torch.where(mask_hcp, sr_quat_hcp, sr_quat_bcc)
 
        return {
            'sr_quat':     sr_quat,
            'sr_quat_bcc': sr_quat_bcc,
            'sr_quat_hcp': sr_quat_hcp,
            'sr_R_bcc':    sr_R_bcc,
            'sr_R_hcp':    sr_R_hcp,
        }
 