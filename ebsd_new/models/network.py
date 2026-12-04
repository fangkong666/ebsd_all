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
    # Each diagonal term equals four times one squared quaternion component.
    # Recover from the largest component so 180-degree rotations retain the
    # relative axis signs and the selected square root stays away from zero.
    r00, r11, r22 = R[..., 0, 0], R[..., 1, 1], R[..., 2, 2]
    diagonal_terms = torch.stack([
        1.0 + r00 + r11 + r22,
        1.0 + r00 - r11 - r22,
        1.0 - r00 + r11 - r22,
        1.0 - r00 - r11 + r22,
    ], dim=-1)
    wx = R[..., 2, 1] - R[..., 1, 2]
    wy = R[..., 0, 2] - R[..., 2, 0]
    wz = R[..., 1, 0] - R[..., 0, 1]
    xy = R[..., 0, 1] + R[..., 1, 0]
    xz = R[..., 0, 2] + R[..., 2, 0]
    yz = R[..., 1, 2] + R[..., 2, 1]
    candidates = torch.stack([
        torch.stack([diagonal_terms[..., 0], wx, wy, wz], dim=-1),
        torch.stack([wx, diagonal_terms[..., 1], xy, xz], dim=-1),
        torch.stack([wy, xy, diagonal_terms[..., 2], yz], dim=-1),
        torch.stack([wz, xz, yz, diagonal_terms[..., 3]], dim=-1),
    ], dim=-2)
    largest = diagonal_terms.argmax(dim=-1, keepdim=True)
    selected = candidates.gather(
        dim=-2, index=largest.unsqueeze(-1).expand(*largest.shape, 4)
    ).squeeze(-2)
    denominator = 2.0 * torch.sqrt(
        diagonal_terms.gather(-1, largest).clamp_min(torch.finfo(R.dtype).eps)
    )
    q = selected / denominator
    q = F.normalize(q, dim=-1, eps=1e-8)
    q = torch.where(q[..., :1] < 0.0, -q, q)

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
    双头EBSD超分网络

    输入:
        lr_quat  [B, 4, H, W]  低分辨率四元数 (w,x,y,z)
        hr_phase [B, 1, H, W]  真值相图（0=BCC绿色，1=HCP红色）

    输出 dict:
        sr_quat   [B, 4, sH, sW]      拼合后的超分辨率四元数
        sr_R_bcc  [B, sH, sW, 3, 3]   BCC 旋转矩阵（损失计算用）
        sr_R_hcp  [B, sH, sW, 3, 3]   HCP 旋转矩阵（损失计算用）
    """

    def __init__(self, config):
        super().__init__()
        n_feats = config.n_feats
        scale   = config.scale_factor

        # ── 共享主干：浅层特征（6通道输入，不含相图）────────────
        self.shallow = nn.Conv2d(6, n_feats, 3, padding=1)

        # ── 共享主干：深层特征 ────────────────────────────────────
        self.res_groups = nn.ModuleList([
            ResidualGroup(config.n_resblocks, n_feats, config.reduction)
            for _ in range(config.n_resgroups)
        ])
        self.lam       = LAM(n_feats, config.n_resgroups)
        self.conv_last = nn.Conv2d(n_feats, n_feats, 3, padding=1)

        # ── 共享主干：上采样 ──────────────────────────────────────
        self.upsample = nn.Sequential(
            nn.Conv2d(n_feats, n_feats * (scale ** 2), 3, padding=1),
            nn.PixelShuffle(scale),
            nn.ReLU(True)
        )

        # ── BCC 独立重建头（立方晶系，绿色，phase_idx=0）─────────
        self.rot_recon_bcc = nn.Sequential(
            nn.Conv2d(n_feats, n_feats // 2, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats // 2, 6, 3, padding=1)
        )

        # ── HCP 独立重建头（六方晶系，红色，phase_idx=1）─────────
        self.rot_recon_hcp = nn.Sequential(
            nn.Conv2d(n_feats, n_feats // 2, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats // 2, 6, 3, padding=1)
        )

    def forward(self, lr_quat, hr_phase):
        """
        Args:
            lr_quat  : [B, 4, H, W]  输入低分辨率四元数
            hr_phase : [B, 1, H, W]  真值相图，0=BCC，1=HCP
        """
        # ── Step 1: 四元数 → 6D ──────────────────────────────────
        lr_6d = quat_to_6d(lr_quat)                   # [B, 6, H, W]

        # ── Step 2: 共享主干 ──────────────────────────────────────
        f0 = self.shallow(lr_6d)                       # [B, C, H, W]

        features = []
        out = f0
        for res_group in self.res_groups:
            out = res_group(out)
            features.append(out)

        fdf = self.lam(features)
        fdf = self.conv_last(fdf) + f0                 # [B, C, H, W]
        fup = self.upsample(fdf)                       # [B, C, sH, sW]
        _, _, sH, sW = fup.shape

        # ── Step 3: 两个头分别产生全图 6D → R → quat ─────────────
        sr_R_bcc    = six_d_to_rotmat(self.rot_recon_bcc(fup))  # [B, sH, sW, 3, 3]
        sr_R_hcp    = six_d_to_rotmat(self.rot_recon_hcp(fup))  # [B, sH, sW, 3, 3]

        sr_quat_bcc = rot_mat_to_quat(sr_R_bcc)        # [B, 4, sH, sW]
        sr_quat_hcp = rot_mat_to_quat(sr_R_hcp)        # [B, 4, sH, sW]

        # ── Step 4: 按真值相图逐像素拼合 ─────────────────────────
        # 上采样相图到超分辨率尺寸，用最近邻保持离散整数值
        phase_up = F.interpolate(
            hr_phase.float(), size=(sH, sW), mode='nearest'
        )                                              # [B, 1, sH, sW]

        # mask_hcp: True → 用 HCP 头；False → 用 BCC 头
        mask_hcp = (phase_up > 0.5).expand(-1, 4, -1, -1)  # [B, 4, sH, sW]

        sr_quat = torch.where(mask_hcp, sr_quat_hcp, sr_quat_bcc)

        return {
            'sr_quat':     sr_quat,      # [B, 4, sH, sW]  拼合后输出（推理用）
            'sr_quat_bcc': sr_quat_bcc,  # [B, 4, sH, sW]  BCC 头输出（损失用）
            'sr_quat_hcp': sr_quat_hcp,  # [B, 4, sH, sW]  HCP 头输出（损失用）
            'sr_R_bcc':    sr_R_bcc,     # [B, sH, sW, 3, 3]
            'sr_R_hcp':    sr_R_hcp,     # [B, sH, sW, 3, 3]
        }
