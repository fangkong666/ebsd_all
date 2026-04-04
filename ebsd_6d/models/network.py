"""
6通道EBSD超分网络 - 双头版本（4通道输出）
两个独立旋转重建头分别负责 BCC 和 HCP

数据流:
  输入  : lr_quat  [B,4,H,W]  四元数 (w,x,y,z)
           hr_phase [B,1,H,W]  真值相图（0=BCC绿色，1=HCP红色）

  内部  : quat → 6D [B,6,H,W]
           → 共享主干网络 → 特征 [B,C,sH,sW]
           → rot_recon_bcc 头 → sr_quat_bcc [B,4,sH,sW]  (直接输出4ch)
           → rot_recon_hcp 头 → sr_quat_hcp [B,4,sH,sW]  (直接输出4ch)
           → 按 phase_mask 逐像素拼合 → sr_quat [B,4,sH,sW]

  输出  : sr_quat     [B,4,sH,sW]  拼合后的超分辨率四元数
          sr_quat_bcc [B,4,sH,sW]  BCC 头输出（损失用）
          sr_quat_hcp [B,4,sH,sW]  HCP 头输出（损失用）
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
    双头EBSD超分网络（6通道输入，4通道输出）

    输入:
        lr_quat  [B, 4, H, W]  低分辨率四元数 (w,x,y,z)
        hr_phase [B, 1, H, W]  真值相图（0=BCC绿色，1=HCP红色）

    输出 dict:
        sr_quat     [B, 4, sH, sW]  拼合后的超分辨率四元数
        sr_quat_bcc [B, 4, sH, sW]  BCC 头输出（损失用）
        sr_quat_hcp [B, 4, sH, sW]  HCP 头输出（损失用）
    """

    def __init__(self, config):
        super().__init__()
        n_feats = config.n_feats
        scale   = config.scale_factor

        # ── 共享主干：浅层特征（6通道输入，quat→6D后输入）────────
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

        # ── BCC 独立重建头（直接输出4ch四元数）───────────────────
        self.rot_recon_bcc = nn.Sequential(
            nn.Conv2d(n_feats, n_feats // 2, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats // 2, 4, 3, padding=1)
        )

        # ── HCP 独立重建头（直接输出4ch四元数）───────────────────
        self.rot_recon_hcp = nn.Sequential(
            nn.Conv2d(n_feats, n_feats // 2, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats // 2, 4, 3, padding=1)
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

        # ── Step 3: 两个头分别直接输出4ch四元数 ──────────────────
        sr_quat_bcc = self.rot_recon_bcc(fup)          # [B, 4, sH, sW]
        sr_quat_hcp = self.rot_recon_hcp(fup)          # [B, 4, sH, sW]

        # ── Step 4: 按真值相图逐像素拼合 ─────────────────────────
        phase_up = F.interpolate(
            hr_phase.float(), size=(sH, sW), mode='nearest'
        )                                              # [B, 1, sH, sW]

        mask_hcp = (phase_up > 0.5).expand(-1, 4, -1, -1)  # [B, 4, sH, sW]

        sr_quat = torch.where(mask_hcp, sr_quat_hcp, sr_quat_bcc)

        return {
            'sr_quat':     sr_quat,      # [B, 4, sH, sW]  拼合后输出（推理用）
            'sr_quat_bcc': sr_quat_bcc,  # [B, 4, sH, sW]  BCC 头输出（损失用）
            'sr_quat_hcp': sr_quat_hcp,  # [B, 4, sH, sW]  HCP 头输出（损失用）
        }