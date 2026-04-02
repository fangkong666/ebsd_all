"""
EBSD超分网络 - 双头版本（无6D）

数据流:
  输入  : lr_quat  [B,4,H,W]  四元数 (w,x,y,z)
           hr_phase [B,1,H,W]  真值相图（0=BCC，1=HCP）

  内部  : 四元数直接输入
           → 共享主干网络 → 特征 [B,C,sH,sW]
           → rot_recon_bcc 头 → sr_quat_bcc [B,4,sH,sW]
           → rot_recon_hcp 头 → sr_quat_hcp [B,4,sH,sW]
           → 按 phase_mask 逐像素拼合 → sr_quat [B,4,sH,sW]

  输出  : sr_quat     [B,4,sH,sW]
          sr_quat_bcc [B,4,sH,sW]
          sr_quat_hcp [B,4,sH,sW]
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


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

    def __init__(self, config):
        super().__init__()
        n_feats = config.n_feats
        scale   = config.scale_factor

        self.shallow = nn.Conv2d(4, n_feats, 3, padding=1)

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
            nn.Conv2d(n_feats // 2, 4, 3, padding=1)
        )

        self.rot_recon_hcp = nn.Sequential(
            nn.Conv2d(n_feats, n_feats // 2, 3, padding=1),
            nn.ReLU(True),
            nn.Conv2d(n_feats // 2, 4, 3, padding=1)
        )

    def forward(self, lr_quat, hr_phase):
        f0 = self.shallow(lr_quat)

        features = []
        out = f0
        for res_group in self.res_groups:
            out = res_group(out)
            features.append(out)

        fdf = self.lam(features)
        fdf = self.conv_last(fdf) + f0
        fup = self.upsample(fdf)
        _, _, sH, sW = fup.shape

        sr_quat_bcc = self.rot_recon_bcc(fup)
        sr_quat_hcp = self.rot_recon_hcp(fup)

        phase_up = F.interpolate(
            hr_phase.float(), size=(sH, sW), mode='nearest'
        )
        mask_hcp = (phase_up > 0.5).expand(-1, 4, -1, -1)
        sr_quat  = torch.where(mask_hcp, sr_quat_hcp, sr_quat_bcc)

        return {
            'sr_quat':     sr_quat,
            'sr_quat_bcc': sr_quat_bcc,
            'sr_quat_hcp': sr_quat_hcp,
        }