"""
损失函数模块 - 单头相图感知对称性 L1 版本
=============================================
单头输出一份四元数，按相图逐像素区分对称群：
  - BCC 像素：24个立方对称
  - HCP 像素：12个六方对称
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


def get_hcp_symmetries() -> torch.Tensor:
    c30 = math.sqrt(3) / 2
    s30 = 0.5
    syms = [
        [ 1.0,  0.0,  0.0,  0.0],
        [ c30,  0.0,  0.0,  s30],
        [ s30,  0.0,  0.0,  c30],
        [ 0.0,  0.0,  0.0,  1.0],
        [-s30,  0.0,  0.0,  c30],
        [-c30,  0.0,  0.0,  s30],
        [ 0.0,  1.0,  0.0,  0.0],
        [ 0.0,  c30,  s30,  0.0],
        [ 0.0,  s30,  c30,  0.0],
        [ 0.0,  0.0,  1.0,  0.0],
        [ 0.0, -s30,  c30,  0.0],
        [ 0.0, -c30,  s30,  0.0],
    ]
    return torch.tensor(syms, dtype=torch.float32)


def get_bcc_symmetries() -> torch.Tensor:
    v = math.sqrt(2) / 2
    syms = [
        [1.0,  0.0,  0.0,  0.0],
        [0.0,  1.0,  0.0,  0.0],
        [0.0,  0.0,  1.0,  0.0],
        [0.0,  0.0,  0.0,  1.0],
        [v,    v,    0.0,  0.0],
        [v,   -v,    0.0,  0.0],
        [v,    0.0,  v,    0.0],
        [v,    0.0, -v,    0.0],
        [v,    0.0,  0.0,  v  ],
        [v,    0.0,  0.0, -v  ],
        [0.0,  v,    v,    0.0],
        [0.0,  v,   -v,    0.0],
        [0.0,  v,    0.0,  v  ],
        [0.0,  v,    0.0, -v  ],
        [0.0,  0.0,  v,    v  ],
        [0.0,  0.0,  v,   -v  ],
        [0.5,  0.5,  0.5,  0.5],
        [0.5,  0.5,  0.5, -0.5],
        [0.5,  0.5, -0.5,  0.5],
        [0.5,  0.5, -0.5, -0.5],
        [0.5, -0.5,  0.5,  0.5],
        [0.5, -0.5,  0.5, -0.5],
        [0.5, -0.5, -0.5,  0.5],
        [0.5, -0.5, -0.5, -0.5],
    ]
    return torch.tensor(syms, dtype=torch.float32)


def quat_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return torch.stack([w, x, y, z], dim=-1)


def apply_symmetries(q: torch.Tensor, syms: torch.Tensor) -> torch.Tensor:
    q_exp    = q.unsqueeze(1)
    syms_exp = syms.unsqueeze(0)
    return quat_multiply(syms_exp, q_exp)   # [N, S, 4]


class SingleHeadSymmetryL1Loss(nn.Module):

    def __init__(self):
        super().__init__()
        self.register_buffer('hcp_syms', get_hcp_symmetries())
        self.register_buffer('bcc_syms', get_bcc_symmetries())

    def _sym_l1(self, q_pred, q_gt, syms):
        if q_pred.shape[0] == 0:
            return q_pred.new_zeros(1).squeeze()

        q_syms   = apply_symmetries(q_pred, syms)        # [N, S, 4]
        q_gt_exp = q_gt.unsqueeze(1)                     # [N, 1, 4]

        dist_pos = (q_syms - q_gt_exp).abs().mean(dim=-1)
        dist_neg = (-q_syms - q_gt_exp).abs().mean(dim=-1)
        dist     = torch.min(dist_pos, dist_neg)          # [N, S]

        return dist.min(dim=-1).values.mean()

    def forward(self, sr_quat, hr_quat, hr_phase):
        """
        sr_quat  : [B, 4, sH, sW]
        hr_quat  : [B, 4, H, W]
        hr_phase : [B, H, W]  long
        """
        _, _, sH, sW = sr_quat.shape

        hr_quat_up = F.interpolate(hr_quat, size=(sH, sW), mode='nearest')
        phase_up   = F.interpolate(
            hr_phase.unsqueeze(1).float(), size=(sH, sW), mode='nearest'
        ).squeeze(1).long()

        sr_quat    = F.normalize(sr_quat,    dim=1, eps=1e-8)
        hr_quat_up = F.normalize(hr_quat_up, dim=1, eps=1e-8)
        sr_quat    = sr_quat    * torch.sign(sr_quat[:,    0:1] + 1e-10)
        hr_quat_up = hr_quat_up * torch.sign(hr_quat_up[:, 0:1] + 1e-10)

        sr_flat  = sr_quat.permute(0, 2, 3, 1).reshape(-1, 4)
        hr_flat  = hr_quat_up.permute(0, 2, 3, 1).reshape(-1, 4)
        ph_flat  = phase_up.reshape(-1)

        mask_bcc = (ph_flat == 0)
        mask_hcp = (ph_flat == 1)

        loss_bcc = self._sym_l1(sr_flat[mask_bcc], hr_flat[mask_bcc], self.bcc_syms)
        loss_hcp = self._sym_l1(sr_flat[mask_hcp], hr_flat[mask_hcp], self.hcp_syms)

        return loss_bcc, loss_hcp


class EBSDCombinedLoss(nn.Module):

    def __init__(self, config):
        super().__init__()
        self.single_loss = SingleHeadSymmetryL1Loss()
        self.w = config.rot_frobenius_weight

    def forward(self, pred: dict, target: dict):
        hr_quat  = target['hr_quat']
        hr_phase = target['hr_phase'].squeeze(1).long()

        loss_bcc, loss_hcp = self.single_loss(
            pred['sr_quat'],
            hr_quat,
            hr_phase,
        )

        total_loss = self.w * (loss_bcc + loss_hcp)

        loss_dict = {
            'loss_bcc': loss_bcc.item(),
            'loss_hcp': loss_hcp.item(),
            'total':    total_loss.item(),
        }

        return total_loss, loss_dict