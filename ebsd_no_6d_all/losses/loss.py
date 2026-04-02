"""
损失函数模块 - 双头对称性 L1 版本
===================================
BCC 和 HCP 两个头分别独立计算对称性 L1 损失，
梯度信号完全解耦，互不干扰。

- BCC 头：只用 BCC 像素的梯度更新，24个立方对称
- HCP 头：只用 HCP 像素的梯度更新，12个六方对称

输入约定：四元数均为标量优先格式 (w, x, y, z)
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# 对称操作定义
# ======================================================================

def get_hcp_symmetries() -> torch.Tensor:
    """HCP 六方晶系 12 个真旋转对称操作，(w,x,y,z)"""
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
    """BCC 立方晶系 24 个真旋转对称操作，(w,x,y,z)"""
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


# ======================================================================
# 四元数乘法
# ======================================================================

def quat_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    """Hamilton 乘积，标量优先 (w,x,y,z)"""
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    w = w1*w2 - x1*x2 - y1*y2 - z1*z2
    x = w1*x2 + x1*w2 + y1*z2 - z1*y2
    y = w1*y2 - x1*z2 + y1*w2 + z1*x2
    z = w1*z2 + x1*y2 - y1*x2 + z1*w2
    return torch.stack([w, x, y, z], dim=-1)


def apply_symmetries(q: torch.Tensor, syms: torch.Tensor) -> torch.Tensor:
    """
    对每个四元数施加全部对称操作。
    Args:
        q:    [N, 4]
        syms: [S, 4]
    Returns:
        [N, S, 4]
    """
    #return quat_multiply(q.unsqueeze(1), syms.unsqueeze(0))
    q_exp    = q.unsqueeze(1)     # [N, 1, 4]
    syms_exp = syms.unsqueeze(0)  # [1, S, 4]
    return quat_multiply(syms_exp, q_exp)   # S * q，顺序修正


# ======================================================================
# 双头对称性 L1 损失
# ======================================================================

class DualHeadSymmetryL1Loss(nn.Module):
    """
    双头对称性 L1 损失。

    关键设计：BCC 头和 HCP 头的损失完全独立计算：
      - BCC 损失只对 BCC 像素求均值 → 梯度只流向 rot_recon_bcc
      - HCP 损失只对 HCP 像素求均值 → 梯度只流向 rot_recon_hcp
      - 两个损失加权求和后 backward()

    这保证了两个头的梯度信号完全解耦。
    """

    def __init__(self):
        super().__init__()
        self.register_buffer('hcp_syms', get_hcp_symmetries())  # [12, 4]
        self.register_buffer('bcc_syms', get_bcc_symmetries())  # [24, 4]

    def _sym_l1(
        self,
        q_pred: torch.Tensor,  # [N, 4]
        q_gt:   torch.Tensor,  # [N, 4]
        syms:   torch.Tensor,  # [S, 4]
    ) -> torch.Tensor:
        """
        计算 N 个像素的对称性 L1 损失均值。
        Returns: scalar
        """
        if q_pred.shape[0] == 0:
            return q_pred.new_zeros(1).squeeze()

        q_syms   = apply_symmetries(q_pred, syms)        # [N, S, 4]
        q_gt_exp = q_gt.unsqueeze(1)                     # [N, 1, 4]

        dist_pos = (q_syms - q_gt_exp).abs().mean(dim=-1)   # [N, S]
        dist_neg = (-q_syms - q_gt_exp).abs().mean(dim=-1)  # [N, S]
        dist     = torch.min(dist_pos, dist_neg)             # [N, S]

        return dist.min(dim=-1).values.mean()

    def forward(
        self,
        sr_quat_bcc: torch.Tensor,  # [B, 4, sH, sW]  BCC 头输出
        sr_quat_hcp: torch.Tensor,  # [B, 4, sH, sW]  HCP 头输出
        hr_quat:     torch.Tensor,  # [B, 4, H, W]    真值四元数
        hr_phase:    torch.Tensor,  # [B, H, W]       真值相图 long
    ):
        """
        Returns:
            loss_bcc : BCC 头的标量损失
            loss_hcp : HCP 头的标量损失
        """
        _, _, sH, sW = sr_quat_bcc.shape

        # 真值四元数上采样到超分尺寸
        hr_quat_up = F.interpolate(hr_quat, size=(sH, sW), mode='nearest')

        # 归一化 + 统一符号
        sr_quat_bcc = F.normalize(sr_quat_bcc, dim=1, eps=1e-8)
        sr_quat_hcp = F.normalize(sr_quat_hcp, dim=1, eps=1e-8)
        hr_quat_up  = F.normalize(hr_quat_up,  dim=1, eps=1e-8)

        sr_quat_bcc = sr_quat_bcc * torch.sign(sr_quat_bcc[:, 0:1] + 1e-10)
        sr_quat_hcp = sr_quat_hcp * torch.sign(sr_quat_hcp[:, 0:1] + 1e-10)
        hr_quat_up  = hr_quat_up  * torch.sign(hr_quat_up[:,  0:1] + 1e-10)

        # 上采样相图到超分尺寸
        phase_up = F.interpolate(
            hr_phase.unsqueeze(1).float(), size=(sH, sW), mode='nearest'
        ).squeeze(1).long()                              # [B, sH, sW]

        # 展平
        B = sr_quat_bcc.shape[0]
        sr_bcc_flat = sr_quat_bcc.permute(0, 2, 3, 1).reshape(-1, 4)  # [B*sH*sW, 4]
        sr_hcp_flat = sr_quat_hcp.permute(0, 2, 3, 1).reshape(-1, 4)
        hr_flat     = hr_quat_up.permute(0, 2, 3, 1).reshape(-1, 4)
        ph_flat     = phase_up.reshape(-1)                              # [B*sH*sW]

        mask_bcc = (ph_flat == 0)
        mask_hcp = (ph_flat == 1)

        # ── BCC 头损失：只用 BCC 像素，梯度只流向 rot_recon_bcc ──
        loss_bcc = self._sym_l1(
            sr_bcc_flat[mask_bcc],
            hr_flat[mask_bcc],
            self.bcc_syms,
        )

        # ── HCP 头损失：只用 HCP 像素，梯度只流向 rot_recon_hcp ──
        loss_hcp = self._sym_l1(
            sr_hcp_flat[mask_hcp],
            hr_flat[mask_hcp],
            self.hcp_syms,
        )

        return loss_bcc, loss_hcp


# ======================================================================
# 组合损失（对外接口）
# ======================================================================

class EBSDCombinedLoss(nn.Module):
    """
    双头 EBSD 超分辨率损失

    total = w_bcc * loss_bcc + w_hcp * loss_hcp

    两个损失权重可以相等，也可以根据两个相的像素占比调整。
    config 里复用 rot_frobenius_weight 作为统一权重。
    """

    def __init__(self, config):
        super().__init__()
        self.dual_loss = DualHeadSymmetryL1Loss()
        self.w = config.rot_frobenius_weight   # 两个头统一权重

    def forward(self, pred: dict, target: dict):
        """
        Args:
            pred:
                'sr_quat'   [B, 4, sH, sW]      拼合四元数（不用于损失）
                'sr_R_bcc'  [B, sH, sW, 3, 3]   不用于此损失，保留接口
                'sr_R_hcp'  [B, sH, sW, 3, 3]   不用于此损失，保留接口
            target:
                'hr_quat'   [B, 4, H, W]
                'hr_phase'  [B, 1, H, W]
        Returns:
            total_loss : scalar tensor
            loss_dict  : dict
        """
        # 注意：损失直接用两个头各自的全图输出，不用拼合后的 sr_quat
        # 需要从网络重新拿到两个头的输出，但当前接口里没有分开存
        # 所以在 train.py 里直接把 pred 传过来，这里通过 sr_quat 无法区分
        # → 改为在 forward 里接收 sr_quat_bcc 和 sr_quat_hcp
        # → 见下方 forward_split 方案

        # 兼容接口：如果 pred 里有分头输出就用，否则报错提示
        if 'sr_quat_bcc' not in pred or 'sr_quat_hcp' not in pred:
            raise KeyError(
                "pred 必须包含 'sr_quat_bcc' 和 'sr_quat_hcp'，"
                "请确认 network.py 的 forward 返回了这两个字段。"
            )

        hr_quat  = target['hr_quat']
        hr_phase = target['hr_phase'].squeeze(1).long()

        loss_bcc, loss_hcp = self.dual_loss(
            pred['sr_quat_bcc'],
            pred['sr_quat_hcp'],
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