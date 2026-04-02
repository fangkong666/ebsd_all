"""
损失函数模块

包含：
  DualHeadSymmetryL1Loss  —— 双头逐像素对称感知 L1
  KAMAwareGradientLoss    —— 对称感知 KAM 梯度匹配损失
  EBSDCombinedLoss        —— 综合损失（整合两者）

KAMAwareGradientLoss 物理动机
------------------------------
EBSD 取向图中相邻像素的取向差构成局部晶格曲率场（Nye 张量），
晶格曲率通过 Ashby(1970) 连续介质描述与几何必要位错密度关联：
    ρ_GND ∝ ‖κ_ij‖ = ‖∂φ_i/∂x_j‖
KAM（Kernel Average Misorientation）是晶格曲率的直接可测代理量。
逐像素损失无法约束这一空间梯度场；本损失在优化目标层面
显式要求 SR 输出的 KAM 分布与 HR Ground Truth 严格对齐。

取向差 proxy 定义
-----------------
  同相像素对 (相 P，对称群 G_P)：
      proxy = 1 - max_{s ∈ G_P} |(s·q_a) · q_b|

  跨相像素对 (相 A 对称群 G_A，相 B 对称群 G_B)：
      proxy = 1 - max_{s1 ∈ G_A, s2 ∈ G_B} |(s1·q_a) · (s2·q_b)|

  proxy 选用 1 - max|dot| 而非 arccos，规避 dot→1 时的梯度奇异。
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# 对称操作生成
# ======================================================================

def get_hcp_symmetries() -> torch.Tensor:
    c30, s30 = math.sqrt(3) / 2, 0.5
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
    return torch.tensor(syms, dtype=torch.float32)   # [12, 4]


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
    return torch.tensor(syms, dtype=torch.float32)   # [24, 4]


# ======================================================================
# 通用四元数工具
# ======================================================================

def quat_multiply(q1: torch.Tensor, q2: torch.Tensor) -> torch.Tensor:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return torch.stack([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dim=-1)


def apply_symmetries(q: torch.Tensor, syms: torch.Tensor) -> torch.Tensor:
    """s*q 左乘。q: [N,4], syms: [S,4] → [N,S,4]"""
    return quat_multiply(syms.unsqueeze(0), q.unsqueeze(1))


# ======================================================================
# 双头对称性 L1 损失（从 ebsd/losses/loss.py 移植，apply_symmetries 改为 s*q）
# ======================================================================

class DualHeadSymmetryL1Loss(nn.Module):
    """
    双头对称性 L1 损失。

    BCC 损失只对 BCC 像素求均值 → 梯度只流向 rot_recon_bcc
    HCP 损失只对 HCP 像素求均值 → 梯度只流向 rot_recon_hcp
    两个损失加权求和后 backward()，梯度信号完全解耦。
    """

    def __init__(self):
        super().__init__()
        self.register_buffer('hcp_syms', get_hcp_symmetries())  # [12, 4]
        self.register_buffer('bcc_syms', get_bcc_symmetries())  # [24, 4]

    def _sym_l1(self, q_pred, q_gt, syms):
        if q_pred.shape[0] == 0:
            return q_pred.new_zeros(1).squeeze()
        q_syms   = apply_symmetries(q_pred, syms)       # [N, S, 4]
        q_gt_exp = q_gt.unsqueeze(1)                    # [N, 1, 4]
        dist_pos = (q_syms - q_gt_exp).abs().mean(dim=-1)
        dist_neg = (-q_syms - q_gt_exp).abs().mean(dim=-1)
        dist     = torch.min(dist_pos, dist_neg)        # [N, S]
        return dist.min(dim=-1).values.mean()

    def forward(self, sr_quat_bcc, sr_quat_hcp, hr_quat, hr_phase):
        """
        sr_quat_bcc : [B, 4, sH, sW]
        sr_quat_hcp : [B, 4, sH, sW]
        hr_quat     : [B, 4,  H,  W]
        hr_phase    : [B, H,  W]  long，0=BCC，1=HCP
        """
        _, _, sH, sW = sr_quat_bcc.shape

        hr_quat_up = F.interpolate(hr_quat, size=(sH, sW), mode='nearest')

        sr_quat_bcc = F.normalize(sr_quat_bcc, dim=1, eps=1e-8)
        sr_quat_hcp = F.normalize(sr_quat_hcp, dim=1, eps=1e-8)
        hr_quat_up  = F.normalize(hr_quat_up,  dim=1, eps=1e-8)

        sr_quat_bcc = sr_quat_bcc * torch.sign(sr_quat_bcc[:, 0:1] + 1e-10)
        sr_quat_hcp = sr_quat_hcp * torch.sign(sr_quat_hcp[:, 0:1] + 1e-10)
        hr_quat_up  = hr_quat_up  * torch.sign(hr_quat_up[:,  0:1] + 1e-10)

        phase_up = F.interpolate(
            hr_phase.unsqueeze(1).float(), size=(sH, sW), mode='nearest'
        ).squeeze(1).long()                             # [B, sH, sW]

        sr_bcc_flat = sr_quat_bcc.permute(0, 2, 3, 1).reshape(-1, 4)
        sr_hcp_flat = sr_quat_hcp.permute(0, 2, 3, 1).reshape(-1, 4)
        hr_flat     = hr_quat_up.permute(0, 2, 3, 1).reshape(-1, 4)
        ph_flat     = phase_up.reshape(-1)

        mask_bcc = (ph_flat == 0)
        mask_hcp = (ph_flat == 1)

        loss_bcc = self._sym_l1(sr_bcc_flat[mask_bcc], hr_flat[mask_bcc], self.bcc_syms)
        loss_hcp = self._sym_l1(sr_hcp_flat[mask_hcp], hr_flat[mask_hcp], self.hcp_syms)

        return loss_bcc, loss_hcp


# ======================================================================
# KAM-Aware 梯度损失（对称感知版，不变）
# ======================================================================

class KAMAwareGradientLoss(nn.Module):
    """
    对称感知 KAM 梯度匹配损失。

    对每个相邻像素对按相 ID 分三类处理：
      BCC-BCC  : 枚举 G_BCC (24 ops)
      HCP-HCP  : 枚举 G_HCP (12 ops)
      跨相     : 枚举 G_BCC × G_HCP (288 组合)

    参数
    ----
    mode             : 'match'（梯度匹配，推荐）| 'smooth'（平滑正则）
    boundary_weight  : 晶界像素损失权重放大系数，1.0=均匀加权
    boundary_thresh  : KAM proxy 超过此值视为晶界
    chunk_size       : 跨相对计算时的分块大小，控制显存峰值
    """

    def __init__(self,
                 mode: str = 'match',
                 boundary_weight: float = 1.0,
                 boundary_thresh: float = 0.02,
                 chunk_size: int = 65536):
        super().__init__()
        assert mode in ('match', 'smooth')
        self.mode            = mode
        self.boundary_weight = boundary_weight
        self.boundary_thresh = boundary_thresh
        self.chunk_size      = chunk_size

        self.register_buffer('bcc_syms', get_bcc_symmetries())   # [24, 4]
        self.register_buffer('hcp_syms', get_hcp_symmetries())   # [12, 4]

    def _sym_aware_proxy(self, qa, qb, syms_a, syms_b):
        """
        proxy = 1 - max_{s1∈G_a, s2∈G_b} |(s1·qa)·(s2·qb)|
        qa, qb   : [N, 4]
        返回     : [N]
        """
        N = qa.shape[0]
        if N == 0:
            return qa.new_zeros(0)

        qa_sym = apply_symmetries(qa, syms_a)   # [N, Sa, 4]
        qb_sym = apply_symmetries(qb, syms_b)   # [N, Sb, 4]

        if self.chunk_size is None or N <= self.chunk_size:
            dots    = torch.einsum('nia,nja->nij', qa_sym, qb_sym).abs()
            max_dot = dots.flatten(1).max(dim=1).values
        else:
            max_dot = qa.new_zeros(N)
            for start in range(0, N, self.chunk_size):
                end  = min(start + self.chunk_size, N)
                dots = torch.einsum(
                    'nia,nja->nij',
                    qa_sym[start:end],
                    qb_sym[start:end],
                ).abs()
                max_dot[start:end] = dots.flatten(1).max(dim=1).values

        return 1.0 - max_dot.clamp(0.0, 1.0)

    def _directional_kam(self, qa_flat, qb_flat, pa_flat, pb_flat):
        """
        qa_flat, qb_flat : [N, 4]
        pa_flat, pb_flat : [N]    0=BCC, 1=HCP
        返回             : [N]
        """
        N   = qa_flat.shape[0]
        out = qa_flat.new_zeros(N)

        m = (pa_flat == 0) & (pb_flat == 0)
        if m.any():
            out[m] = self._sym_aware_proxy(
                qa_flat[m], qb_flat[m], self.bcc_syms, self.bcc_syms)

        m = (pa_flat == 1) & (pb_flat == 1)
        if m.any():
            out[m] = self._sym_aware_proxy(
                qa_flat[m], qb_flat[m], self.hcp_syms, self.hcp_syms)

        m = (pa_flat == 0) & (pb_flat == 1)
        if m.any():
            out[m] = self._sym_aware_proxy(
                qa_flat[m], qb_flat[m], self.bcc_syms, self.hcp_syms)

        m = (pa_flat == 1) & (pb_flat == 0)
        if m.any():
            out[m] = self._sym_aware_proxy(
                qa_flat[m], qb_flat[m], self.hcp_syms, self.bcc_syms)

        return out

    def _compute_kam(self, q, phase):
        """
        q     : [B, 4, H, W]
        phase : [B, H, W]  long
        返回  : kam_x [B,H,W-1], kam_y [B,H-1,W]
        """
        B, _, H, W = q.shape
        q_hwc = q.permute(0, 2, 3, 1)   # [B, H, W, 4]

        def _kam_dir(qa, qb, pa, pb, out_shape):
            qa_f = qa.reshape(-1, 4)
            qb_f = qb.reshape(-1, 4)
            pa_f = pa.reshape(-1)
            pb_f = pb.reshape(-1)
            proxy = self._directional_kam(qa_f, qb_f, pa_f, pb_f)
            return proxy.reshape(out_shape)

        kam_x = _kam_dir(
            q_hwc[:, :, :-1, :], q_hwc[:, :, 1:, :],
            phase[:, :, :-1],     phase[:, :, 1:],
            (B, H, W - 1),
        )
        kam_y = _kam_dir(
            q_hwc[:, :-1, :, :], q_hwc[:, 1:, :, :],
            phase[:, :-1, :],     phase[:, 1:, :],
            (B, H - 1, W),
        )
        return kam_x, kam_y

    def _boundary_weights(self, hr_kam_x, hr_kam_y):
        if self.boundary_weight <= 1.0 + 1e-6:
            return torch.ones_like(hr_kam_x), torch.ones_like(hr_kam_y)
        bw = self.boundary_weight
        th = self.boundary_thresh
        wx = torch.where(hr_kam_x > th,
                         hr_kam_x.new_full((), bw),
                         hr_kam_x.new_ones(()))
        wy = torch.where(hr_kam_y > th,
                         hr_kam_y.new_full((), bw),
                         hr_kam_y.new_ones(()))
        return wx, wy

    def forward(self, sr_quat, hr_quat, hr_phase):
        """
        sr_quat  : [B, 4, sH, sW]
        hr_quat  : [B, 4,  H,  W]
        hr_phase : [B, H,  W]     long，0=BCC，1=HCP
        返回     : scalar loss
        """
        sr_q = F.normalize(sr_quat, dim=1, eps=1e-8)
        hr_q = F.normalize(hr_quat, dim=1, eps=1e-8)

        _, _, sH, sW = sr_q.shape
        if hr_q.shape[-2:] != (sH, sW):
            hr_q = F.normalize(
                F.interpolate(hr_q, size=(sH, sW), mode='nearest'),
                dim=1, eps=1e-8)
            hr_phase = F.interpolate(
                hr_phase.unsqueeze(1).float(), size=(sH, sW), mode='nearest'
            ).squeeze(1).long()

        sr_kx, sr_ky = self._compute_kam(sr_q, hr_phase)
        hr_kx, hr_ky = self._compute_kam(hr_q, hr_phase)

        if self.mode == 'match':
            wx, wy = self._boundary_weights(hr_kx, hr_ky)
            loss = (((sr_kx - hr_kx).abs() * wx).mean() +
                    ((sr_ky - hr_ky).abs() * wy).mean()) * 0.5
        else:   # smooth
            loss = (sr_kx.mean() + sr_ky.mean()) * 0.5

        return loss


# ======================================================================
# 综合损失
# ======================================================================

class EBSDCombinedLoss(nn.Module):
    """
    total = w_rot  * (loss_bcc + loss_hcp)   ← 双头逐像素对称 L1
          + w_grad * loss_grad               ← KAM-Aware 梯度损失
    """

    def __init__(self, config):
        super().__init__()
        self.pixel_loss = DualHeadSymmetryL1Loss()
        self.grad_loss  = KAMAwareGradientLoss(
            mode             = getattr(config, 'grad_loss_mode',       'match'),
            boundary_weight  = getattr(config, 'grad_boundary_weight', 1.0),
            boundary_thresh  = getattr(config, 'grad_boundary_thresh', 0.02),
            chunk_size       = getattr(config, 'grad_chunk_size',      65536),
        )
        self.w_rot  = config.rot_frobenius_weight
        self.w_grad = getattr(config, 'grad_loss_weight', 1.0)

    def forward(self, pred: dict, target: dict):
        """
        pred:
            'sr_quat'     [B, 4, sH, sW]  合并后输出（KAM梯度损失用）
            'sr_quat_bcc' [B, 4, sH, sW]  BCC头输出（像素损失用）
            'sr_quat_hcp' [B, 4, sH, sW]  HCP头输出（像素损失用）
        target:
            'hr_quat'  [B, 4, H, W]
            'hr_phase' [B, 1, H, W]
        """
        hr_quat  = target['hr_quat']
        hr_phase = target['hr_phase'].squeeze(1).long()

        loss_bcc, loss_hcp = self.pixel_loss(
            pred['sr_quat_bcc'],
            pred['sr_quat_hcp'],
            hr_quat,
            hr_phase,
        )

        loss_grad = self.grad_loss(
            pred['sr_quat'], hr_quat, hr_phase)

        total = self.w_rot * (loss_bcc + loss_hcp) + self.w_grad * loss_grad

        return total, {
            'loss_bcc':  loss_bcc.item(),
            'loss_hcp':  loss_hcp.item(),
            'loss_grad': loss_grad.item(),
            'total':     total.item(),
        }