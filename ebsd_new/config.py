"""
全局配置 - EBSD 6D 多头超分辨率网络
损失: 对称 L1 + KAM-Aware 梯度损失（晶格曲率约束）
"""
import os

class Config:
    # ── 数据目录 ────────────────────────────────────────────────
    data_root    = '/root/autodl-tmp/dataset'
    train_hr_dir = os.path.join(data_root, 'train/hr')
    train_lr_dir = os.path.join(data_root, 'train/lr')
    val_hr_dir   = os.path.join(data_root, 'val/hr')
    val_lr_dir   = os.path.join(data_root, 'val/lr')
    test_hr_dir  = os.path.join(data_root, 'test/hr')
    test_lr_dir  = os.path.join(data_root, 'test/lr')
    # None 从头训练，'./checkpoints/latest.pt' 恢复完整训练状态。
    # 旧版纯权重 .pth 文件用于从第 1 轮开始微调。
    resume_checkpoint = '/root/ebsd_new/best_model.pth'

    # ── 数据维度 ────────────────────────────────────────────────
    scale_factor  = 4
    quat_channels = 4
    phase_classes = 2

    # ── 网络结构 ────────────────────────────────────────────────
    n_feats     = 64
    n_resgroups = 5
    n_resblocks = 10
    reduction   = 16

    # ── 训练超参 ────────────────────────────────────────────────
    batch_size    = 2
    num_epochs    = 30
    learning_rate = 1e-4
    checkpoint_dir = './checkpoints'
    log_dir        = './logs'
    save_freq      = 10

    # ── 损失权重（原有）────────────────────────────────────────
    rot_frobenius_weight = 10.0

    # ── KAM-Aware 梯度损失（新增）─────────────────────────────
    #
    # grad_loss_weight
    #   整体权重。建议初始 1.0，训练首个 epoch 后对比
    #   loss_grad 与 rot_frobenius_weight*(bcc+hcp) 的量级，按比例调整。
    #
    # grad_loss_mode
    #   'match'  → 梯度匹配：要求 SR 的 KAM 分布逐像素对齐 HR（推荐）
    #   'smooth' → 平滑正则：仅惩罚 SR 内部相邻突变，不参考 GT
    #
    # grad_boundary_weight
    #   KAM proxy > grad_boundary_thresh 的像素对（晶界处）额外乘以该系数。
    #   1.0 = 全图均匀；2.0~5.0 = 重点保真晶界取向梯度。
    #   消融建议：先跑 1.0，再尝试 2.0，观察晶界 MAE 变化。
    #
    # grad_boundary_thresh
    #   proxy = 1 - max|dot| ≈ 1 - cos(ω/2)，单调对应错向角 ω。
    #   0.02 ≈ ω ≈ 16°（适合 Ti-6Al-4V，通常以 10°~15° 为相界）。
    #   可根据材料和晶界定义灵活调整。
    #
    # grad_chunk_size
    #   跨相像素对计算时（G_BCC × G_HCP = 288 组合）的分块大小。
    #   降低此值可减少显存峰值，以轻微增加计算时间为代价。
    #   None = 不分块（显存充足时可用）。

    grad_loss_weight     = 1.0
    grad_loss_mode       = 'match'
    grad_boundary_weight = 1.0
    grad_boundary_thresh = 0.02
    grad_chunk_size      = 65536


config = Config()

if __name__ == '__main__':
    print("=" * 60)
    print("EBSD SR  |  6D → R(3×3)  |  SymL1 + KAM Gradient Loss")
    for k in ['scale_factor','n_feats','n_resgroups','n_resblocks',
              'rot_frobenius_weight','grad_loss_weight','grad_loss_mode',
              'grad_boundary_weight','grad_boundary_thresh','grad_chunk_size']:
        print(f"  {k:<26}: {getattr(config, k)}")
    print("=" * 60)
