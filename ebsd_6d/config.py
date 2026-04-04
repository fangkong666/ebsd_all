"""
全局配置文件 - 多模态EBSD超分辨率网络
旋转表示: 6D (CVPR 2019) → Gram-Schmidt → 3×3旋转矩阵
损失函数: Frobenius范数 (旋转矩阵空间) + CrossEntropy (相图分类)
"""
import os

class Config:
    # ==================== 数据目录配置 ====================
    data_root = '/root/autodl-tmp/dataset'

    train_hr_dir = os.path.join(data_root, 'train/hr')
    train_lr_dir = os.path.join(data_root, 'train/lr')

    val_hr_dir   = os.path.join(data_root, 'val/hr')
    val_lr_dir   = os.path.join(data_root, 'val/lr')

    test_hr_dir  = os.path.join(data_root, 'test/hr')
    test_lr_dir  = os.path.join(data_root, 'test/lr')
    #resume_checkpoint = '/root/autodl-tmp/best_model_ebsd_60.pth'  # 设为 None 则从头训练
    resume_checkpoint = None  # 设为 None 则从头训练
    # ==================== 数据维度配置 ====================
    scale_factor  = 4   # 超分辨率放大倍数
    quat_channels = 4   # 输入四元数通道数（网络内部自动转为6D）
    phase_classes = 2   # 相图类别数（运行时由 auto_detect 覆盖）

    # ==================== 模型架构配置 ====================
    n_feats     = 64    # 基础特征通道数
    n_resgroups = 5     # 残差组数量
    n_resblocks = 10    # 每组内 RCAB 模块数
    reduction   = 16    # 注意力通道压缩比

    # ==================== 训练超参数 ====================
    batch_size    = 4
    num_epochs    = 60
    learning_rate = 1e-4

    checkpoint_dir = './checkpoints'
    save_freq      = 10

    # ==================== 损失函数权重 ====================
    # rot_frobenius_weight : 旋转矩阵 Frobenius 距离损失权重
    #   衡量 ||R_pred - R_gt||_F，数学上近似旋转角θ，物理意义明确
    # phase_ce_weight      : 相图 CrossEntropy 分类损失权重
    rot_frobenius_weight = 10.0
    phase_ce_weight      = 1.0


config = Config()

if __name__ == '__main__':
    print("=" * 55)
    print("EBSD SR Config  |  6D rot → R(3×3) Frobenius Loss")
    print(f"  data_root      : {config.data_root}")
    print(f"  scale_factor   : {config.scale_factor}x")
    print(f"  n_feats        : {config.n_feats}")
    print(f"  n_resgroups    : {config.n_resgroups}")
    print(f"  n_resblocks    : {config.n_resblocks}")
    print(f"  rot_frob_w     : {config.rot_frobenius_weight}")
    print(f"  phase_ce_w     : {config.phase_ce_weight}")
    print("=" * 55)