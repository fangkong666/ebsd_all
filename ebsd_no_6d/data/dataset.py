"""
数据集模块
- auto_detect_phase_colors : 扫描数据集目录，提取所有唯一的相图RGB颜色
- EBSDDataset              : 加载 LR/HR 四元数NPZ + HR相图PNG（不加载LR相图）
- get_dataloader           : 返回 DataLoader

文件命名支持两种格式：
  原始格式 : quats_slice_0000.npz        / phase_slice_0000.png
  合并格式 : dataset_0928_quats_slice_0000.npz / dataset_0928_phase_slice_0000.png
"""
import os
import glob
import json
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image


# ======================================================================
# 相图颜色自动扫描
# ======================================================================

def auto_detect_phase_colors(phase_dirs, save_path="phase_colors.json"):
    """
    自动扫描数据集目录，提取所有唯一的相图 RGB 颜色，并保存为 JSON。
    若 JSON 已存在则直接加载，不重复扫描。
    """
    if os.path.exists(save_path):
        print(f"[INFO] 检测到已存在颜色映射表: {save_path}，直接加载...")
        with open(save_path, 'r') as f:
            colors = json.load(f)
        return [tuple(c) for c in colors]

    print("[INFO] 首次运行，扫描数据集提取相图颜色...")
    unique_colors = set()

    for phase_dir in phase_dirs:
        if not os.path.exists(phase_dir):
            continue
        for f in glob.glob(os.path.join(phase_dir, '*phase_*.png')):
            img_arr = np.array(Image.open(f).convert('RGB')).reshape(-1, 3)
            for c in np.unique(img_arr, axis=0):
                unique_colors.add(tuple(int(x) for x in c))

    sorted_colors = sorted(list(unique_colors))

    with open(save_path, 'w') as f:
        json.dump(sorted_colors, f)

    print(f"[INFO] 扫描完成，发现 {len(sorted_colors)} 种相，已保存至 {save_path}")
    return sorted_colors


# ======================================================================
# 数据集
# ======================================================================

class EBSDDataset(Dataset):
    """
    加载 LR/HR 配对的四元数 NPZ + HR 相图 PNG。
    不再加载 LR 相图（网络输入只有6通道旋转，不接受相图）。
    HR 相图仍然加载，用于损失函数中的双相对称性 mask。

    目录结构（两种命名均支持）:
        hr_dir/
            quats_slice_<id>.npz                       ← 原始格式
            dataset_xxxx_quats_slice_<id>.npz          ← 合并格式
            对应的 phase_*.png 同理
        lr_dir/
            quats_slice_<id>_ds{scale}x.npz
            dataset_xxxx_quats_slice_<id>_ds{scale}x.npz
    """

    def __init__(self, hr_dir, lr_dir, scale_factor=4):
        self.hr_dir       = hr_dir
        self.lr_dir       = lr_dir
        self.scale_factor = scale_factor

        # 加载全局颜色字典
        with open("phase_colors.json", 'r') as f:
            self.phase_colors = json.load(f)

        # 收集所有文件，保留完整 stem 作为 prefix
        self.files = []
        for f in glob.glob(os.path.join(hr_dir, '*quats_*.npz')):
            prefix = os.path.basename(f).replace('.npz', '')
            self.files.append(prefix)

        if len(self.files) == 0:
            raise RuntimeError(f"[ERROR] 在 {hr_dir} 中未找到任何 quats_*.npz 文件！")

    # ── 私有加载方法 ───────────────────────────────────────────────

    def _load_quat(self, path):
        """
        加载四元数 NPZ → [H, W, 4] numpy float32
        文件存储顺序是 (x,y,z,w)，重排为网络需要的 (w,x,y,z)
        """
        data = np.load(path)['quats']
        size = int(np.sqrt(data.shape[0]))
        data = data.reshape(size, size, 4).astype(np.float32)
        # (x,y,z,w) → (w,x,y,z)
        data = np.stack([data[..., 3], data[..., 0],
                         data[..., 1], data[..., 2]], axis=-1)
        return data

    def _load_phase(self, path):
        """加载相图 PNG → [H, W] int64 类别索引"""
        img_arr = np.array(Image.open(path).convert('RGB'))
        h, w    = img_arr.shape[:2]
        class_map = np.zeros((h, w), dtype=np.int64)
        for class_idx, color in enumerate(self.phase_colors):
            mask = np.all(img_arr == np.array(color), axis=-1)
            class_map[mask] = class_idx
        return class_map

    # ── Dataset 接口 ───────────────────────────────────────────────

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        prefix    = self.files[idx]                          # e.g. dataset_0928_quats_slice_0000
        lr_suffix = f'_ds{self.scale_factor}x'

        phase_prefix = prefix.replace('quats_', 'phase_')   # e.g. dataset_0928_phase_slice_0000

        hr_quat  = self._load_quat(
            os.path.join(self.hr_dir, f'{prefix}.npz'))
        hr_phase = self._load_phase(
            os.path.join(self.hr_dir, f'{phase_prefix}.png'))
        lr_quat  = self._load_quat(
            os.path.join(self.lr_dir, f'{prefix}{lr_suffix}.npz'))

        return {
            'lr_quat':  torch.from_numpy(lr_quat).permute(2, 0, 1),         # [4, H, W]
            'hr_quat':  torch.from_numpy(hr_quat).permute(2, 0, 1),         # [4, H, W]
            'hr_phase': torch.from_numpy(hr_phase).float().unsqueeze(0),    # [1, H, W]
        }


# ======================================================================
# DataLoader 工厂
# ======================================================================

def get_dataloader(config, mode='train'):
    """
    Args:
        config : Config 对象
        mode   : 'train' | 'val' | 'test'
    Returns:
        DataLoader
    """
    if mode == 'train':
        hr_dir, lr_dir = config.train_hr_dir, config.train_lr_dir
        shuffle = True
    elif mode == 'val':
        hr_dir, lr_dir = config.val_hr_dir, config.val_lr_dir
        shuffle = False
    else:
        hr_dir, lr_dir = config.test_hr_dir, config.test_lr_dir
        shuffle = False

    dataset = EBSDDataset(hr_dir, lr_dir, config.scale_factor)
    return DataLoader(dataset,
                      batch_size=config.batch_size,
                      shuffle=shuffle,
                      num_workers=2,
                      pin_memory=True)