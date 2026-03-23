"""
推理脚本 - 6D单头网络版本
"""
import os
import json
import torch
import numpy as np
from PIL import Image

from config import config
from models.network import MultiModalSRNet


def save_quaternions(quat_array, save_path):
    sH, sW, _ = quat_array.shape
    flat = quat_array.reshape(sH * sW, 4)
    # (w,x,y,z) → (x,y,z,w)
    flat = np.stack([flat[:, 1], flat[:, 2], flat[:, 3], flat[:, 0]], axis=-1)
    np.savetxt(save_path, flat, fmt='%.7f', header="q1 q2 q3 q4", comments='')
    print(f"[INFO] 已保存四元数: {save_path}")


def infer(model_path, lr_quat_path, output_dir):
    with open("phase_colors.json", 'r') as f:
        phase_colors = json.load(f)
    config.phase_classes = len(phase_colors)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(output_dir, exist_ok=True)

    model = MultiModalSRNet(config).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"[INFO] 模型加载完成: {model_path}")

    try:
        lr_quat_raw = np.loadtxt(lr_quat_path, skiprows=1)
    except Exception:
        lr_quat_raw = np.loadtxt(lr_quat_path)

    size = int(np.sqrt(lr_quat_raw.shape[0]))
    lr_quat = lr_quat_raw.reshape(size, size, 4).astype(np.float32)
    # (x,y,z,w) → (w,x,y,z)
    lr_quat = np.stack([lr_quat[..., 3], lr_quat[..., 0],
                        lr_quat[..., 1], lr_quat[..., 2]], axis=-1)

    lr_quat_t = (torch.from_numpy(lr_quat)
                 .float().permute(2, 0, 1).unsqueeze(0).to(device))   # [1,4,H,W]

    with torch.no_grad():
        outputs = model(lr_quat_t)          # ← 单头，不需要 hr_phase
        sr_quat = (outputs['sr_quat']
                   .squeeze(0).permute(1, 2, 0).cpu().numpy())         # [sH, sW, 4]

    prefix = os.path.basename(lr_quat_path).replace('quats_', '').replace('.txt', '')
    save_quaternions(sr_quat, os.path.join(output_dir, f'sr_quats_{prefix}.txt'))
    print(f"[INFO] 推理完成，结果已保存至 {output_dir}")


if __name__ == '__main__':
    infer(
        model_path   = './checkpoints/best_model.pth',
        lr_quat_path = '/root/autodl-tmp/data_even/val/lr/quats_slice_0014_ds4x.txt',
        output_dir   = './results'
    )