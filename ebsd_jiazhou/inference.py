"""
推理脚本 - 双头网络版本
推理时传入真值相图（仿真数据保证准确）做路由，输出超分辨率四元数 TXT。
"""
import os
import json
import torch
import numpy as np
from PIL import Image

from config import config
from models.network import MultiModalSRNet


# ======================================================================
# 保存工具
# ======================================================================

def save_quaternions(quat_array, save_path):
    """
    保存四元数为标准 TXT 格式
    网络输出 (w,x,y,z) → 保存回文件格式 (x,y,z,w) 与 GenerateIPF.py 对应
    Args:
        quat_array: [H, W, 4]  numpy array，(w,x,y,z) 顺序
        save_path : str
    """
    sH, sW, _ = quat_array.shape
    flat = quat_array.reshape(sH * sW, 4)
    # (w,x,y,z) → (x,y,z,w)
    flat = np.stack([flat[:, 1], flat[:, 2], flat[:, 3], flat[:, 0]], axis=-1)
    np.savetxt(save_path, flat, fmt='%.7f', header="q1 q2 q3 q4", comments='')
    print(f"[INFO] 已保存四元数: {save_path}")


# ======================================================================
# 推理主函数
# ======================================================================

def infer(model_path, lr_quat_path, hr_phase_path, output_dir):
    """
    对单个 LR 切片进行超分辨率推理。

    Args:
        model_path    : 训练好的权重路径 (.pth)
        lr_quat_path  : LR 四元数 TXT 文件（x,y,z,w 顺序）
        hr_phase_path : 真值相图 PNG（与 LR 对应的高分辨率相图，
                        推理时用于路由到正确的重建头）
        output_dir    : 输出目录
    """
    with open("phase_colors.json", 'r') as f:
        phase_colors = json.load(f)
    config.phase_classes = len(phase_colors)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    os.makedirs(output_dir, exist_ok=True)

    # ── 加载模型 ──────────────────────────────────────────────────
    model = MultiModalSRNet(config).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    print(f"[INFO] 模型加载完成: {model_path}")

    # ── 读取 LR 四元数（文件是 x,y,z,w，重排为 w,x,y,z）─────────
    try:
        lr_quat_raw = np.loadtxt(lr_quat_path, skiprows=1)
    except Exception:
        lr_quat_raw = np.loadtxt(lr_quat_path)

    size = int(np.sqrt(lr_quat_raw.shape[0]))
    lr_quat = lr_quat_raw.reshape(size, size, 4).astype(np.float32)
    # (x,y,z,w) → (w,x,y,z)
    lr_quat = np.stack([lr_quat[..., 3], lr_quat[..., 0],
                        lr_quat[..., 1], lr_quat[..., 2]], axis=-1)

    # ── 读取真值相图（RGB → 类别索引）────────────────────────────
    hr_phase_img = np.array(Image.open(hr_phase_path).convert('RGB'))
    hr_H, hr_W   = hr_phase_img.shape[:2]
    hr_phase     = np.zeros((hr_H, hr_W), dtype=np.int64)
    for class_idx, color in enumerate(phase_colors):
        mask = np.all(hr_phase_img == np.array(color), axis=-1)
        hr_phase[mask] = class_idx

    # ── 转为 Tensor ───────────────────────────────────────────────
    lr_quat_t  = (torch.from_numpy(lr_quat)
                  .float().permute(2, 0, 1).unsqueeze(0).to(device))   # [1,4,H,W]
    hr_phase_t = (torch.from_numpy(hr_phase)
                  .float().unsqueeze(0).unsqueeze(0).to(device))        # [1,1,H,W]

    # ── 推理 ──────────────────────────────────────────────────────
    with torch.no_grad():
        #outputs  = model(lr_quat_t, hr_phase_t)
        outputs  = model(lr_quat_t)
        sr_quat  = (outputs['sr_quat']
                    .squeeze(0).permute(1, 2, 0).cpu().numpy())         # [sH, sW, 4]

    # ── 保存结果 ──────────────────────────────────────────────────
    prefix = os.path.basename(lr_quat_path).replace('quats_', '').replace('.txt', '')
    save_quaternions(sr_quat, os.path.join(output_dir, f'sr_quats_{prefix}.txt'))

    print(f"[INFO] 推理完成，结果已保存至 {output_dir}")


if __name__ == '__main__':
    infer(
        model_path    = './checkpoints/best_model.pth',
        lr_quat_path  = '/root/autodl-tmp/data_even/val/lr/quats_slice_0014_ds4x.txt',
        hr_phase_path = '/root/autodl-tmp/data_even/val/hr/phase_slice_0014.png',
        output_dir    = './results'
    )