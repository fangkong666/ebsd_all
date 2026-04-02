"""
auto.py — ebsd_6d_singular_dot 方法（六通道输入六通道输出，单头）
================================================================
两阶段流水线：
  阶段一：加载模型 → 批量推理 → 保存 SR 四元数 NPZ → 释放显存
  阶段二：逐切片评估（纯 CPU）
    - 取向差 MAE（Alpha/Beta/整体）
    - PSNR / SSIM（在 IPF 彩色图像空间计算，与论文一致）
    - 热力图（jet 色图，vmin=0°, vmax=20°，超出部分饱和）
    - >10° 像素数量统计 + 空间分布图
    - IPF 极图

输出目录结构:
  <OUTPUT_ROOT>/<stem>/
      sr_quats_<stem>.npz
      misorientation_<stem>.txt
      heatmap_<stem>.png          # 0~20° jet 热力图
      heatmap_gt10_<stem>.png     # >10° 二值分布图
      ipf_sr_<stem>.png           # SR 的 IPF 极图
      ipf_gt_<stem>.png           # GT 的 IPF 极图（用于 PSNR/SSIM）
  <OUTPUT_ROOT>/summary.txt
"""

import os
import sys
import glob
import json
import itertools
import argparse

import numpy as np
import torch
import imageio.v2 as imageio
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from PIL import Image

from orix.quaternion import Orientation
from orix.quaternion.symmetry import Oh, D6h
from orix.plot import IPFColorKeyTSL
from orix.vector import Vector3d

try:
    from skimage.metrics import peak_signal_noise_ratio as psnr_fn
    from skimage.metrics import structural_similarity as ssim_fn
    SKIMAGE_OK = True
except ImportError:
    SKIMAGE_OK = False
    print("[WARN] skimage 未安装，PSNR/SSIM 将跳过。pip install scikit-image")

# ── 将当前脚本目录加入路径，确保 import config / models 正常 ──────────
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from config import config
from models.network import MultiModalSRNet

# ======================================================================
# 用户配置区（可通过命令行覆盖）
# ======================================================================
LR_DIR       = '/root/autodl-tmp/dataset/val/lr'
HR_DIR       = '/root/autodl-tmp/dataset/val/hr'
MODEL_PATH   = './checkpoints_100/best_model.pth'
OUTPUT_ROOT  = './batch_results_100'
N_SAMPLES    = 256
LR_SUFFIX    = '_ds4x'
HEATMAP_VMAX = 20.0   # 热力图上限（度），超出此值饱和为深红
ERROR_THRESH = 10.0   # >10° 像素统计阈值

# ======================================================================
# 对称性操作
# ======================================================================

def get_cubic_symmetries():
    syms = [(1,0,0,0),(0,1,0,0),(0,0,1,0),(0,0,0,1)]
    val = np.sqrt(2)/2
    for p in [(val,val,0,0),(val,-val,0,0),(val,0,val,0),(val,0,-val,0),
              (val,0,0,val),(val,0,0,-val)]:
        syms.append(p)
    for p in [(0,val,val,0),(0,val,-val,0),(0,val,0,val),(0,val,0,-val),
              (0,0,val,val),(0,0,val,-val)]:
        syms.append(p)
    for p in itertools.product([0.5,-0.5], repeat=3):
        syms.append((0.5,p[0],p[1],p[2]))
    return np.array(syms)


def get_hexagonal_symmetries():
    c30 = np.sqrt(3)/2
    return np.array([
        (1.0,0,0,0),(c30,0,0,0.5),(0.5,0,0,c30),(0,0,0,1),
        (-0.5,0,0,c30),(-c30,0,0,0.5),
        (0,1,0,0),(0,c30,0.5,0),(0,0.5,c30,0),
        (0,0,1,0),(0,-0.5,c30,0),(0,-c30,0.5,0),
    ])


def apply_symmetry_and_dot(sym, q_sr, q_gt):
    s0,s1,s2,s3 = sym
    q0,q1,q2,q3 = q_sr[:,0],q_sr[:,1],q_sr[:,2],q_sr[:,3]
    r = np.stack([
        s0*q0-s1*q1-s2*q2-s3*q3,
        s0*q1+s1*q0+s2*q3-s3*q2,
        s0*q2-s1*q3+s2*q0+s3*q1,
        s0*q3+s1*q2-s2*q1+s3*q0,
    ], axis=-1)
    return np.abs(np.sum(q_gt * r, axis=1))


def calc_misorientation(q_gt, q_sr, symmetries):
    if len(q_gt) == 0:
        return np.array([])
    max_dot = np.zeros(len(q_gt))
    for sym in symmetries:
        max_dot = np.maximum(max_dot, apply_symmetry_and_dot(sym, q_sr, q_gt))
    return np.degrees(2 * np.arccos(np.clip(max_dot, -1.0, 1.0)))

# ======================================================================
# IPF 极图生成（内联，用于 PSNR/SSIM 计算）
# ======================================================================

def generate_ipf_rgb(quat_wxyz_flat, phase_img_flat, H, W):
    """
    Args:
        quat_wxyz_flat : (N, 4)  w,x,y,z 顺序
        phase_img_flat : (N, 3)  RGB 像素值
    Returns:
        (H, W, 3)  uint8 IPF 彩色图像
    """
    rgb = np.zeros((H*W, 3), dtype=np.float64)
    z   = Vector3d([0, 0, 1])

    idx_alpha = (phase_img_flat[:,0] > 150) & (phase_img_flat[:,1] < 100)  # 红 → HCP
    idx_beta  = (phase_img_flat[:,1] > 150) & (phase_img_flat[:,0] < 100)  # 绿 → BCC

    if np.any(idx_alpha):
        ori = Orientation(quat_wxyz_flat[idx_alpha], symmetry=D6h)
        rgb[idx_alpha] = IPFColorKeyTSL(D6h, direction=z).orientation2color(ori)
    if np.any(idx_beta):
        ori = Orientation(quat_wxyz_flat[idx_beta], symmetry=Oh)
        rgb[idx_beta]  = IPFColorKeyTSL(Oh,  direction=z).orientation2color(ori)

    return (rgb * 255).astype(np.uint8).reshape(H, W, 3)

# ======================================================================
# 工具函数
# ======================================================================

def load_quat_npz_as_wxyz(path):
    """NPZ 存储 (x,y,z,w) → 返回 (N,4) (w,x,y,z)"""
    raw = np.load(path)['quats']
    return np.stack([raw[:,3], raw[:,0], raw[:,1], raw[:,2]], axis=-1).astype(np.float32)


def save_quaternions_npz(quat_hwc, save_path):
    """(H,W,4) (w,x,y,z) → 保存为 NPZ，key='quats'，列顺序 (x,y,z,w)"""
    flat = quat_hwc.reshape(-1, 4)
    out  = np.stack([flat[:,1], flat[:,2], flat[:,3], flat[:,0]], axis=-1)
    np.savez_compressed(save_path, quats=out)


def collect_stems(lr_dir, suffix):
    files = sorted(glob.glob(os.path.join(lr_dir, f'*quats_*{suffix}.npz')))
    return [os.path.basename(f).replace(f'{suffix}.npz', '') for f in files]


def even_sample(ids, n):
    if n >= len(ids):
        return ids
    return [ids[i] for i in np.linspace(0, len(ids)-1, n, dtype=int)]


def calc_psnr_ssim(img_a, img_b):
    """
    在 uint8 IPF 图像上计算 PSNR / SSIM（与论文一致）。
    Args:
        img_a, img_b : (H, W, 3) uint8
    Returns:
        (psnr, ssim)
    """
    if not SKIMAGE_OK:
        return float('nan'), float('nan')
    psnr_val = psnr_fn(img_a, img_b, data_range=255)
    try:
        ssim_val = ssim_fn(img_a, img_b, channel_axis=-1, data_range=255)
    except TypeError:
        ssim_val = ssim_fn(img_a, img_b, multichannel=True, data_range=255)
    return float(psnr_val), float(ssim_val)

# ======================================================================
# 阶段一：批量推理（ebsd_6d_singular_dot — 六通道输入，单头，不需要 hr_phase）
# ======================================================================

def phase1_infer_all(selected_stems, args, phase_colors):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model  = MultiModalSRNet(config).to(device)
    model.load_state_dict(torch.load(args.model_path, map_location=device))
    model.eval()
    print(f"[阶段一] 模型已加载: {args.model_path}  (device={device})")
    print(f"[阶段一] 开始推理 {len(selected_stems)} 个切片...\n")

    done = []
    for idx, stem in enumerate(selected_stems, 1):
        phase_stem = stem.replace('quats_', 'phase_')

        lr_path  = os.path.join(args.lr_dir, f'{stem}{LR_SUFFIX}.npz')
        hr_phase = os.path.join(args.hr_dir, f'{phase_stem}.png')
        gt_path  = os.path.join(args.hr_dir, f'{stem}.npz')

        missing = [p for p in [lr_path, hr_phase, gt_path] if not os.path.exists(p)]
        if missing:
            print(f"  [{idx}/{len(selected_stems)}] 跳过 {stem}（文件缺失: {missing}）")
            continue

        out_dir = os.path.join(args.output_root, stem)
        os.makedirs(out_dir, exist_ok=True)

        # 读 LR 四元数
        lr_wxyz = load_quat_npz_as_wxyz(lr_path)
        size    = int(np.sqrt(lr_wxyz.shape[0]))
        lr_quat = lr_wxyz.reshape(size, size, 4)

        # 读 HR 相图 → 类别索引
        hr_img     = np.array(Image.open(hr_phase).convert('RGB'))
        hr_H, hr_W = hr_img.shape[:2]
        hr_cls     = np.zeros((hr_H, hr_W), dtype=np.int64)
        for ci, color in enumerate(phase_colors):
            hr_cls[np.all(hr_img == np.array(color), axis=-1)] = ci

        lr_t = torch.from_numpy(lr_quat).float().permute(2,0,1).unsqueeze(0).to(device)
        ph_t = torch.from_numpy(hr_cls).float().unsqueeze(0).unsqueeze(0).to(device)

        # ── ebsd_6d_singular_dot：六通道输入，单头，不需要传入 hr_phase ───────────────
        with torch.no_grad():
            sr_quat = (model(lr_t)['sr_quat']
                       .squeeze(0).permute(1,2,0).cpu().numpy())  # (sH,sW,4)

        sH, sW  = sr_quat.shape[:2]
        sr_path = os.path.join(out_dir, f'{stem}{LR_SUFFIX}.npz')
        save_quaternions_npz(sr_quat, sr_path)
        print(f"  [{idx}/{len(selected_stems)}] ✓ {stem}  →  sr 已保存")

        done.append((stem, sr_path, hr_phase, gt_path, sH, sW))

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"\n[阶段一] 推理完毕，成功 {len(done)}/{len(selected_stems)} 个，GPU 显存已释放。")
    return done

# ======================================================================
# 阶段二：评估（纯 CPU）
# ======================================================================

def phase2_eval_all(done_list, output_root):
    syms_alpha = get_hexagonal_symmetries()
    syms_beta  = get_cubic_symmetries()
    print(f"[阶段二] 开始评估 {len(done_list)} 个切片...\n")

    summary = []

    for idx, (stem, sr_path, hr_phase, gt_path, sH, sW) in enumerate(done_list, 1):
        print(f"  [{idx}/{len(done_list)}] 评估 {stem}")
        out_dir = os.path.join(output_root, stem)

        # ── 读取 SR & GT 四元数 ────────────────────────────────────
        sr_flat = load_quat_npz_as_wxyz(sr_path).astype(np.float64)
        gt_flat = load_quat_npz_as_wxyz(gt_path).astype(np.float64)

        # 归一化
        sr_flat /= (np.linalg.norm(sr_flat, axis=1, keepdims=True) + 1e-8)
        gt_flat /= (np.linalg.norm(gt_flat, axis=1, keepdims=True) + 1e-8)

        # ── 读取相图 ───────────────────────────────────────────────
        img      = imageio.imread(hr_phase)
        H, W     = img.shape[:2]
        flat_img = img.reshape(-1, img.shape[-1])

        idx_beta  = (flat_img[:,0] < 10)  & (flat_img[:,1] > 100)   # 绿 → BCC
        idx_alpha = (flat_img[:,0] > 200) & (flat_img[:,1] < 10)    # 红 → HCP

        # ── 取向差计算 ─────────────────────────────────────────────
        error = np.zeros(len(gt_flat))
        if np.any(idx_alpha):
            error[idx_alpha] = calc_misorientation(
                gt_flat[idx_alpha], sr_flat[idx_alpha], syms_alpha)
        if np.any(idx_beta):
            error[idx_beta]  = calc_misorientation(
                gt_flat[idx_beta],  sr_flat[idx_beta],  syms_beta)

        alpha_mae = float(np.mean(error[idx_alpha])) if np.any(idx_alpha) else float('nan')
        beta_mae  = float(np.mean(error[idx_beta]))  if np.any(idx_beta)  else float('nan')
        total_mae = float(np.mean(error))

        # ── >10° 像素统计 ──────────────────────────────────────────
        mask_gt10        = error > ERROR_THRESH
        n_gt10           = int(np.sum(mask_gt10))
        total_pixels     = len(error)
        ratio_gt10       = n_gt10 / total_pixels * 100.0
        alpha_gt10       = int(np.sum(mask_gt10 & idx_alpha)) if np.any(idx_alpha) else 0
        beta_gt10        = int(np.sum(mask_gt10 & idx_beta))  if np.any(idx_beta)  else 0
        print(f"         Alpha={alpha_mae:.4f}°  Beta={beta_mae:.4f}°  "
              f"Total={total_mae:.4f}°  >10°:{n_gt10}({ratio_gt10:.2f}%)")

        # ── IPF 图生成（用于 PSNR/SSIM）──────────────────────────
        sr_ipf = generate_ipf_rgb(sr_flat, flat_img, sH, sW)
        gt_ipf = generate_ipf_rgb(gt_flat, flat_img, H,  W)

        psnr_val, ssim_val = calc_psnr_ssim(sr_ipf, gt_ipf)
        print(f"         PSNR={psnr_val:.4f} dB  SSIM={ssim_val:.4f}")

        # ── 保存 IPF 图 ────────────────────────────────────────────
        imageio.imwrite(os.path.join(out_dir, f'ipf_sr_{stem}.png'), sr_ipf)
        imageio.imwrite(os.path.join(out_dir, f'ipf_gt_{stem}.png'), gt_ipf)

        # ── 取向差 TXT ─────────────────────────────────────────────
        txt_path = os.path.join(out_dir, f'misorientation_{stem}.txt')
        with open(txt_path, 'w') as f:
            f.write(f"# 切片 {stem}  取向差统计\n")
            f.write(f"Alpha相(HCP) 平均取向差   : {alpha_mae:.4f} °\n")
            f.write(f"Beta相(BCC)  平均取向差   : {beta_mae:.4f}  °\n")
            f.write(f"整体 Total MAE            : {total_mae:.4f} °\n")
            f.write(f"PSNR (IPF图像)            : {psnr_val:.4f} dB\n")
            f.write(f"SSIM (IPF图像)            : {ssim_val:.4f}\n")
            f.write(f">10° 像素数量             : {n_gt10} / {total_pixels} ({ratio_gt10:.2f}%)\n")
            f.write(f"  其中 Alpha相 >10° 像素  : {alpha_gt10}\n")
            f.write(f"  其中 Beta 相 >10° 像素  : {beta_gt10}\n")
            f.write(f"# 逐像素取向差（度），共 {total_pixels} 个像素\n")
            np.savetxt(f, error.reshape(-1, 1), fmt='%.6f')

        # ── 热力图（0~20°，超出饱和）──────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        im = ax.imshow(
            error.reshape(H, W),
            cmap='jet',
            vmin=0,
            vmax=HEATMAP_VMAX,
            interpolation='nearest'
        )
        cbar = fig.colorbar(im, ax=ax, extend='max')
        cbar.set_label('Misorientation Error (Degrees)', fontsize=12)
        ax.set_title(f'Misorientation Error Map (0–{HEATMAP_VMAX}°) — {stem}', fontsize=13)
        ax.axis('off')
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'heatmap_{stem}.png'), dpi=150)
        plt.close(fig)

        # ── >10° 空间分布图 ────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(10, 8))
        dist_img = mask_gt10.reshape(H, W).astype(np.uint8)
        ax.imshow(dist_img, cmap='Reds', vmin=0, vmax=1, interpolation='nearest')
        ax.set_title(
            f'Pixels with Misorientation > {ERROR_THRESH}° — {stem}\n'
            f'Count: {n_gt10} / {total_pixels}  ({ratio_gt10:.2f}%)',
            fontsize=12
        )
        ax.axis('off')
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f'heatmap_gt10_{stem}.png'), dpi=150)
        plt.close(fig)

        summary.append((stem, alpha_mae, beta_mae, total_mae,
                         psnr_val, ssim_val, n_gt10, ratio_gt10))

    return summary

# ======================================================================
# 主入口
# ======================================================================

def parse_args():
    parser = argparse.ArgumentParser(description='ebsd 批量推理 & 评估')
    parser.add_argument('--n_samples',   type=int,   default=N_SAMPLES)
    parser.add_argument('--lr_dir',      default=LR_DIR)
    parser.add_argument('--hr_dir',      default=HR_DIR)
    parser.add_argument('--model_path',  default=MODEL_PATH)
    parser.add_argument('--output_root', default=OUTPUT_ROOT)
    return parser.parse_args()


def main():
    args = parse_args()

    with open('phase_colors.json', 'r') as f:
        phase_colors = json.load(f)
    config.phase_classes = len(phase_colors)

    all_stems = collect_stems(args.lr_dir, LR_SUFFIX)
    if not all_stems:
        raise FileNotFoundError(
            f"在 {args.lr_dir} 中未找到 *quats_*{LR_SUFFIX}.npz 文件！")

    selected_stems = even_sample(all_stems, args.n_samples)
    print(f"[INFO] 共 {len(all_stems)} 个切片，平均抽取 {len(selected_stems)} 个\n")

    os.makedirs(args.output_root, exist_ok=True)

    done_list = phase1_infer_all(selected_stems, args, phase_colors)
    summary   = phase2_eval_all(done_list, args.output_root)

    if not summary:
        print("[WARN] 没有成功处理任何切片，请检查路径与文件名。")
        return

    alpha_vals = [r[1] for r in summary if not np.isnan(r[1])]
    beta_vals  = [r[2] for r in summary if not np.isnan(r[2])]
    total_vals = [r[3] for r in summary]
    psnr_vals  = [r[4] for r in summary if not np.isnan(r[4])]
    ssim_vals  = [r[5] for r in summary if not np.isnan(r[5])]
    gt10_vals  = [r[6] for r in summary]
    gt10_ratio = [r[7] for r in summary]

    summary_path = os.path.join(args.output_root, 'summary.txt')
    header = (f"{'切片stem':<52} {'Alpha MAE°':>11} {'Beta MAE°':>10} "
              f"{'Total MAE°':>11} {'PSNR dB':>9} {'SSIM':>7} "
              f"{'>10° 数量':>10} {'>10° 比例%':>11}")
    sep = '-' * len(header)
    with open(summary_path, 'w') as f:
        f.write(header + '\n')
        f.write(sep + '\n')
        for stem, a, b, t, p, s, n, r in summary:
            f.write(f"{stem:<52} {a:>11.4f} {b:>10.4f} "
                    f"{t:>11.4f} {p:>9.4f} {s:>7.4f} "
                    f"{n:>10d} {r:>11.2f}\n")
        f.write(sep + '\n')
        f.write(f"{'整体平均':<52} "
                f"{np.mean(alpha_vals):>11.4f} "
                f"{np.mean(beta_vals):>10.4f} "
                f"{np.mean(total_vals):>11.4f} "
                f"{np.mean(psnr_vals):>9.4f} "
                f"{np.mean(ssim_vals):>7.4f} "
                f"{int(np.mean(gt10_vals)):>10d} "
                f"{np.mean(gt10_ratio):>11.2f}\n")

    print(f"\n{'='*65}")
    print(f"[完成] 共处理 {len(summary)} 个切片")
    print(f"  整体 Alpha MAE  : {np.mean(alpha_vals):.4f}°")
    print(f"  整体 Beta  MAE  : {np.mean(beta_vals):.4f}°")
    print(f"  整体 Total MAE  : {np.mean(total_vals):.4f}°")
    print(f"  整体 PSNR       : {np.mean(psnr_vals):.4f} dB")
    print(f"  整体 SSIM       : {np.mean(ssim_vals):.4f}")
    print(f"  平均 >10° 比例  : {np.mean(gt10_ratio):.2f}%")
    print(f"  汇总文件        : {summary_path}")


if __name__ == '__main__':
    main()