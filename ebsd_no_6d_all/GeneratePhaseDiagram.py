import numpy as np
import imageio.v2 as imageio
import itertools
import matplotlib.pyplot as plt

# ================= 配置区 =================
GT_QUAT_FILE = "/root/autodl-tmp/data_even/val/hr/quats_slice_0014.txt"  # 真值四元数文本
SR_QUAT_FILE = "/root/ebsd_no_6d/results/sr_quats_slice_0014_ds4x.txt"  # 超分辨四元数文本
PHASE_IMG_FILE = "/root/autodl-tmp/data_even/val/hr/phase_slice_0014.png"  # 相图图片
OUTPUT_ERROR_MAP = "/root/ebsd_no_6d/results/misorientation_error_map.png"  # 输出的热图文件名


# ==========================================

def get_cubic_symmetries():
    """获取立方晶系 (BCC/Beta相) 的24个四元数对称操作 (w, x, y, z)"""
    syms = []
    for p in [(1, 0, 0, 0), (0, 1, 0, 0), (0, 0, 1, 0), (0, 0, 0, 1)]:
        syms.append(p)
    val = np.sqrt(2) / 2
    for p in [(val, val, 0, 0), (val, -val, 0, 0),
              (val, 0, val, 0), (val, 0, -val, 0),
              (val, 0, 0, val), (val, 0, 0, -val)]:
        syms.append(p)
    for p in [(0, val, val, 0), (0, val, -val, 0),
              (0, val, 0, val), (0, val, 0, -val),
              (0, 0, val, val), (0, 0, val, -val)]:
        syms.append(p)
    for p in itertools.product([0.5, -0.5], repeat=3):
        syms.append((0.5, p[0], p[1], p[2]))
    return np.array(syms)


def get_hexagonal_symmetries():
    """获取六方晶系 (HCP/Alpha相) 的12个四元数对称操作"""
    syms = []
    c30 = np.sqrt(3) / 2
    syms.append((1.0, 0.0, 0.0, 0.0))
    syms.append((c30, 0.0, 0.0, 0.5))
    syms.append((0.5, 0.0, 0.0, c30))
    syms.append((0.0, 0.0, 0.0, 1.0))
    syms.append((-0.5, 0.0, 0.0, c30))
    syms.append((-c30, 0.0, 0.0, 0.5))
    syms.append((0.0, 1.0, 0.0, 0.0))
    syms.append((0.0, c30, 0.5, 0.0))
    syms.append((0.0, 0.5, c30, 0.0))
    syms.append((0.0, 0.0, 1.0, 0.0))
    syms.append((0.0, -0.5, c30, 0.0))
    syms.append((0.0, -c30, 0.5, 0.0))
    return np.array(syms)


def apply_symmetry_and_dot(sym, q_sr, q_gt):
    s0, s1, s2, s3 = sym
    q0, q1, q2, q3 = q_sr[:, 0], q_sr[:, 1], q_sr[:, 2], q_sr[:, 3]

    r0 = s0 * q0 - s1 * q1 - s2 * q2 - s3 * q3
    r1 = s0 * q1 + s1 * q0 + s2 * q3 - s3 * q2
    r2 = s0 * q2 - s1 * q3 + s2 * q0 + s3 * q1
    r3 = s0 * q3 + s1 * q2 - s2 * q1 + s3 * q0

    q_sym = np.stack([r0, r1, r2, r3], axis=-1)
    dot_product = np.abs(np.sum(q_gt * q_sym, axis=1))
    return dot_product


def calc_misorientation(q_gt, q_sr, symmetries):
    if len(q_gt) == 0:
        return np.array([])

    max_dot = np.zeros(len(q_gt))
    for sym in symmetries:
        dot_product = apply_symmetry_and_dot(sym, q_sr, q_gt)
        max_dot = np.maximum(max_dot, dot_product)

    # 防止由于浮点数微小误差导致 max_dot > 1.0 引起 arccos 报错
    max_dot = np.clip(max_dot, -1.0, 1.0)
    misorientation_rad = 2 * np.arccos(max_dot)
    return np.degrees(misorientation_rad)


def main():
    print("[INFO] 加载数据与对称性操作...")
    syms_alpha = get_hexagonal_symmetries()
    syms_beta = get_cubic_symmetries()

    q_gt = np.loadtxt(GT_QUAT_FILE, skiprows=1)
    q_sr = np.loadtxt(SR_QUAT_FILE, skiprows=1)
    # 文件是 (x,y,z,w)，重排为 (w,x,y,z)
    q_gt = np.stack([q_gt[:,3], q_gt[:,0], q_gt[:,1], q_gt[:,2]], axis=-1)
    q_sr = np.stack([q_sr[:,3], q_sr[:,0], q_sr[:,1], q_sr[:,2]], axis=-1)
    # ================= 关键新增：归一化处理 =================
    print("[INFO] 对四元数进行逐点归一化...")
    # 计算每个四元数的模长 (L2范数)，keepdims=True 保证形状为 (N, 1) 以便广播除法
    norm_gt = np.linalg.norm(q_gt, axis=1, keepdims=True)
    norm_sr = np.linalg.norm(q_sr, axis=1, keepdims=True)

    # 加上一个极小值 1e-8 防止除以 0
    q_gt = q_gt / (norm_gt + 1e-8)
    q_sr = q_sr / (norm_sr + 1e-8)
    # =======================================================

    img = imageio.imread(PHASE_IMG_FILE)
    H, W = img.shape[0], img.shape[1]
    img_flat = img.reshape(-1, img.shape[-1])

    n_points = len(q_gt)
    if H * W != n_points:
        raise ValueError(f"相图尺寸 ({H}x{W}={H * W}) 和四元数行数 ({n_points}) 不匹配！")

    print("[INFO] 区分 Alpha/Beta 相...")
    # dominant_color = np.argmax(img_flat[:, :3], axis=1)
    # idx_alpha = (dominant_color == 0)  # 红通道最大 -> Alpha
    # idx_beta = (dominant_color == 1)  # 绿通道最大 -> Beta
    idx_beta  = (img_flat[:, 0] < 10) & (img_flat[:, 1] > 100)   # 绿色 → BCC
    idx_alpha = (img_flat[:, 0] > 200) & (img_flat[:, 1] < 10)   # 红色 → HCP

    error_array = np.zeros(n_points)

    print("[INFO] 计算 Alpha 相取向差...")
    if np.sum(idx_alpha) > 0:
        error_array[idx_alpha] = calc_misorientation(q_gt[idx_alpha], q_sr[idx_alpha], syms_alpha)

    print("[INFO] 计算 Beta 相取向差...")
    if np.sum(idx_beta) > 0:
        error_array[idx_beta] = calc_misorientation(q_gt[idx_beta], q_sr[idx_beta], syms_beta)

    print("\n================ 结果 ================")
    if np.sum(idx_alpha) > 0:
        print(f"Alpha 相 (HCP) 平均取向差: {np.mean(error_array[idx_alpha]):.4f} 度")
    if np.sum(idx_beta) > 0:
        print(f"Beta 相 (BCC) 平均取向差 : {np.mean(error_array[idx_beta]):.4f} 度")
    print(f"整体 平均取向差 (Total MAE): {np.mean(error_array):.4f} 度")
    print("======================================")

    print(f"[INFO] 正在生成并保存误差热图到 {OUTPUT_ERROR_MAP} ...")
    error_map_2d = error_array.reshape((H, W))

    plt.figure(figsize=(10, 8))
    plt.imshow(error_map_2d, cmap='jet', interpolation='nearest')
    cbar = plt.colorbar()
    cbar.set_label('Misorientation Error (Degrees)', fontsize=12)
    plt.title('Misorientation Error Map', fontsize=16)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(OUTPUT_ERROR_MAP, dpi=300)
    plt.close()
    print("[INFO] 热图保存成功！")


if __name__ == "__main__":
    main()