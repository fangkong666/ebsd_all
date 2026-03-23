import numpy as np
import imageio.v2 as imageio
from orix.quaternion import Orientation
from orix.quaternion.symmetry import Oh, D6h
from orix.plot import IPFColorKeyTSL
from orix.vector import Vector3d

# ====== 配置区 ======
QUAT_TXT = "/home/yolo/workplace/dachuang/ebsd/results/sr_quats_slice_0000_ds4x.txt"  # 你的四元数文件 (真值或超分辨结果)
PHASE_IMG = "/home/yolo/workplace/dachuang/ebsd/results/sr_phase_slice_0000_ds4x.png"  # 对应的相图图片 (用于区分 alpha 和 beta)
OUT_IPF = "/home/yolo/workplace/dachuang/ebsd/results/recon_ipf_sr_0000_ds4x.png"  # 输出的 IPF 图像名
# QUAT_TXT = "/mnt/d/BaiduNetdiskDownload/data/test/hr/quats_slice_0000.txt"  # 你的四元数文件 (真值或超分辨结果)/mnt/d/BaiduNetdiskDownload/data/test/hr
# PHASE_IMG = "/mnt/d/BaiduNetdiskDownload/data/test/hr/phase_slice_0000.png"  # 对应的相图图片 (用于区分 alpha 和 beta)
# OUT_IPF = "/home/yolo/workplace/dachuang/ebsd/results/ipf_slice_0000.png"  # 输出的 IPF 图像名
# 请手动填入该层图像的实际 高(H) 和 宽(W)
# 如果是 ds4x 的超分辨结果，记得这里的 H, W 是放大后的尺寸！
H, W = 1024, 1024


# ===================

def map_dual_phase_ipf():
    # 1. 加载四元数并重塑为 (H, W, 4)
    quats_flat = np.loadtxt(QUAT_TXT, skiprows=1)  # 如果有 header "q0 q1 q2 q3" 就跳过第一行
    if len(quats_flat) != H * W:
        raise ValueError(f"四元数数量 ({len(quats_flat)}) 与 H*W ({H * W}) 不匹配！")

    # 【注意】DREAM.3D 导出的四元数通常是 Vector-Scalar (x, y, z, w)
    # 而 orix 默认需要 Scalar-Vector (w, x, y, z)
    # 假设你的列是 q0=x, q1=y, q2=z, q3=w，需要做列调换：
    quats_orix_format = np.column_stack([
        quats_flat[:, 3],  # w
        quats_flat[:, 0],  # x
        quats_flat[:, 1],  # y
        quats_flat[:, 2]  # z
    ])

    # 2. 读取相图并提取相 ID
    # 假设你的相图是 RGB，且红色=(255,0,0)是 alpha(相1), 绿色=(0,200,0)是 beta(相2)
    phase_rgb = imageio.imread(PHASE_IMG)
    if phase_rgb.shape[:2] != (H, W):
        raise ValueError("相图尺寸与 H*W 不匹配！")

    phases_flat = np.zeros(H * W, dtype=int)
    phase_rgb_flat = phase_rgb.reshape(-1, 3)

    # 简单的颜色匹配转 ID (根据你之前脚本的 palette)
    # 红色通道占优 -> Phase 1 (Alpha)
    phases_flat[(phase_rgb_flat[:, 0] > 150) & (phase_rgb_flat[:, 1] < 100)] = 1
    # 绿色通道占优 -> Phase 2 (Beta)
    phases_flat[(phase_rgb_flat[:, 1] > 150) & (phase_rgb_flat[:, 0] < 100)] = 2

    # 3. 准备空画布 (N, 3)
    rgb_flat = np.zeros((H * W, 3), dtype=np.float64)
    z_dir = Vector3d([0, 0, 1])  # IPF-Z 的参考方向

    # 4. 处理 Alpha 相 (HCP, 晶体学点群 6/mmm -> D6h)
    mask_alpha = (phases_flat == 1)
    if np.any(mask_alpha):
        print("[INFO] 正在计算 Alpha 相 (HCP) 的 IPF 颜色...")
        ori_alpha = Orientation(quats_orix_format[mask_alpha], symmetry=D6h)
        ckey_alpha = IPFColorKeyTSL(D6h, direction=z_dir)
        rgb_flat[mask_alpha] = ckey_alpha.orientation2color(ori_alpha)

    # 5. 处理 Beta 相 (BCC, 晶体学点群 m-3m -> Oh)
    mask_beta = (phases_flat == 2)
    if np.any(mask_beta):
        print("[INFO] 正在计算 Beta 相 (BCC) 的 IPF 颜色...")
        ori_beta = Orientation(quats_orix_format[mask_beta], symmetry=Oh)
        ckey_beta = IPFColorKeyTSL(Oh, direction=z_dir)
        rgb_flat[mask_beta] = ckey_beta.orientation2color(ori_beta)

    # 6. 保存图像
    rgb_img = (rgb_flat * 255).astype(np.uint8).reshape(H, W, 3)
    imageio.imwrite(OUT_IPF, rgb_img)
    print(f"[SUCCESS] IPF 映射完成，已保存至 {OUT_IPF}")


if __name__ == "__main__":
    map_dual_phase_ipf()