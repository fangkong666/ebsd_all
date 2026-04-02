"""
训练脚本 - EBSD 双头超分辨率网络
"""
import os
import csv
import logging
from datetime import datetime

import torch
import torch.optim as optim
from tqdm import tqdm

from config import config
from models.network import MultiModalSRNet
from losses.loss import EBSDCombinedLoss
from data.dataset import EBSDDataset, get_dataloader
from data.dataset import auto_detect_phase_colors


# ======================================================================
# 日志初始化
# ======================================================================

def setup_logger(log_dir: str) -> logging.Logger:
    """
    初始化日志器，同时输出到控制台和文件。
    日志文件按启动时间命名，保存在 log_dir 下。
    """
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = os.path.join(log_dir, f"train_{timestamp}.log")

    logger = logging.getLogger("ebsd_train")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False          # 避免重复输出到根 logger

    fmt = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # 控制台 handler
    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    # 文件 handler（记录 DEBUG 及以上）
    fh = logging.FileHandler(log_path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)

    logger.info(f"日志文件: {log_path}")
    return logger


# ======================================================================
# CSV 记录器
# ======================================================================

class CSVLogger:
    """
    将每个 epoch 的训练/验证指标追加写入 CSV 文件。

    列：epoch, train_loss, train_bcc, train_hcp,
             val_loss,   val_bcc,   val_hcp,   is_best
    """

    FIELDNAMES = [
        "epoch",
        "train_loss", "train_bcc", "train_hcp",
        "val_loss",   "val_bcc",   "val_hcp",
        "is_best",
    ]

    def __init__(self, csv_path: str):
        self.csv_path = csv_path
        # 写表头
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writeheader()

    def write(self, epoch: int,
              train_loss: float, train_bcc: float, train_hcp: float,
              val_loss:   float, val_bcc:   float, val_hcp:   float,
              is_best:    bool):
        row = {
            "epoch":      epoch,
            "train_loss": f"{train_loss:.6f}",
            "train_bcc":  f"{train_bcc:.6f}",
            "train_hcp":  f"{train_hcp:.6f}",
            "val_loss":   f"{val_loss:.6f}",
            "val_bcc":    f"{val_bcc:.6f}",
            "val_hcp":    f"{val_hcp:.6f}",
            "is_best":    int(is_best),
        }
        with open(self.csv_path, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=self.FIELDNAMES)
            writer.writerow(row)


# ======================================================================
# 辅助函数
# ======================================================================

def validate(model, val_loader, criterion, device):
    model.eval()
    val_loss = 0.0
    val_bcc  = 0.0
    val_hcp  = 0.0

    with torch.no_grad():
        for batch in val_loader:
            lr_quat  = batch['lr_quat'].to(device)
            hr_quat  = batch['hr_quat'].to(device)
            hr_phase = batch['hr_phase'].to(device)

            #outputs = model(lr_quat, hr_phase)
            outputs = model(lr_quat)
            targets = {'hr_quat': hr_quat, 'hr_phase': hr_phase}

            loss, loss_dict = criterion(outputs, targets)
            val_loss += loss.item()
            val_bcc  += loss_dict['loss_bcc']
            val_hcp  += loss_dict['loss_hcp']

    n = len(val_loader)
    return val_loss / n, val_bcc / n, val_hcp / n


# ======================================================================
# 主训练流程
# ======================================================================

def main():
    # ---- 日志 & CSV 初始化 ----
    log_dir    = getattr(config, 'log_dir', 'logs')
    logger     = setup_logger(log_dir)

    timestamp  = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_path   = os.path.join(log_dir, f"metrics_{timestamp}.csv")
    csv_logger = CSVLogger(csv_path)
    logger.info(f"训练指标 CSV: {csv_path}")

    # ---- 数据集 & 相检测 ----
    dirs_to_scan = [config.train_hr_dir, config.val_hr_dir, config.test_hr_dir]
    global_colors = auto_detect_phase_colors(dirs_to_scan, save_path="phase_colors.json")
    config.phase_classes = len(global_colors)
    logger.info(f"检测到 {config.phase_classes} 个相")

    # ---- 设备 ----
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"使用设备: {device}")
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    # ---- 数据加载 ----
    train_loader = get_dataloader(config, mode='train')
    val_loader   = get_dataloader(config, mode='val')

    # ---- 模型 / 损失 / 优化器 ----
    # model     = MultiModalSRNet(config).to(device)
    # criterion = EBSDCombinedLoss(config).to(device)
    # optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    # n_params = sum(p.numel() for p in model.parameters()) / 1e6
    # logger.info(f"模型参数量: {n_params:.2f} M")
    # logger.info(
    #     f"训练集 {len(train_loader)} batch | 验证集 {len(val_loader)} batch"
    # )
    # logger.info(
    #     f"损失函数: DualHead SymL1  (rot_frobenius_weight={config.rot_frobenius_weight})"
    # )
    # logger.info(f"共训练 {config.num_epochs} 个 epoch，lr={config.learning_rate}")
    model     = MultiModalSRNet(config).to(device)
    criterion = EBSDCombinedLoss(config).to(device)
    optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)

    # ── 断点续训 ──────────────────────────────────────────────────
    resume = getattr(config, 'resume_checkpoint', None)
    if resume and os.path.exists(resume):
        model.load_state_dict(torch.load(resume, map_location=device))
        logger.info(f"已加载断点权重: {resume}")
    else:
        logger.info("从头开始训练")
    total_params = sum(p.numel() for p in model.parameters()) / 1e6
    logger.info(f"模型参数: {total_params:.2f} M")
    logger.info(f"训练 {config.num_epochs} epochs，lr={config.learning_rate}")
    best_val_loss = float('inf')

    # ==============================
    # 训练循环
    # ==============================
    for epoch in range(1, config.num_epochs + 1):
        model.train()
        train_loss = 0.0
        train_bcc  = 0.0
        train_hcp  = 0.0

        pbar = tqdm(train_loader,
                    desc=f"Epoch {epoch}/{config.num_epochs} [Train]",
                    leave=False)

        for batch in pbar:
            lr_quat  = batch['lr_quat'].to(device)
            hr_quat  = batch['hr_quat'].to(device)
            hr_phase = batch['hr_phase'].to(device)

            optimizer.zero_grad()

            #outputs = model(lr_quat, hr_phase)
            outputs = model(lr_quat)
            targets = {'hr_quat': hr_quat, 'hr_phase': hr_phase}

            loss, loss_dict = criterion(outputs, targets)
            loss.backward()
            optimizer.step()

            train_loss += loss.item()
            train_bcc  += loss_dict['loss_bcc']
            train_hcp  += loss_dict['loss_hcp']

            pbar.set_postfix({
                'Total': f"{loss.item():.4f}",
                'BCC':   f"{loss_dict['loss_bcc']:.4f}",
                'HCP':   f"{loss_dict['loss_hcp']:.4f}",
            })

        # ---- 计算 epoch 均值 ----
        n_train       = len(train_loader)
        avg_train     = train_loss / n_train
        avg_train_bcc = train_bcc  / n_train
        avg_train_hcp = train_hcp  / n_train

        avg_val, avg_val_bcc, avg_val_hcp = validate(
            model, val_loader, criterion, device
        )

        # ---- 日志输出 ----
        logger.info(
            f"Epoch [{epoch:>4d}/{config.num_epochs}]  "
            f"Train → Total:{avg_train:.4f}  BCC:{avg_train_bcc:.4f}  HCP:{avg_train_hcp:.4f}  |  "
            f"Val   → Total:{avg_val:.4f}  BCC:{avg_val_bcc:.4f}  HCP:{avg_val_hcp:.4f}"
        )

        # ---- 判断是否最优 ----
        is_best = avg_val < best_val_loss
        if is_best:
            best_val_loss = avg_val
            torch.save(
                model.state_dict(),
                os.path.join(config.checkpoint_dir, 'best_model.pth')
            )
            logger.info(f"  ✓ 验证集最优更新 → best_val_loss={best_val_loss:.6f}，已保存 best_model.pth")

        # ---- CSV 写入 ----
        csv_logger.write(
            epoch,
            avg_train, avg_train_bcc, avg_train_hcp,
            avg_val,   avg_val_bcc,   avg_val_hcp,
            is_best,
        )

        # ---- 周期性保存 checkpoint ----
        if epoch % config.save_freq == 0:
            ckpt_path = os.path.join(config.checkpoint_dir, f'model_ep{epoch}.pth')
            torch.save(model.state_dict(), ckpt_path)
            logger.info(f"  已保存周期 checkpoint → {ckpt_path}")

    logger.info("训练完成。")
    logger.info(f"最优验证损失: {best_val_loss:.6f}")
    logger.info(f"训练指标已记录至: {csv_path}")


if __name__ == '__main__':
    main()