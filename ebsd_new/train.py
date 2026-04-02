"""
训练脚本 - EBSD 6D 单头超分辨率网络（含 KAM-Aware 梯度损失）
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
from data.dataset import get_dataloader, auto_detect_phase_colors


# ======================================================================
# 日志工具
# ======================================================================

def setup_logger(log_dir: str) -> logging.Logger:
    os.makedirs(log_dir, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path  = os.path.join(log_dir, f"train_{timestamp}.log")

    logger = logging.getLogger("ebsd_train")
    logger.setLevel(logging.DEBUG)
    logger.propagate = False

    fmt = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    ch = logging.StreamHandler()
    ch.setLevel(logging.INFO)
    ch.setFormatter(fmt)

    fh = logging.FileHandler(log_path, mode="a", encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(fmt)

    logger.addHandler(ch)
    logger.addHandler(fh)

    logger.info(f"日志文件: {log_path}")
    return logger


class CSVLogger:
    FIELDS = ["epoch",
              "train_total", "train_bcc", "train_hcp", "train_grad",
              "val_total",   "val_bcc",   "val_hcp",   "val_grad",
              "is_best"]

    def __init__(self, path):
        self.path = path
        with open(path, "w", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, self.FIELDS).writeheader()

    def write(self, **kw):
        row = {k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in kw.items()}
        with open(self.path, "a", newline="", encoding="utf-8") as f:
            csv.DictWriter(f, self.FIELDS).writerow(row)


# ======================================================================
# 验证
# ======================================================================

def validate(model, loader, criterion, device):
    model.eval()
    totals = dict(total=0., bcc=0., hcp=0., grad=0.)
    with torch.no_grad():
        for batch in loader:
            lr_q  = batch['lr_quat'].to(device)
            hr_q  = batch['hr_quat'].to(device)
            hr_ph = batch['hr_phase'].to(device)
            out   = model(lr_q, hr_ph)
            _, ld = criterion(out, {'hr_quat': hr_q, 'hr_phase': hr_ph})
            totals['total'] += ld['total']
            totals['bcc']   += ld['loss_bcc']
            totals['hcp']   += ld['loss_hcp']
            totals['grad']  += ld['loss_grad']
    n = len(loader)
    return {k: v / n for k, v in totals.items()}


# ======================================================================
# 主训练循环
# ======================================================================

def main():
    log_dir    = getattr(config, 'log_dir', 'logs')
    logger     = setup_logger(log_dir)
    ts         = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_logger = CSVLogger(os.path.join(log_dir, f"metrics_{ts}.csv"))

    # 打印完整损失配置
    logger.info("=" * 60)
    logger.info("损失函数配置")
    logger.info(f"  rot_frobenius_weight : {config.rot_frobenius_weight}")
    logger.info(f"  grad_loss_weight     : {getattr(config,'grad_loss_weight',1.0)}")
    logger.info(f"  grad_loss_mode       : {getattr(config,'grad_loss_mode','match')}")
    logger.info(f"  grad_boundary_weight : {getattr(config,'grad_boundary_weight',1.0)}")
    logger.info(f"  grad_boundary_thresh : {getattr(config,'grad_boundary_thresh',0.02)}")
    logger.info(f"  grad_chunk_size      : {getattr(config,'grad_chunk_size',65536)}")
    logger.info("=" * 60)

    # 自动检测相颜色
    global_colors = auto_detect_phase_colors(
        [config.train_hr_dir, config.val_hr_dir, config.test_hr_dir],
        save_path="phase_colors.json")
    config.phase_classes = len(global_colors)
    logger.info(f"检测到 {config.phase_classes} 个相")

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f"设备: {device}")
    os.makedirs(config.checkpoint_dir, exist_ok=True)

    train_loader = get_dataloader(config, mode='train')
    val_loader   = get_dataloader(config, mode='val')
    logger.info(f"训练 {len(train_loader)} batch | 验证 {len(val_loader)} batch")

    # model     = MultiModalSRNet(config).to(device)
    # criterion = EBSDCombinedLoss(config).to(device)
    # optimizer = optim.Adam(model.parameters(), lr=config.learning_rate)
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

    best_val = float('inf')

    for epoch in range(1, config.num_epochs + 1):
        model.train()
        acc = dict(total=0., bcc=0., hcp=0., grad=0.)

        pbar = tqdm(train_loader,
                    desc=f"Epoch {epoch}/{config.num_epochs}",
                    leave=False)
        for batch in pbar:
            lr_q  = batch['lr_quat'].to(device)
            hr_q  = batch['hr_quat'].to(device)
            hr_ph = batch['hr_phase'].to(device)

            optimizer.zero_grad()
            out        = model(lr_q, hr_ph)
            loss, ld   = criterion(out, {'hr_quat': hr_q, 'hr_phase': hr_ph})
            loss.backward()
            optimizer.step()

            acc['total'] += ld['total']
            acc['bcc']   += ld['loss_bcc']
            acc['hcp']   += ld['loss_hcp']
            acc['grad']  += ld['loss_grad']

            pbar.set_postfix({
                'T': f"{ld['total']:.4f}",
                'B': f"{ld['loss_bcc']:.4f}",
                'H': f"{ld['loss_hcp']:.4f}",
                'G': f"{ld['loss_grad']:.4f}",
            })

        n  = len(train_loader)
        tr = {k: v / n for k, v in acc.items()}
        vl = validate(model, val_loader, criterion, device)

        logger.info(
            f"Ep[{epoch:>4d}/{config.num_epochs}]  "
            f"Train  T:{tr['total']:.4f}  B:{tr['bcc']:.4f}  "
            f"H:{tr['hcp']:.4f}  G:{tr['grad']:.4f}  |  "
            f"Val    T:{vl['total']:.4f}  B:{vl['bcc']:.4f}  "
            f"H:{vl['hcp']:.4f}  G:{vl['grad']:.4f}"
        )

        is_best = vl['total'] < best_val
        if is_best:
            best_val = vl['total']
            torch.save(model.state_dict(),
                       os.path.join(config.checkpoint_dir, 'best_model.pth'))
            logger.info(f"  ✓ best_val={best_val:.6f}  →  best_model.pth")

        csv_logger.write(
            epoch=epoch,
            train_total=tr['total'], train_bcc=tr['bcc'],
            train_hcp=tr['hcp'],    train_grad=tr['grad'],
            val_total=vl['total'],  val_bcc=vl['bcc'],
            val_hcp=vl['hcp'],      val_grad=vl['grad'],
            is_best=int(is_best),
        )

        if epoch % config.save_freq == 0:
            ckpt = os.path.join(config.checkpoint_dir, f'model_ep{epoch}.pth')
            torch.save(model.state_dict(), ckpt)
            logger.info(f"  checkpoint → {ckpt}")

    logger.info(f"训练完成。best_val={best_val:.6f}")


if __name__ == '__main__':
    main()
