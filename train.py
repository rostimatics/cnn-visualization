"""
训练脚本 —— 在 CIFAR-10 上训练 CNN 模型。

用法：
    python train.py                              # 默认 SmallCNN, 15 epochs
    python train.py --model tiny --epochs 10     # 用 TinyCNN 快速训练
    python train.py --device cpu                 # 强制 CPU（小模型可能比 MPS 快）
    python train.py --subset 0.2                 # 只用 20% 数据快速调试

输出：
    outputs/best_model.pth      — 验证集最高准确率模型
    outputs/training_curve.png  — 训练曲线图
    outputs/training_log.txt    — 训练日志
"""

import argparse
import time
from pathlib import Path
import sys

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
import matplotlib.pyplot as plt

# 动态添加项目根目录到 path（方便直接运行此脚本）
sys.path.insert(0, str(Path(__file__).resolve().parent))

from models.cnn_model import get_model
from utils import (
    set_seed, get_device, get_dataloaders,
    ensure_output_dir, set_chinese_font, save_figure,
)


def train_one_epoch(model, loader, criterion, optimizer, device):
    """训练一个 epoch，返回 (loss, accuracy)"""
    model.train()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += inputs.size(0)
    return total_loss / total, 100.0 * correct / total


@torch.no_grad()
def evaluate(model, loader, criterion, device):
    """评估，返回 (loss, accuracy)"""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0
    for inputs, targets in loader:
        inputs, targets = inputs.to(device), targets.to(device)
        outputs = model(inputs)
        loss = criterion(outputs, targets)

        total_loss += loss.item() * inputs.size(0)
        _, preds = outputs.max(1)
        correct += preds.eq(targets).sum().item()
        total += inputs.size(0)
    return total_loss / total, 100.0 * correct / total


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="训练 CNN on CIFAR-10",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--model", choices=["small", "tiny"], default="small",
                        help="模型类型（small=50万参数, tiny=10K参数）")
    parser.add_argument("--epochs", type=int, default=15, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=128, help="批次大小")
    parser.add_argument("--lr", type=float, default=0.01, help="初始学习率")
    parser.add_argument("--weight-decay", type=float, default=1e-4, help="权重衰减")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default="auto",
                        help="计算设备（小模型 CPU 可能比 MPS 快）")
    parser.add_argument("--subset", type=float, default=1.0,
                        help="训练集子集比例（0-1，调试用）")
    parser.add_argument("--seed", type=int, default=42, help="随机种子")
    parser.add_argument("--num-workers", type=int, default=0,
                        help="数据加载子进程数（macOS MPS 下建议 0）")
    args = parser.parse_args(argv)

    # ---- 初始化 ----
    set_seed(args.seed)
    set_chinese_font()
    device = get_device(args.device)
    out_dir = ensure_output_dir()

    print("=" * 60)
    print(f"配置: model={args.model}, epochs={args.epochs}, "
          f"lr={args.lr}, batch={args.batch_size}")
    print(f"设备: {device}")
    print("=" * 60)

    # ---- 数据 ----
    train_loader, test_loader = get_dataloaders(
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        subset_ratio=args.subset,
        seed=args.seed,
    )

    # ---- 模型 ----
    model = get_model(name=args.model, num_classes=10).to(device)

    # ---- 损失 & 优化器 ----
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.SGD(
        model.parameters(), lr=args.lr,
        momentum=0.9, weight_decay=args.weight_decay, nesterov=True,
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs)

    # ---- 训练循环 ----
    best_acc = 0.0
    history = {"train_loss": [], "train_acc": [], "test_loss": [], "test_acc": []}
    log_lines = []

    t_start = time.time()
    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        train_loss, train_acc = train_one_epoch(
            model, train_loader, criterion, optimizer, device,
        )
        test_loss, test_acc = evaluate(model, test_loader, criterion, device)
        scheduler.step()
        epoch_time = time.time() - t0

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["test_loss"].append(test_loss)
        history["test_acc"].append(test_acc)

        marker = ""
        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), out_dir / "best_model.pth")
            # 同时记录模型类型（方便可视化时加载正确架构）
            (out_dir / "model_name.txt").write_text(args.model)
            marker = " ★"

        msg = (f"Epoch {epoch:3d}/{args.epochs} | "
               f"Train: loss={train_loss:.4f} acc={train_acc:.2f}% | "
               f"Test: loss={test_loss:.4f} acc={test_acc:.2f}%{marker} | "
               f"{epoch_time:.1f}s")
        print(msg)
        log_lines.append(msg)

    total_time = time.time() - t_start
    summary = (f"\n{'=' * 60}\n"
               f"训练完成！最佳测试准确率: {best_acc:.2f}% | "
               f"总用时: {total_time:.1f}s ({total_time/60:.1f}min)")
    print(summary)
    log_lines.append(summary)

    # 保存训练日志
    (out_dir / "training_log.txt").write_text("\n".join(log_lines))

    # ---- 绘制训练曲线 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))

    ax1.plot(history["train_loss"], label="Train Loss", color="#3b82f6", marker="o", markersize=4)
    ax1.plot(history["test_loss"], label="Test Loss", color="#ef4444", marker="s", markersize=4)
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.set_title("Loss Curve")
    ax1.legend()
    ax1.grid(alpha=0.3)

    ax2.plot(history["train_acc"], label="Train Acc", color="#3b82f6", marker="o", markersize=4)
    ax2.plot(history["test_acc"], label="Test Acc", color="#ef4444", marker="s", markersize=4)
    ax2.axhline(y=best_acc, color="green", linestyle="--", alpha=0.5,
                label=f"Best: {best_acc:.2f}%")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy (%)")
    ax2.set_title("Accuracy Curve")
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.suptitle(
        f"{args.model.upper()}CNN — CIFAR-10 Training Curves",
        fontsize=13, fontweight="bold",
    )
    save_figure(fig, "training_curve.png")

    return best_acc


if __name__ == "__main__":
    main()
