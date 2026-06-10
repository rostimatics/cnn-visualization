"""
混淆矩阵可视化 —— 展示模型在哪些类别上容易混淆，定位错误模式。

价值：
    - 答辩时直观说明「模型在哪些类上做得好/差」
    - 与 t-SNE 结果交叉验证（容易混淆的类，t-SNE 中往往聚类重叠）
    - 与 Grad-CAM 错误分析配合，从「整体统计」到「单样本解释」形成完整证据链
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, classification_report
from torch.utils.data import DataLoader

from utils import CIFAR10_CLASSES, get_device, save_figure


@torch.no_grad()
def _collect_predictions(model: torch.nn.Module, loader: DataLoader):
    """收集整个数据集的预测和真实标签"""
    device = get_device()
    model = model.to(device)
    model.eval()

    all_preds, all_labels = [], []
    for inputs, targets in loader:
        inputs = inputs.to(device)
        outputs = model(inputs)
        preds = outputs.argmax(dim=1)
        all_preds.append(preds.cpu().numpy())
        all_labels.append(targets.numpy())

    return np.concatenate(all_preds), np.concatenate(all_labels)


def visualize_confusion_matrix(
    model: torch.nn.Module,
    loader: DataLoader,
    save_path: str = "confusion_matrix.png",
) -> plt.Figure:
    """
    生成混淆矩阵可视化（包含计数版和归一化版）。

    Args:
        model: 训练好的模型
        loader: 数据加载器（通常是测试集）
        save_path: 输出文件名

    Returns:
        matplotlib Figure
    """
    print("[混淆矩阵] 收集预测中...")
    preds, labels = _collect_predictions(model, loader)

    # 整体精度
    overall_acc = (preds == labels).mean() * 100

    # 混淆矩阵
    cm = confusion_matrix(labels, preds)
    cm_norm = cm.astype("float") / cm.sum(axis=1, keepdims=True)  # 按真实类归一化

    # 类别精度（对角线 / 行总和）
    per_class_acc = cm.diagonal() / cm.sum(axis=1)

    # ---- 绘图 ----
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 左：原始计数
    ax = axes[0]
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES,
        cbar=True, square=True, ax=ax,
        annot_kws={"size": 9},
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Confusion Matrix (Counts)", fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)

    # 右：归一化（更直观地看「召回率」）
    ax = axes[1]
    sns.heatmap(
        cm_norm, annot=True, fmt=".2f", cmap="Reds",
        xticklabels=CIFAR10_CLASSES, yticklabels=CIFAR10_CLASSES,
        cbar=True, square=True, ax=ax,
        annot_kws={"size": 9}, vmin=0, vmax=1,
    )
    ax.set_xlabel("Predicted Label", fontsize=11)
    ax.set_ylabel("True Label", fontsize=11)
    ax.set_title("Confusion Matrix (Row-Normalized = Recall)",
                 fontsize=12, fontweight="bold")
    ax.tick_params(axis="x", rotation=45)
    ax.tick_params(axis="y", rotation=0)

    fig.suptitle(
        f"Confusion Matrix on CIFAR-10 Test Set  |  Overall Accuracy: {overall_acc:.2f}%",
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, save_path)

    # ---- 终端打印分析 ----
    print(f"\n[混淆矩阵] 整体准确率: {overall_acc:.2f}%")
    print("\n[混淆矩阵] 各类别准确率：")
    sorted_idx = np.argsort(per_class_acc)
    for i in sorted_idx:
        bar = "█" * int(per_class_acc[i] * 30)
        print(f"  {CIFAR10_CLASSES[i]:>10}  {per_class_acc[i]*100:5.2f}%  {bar}")

    # 找出最容易混淆的 top-5 类对
    print("\n[混淆矩阵] 最容易混淆的类对（top 5）：")
    pairs = []
    for i in range(len(CIFAR10_CLASSES)):
        for j in range(len(CIFAR10_CLASSES)):
            if i != j and cm[i, j] > 0:
                pairs.append((i, j, cm[i, j], cm_norm[i, j]))
    pairs.sort(key=lambda x: -x[2])
    for i, j, count, ratio in pairs[:5]:
        print(f"  {CIFAR10_CLASSES[i]:>10} → {CIFAR10_CLASSES[j]:<10}  "
              f"误判 {count} 张 ({ratio*100:.1f}%)")

    # 详细分类报告
    print("\n[混淆矩阵] 完整分类报告：")
    print(classification_report(
        labels, preds,
        target_names=CIFAR10_CLASSES,
        digits=3,
    ))

    return fig


if __name__ == "__main__":
    from models.cnn_model import get_model
    from utils import get_dataloaders
    model = get_model(name="small", pretrained_path="outputs/best_model.pth")
    _, test_loader = get_dataloaders(batch_size=256)
    visualize_confusion_matrix(model, test_loader)
