"""
t-SNE 特征降维可视化 —— 将高维特征空间映射到 2D，观察类别可分性。

原理：
    1. 用训练好的 CNN 提取所有测试样本的倒数第二层特征（128维 GAP 输出）
    2. 使用 t-SNE（t-distributed Stochastic Neighbor Embedding）降到 2 维
    3. 按真实类别着色散点图可视化

解读：
    - 同类点聚在一起 → CNN 学到了好的特征表示
    - 不同类点重叠 → 模型难以区分的类别（结合混淆矩阵交叉验证）
    - 离群点 → 可能是难样本或标注错误
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import numpy as np
import matplotlib.pyplot as plt
from sklearn.manifold import TSNE
from torch.utils.data import DataLoader
from utils import (
    CIFAR10_CLASSES, get_dataloaders, get_device, save_figure,
)


@torch.no_grad()
def extract_features(model: torch.nn.Module, loader: DataLoader) -> tuple:
    """
    提取整个数据集的 GAP 特征和标签。

    Returns:
        features: np.ndarray shape (N, 128)
        labels: np.ndarray shape (N,)
        predictions: np.ndarray shape (N,)
    """
    device = get_device()
    model = model.to(device)
    model.eval()

    all_features, all_labels, all_preds = [], [], []

    for inputs, targets in loader:
        inputs = inputs.to(device)
        feats = model.get_features(inputs)  # (B, 128)
        outputs = model(inputs)             # (B, 10)

        all_features.append(feats.cpu().numpy())
        all_labels.append(targets.numpy())
        all_preds.append(outputs.argmax(dim=1).cpu().numpy())

    return (
        np.concatenate(all_features, axis=0),
        np.concatenate(all_labels, axis=0),
        np.concatenate(all_preds, axis=0),
    )


def visualize_tsne(
    model: torch.nn.Module,
    loader: DataLoader,
    max_samples: int = 2000,
    perplexity: int = 30,
    random_state: int = 42,
    save_path: str = "tsne_visualization.png",
) -> plt.Figure:
    """
    t-SNE 可视化。

    Args:
        model: 训练好的模型
        loader: 数据加载器（通常用测试集）
        max_samples: 最多使用的样本数（t-SNE 计算量大）
        perplexity: t-SNE 困惑度参数
        random_state: 随机种子，保证可复现
        save_path: 输出文件名

    Returns:
        matplotlib Figure
    """
    print("[t-SNE] 提取特征中...")
    features, labels, preds = extract_features(model, loader)

    # 随机抽样（提速）
    N = len(features)
    if N > max_samples:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(N, max_samples, replace=False)
        features = features[idx]
        labels = labels[idx]
        preds = preds[idx]
        print(f"[t-SNE] 抽样 {max_samples}/{N} 个样本")

    print(f"[t-SNE] 降维中... (perplexity={perplexity})")
    tsne = TSNE(
        n_components=2,
        perplexity=perplexity,
        random_state=random_state,
        max_iter=1000,
        verbose=1,
    )
    features_2d = tsne.fit_transform(features)

    # ---- 图 1: t-SNE 散点图 ----
    cmap = plt.cm.tab10
    fig, axes = plt.subplots(1, 2, figsize=(16, 7))

    # 左图：按真实类别着色
    ax = axes[0]
    for cls in range(10):
        mask = labels == cls
        ax.scatter(
            features_2d[mask, 0], features_2d[mask, 1],
            c=[cmap(cls)], label=CIFAR10_CLASSES[cls],
            s=8, alpha=0.6, edgecolors="none",
        )
    ax.set_title("t-SNE — Colored by True Class", fontsize=13, fontweight="bold")
    ax.legend(markerscale=3, fontsize=8, loc="lower left", ncol=2)
    ax.set_xticks([])
    ax.set_yticks([])

    # 右图：标记预测错误点
    ax = axes[1]
    errors = preds != labels
    correct = ~errors

    # 正确的点（灰色背景）
    ax.scatter(
        features_2d[correct, 0], features_2d[correct, 1],
        c="lightgray", s=5, alpha=0.3, edgecolors="none",
        label="Correct",
    )
    # 错误的点（红色高亮）
    ax.scatter(
        features_2d[errors, 0], features_2d[errors, 1],
        c="red", s=15, alpha=0.8, edgecolors="black", linewidth=0.3,
        label=f"Errors ({errors.sum()})",
    )
    ax.set_title(
        f"t-SNE — Error Highlight (red: {errors.sum()} misclassified)",
        fontsize=13, fontweight="bold",
    )
    ax.legend(fontsize=10)
    ax.set_xticks([])
    ax.set_yticks([])

    fig.suptitle(
        "Feature Space Visualization via t-SNE — How Well Does the CNN Separate Classes?",
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


if __name__ == "__main__":
    from models.cnn_model import get_model
    model = get_model(name="small", pretrained_path="outputs/best_model.pth")
    _, test_loader = get_dataloaders(batch_size=256)
    visualize_tsne(model, test_loader)
