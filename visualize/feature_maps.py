"""
特征图可视化 —— 输入一张图片，展示 CNN 各层输出的 Feature Map。

原理：
    使用 PyTorch 的 register_forward_hook 在每一层卷积后抓取输出张量。
    每一层的输出 shape = (B, C, H, W)，取前 N 个通道分别显示为热度图。
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np
from utils import (
    get_test_transform, CIFAR10_CLASSES,
    denormalize, tensor_to_img, save_figure,
)


def _register_hooks(model: nn.Module, target_layers: list):
    """注册 forward hook 抓取目标层输出"""
    activations = {}
    handles = []

    def make_hook(name):
        def fn(module, input, output):
            activations[name] = output.detach().cpu()
        return fn

    for name, module in model.named_modules():
        if name in target_layers:
            handles.append(module.register_forward_hook(make_hook(name)))
    return activations, handles


def visualize_feature_maps(
    model: nn.Module,
    input_image: torch.Tensor,
    layer_names: list = None,
    max_channels: int = 16,
    save_path: str = "feature_maps.png",
    title_suffix: str = "",
) -> plt.Figure:
    """
    输入一张图，可视化所有指定卷积层的特征图。

    Args:
        model: 训练好的模型
        input_image: shape (1, 3, 32, 32)，已归一化
        layer_names: 要可视化的层名
        max_channels: 每层最多显示的特征图通道数
        save_path: 输出文件名
        title_suffix: 大标题后缀（如类别名）

    Returns:
        matplotlib Figure
    """
    if layer_names is None:
        from models.cnn_model import CONV_LAYER_NAMES
        layer_names = CONV_LAYER_NAMES

    model.eval()
    activations, handles = _register_hooks(model, layer_names)

    with torch.no_grad():
        _ = model(input_image)
    for h in handles:
        h.remove()

    # 过滤只保留有数据的层（按 layer_names 顺序）
    ordered = [(n, activations[n]) for n in layer_names if n in activations]
    if not ordered:
        print("[特征图] 未抓到任何层输出")
        return None

    n_layers = len(ordered)

    # 第 0 列：原图 + 层名；后面 max_channels 列：特征图
    n_cols = max_channels + 1
    fig, axes = plt.subplots(
        n_layers, n_cols,
        figsize=(1.6 * n_cols, 1.8 * n_layers),
        squeeze=False,
    )

    # 反归一化原图
    original_img = tensor_to_img(denormalize(input_image[0]))

    for row, (name, fm) in enumerate(ordered):
        fm = fm[0]  # (C, H, W)
        n_ch = min(fm.size(0), max_channels)

        # 第一列：原图缩略 + 层信息
        ax_label = axes[row][0]
        if row == 0:
            ax_label.imshow(original_img)
            ax_label.set_title("Input", fontsize=9, fontweight="bold")
        else:
            ax_label.text(
                0.5, 0.5, f"{name}\n{fm.size(0)} ch\n{fm.size(1)}×{fm.size(2)}",
                ha="center", va="center", fontsize=9,
                fontweight="bold", transform=ax_label.transAxes,
            )
        ax_label.axis("off")
        if row > 0:
            ax_label.text(
                -0.1, 0.5, name,
                ha="right", va="center",
                fontsize=10, fontweight="bold",
                transform=ax_label.transAxes,
            )

        # 后续列：特征图通道
        for c in range(n_ch):
            ax = axes[row][c + 1]
            ax.imshow(fm[c].numpy(), cmap="viridis")
            ax.set_xticks([])
            ax.set_yticks([])
        for c in range(n_ch, max_channels):
            axes[row][c + 1].axis("off")

    title = "Feature Map Visualization — From Edges (Shallow) to Semantics (Deep)"
    if title_suffix:
        title += f"  |  {title_suffix}"
    fig.suptitle(title, fontsize=13, fontweight="bold")
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def demo_feature_maps(model_path: str = "outputs/best_model.pth", model_name: str = "small"):
    """演示：从测试集取一张图，展示特征图"""
    import torchvision
    from models.cnn_model import get_model
    from utils import DATA_DIR

    raw_testset = torchvision.datasets.CIFAR10(
        root=str(DATA_DIR), train=False, download=True,
        transform=get_test_transform(),
    )
    img, label = raw_testset[42]  # 固定索引，方便复现
    cls_name = CIFAR10_CLASSES[label]
    print(f"[特征图] 示例图片: {cls_name} (class {label})")

    model = get_model(name=model_name, pretrained_path=model_path)
    visualize_feature_maps(
        model, img.unsqueeze(0),
        title_suffix=f"Sample: {cls_name}",
    )


if __name__ == "__main__":
    demo_feature_maps()
