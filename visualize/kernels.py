"""
卷积核可视化 —— 展示卷积层的权重，观察 CNN 学到了什么样的特征检测器。

原理：
    Conv2d.weight shape = (out_channels, in_channels, kH, kW)
    每个输出通道对应一个 kH×kW×in_channels 的「滤波器」。

策略：
    - 第一层（in_c=3）：直接当 RGB 图像显示（每个核就是一个彩色小图）
    - 深层（in_c 较大）：对输入通道求平均，显示「平均响应模式」
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import matplotlib.pyplot as plt
import numpy as np
from utils import save_figure


def _normalize_kernel(w: torch.Tensor) -> torch.Tensor:
    """归一化到 [0, 1]"""
    w_min, w_max = w.min(), w.max()
    return (w - w_min) / (w_max - w_min + 1e-8)


def _plot_first_layer_rgb(weight: torch.Tensor, ax, max_show: int = 32):
    """
    第一层卷积核（in_c=3）当 RGB 图显示。
    weight: (out_c, 3, kH, kW)
    """
    out_c = min(weight.size(0), max_show)
    w = weight[:out_c]  # (out_c, 3, kH, kW)
    w = _normalize_kernel(w)

    # 网格排列
    cols = 8
    rows = (out_c + cols - 1) // cols
    grid = torch.zeros(3, rows * w.size(2), cols * w.size(3))
    for i in range(out_c):
        r, c = i // cols, i % cols
        kh, kw = w.size(2), w.size(3)
        grid[:, r * kh:(r + 1) * kh, c * kw:(c + 1) * kw] = w[i]

    img = grid.permute(1, 2, 0).numpy()
    ax.imshow(img, interpolation="nearest")


def _plot_deep_layer_avg(weight: torch.Tensor, ax, max_show: int = 32):
    """
    深层卷积核：对输入通道求平均，显示空间响应模式。
    weight: (out_c, in_c, kH, kW)
    """
    out_c = min(weight.size(0), max_show)
    w = weight[:out_c].mean(dim=1)  # (out_c, kH, kW) — 沿 in_c 平均
    w = _normalize_kernel(w)

    cols = 8
    rows = (out_c + cols - 1) // cols
    grid = torch.zeros(rows * w.size(1), cols * w.size(2))
    for i in range(out_c):
        r, c = i // cols, i % cols
        kh, kw = w.size(1), w.size(2)
        grid[r * kh:(r + 1) * kh, c * kw:(c + 1) * kw] = w[i]

    ax.imshow(grid.numpy(), cmap="gray", interpolation="nearest")


def visualize_kernels(
    model: torch.nn.Module,
    layer_names: list = None,
    max_kernels_per_layer: int = 32,
    save_path: str = "kernel_visualization.png",
) -> plt.Figure:
    """
    可视化各卷积层的卷积核。

    Args:
        model: 训练好的模型
        layer_names: 要可视化的卷积层名列表，默认全部
        max_kernels_per_layer: 每层最多展示的卷积核数
        save_path: 保存文件名

    Returns:
        matplotlib Figure
    """
    if layer_names is None:
        from models.cnn_model import CONV_LAYER_NAMES
        layer_names = CONV_LAYER_NAMES

    model.eval()

    # 收集所有卷积层
    layer_data = []
    for name, module in model.named_modules():
        if name in layer_names and isinstance(module, torch.nn.Conv2d):
            w = module.weight.detach().cpu().clone()
            layer_data.append((name, w))

    if not layer_data:
        print("[核可视化] 未找到卷积层")
        return None

    n = len(layer_data)
    fig, axes = plt.subplots(n, 1, figsize=(11, 2.2 * n), squeeze=False)

    for idx, (name, w) in enumerate(layer_data):
        out_c, in_c, kh, kw = w.shape
        ax = axes[idx][0]

        if in_c == 3:
            _plot_first_layer_rgb(w, ax, max_kernels_per_layer)
            mode = "RGB 直显（输入通道 = 3）"
        else:
            _plot_deep_layer_avg(w, ax, max_kernels_per_layer)
            mode = f"沿 {in_c} 个输入通道求平均（深层近似可视化）"

        shown = min(out_c, max_kernels_per_layer)
        ax.set_title(
            f"Layer: {name}  |  shape={tuple(w.shape)}  |  显示前 {shown} 个核  |  {mode}",
            fontsize=10, fontweight="bold",
        )
        ax.set_xticks([])
        ax.set_yticks([])

    fig.suptitle(
        "Convolutional Kernel Visualization",
        fontsize=13, fontweight="bold", y=1.0,
    )
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


if __name__ == "__main__":
    from models.cnn_model import get_model
    m = get_model(name="small", pretrained_path="outputs/best_model.pth")
    visualize_kernels(m)
