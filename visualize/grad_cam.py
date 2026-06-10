"""
Grad-CAM 热力图可视化 —— 本项目核心模块。

算法原理（Grad-CAM, Selvaraju et al. 2017）：
    1. 前向传播：输入图片 → 得到预测 logits
    2. 反向传播：对目标类别 logit 求梯度，回传到最后一层卷积
    3. 权重计算：对梯度做 Global Average Pooling（每通道一个权重）
    4. 热力图生成：权重 × 特征图 → ReLU → 上采样到原图大小
    5. 叠加显示：热力图以 Jet colormap 叠加到原图上

    αₖ = GAP(∂yᶜ / ∂Aₖ)        — 通道 k 的「重要性权重」
    Lᴳʳᵃᵈ⁻ᶜᴬᴹ = ReLU(Σ αₖ · Aₖ) — 类别相关区域的热力图
"""

from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt
import numpy as np
import cv2

from utils import CIFAR10_CLASSES, denormalize, tensor_to_img, save_figure


class GradCAM:
    """
    Grad-CAM 实现。支持上下文管理器自动释放 hook。

    用法:
        with GradCAM(model, "conv3_1") as gradcam:
            heatmap = gradcam.generate(input_image, target_class=None)
    """

    def __init__(self, model: torch.nn.Module, target_layer_name: str):
        self.model = model
        self.model.eval()
        self.activations = None
        self.gradients = None
        self._handles = []
        self._register_hooks(target_layer_name)

    def _register_hooks(self, target_name: str):
        """注册前向/反向 hook，抓取特征图和梯度"""
        def forward_hook(module, input, output):
            self.activations = output.detach()

        def backward_hook(module, grad_in, grad_out):
            self.gradients = grad_out[0].detach()

        for name, module in self.model.named_modules():
            if name == target_name:
                self._handles.append(module.register_forward_hook(forward_hook))
                self._handles.append(module.register_full_backward_hook(backward_hook))
                print(f"[Grad-CAM] 已挂载到层: {name}")
                return
        raise ValueError(f"未找到目标层: {target_name}")

    def remove_hooks(self):
        """释放 hook，避免多次实例化时累积"""
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.remove_hooks()

    def generate(self, input_image: torch.Tensor, target_class: int = None) -> np.ndarray:
        """
        生成 Grad-CAM 热力图。

        Args:
            input_image: shape (1, 3, H, W)，已归一化
            target_class: 目标类别索引，None 则用最高分预测类

        Returns:
            heatmap: shape (H, W), np.ndarray, 范围 [0, 1]
        """
        self.model.zero_grad()

        # 1. 前向传播
        output = self.model(input_image)
        if target_class is None:
            target_class = output.argmax(dim=1).item()

        # 2. 反向传播（只回传目标类）
        one_hot = torch.zeros_like(output)
        one_hot[0, target_class] = 1
        output.backward(gradient=one_hot)

        # 3. 计算权重 αₖ = GAP(∂y / ∂Aₖ)
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)

        # 4. 加权求和 + ReLU
        cam = (weights * self.activations).sum(dim=1, keepdim=True)
        cam = F.relu(cam)

        # 5. 上采样到输入图大小
        cam = F.interpolate(
            cam, size=input_image.shape[2:],
            mode="bilinear", align_corners=False,
        )

        # 6. 归一化到 [0, 1]
        cam = cam.squeeze().cpu().numpy()
        cam_min, cam_max = cam.min(), cam.max()
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        return cam


def overlay_heatmap(
    image: np.ndarray, heatmap: np.ndarray, alpha: float = 0.5,
) -> np.ndarray:
    """
    将热力图叠加到原图上。

    Args:
        image: (H, W, C), uint8, RGB
        heatmap: (H, W), float32, [0, 1]
        alpha: 热力图透明度

    Returns:
        叠加图 (H, W, C), uint8, RGB
    """
    if heatmap.shape != image.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

    heatmap_colored = cv2.applyColorMap(
        (heatmap * 255).astype(np.uint8), cv2.COLORMAP_JET,
    )
    heatmap_colored = cv2.cvtColor(heatmap_colored, cv2.COLOR_BGR2RGB)
    return (heatmap_colored * alpha + image * (1 - alpha)).astype(np.uint8)


def visualize_gradcam(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels=None,
    target_layer: str = "conv3_1",
    num_samples: int = 8,
    save_path: str = "gradcam_visualization.png",
) -> plt.Figure:
    """
    批量生成 Grad-CAM 可视化（原图 / 热力图 / 叠加图，三行对照）。
    """
    N = min(num_samples, images.size(0))

    # 预测一次（不需要梯度）
    model.eval()
    with torch.no_grad():
        preds = model(images[:N]).argmax(dim=1).tolist()

    fig, axes = plt.subplots(3, N, figsize=(2.5 * N, 8), squeeze=False)

    with GradCAM(model, target_layer) as gradcam:
        for i in range(N):
            img_tensor = images[i:i + 1]
            original = tensor_to_img(denormalize(images[i]))
            heatmap = gradcam.generate(img_tensor, target_class=None)
            overlaid = overlay_heatmap(original, heatmap)

            label_text = CIFAR10_CLASSES[preds[i]]
            color = "green"
            if labels is not None and preds[i] != labels[i]:
                color = "red"

            # 行 1：原图 + 预测
            axes[0][i].imshow(original)
            axes[0][i].set_title(f"Pred: {label_text}", color=color, fontsize=10)
            axes[0][i].axis("off")

            # 行 2：热力图
            axes[1][i].imshow(heatmap, cmap="jet")
            axes[1][i].set_title("Grad-CAM Heatmap", fontsize=10)
            axes[1][i].axis("off")

            # 行 3：叠加
            axes[2][i].imshow(overlaid)
            if labels is not None:
                true_text = CIFAR10_CLASSES[labels[i]]
                axes[2][i].set_title(f"True: {true_text}", fontsize=10)
            axes[2][i].axis("off")

    fig.suptitle(
        "Grad-CAM: What Does the CNN Look At When Making Decisions?",
        fontsize=14, fontweight="bold",
    )
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


def visualize_gradcam_with_errors(
    model: torch.nn.Module,
    images: torch.Tensor,
    labels: torch.Tensor,
    target_layer: str = "conv3_1",
    num_samples: int = 6,
    save_path: str = "gradcam_errors.png",
):
    """
    专门可视化分类错误样本的 Grad-CAM，解释模型为什么会犯错。
    答辩核心加分项 —— 把错误从「黑盒」变成可解释的现象。
    """
    model.eval()
    with torch.no_grad():
        outputs = model(images)
        preds = outputs.argmax(dim=1)

    errors = (preds != labels).nonzero(as_tuple=True)[0]
    if len(errors) == 0:
        print("[Grad-CAM 错误分析] 没有错误样本，无法分析")
        return None

    if len(errors) > num_samples:
        idx = torch.randperm(len(errors))[:num_samples]
        errors = errors[idx]

    print(f"[Grad-CAM 错误分析] 错误样本 {len(errors)} 个 (展示 {num_samples} 个)")

    N = len(errors)
    fig, axes = plt.subplots(2, N, figsize=(2.5 * N, 5.5), squeeze=False)

    with GradCAM(model, target_layer) as gradcam:
        for i, ei in enumerate(errors):
            img_tensor = images[ei:ei + 1]
            original = tensor_to_img(denormalize(images[ei]))
            heatmap = gradcam.generate(img_tensor, target_class=preds[ei].item())
            overlaid = overlay_heatmap(original, heatmap)

            axes[0][i].imshow(original)
            axes[0][i].set_title(
                f"True: {CIFAR10_CLASSES[labels[ei]]}\n→ Pred: {CIFAR10_CLASSES[preds[ei]]}",
                color="red", fontsize=9,
            )
            axes[0][i].axis("off")

            axes[1][i].imshow(overlaid)
            axes[1][i].set_title(
                "Grad-CAM\n(attended to wrong region)",
                fontsize=9, color="darkred",
            )
            axes[1][i].axis("off")

    fig.suptitle(
        "Error Analysis: Why Did the Model Make Wrong Predictions?",
        fontsize=14, fontweight="bold", color="darkred",
    )
    fig.tight_layout()
    save_figure(fig, save_path)
    return fig


if __name__ == "__main__":
    from models.cnn_model import get_model
    from utils import get_dataloaders

    model = get_model(name="small", pretrained_path="outputs/best_model.pth")
    _, test_loader = get_dataloaders(batch_size=64)
    images, labels = next(iter(test_loader))
    visualize_gradcam(model, images, labels.tolist())
