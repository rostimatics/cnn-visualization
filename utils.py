"""
工具函数 —— 数据加载、图像反归一化、设备检测等通用功能。
"""

import random
import torch
import torchvision
import torchvision.transforms as transforms
from torch.utils.data import DataLoader, Subset
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Tuple, Optional

# 项目根目录
PROJECT_ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = PROJECT_ROOT / "outputs"
DATA_DIR = PROJECT_ROOT / "data"

# CIFAR-10 统计量（用于归一化/反归一化）
CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

# CIFAR-10 类别名
CIFAR10_CLASSES = [
    "airplane", "automobile", "bird", "cat", "deer",
    "dog", "frog", "horse", "ship", "truck",
]


def set_seed(seed: int = 42):
    """固定随机种子，保证实验可复现"""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_device(prefer: str = "auto") -> torch.device:
    """
    选择设备。

    Args:
        prefer: "auto" | "cpu" | "mps" | "cuda"
                auto: MPS > CUDA > CPU
                cpu : 强制 CPU（小模型上 CPU 通常比 MPS 快）

    Returns:
        torch.device
    """
    prefer = prefer.lower()
    if prefer == "cpu":
        return torch.device("cpu")
    if prefer == "mps":
        if torch.backends.mps.is_available():
            return torch.device("mps")
        print("[设备] 警告：MPS 不可用，回退到 CPU")
        return torch.device("cpu")
    if prefer == "cuda":
        if torch.cuda.is_available():
            return torch.device("cuda")
        print("[设备] 警告：CUDA 不可用，回退到 CPU")
        return torch.device("cpu")
    # auto
    if torch.backends.mps.is_available():
        return torch.device("mps")
    elif torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_train_transform() -> transforms.Compose:
    """训练数据增强：随机裁剪 + 水平翻转 + 归一化"""
    return transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_test_transform() -> transforms.Compose:
    """测试：仅归一化，不做增强"""
    return transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR10_MEAN, CIFAR10_STD),
    ])


def get_dataloaders(
    batch_size: int = 128,
    num_workers: int = 0,
    data_dir: str = None,
    subset_ratio: float = 1.0,
    seed: int = 42,
) -> Tuple[DataLoader, DataLoader]:
    """
    加载 CIFAR-10 数据集（自动下载）。

    Args:
        batch_size: 批次大小
        num_workers: 数据加载子进程数（macOS MPS 下建议 0）
        data_dir: 数据目录
        subset_ratio: 训练集子集比例（0 < r ≤ 1），调试时可设为 0.2 加速
        seed: 子集采样的随机种子

    Returns:
        train_loader, test_loader
    """
    if data_dir is None:
        data_dir = str(DATA_DIR)

    # 检查数据是否已经解压好（避免每次都尝试下载）
    data_extracted = (Path(data_dir) / "cifar-10-batches-py" / "data_batch_1").exists()

    try:
        trainset = torchvision.datasets.CIFAR10(
            root=data_dir, train=True,
            download=not data_extracted,
            transform=get_train_transform(),
        )
        testset = torchvision.datasets.CIFAR10(
            root=data_dir, train=False,
            download=not data_extracted,
            transform=get_test_transform(),
        )
    except Exception as e:
        if "Connection" in str(e) or "URLError" in str(type(e).__name__):
            print("\n" + "=" * 60)
            print("❌ CIFAR-10 下载失败 — cs.toronto.edu 在国内被墙")
            print("=" * 60)
            print("解决方法：")
            print("  1. 开代理/VPN 后重新运行 python main.py --train --model tiny --epochs 10")
            print("  2. 或者手动下载后放到 data/ 目录：")
            print(f"     下载地址: https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz")
            print(f"     放置路径: {data_dir}/cifar-10-python.tar.gz")
            print(f"     然后解压: tar -xzf {data_dir}/cifar-10-python.tar.gz -C {data_dir}/")
            print("=" * 60 + "\n")
        raise

    # 训练集子集（调试用）
    if 0 < subset_ratio < 1.0:
        n = int(len(trainset) * subset_ratio)
        rng = np.random.RandomState(seed)
        idx = rng.choice(len(trainset), n, replace=False)
        trainset = Subset(trainset, idx.tolist())
        print(f"[数据] 训练集采样 {subset_ratio:.0%}: {n} 张")

    train_loader = DataLoader(
        trainset, batch_size=batch_size, shuffle=True,
        num_workers=num_workers,
    )
    test_loader = DataLoader(
        testset, batch_size=batch_size, shuffle=False,
        num_workers=num_workers,
    )

    print(f"[数据] CIFAR-10: 训练 {len(trainset)} 张, 测试 {len(testset)} 张")
    return train_loader, test_loader


def denormalize(tensor: torch.Tensor) -> torch.Tensor:
    """
    反归一化 CIFAR-10 图像，将 [-2, 2] 范围恢复到 [0, 1]。

    Args:
        tensor: shape (C, H, W) 或 (B, C, H, W)

    Returns:
        同 shape 的 [0, 1] 范围 tensor
    """
    mean = torch.tensor(CIFAR10_MEAN, device=tensor.device).view(-1, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=tensor.device).view(-1, 1, 1)
    return tensor * std + mean


def tensor_to_img(tensor: torch.Tensor) -> np.ndarray:
    """
    将 PyTorch tensor 转为 HWC uint8 numpy 图像。

    Args:
        tensor: shape (C, H, W)，范围 [0, 1]

    Returns:
        numpy array shape (H, W, C), dtype uint8
    """
    img = tensor.detach().cpu().clone()
    img = img.clamp(0, 1)
    img = (img * 255).byte().permute(1, 2, 0).numpy()
    return img


def ensure_output_dir() -> Path:
    """确保输出目录存在，返回路径"""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    return OUTPUT_DIR


def set_chinese_font():
    """尝试设置中文字体（macOS 优先），失败则回退英文"""
    try:
        plt.rcParams["font.sans-serif"] = ["Arial Unicode MS", "PingFang SC", "SimHei"]
        plt.rcParams["axes.unicode_minus"] = False
    except Exception:
        pass


def save_figure(fig: plt.Figure, name: str) -> Path:
    """保存图片到 outputs/ 目录"""
    out = ensure_output_dir()
    path = out / name
    fig.savefig(str(path), dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print(f"[保存] {path}")
    return path
