"""
主入口 —— 一键运行所有 CNN 可视化分析。

用法:
    # 训练（推荐 TinyCNN，M5 Air 只要 30 秒）
    python main.py --train --model tiny --epochs 10
    python main.py --train --model small --epochs 15

    # 一键运行全部可视化（自动检测训练好的模型）
    python main.py --all

    # 单独运行某个模块
    python main.py --kernels
    python main.py --feature_maps
    python main.py --gradcam
    python main.py --errors        # Grad-CAM 错误分析
    python main.py --tsne
    python main.py --confusion     # 混淆矩阵

    # 强制 CPU（小模型上 CPU 通常比 MPS 快）
    python main.py --train --model tiny --device cpu

工作流程:
    1. train         → 训练 CNN
    2. kernels       → 卷积核可视化
    3. feature_maps  → 中间层特征图
    4. gradcam       → Grad-CAM 热力图
    5. errors        → 错误样本 Grad-CAM 分析
    6. tsne          → t-SNE 特征空间
    7. confusion     → 混淆矩阵
"""

import argparse
import sys
from pathlib import Path

# 确保项目根目录在 path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

import torch

from models.cnn_model import get_model
from utils import (
    get_dataloaders, set_chinese_font, ensure_output_dir,
)
from visualize import (
    visualize_kernels,
    visualize_feature_maps,
    visualize_gradcam,
    visualize_gradcam_with_errors,
    visualize_tsne,
    visualize_confusion_matrix,
    demo_feature_maps,
)

# ─── 路径配置 ─────────────────────────────────────────────
MODEL_PATH = PROJECT_ROOT / "outputs" / "best_model.pth"
MODEL_NAME_FILE = PROJECT_ROOT / "outputs" / "model_name.txt"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


def get_saved_model_name(default: str = "small") -> str:
    """读取训练时保存的模型类型"""
    if MODEL_NAME_FILE.exists():
        return MODEL_NAME_FILE.read_text().strip()
    return default


def check_model() -> bool:
    """检查模型是否已训练"""
    if MODEL_PATH.exists():
        name = get_saved_model_name()
        print(f"[检查] ✅ 模型文件存在: {MODEL_PATH} (架构: {name})")
        return True
    print(f"[检查] ❌ 未找到模型: {MODEL_PATH}")
    print("  请先运行: python main.py --train")
    return False


def load_trained_model():
    """加载训练好的模型（自动识别架构）"""
    name = get_saved_model_name()
    return get_model(name=name, pretrained_path=str(MODEL_PATH))


def run_train(args):
    """运行训练，把相关参数转发给 train.py"""
    from train import main as train_main

    # 构造 train.py 的命令行参数（只转发训练相关参数）
    train_argv = []
    if args.model:
        train_argv += ["--model", args.model]
    if args.epochs is not None:
        train_argv += ["--epochs", str(args.epochs)]
    if args.batch_size is not None:
        train_argv += ["--batch-size", str(args.batch_size)]
    if args.lr is not None:
        train_argv += ["--lr", str(args.lr)]
    if args.device:
        train_argv += ["--device", args.device]
    if args.subset is not None:
        train_argv += ["--subset", str(args.subset)]
    if args.seed is not None:
        train_argv += ["--seed", str(args.seed)]

    print("=" * 60)
    print("🏋️  开始训练")
    print("=" * 60)
    train_main(argv=train_argv)


def run_kernels():
    if not check_model():
        return
    print("\n" + "=" * 60)
    print("🔍 卷积核可视化")
    print("=" * 60)
    visualize_kernels(load_trained_model(), save_path="kernel_visualization.png")


def run_feature_maps():
    if not check_model():
        return
    print("\n" + "=" * 60)
    print("🗺️  特征图可视化")
    print("=" * 60)
    demo_feature_maps(str(MODEL_PATH), model_name=get_saved_model_name())


def run_gradcam():
    if not check_model():
        return
    print("\n" + "=" * 60)
    print("🔥 Grad-CAM 热力图可视化")
    print("=" * 60)
    model = load_trained_model()
    _, test_loader = get_dataloaders(batch_size=64)
    images, labels = next(iter(test_loader))
    visualize_gradcam(
        model, images, labels.tolist(),
        save_path="gradcam_visualization.png",
    )


def run_errors():
    if not check_model():
        return
    print("\n" + "=" * 60)
    print("❌ Grad-CAM 错误分析")
    print("=" * 60)
    model = load_trained_model()
    _, test_loader = get_dataloaders(batch_size=512)
    all_images, all_labels = [], []
    for imgs, lbls in test_loader:
        all_images.append(imgs)
        all_labels.append(lbls)
    images = torch.cat(all_images)
    labels = torch.cat(all_labels)
    print(f"[错误分析] 测试集总量: {images.size(0)} 张")
    visualize_gradcam_with_errors(model, images, labels, save_path="gradcam_errors.png")


def run_tsne():
    if not check_model():
        return
    print("\n" + "=" * 60)
    print("📊 t-SNE 特征空间可视化")
    print("=" * 60)
    model = load_trained_model()
    _, test_loader = get_dataloaders(batch_size=256)
    visualize_tsne(model, test_loader, save_path="tsne_visualization.png")


def run_confusion():
    if not check_model():
        return
    print("\n" + "=" * 60)
    print("📋 混淆矩阵")
    print("=" * 60)
    model = load_trained_model()
    _, test_loader = get_dataloaders(batch_size=256)
    visualize_confusion_matrix(model, test_loader, save_path="confusion_matrix.png")


def run_all(args):
    """一键运行全部"""
    set_chinese_font()
    ensure_output_dir()

    if not MODEL_PATH.exists():
        print("[提示] 未找到训练好的模型，自动开始训练...")
        run_train(args)
        print()

    run_kernels()
    run_feature_maps()
    run_gradcam()
    run_errors()
    run_tsne()
    run_confusion()

    print("\n" + "=" * 60)
    print("✅ 全部可视化完成！图片保存在 outputs/ 目录下：")
    print("=" * 60)
    for f in sorted(OUTPUT_DIR.glob("*.png")):
        print(f"  📁 {f.name}")
    print(f"\n模型文件: {MODEL_PATH}")


def main():
    parser = argparse.ArgumentParser(
        description="CNN 可视化与可解释性研究",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  python main.py --train --model tiny --epochs 10
  python main.py --all --model tiny --epochs 10
  python main.py --gradcam
  python main.py --confusion
        """,
    )
    # 任务开关
    parser.add_argument("--train", action="store_true", help="训练模型")
    parser.add_argument("--kernels", action="store_true", help="卷积核可视化")
    parser.add_argument("--feature_maps", action="store_true", help="特征图可视化")
    parser.add_argument("--gradcam", action="store_true", help="Grad-CAM 热力图")
    parser.add_argument("--errors", action="store_true", help="Grad-CAM 错误分析")
    parser.add_argument("--tsne", action="store_true", help="t-SNE 降维")
    parser.add_argument("--confusion", action="store_true", help="混淆矩阵")
    parser.add_argument("--all", action="store_true", help="一键运行全部")

    # 训练参数（转发给 train.py）
    parser.add_argument("--model", choices=["small", "tiny"], default=None,
                        help="模型类型 (small | tiny)")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数")
    parser.add_argument("--batch-size", type=int, default=None, help="批次大小")
    parser.add_argument("--lr", type=float, default=None, help="学习率")
    parser.add_argument("--device", choices=["auto", "cpu", "mps", "cuda"], default=None,
                        help="计算设备")
    parser.add_argument("--subset", type=float, default=None, help="训练集子集比例")
    parser.add_argument("--seed", type=int, default=None, help="随机种子")

    args = parser.parse_args()

    # 没有任何任务开关时显示帮助
    task_flags = ["train", "kernels", "feature_maps", "gradcam",
                  "errors", "tsne", "confusion", "all"]
    if not any(getattr(args, f) for f in task_flags):
        parser.print_help()
        return

    if args.all:
        run_all(args)
        return

    if args.train:
        run_train(args)
    if args.kernels:
        run_kernels()
    if args.feature_maps:
        run_feature_maps()
    if args.gradcam:
        run_gradcam()
    if args.errors:
        run_errors()
    if args.tsne:
        run_tsne()
    if args.confusion:
        run_confusion()


if __name__ == "__main__":
    main()
