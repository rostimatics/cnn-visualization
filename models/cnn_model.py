"""
CNN 模型定义 —— 提供两个轻量级 CNN 变体，专为 CIFAR-10 可视化分析设计。

设计原则：
- 足够浅，便于逐层解释
- 使用 BatchNorm 加速收敛
- GlobalAvgPool 替代全连接，减少参数
- 内置 hook 支持，方便可视化中间层输出
- 两个模型共享相同的层命名，可视化代码可通用

模型对比：
- SmallCNN  : ~141K 参数, 预期 78-82% 精度, M5 Air MPS ~5min/15epoch
- TinyCNN   : ~9.4K 参数, 预期 65-72% 精度, M5 Air CPU  ~30sec/10epoch ⭐ 推荐
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class SmallCNN(nn.Module):
    """
    标准轻量级 CNN，CIFAR-10 (3×32×32)。

    结构：
        Block 1: Conv(3→32) ×2 → MaxPool       → (32, 16, 16)
        Block 2: Conv(32→64) ×2 → MaxPool      → (64, 8, 8)
        Block 3: Conv(64→128)                  → (128, 8, 8)
        Classifier: GAP → Dropout → Linear(128→10)
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.3):
        super().__init__()
        # ---- Block 1 ----
        self.conv1_1 = nn.Conv2d(3, 32, 3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(32)
        self.conv1_2 = nn.Conv2d(32, 32, 3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(2, 2)
        # ---- Block 2 ----
        self.conv2_1 = nn.Conv2d(32, 64, 3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(64)
        self.conv2_2 = nn.Conv2d(64, 64, 3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(2, 2)
        # ---- Block 3 ----
        self.conv3_1 = nn.Conv2d(64, 128, 3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(128)
        # ---- Classifier ----
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(128, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1_1(self.conv1_1(x)))
        x = F.relu(self.bn1_2(self.conv1_2(x)))
        x = self.pool1(x)
        x = F.relu(self.bn2_1(self.conv2_1(x)))
        x = F.relu(self.bn2_2(self.conv2_2(x)))
        x = self.pool2(x)
        x = F.relu(self.bn3_1(self.conv3_1(x)))
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取 GAP 后的特征向量（128 维），用于 t-SNE"""
        x = F.relu(self.bn1_1(self.conv1_1(x)))
        x = F.relu(self.bn1_2(self.conv1_2(x)))
        x = self.pool1(x)
        x = F.relu(self.bn2_1(self.conv2_1(x)))
        x = F.relu(self.bn2_2(self.conv2_2(x)))
        x = self.pool2(x)
        x = F.relu(self.bn3_1(self.conv3_1(x)))
        x = self.gap(x)
        return x.view(x.size(0), -1)


class TinyCNN(nn.Module):
    """
    超轻量级 CNN，~10K 参数，专为低算力笔记本（如 M5 Air）设计。

    结构：
        Block 1: Conv(3→8) ×2 → MaxPool       → (8, 16, 16)
        Block 2: Conv(8→16) ×2 → MaxPool      → (16, 8, 8)
        Block 3: Conv(16→32)                  → (32, 8, 8)
        Classifier: GAP → Linear(32→10)

    与 SmallCNN 共享层命名（conv1_1, conv1_2, conv2_1, conv2_2, conv3_1），
    可视化代码无需修改。
    """

    def __init__(self, num_classes: int = 10, dropout: float = 0.2):
        super().__init__()
        # ---- Block 1 ----
        self.conv1_1 = nn.Conv2d(3, 8, 3, padding=1)
        self.bn1_1 = nn.BatchNorm2d(8)
        self.conv1_2 = nn.Conv2d(8, 8, 3, padding=1)
        self.bn1_2 = nn.BatchNorm2d(8)
        self.pool1 = nn.MaxPool2d(2, 2)
        # ---- Block 2 ----
        self.conv2_1 = nn.Conv2d(8, 16, 3, padding=1)
        self.bn2_1 = nn.BatchNorm2d(16)
        self.conv2_2 = nn.Conv2d(16, 16, 3, padding=1)
        self.bn2_2 = nn.BatchNorm2d(16)
        self.pool2 = nn.MaxPool2d(2, 2)
        # ---- Block 3 ----
        self.conv3_1 = nn.Conv2d(16, 32, 3, padding=1)
        self.bn3_1 = nn.BatchNorm2d(32)
        # ---- Classifier ----
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(32, num_classes)

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.bn1_1(self.conv1_1(x)))
        x = F.relu(self.bn1_2(self.conv1_2(x)))
        x = self.pool1(x)
        x = F.relu(self.bn2_1(self.conv2_1(x)))
        x = F.relu(self.bn2_2(self.conv2_2(x)))
        x = self.pool2(x)
        x = F.relu(self.bn3_1(self.conv3_1(x)))
        x = self.gap(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

    def get_features(self, x: torch.Tensor) -> torch.Tensor:
        """提取 GAP 后的特征向量（32 维），用于 t-SNE"""
        x = F.relu(self.bn1_1(self.conv1_1(x)))
        x = F.relu(self.bn1_2(self.conv1_2(x)))
        x = self.pool1(x)
        x = F.relu(self.bn2_1(self.conv2_1(x)))
        x = F.relu(self.bn2_2(self.conv2_2(x)))
        x = self.pool2(x)
        x = F.relu(self.bn3_1(self.conv3_1(x)))
        x = self.gap(x)
        return x.view(x.size(0), -1)


# ---------------------------------------------------------------------------
# 层名映射：所有模型共用，可视化代码无需关心具体模型
# ---------------------------------------------------------------------------

CONV_LAYER_NAMES = [
    "conv1_1", "conv1_2",
    "conv2_1", "conv2_2",
    "conv3_1",
]

LAST_CONV_NAME = "conv3_1"

MODEL_REGISTRY = {
    "small": SmallCNN,
    "tiny": TinyCNN,
}


def get_model(
    name: str = "small",
    num_classes: int = 10,
    pretrained_path: str = None,
) -> nn.Module:
    """
    构建模型实例，可选加载预训练权重。

    Args:
        name: "small" | "tiny"
        num_classes: 分类数（CIFAR-10 默认 10）
        pretrained_path: .pth 权重文件路径

    Returns:
        模型实例
    """
    if name not in MODEL_REGISTRY:
        raise ValueError(f"未知模型 '{name}'，可选: {list(MODEL_REGISTRY.keys())}")

    model = MODEL_REGISTRY[name](num_classes=num_classes)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[模型] {name.upper()} | 参数量: {n_params:,}")

    if pretrained_path:
        state = torch.load(pretrained_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        print(f"[模型] 已加载权重: {pretrained_path}")
    return model
