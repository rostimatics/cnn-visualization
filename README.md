# CNN 可视化与可解释性研究

> CIFAR-10 图像分类 + 卷积核可视化 + 特征图可视化 + Grad-CAM 热力图 + t-SNE 降维分析 + 混淆矩阵
>
> 江南大学 计算机专业 期末大作业

---

## 📁 项目结构

```
cnn-visualization/
├── models/
│   └── cnn_model.py            # 两个 CNN 变体: SmallCNN (50万参数) + TinyCNN (10K参数)
├── visualize/
│   ├── kernels.py              # 卷积核可视化（智能区分浅层/深层）
│   ├── feature_maps.py         # 特征图可视化（hook 抓取中间层）
│   ├── grad_cam.py             # Grad-CAM 热力图 + 错误分析（核心⭐）
│   ├── tsne.py                 # t-SNE 降维可视化
│   └── confusion_matrix.py     # 混淆矩阵 + 分类报告
├── train.py                    # 训练脚本（支持子集采样、设备选择）
├── utils.py                    # 工具函数
├── main.py                     # 主入口（一键运行）
├── outputs/                    # 输出目录
└── requirements.txt            # 依赖
```

---

## 🚀 快速开始

### 1. 安装依赖

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

### 2. 训练（推荐 TinyCNN，M5 Air 30 秒搞定）

```bash
# 超快训练（推荐用于 M5 Air）
python main.py --train --model tiny --epochs 10

# 标准训练（精度更高，需要 5-10 分钟）
python main.py --train --model small --epochs 15
```

### 3. 一键运行全部可视化

```bash
python main.py --all
```

### 4. 单独运行某个模块

```bash
python main.py --kernels       # 卷积核可视化
python main.py --feature_maps  # 特征图可视化
python main.py --gradcam       # Grad-CAM 热力图
python main.py --errors        # Grad-CAM 错误分析
python main.py --tsne          # t-SNE 特征空间
python main.py --confusion     # 混淆矩阵
```

### 5. 调试模式（用 20% 数据快速验证流程）

```bash
python main.py --train --model tiny --epochs 5 --subset 0.2
```

---

## 🎯 模型对比

| 模型 | 参数量 | 预期精度 | M5 Air CPU | M5 Air MPS | 适用场景 |
|------|--------|---------|------------|------------|---------|
| **TinyCNN** | ~9.4K | 65-72% | ~30 秒 | ~30 秒 | M5 Air 推荐 ⭐ |
| **SmallCNN** | ~141K | 78-82% | ~10 分钟 | ~5 分钟 | 标准实验 |

**重要发现：** 小模型在 M5 Air 上 **CPU 比 MPS 快**（GPU 启动开销 > 计算量本身）。
`--device cpu` 强制 CPU 可能更稳定。

---

## 📊 五大可视化模块

| 模块 | 原理 | 回答的问题 |
|------|------|-----------|
| **卷积核可视化** | 直接可视化 weight | 网络学到了哪些低级特征检测器？ |
| **特征图可视化** | forward hook 抓中间输出 | 浅层→深层，特征如何从边缘演变为语义？ |
| **Grad-CAM** ⭐ | 反向梯度 × 特征图 → 热力图 | 模型做决策时「看」哪里？ |
| **错误分析** ⭐ | 错样本的 Grad-CAM | 模型为什么会分错？ |
| **t-SNE** | 高维特征 → 2D 散点 | 同类是否聚集？哪些类容易混淆？ |
| **混淆矩阵** | 预测 vs 真实 计数 | 整体精度结构 + 每类召回 |

---

## 🔬 Grad-CAM 核心原理

```
输入图片 → 前向传播 → 预测 logits
             ↓
        反向传播 ← 目标类别 one-hot
             ↓
       ∂y/∂A (最后一层卷积梯度)
             ↓
       权重 αₖ = GAP(梯度)
             ↓
       热力图 = ReLU(Σ αₖ · Aₖ)
             ↓
       上采样 + Jet colormap 叠加
```

---

## 💡 答辩要点建议

1. **引言** — 从 MNIST 实践引出对 CNN 内部机制的好奇
2. **模型设计** — 解释为什么选浅层 CNN（参数少 + 每层可解释）
3. **卷积核** — Conv1 呈现 Gabor-like 滤波器（边缘/颜色检测器）
4. **特征图** — 浅层保留空间细节，深层语义化、稀疏化
5. **Grad-CAM** ⭐核心
   - 正确分类时热力图聚焦主体 → 决策有据
   - 错误分类时热力图分散/偏离主体 → 解释错误来源
6. **t-SNE + 混淆矩阵** — 双重证据：聚类重叠 ↔ 易混淆类对
7. **总结** — CNN 不是黑盒：通过可视化方法可以解释、调试、改进

---

## ⚙️ 技术栈

- **框架** PyTorch 2.x
- **设备** macOS（MPS / CPU 自动选择）
- **数据集** CIFAR-10 (60,000 张 32×32 彩色，10 类)
- **模型** SmallCNN / TinyCNN（共享层命名，可视化代码通用）

---

## 📝 实验产出（outputs/ 目录）

| 文件 | 说明 |
|------|------|
| `best_model.pth` | 验证集最高精度的模型权重 |
| `model_name.txt` | 模型架构名（small / tiny） |
| `training_log.txt` | 完整训练日志 |
| `training_curve.png` | 训练曲线（loss + acc） |
| `kernel_visualization.png` | 卷积核可视化 |
| `feature_maps.png` | 特征图可视化 |
| `gradcam_visualization.png` | Grad-CAM 热力图 |
| `gradcam_errors.png` | 错误分析 |
| `tsne_visualization.png` | t-SNE 降维 |
| `confusion_matrix.png` | 混淆矩阵 |
