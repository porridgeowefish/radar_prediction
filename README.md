

# 华南地区雷达回波短临预报系统
# South China Radar Echo Nowcasting System

![Project Status](https://img.shields.io/badge/Status-Research-blue) ![Framework](https://img.shields.io/badge/Framework-PyTorch-orange) ![License](https://img.shields.io/badge/License-MIT-green)

**本项目旨在利用深度学习方法解决高分辨率气象雷达回波的外推预测问题。** 通过构建高质量的华南地区雷达回波数据集，并对比 LSTM-CNN 与 Vision Transformer (ViT) 两种架构在时空序列预测中的性能，实现了对未来 1 小时降水趋势的有效预测。

---

## 📖 目录 (Table of Contents)

1. [项目背景](#-项目背景-background)
2. [数据集说明](#-数据集说明-dataset)
3. [模型架构](#-模型架构-methodology)
4. [目录结构](#-目录结构-directory-structure)
5. [环境准备](#-环境准备-prerequisites)
6. [快速开始](#-快速开始-quick-start)
7. [实验结果](#-实验结果-benchmark-results)
8. [致谢与引用](#-致谢与引用-citation)

---

## 🌩️ 项目背景 (Background)

雷达回波外推（Radar Echo Extrapolation）是气象短临预报（0-2小时）的核心技术，对于台风监测、暴雨预警具有重要意义。传统的各种光流法（Optical Flow）难以捕捉对流云团的非线性生消过程。

本项目基于 **2025年6月至11月** 华南地区多次台风与强对流过程的雷达拼图数据，构建了一套完整的 **ETL (Extract, Transform, Load) 数据清洗流水线**，并实现了基于深度学习的时空序列预测模型。

---

## 💾 数据集说明 (Dataset)

我们构建了一个名为 **South China Radar Echo Dataset (SC-RED)** 的数据集。

### 1. 数据统计
*   **样本总量**: 32,428 帧原始雷达图，处理后生成约 20,140 个训练序列。
*   **序列格式**: `(Batch, 20, 1, 512, 512)`。
    *   **输入**: 过去 1 小时 (10帧)。
    *   **预测**: 未来 1 小时 (10帧)。
*   **时空分辨率**: 6分钟/帧，512x512 像素。

### 2. 预处理流水线 (Pre-processing V3)
为了解决原始气象图中的噪声和物理不一致性，我们实施了以下核心策略（详见 `codes/data_process.py`）：

*   **空间域清洗**:
    *   **KDTree 映射**: 将 RGB 伪彩图精确映射为 dBZ 物理数值，剔除背景。
    *   **非对称形态学修复**: 使用 $4 \times 8$ 矩形核消除地名文字干扰，同时保留云团的物理结构，避免产生“对流空洞”。
*   **时间域增强**:
    *   **光流插值 (Farneback)**: 对 $<30$ 分钟的缺失帧进行运动估算插值，保证时序连贯。
    *   **Lazy Loading 存储**: 采用 `PNG + TXT索引` 方案，将 500GB+ 的浮点数据压缩至 ~4GB，并在训练时实时读取。

---

## 🧠 模型架构 (Methodology)

本项目实现了两类主流的时空预测模型进行对比研究（代码位于 `codes/model_design/`）：

### 1. LSTM-CNN (Baseline)
基于编码器-解码器（Encoder-Decoder）结构的经典模型。
*   **编码器**: 3层 CNN 提取空间特征。
*   **核心层**: **ConvLSTM** 单元，在卷积操作中引入 LSTM 门控机制，捕捉局部时空演变。
*   **解码器**: 转置卷积恢复图像尺寸。

### 2. SimpleViT (Ours)
针对雷达云图长距离依赖特性改进的 Vision Transformer。
*   **Patch Embedding**: 采用双卷积结构增强局部特征提取。
*   **Transformer Block**: 多头自注意力机制 (Multi-head Self-Attention) 捕捉全局天气系统的关联。
*   **Temporal Neck**: 引入 LSTM 层处理 Patch 序列的时间动态。
*   **Projection Head**: 多层感知机将特征重构回像素空间。

---

## 📂 目录结构 (Directory Structure)

```text
Project_Root/
├── codes/
│   ├── checkpoints/            # 训练好的模型权重 (.pth)
│   ├── eval_results/           # 模型预测结果的可视化 (GIF/PNG)
│   ├── model_design/           # [核心代码] 模型与训练逻辑
│   │   ├── lstm_cnn_model.py   # 模型定义 (LSTM-CNN & SimpleViT)
│   │   ├── train_lstm_cnn_model.py # 训练脚本
│   │   └── evaluate_models.py  # 评估与推理脚本
│   ├── data_process.py         # 数据预处理 ETL 脚本
│   ├── picture_analysis.py     # 数据完整性分析工具
│   └── pre_process_eval.py     # 数据质量评估工具
├── docs/                       # 项目文档与演示素材
├── processed_data/             # [数据存放处]
│   ├── images/                 # 清洗后的 PNG 图片
│   └── train_list.txt          # 序列索引文件
└── README.md                   # 项目说明文档
```

---

## 🛠️ 环境准备 (Prerequisites)

推荐使用 Linux 环境及 NVIDIA GPU 进行训练。

```bash
# 基础依赖
pip install torch torchvision numpy opencv-python matplotlib imageio tqdm pandas scipy

# 可选：混合精度训练加速 (如使用 PyTorch 自带 AMP 可跳过)
# pip install apex 
```

---

## 🚀 快速开始 (Quick Start)

### 第一步：数据准备
虽然原始数据未包含在仓库中，但你可以使用以下格式准备自己的数据放入 `processed_data/images/`，并生成 `train_list.txt`。

*   图片格式：单通道灰度 PNG ($512 \times 512$)
*   索引格式 (`train_list.txt`): 每行 20 个文件名，逗号分隔。

### 第二步：模型训练
使用 `train_lstm_cnn_model.py` 启动训练。你可以通过修改脚本头部的 `CONFIG` 字典来调整参数。

```python
# codes/model_design/train_lstm_cnn_model.py
CONFIG = {
    'model_type': 'vit',       # 可选 'lstm_cnn' 或 'vit'
    'batch_size': 8,           # 根据显存调整
    'learning_rate': 0.001,
    'num_epochs': 10,
    'use_amp': True            # 开启混合精度训练
}
```

**运行训练命令：**
```bash
python codes/model_design/train_lstm_cnn_model.py
```
训练过程中，最佳模型将自动保存至 `codes/checkpoints/`。

### 第三步：评估与可视化
使用训练好的权重进行推理，生成对比 GIF。

1. 确认 `evaluate_models.py` 中的 `model_paths` 指向正确的 `.pth` 文件。
2. 运行评估脚本：

```bash
python codes/model_design/evaluate_models.py
```
结果将保存在 `codes/eval_results/` 中。

---

## 📊 实验结果 (Benchmark Results)

我们在测试集上对两种模型进行了定量评估（MSE Loss）与定性分析（Visual Turing Test）。

### 1. 定量指标
| 模型架构 | 参数量 | 平均 MSE 损失 (越低越好) | 训练耗时 (每 Epoch) |
| :--- | :---: | :---: | :---: |
| LSTM-CNN | Low | 0.003370 | Fast |
| **SimpleViT** | **High** | **0.002914** | Moderate |

> **结论**: SimpleViT 在捕捉雷达回波的细节纹理和高回波中心（如台风眼）的保持上表现更优，MSE 降低了约 13.5%。

### 2. 可视化展示
下图展示了 SimpleViT 模型对未来 1 小时的预测效果（红色文字部分）：

*(此处展示生成的 GIF 示例，如 docs/eval_sample.gif)*
![Prediction Demo](docs/eval_sample.gif)

---

## 📜 协议 (License)

本项目代码遵循 MIT 协议开源。数据集仅供学术研究使用，严禁用于商业用途。

---

**Author**: [Your Name/Team Name]
**Date**: 2025-11-19