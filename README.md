# 对抗攻击实验 — 迭代方法提升白盒攻击成功率

华中科技大学 网络空间安全学院《人工智能应用安全》课程实验，对比 **FGSM / BIM / PGD** 三种白盒对抗攻击算法。

## 快速开始

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 训练模型（LeNet on MNIST，约10分钟CPU）
python train_model.py

# 3. 运行对抗攻击实验
python run_experiments.py
```

## 文件说明

| 文件 | 说明 |
|------|------|
| `train_model.py` | 定义 LeNet 网络，在 MNIST 上训练并保存模型 |
| `attacks.py` | 实现 FGSM / BIM / PGD 三种算法 |
| `run_experiments.py` | 加载模型，遍历不同 ε 运行三种攻击，生成对比图表 |
| `generate_report.py` | 生成实验报告 .docx（可选） |

## 算法简介

| 算法 | 类型 | 核心思想 |
|------|------|----------|
| **FGSM** | 单步 | x_adv = x + ε · sign(∇_x L) |
| **BIM** (I-FGSM) | 迭代 | 多步小步长 FGSM，每步投影到 ε-L∞ 球 |
| **PGD** | 迭代+随机 | BIM + random start，逃离梯度平坦区 |

## 实验结果（MNIST, 1000样本）

| ε | FGSM ASR | BIM ASR | PGD ASR |
|---|----------|---------|---------|
| 0.10 | 7.85% | 13.25% | 11.72% |
| 0.20 | 34.86% | 71.36% | **80.43%** |
| 0.30 | 58.72% | 96.23% | **99.59%** |

> 结论：迭代攻击显著优于单步 FGSM，PGD 在 ε=0.30 时几乎完全攻破模型。

## 环境

- Python 3.9+ / PyTorch 2.x
- CPU 可运行（如需 GPU 加速，安装 CUDA 版 PyTorch）
- MNIST 数据集由 torchvision 自动下载
