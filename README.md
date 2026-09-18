# DL-learning

一个用于记录 **Deep Learning / PyTorch 学习过程** 的个人学习仓库。

本仓库按照学习顺序整理了从 PyTorch 基础到 ANN、CNN、RNN 的代码与案例，适合作为后续复习和继续学习 NLP / Transformer 的基础代码库。

> 当前内容：`day01 ~ day07`  
> 主要框架：**PyTorch**  
> 当前覆盖：Tensor / Autograd / ANN / CNN / Embedding / RNN

---

## 🚀 快速入口

如果你是第一次看这个仓库：

- [📖 Deep Learning 快速复习指南](./REVIEW_GUIDE.md)
- [📦 安装依赖](./requirements.txt)

如果你只是想快速恢复之前学过的内容，推荐直接从：

> **[REVIEW_GUIDE.md](./REVIEW_GUIDE.md)**

开始。

---

## 🗺️ 学习路线

```text
PyTorch
  ↓
Tensor
  ↓
Autograd
  ↓
Neural Network
  ↓
Loss + Optimizer
  ↓
ANN
  ↓
CNN
  ↓
Embedding
  ↓
RNN
  ↓
LSTM / GRU
  ↓
Attention
  ↓
Transformer
```

当前仓库已经完成到 **RNN**。

---

## 📚 章节导航

| 章节 | 内容 | 入口 |
| --- | --- | --- |
| Day 01 | Tensor 创建、dtype、随机张量 | [进入 Day 01](./day01/README.md) |
| Day 02 | Tensor 运算、索引、shape、Autograd | [进入 Day 02](./day02/README.md) |
| Day 03 | Autograd、线性回归、激活函数 | [进入 Day 03](./day03/README.md) |
| Day 04 | nn.Module、网络搭建、Loss Function | [进入 Day 04](./day04/README.md) |
| Day 05 | Optimizer、Learning Rate、Dropout、BatchNorm、ANN | [进入 Day 05](./day05/README.md) |
| Day 06 | ANN 优化、Conv2d、Pooling | [进入 Day 06](./day06/README.md) |
| Day 07 | CIFAR-10 CNN、Embedding、RNN、文本生成 | [进入 Day 07](./day07/README.md) |

---

## 🗂️ 仓库结构

```text
DL-learning/
│
├── README.md
├── REVIEW_GUIDE.md
├── requirements.txt
├── .gitignore
│
├── day01/
│   ├── README.md
│   └── Tensor 基础代码
│
├── day02/
│   ├── README.md
│   └── Tensor 运算 + Autograd
│
├── day03/
│   ├── README.md
│   └── 自动微分 + 线性回归 + 激活函数
│
├── day04/
│   ├── README.md
│   └── Neural Network + Loss
│
├── day05/
│   ├── README.md
│   ├── data/
│   ├── model/
│   └── Optimizer + 正则化 + ANN
│
├── day06/
│   ├── README.md
│   ├── data/
│   ├── model/
│   └── CNN 基础
│
└── day07/
    ├── README.md
    ├── data/
    ├── model/
    └── CNN + Embedding + RNN
```

---

## 🧩 主要实践案例

### ANN 手机价格分类

位置：

- [基础版本](./day05/07_ANN案例_手机价格分类案例.py)
- [优化版本](./day06/02_ANN案例_手机价格分类案例_优化版.py)

主要流程：

```text
CSV
 ↓
Train / Test Split
 ↓
TensorDataset
 ↓
DataLoader
 ↓
ANN / MLP
 ↓
Loss
 ↓
Optimizer
 ↓
Train
 ↓
Evaluate
```

---

### CNN CIFAR-10 图像分类

位置：

- [CNN 图像分类](./day07/01_CNN案例_图像分类.py)

主要结构：

```text
Image
 ↓
Conv2d
 ↓
Pooling
 ↓
Conv2d
 ↓
Pooling
 ↓
Flatten
 ↓
Fully Connected
 ↓
10-Class Prediction
```

---

### RNN 文本生成

位置：

- [Embedding 演示](./day07/02_词嵌入层演示.py)
- [RNN 层简介](./day07/03_RNN层简介.py)
- [RNN AI 歌词生成器](./day07/04_RNN案例_AI歌词生成器.py)

主线：

```text
Text
 ↓
Token
 ↓
Vocabulary
 ↓
Token ID
 ↓
Embedding
 ↓
RNN
 ↓
Linear
 ↓
Next-token Prediction
```

---

## 🛠️ 环境

安装仓库所需的常用依赖：

```bash
pip install -r requirements.txt
```

当前依赖主要包括：

- PyTorch
- torchvision
- NumPy
- pandas
- matplotlib
- scikit-learn
- jieba
- torchsummary

---

## ▶️ 运行示例

克隆仓库：

```bash
git clone https://github.com/zhchris-hub/DL-learning.git
cd DL-learning
```

例如：

```bash
python "day01/01_张量的基本创建.py"
```

或者：

```bash
python "day07/01_CNN案例_图像分类.py"
```

---

## ⚠️ 当前代码说明

这是早期学习阶段保留下来的代码，因此部分文件仍使用 Windows 本机绝对路径，例如：

```text
D:/Project/DL_Project/...
```

在其他电脑或其他目录运行时，需要根据实际位置调整路径。

目前暂时保留原始学习代码，不主动修改其实现逻辑，方便回顾当时的学习过程。

---

## 📌 当前进度

- [x] PyTorch Tensor
- [x] Tensor Operations
- [x] Autograd
- [x] Activation Functions
- [x] Loss Functions
- [x] Optimizers
- [x] ANN
- [x] Dropout / BatchNorm
- [x] CNN Basics
- [x] CIFAR-10 Classification
- [x] Embedding
- [x] RNN Basics
- [x] RNN Text Generation
- [ ] LSTM / GRU
- [ ] Seq2Seq
- [ ] Attention
- [ ] Transformer
- [ ] Hugging Face
- [ ] NLP Projects

---

## 🎯 仓库定位

这个仓库主要承担两个作用：

1. **保留 Deep Learning 学习过程中的代码**
2. **作为后续复习和进入 NLP / Transformer 的基础知识索引**

后续新增内容时，可以继续保持：

```text
章节 README
     +
示例代码
     +
综合案例
```

这样的结构。
