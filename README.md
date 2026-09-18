# DL-learning

一个用于记录 **Deep Learning / PyTorch 学习过程** 的个人学习仓库。

本仓库按照循序渐进的方式整理深度学习基础代码，从 PyTorch 张量与自动微分开始，逐步进入神经网络、优化方法、ANN、CNN 和 RNN，并配有若干完整的小型实践案例。

> 当前内容：`day01 ~ day07`  
> 主要框架：**PyTorch**  
> 学习方向：Deep Learning / Computer Vision / NLP

---

## 📚 学习路线

| 阶段 | 主要内容 |
| --- | --- |
| Day 01 | Tensor 基础：张量创建、数据类型等 |
| Day 02 | Tensor 运算、索引、形状变换、拼接、自动微分入门 |
| Day 03 | 自动微分、线性回归、Sigmoid / Tanh / ReLU / Softmax |
| Day 04 | 参数初始化、神经网络搭建、分类与回归损失函数 |
| Day 05 | 优化算法、学习率、Dropout、BatchNorm、ANN 综合案例 |
| Day 06 | ANN 优化、图像基础、卷积层与池化层 |
| Day 07 | CNN 图像分类、Embedding、RNN、文本生成 |

---

## 🗂️ 目录结构

```text
DL-learning/
├── day01/      # PyTorch Tensor 基础
├── day02/      # Tensor 运算与 Autograd
├── day03/      # 自动微分、线性回归、激活函数
├── day04/      # 神经网络、参数初始化、Loss
├── day05/      # 优化、正则化、ANN 手机价格分类
├── day06/      # ANN 优化、卷积与池化
├── day07/      # CNN、Embedding、RNN 与文本生成
└── README.md
```

---

## 🚀 主要实践案例

### 1. ANN 手机价格分类

使用手机的多维特征预测价格区间，完整经历：

```text
数据读取
   ↓
训练集 / 测试集划分
   ↓
TensorDataset + DataLoader
   ↓
搭建全连接神经网络
   ↓
Loss + Optimizer
   ↓
训练与测试
```

涉及：

- `torch.nn.Linear`
- 激活函数
- Cross Entropy Loss
- SGD / Adam
- 数据标准化
- Dropout
- Batch Normalization

相关代码位于 `day05/` 和 `day06/`。

### 2. CNN CIFAR-10 图像分类

基于 CIFAR-10 数据集完成一个基础 CNN 图像分类流程。

主要结构：

```text
Image
  ↓
Conv2d
  ↓
MaxPool2d
  ↓
Conv2d
  ↓
MaxPool2d
  ↓
Flatten
  ↓
Fully Connected
  ↓
10-Class Prediction
```

涉及卷积、池化、全连接层、模型训练与测试等基本流程。

代码：

```text
day07/01_CNN案例_图像分类.py
```

### 3. RNN AI 歌词生成

使用中文歌词语料进行分词，构建词表，并利用 RNN 完成一个简单的文本生成案例。

主要流程：

```text
文本
 ↓
Jieba 分词
 ↓
Vocabulary
 ↓
Embedding
 ↓
RNN
 ↓
Linear
 ↓
Next Token Prediction
```

代码：

```text
day07/04_RNN案例_AI歌词生成器.py
```

---

## 🧠 当前涉及的核心知识

### PyTorch 基础

- Tensor 创建与数据类型
- Tensor 与 NumPy 转换
- 索引、切片与形状变化
- 矩阵运算
- Autograd 自动微分
- `detach()`

### Neural Network

- 全连接层 `Linear`
- 参数初始化
- Forward Propagation
- Backpropagation
- Loss Function
- Optimizer
- Learning Rate

### 训练优化

- SGD
- Adam
- Learning Rate Decay
- Dropout
- Batch Normalization

### Computer Vision

- Convolution
- Pooling
- CNN
- CIFAR-10 图像分类

### NLP / Sequence Model

- Tokenization
- Vocabulary
- Embedding
- RNN
- Text Generation

---

## 🛠️ 环境与依赖

项目以 Python + PyTorch 为主。

可以根据代码涉及的模块安装常用依赖：

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn jieba torchsummary
```

建议使用虚拟环境管理依赖。

例如：

```bash
python -m venv .venv
```

Windows：

```bash
.venv\Scripts\activate
```

然后安装依赖：

```bash
pip install torch torchvision numpy pandas matplotlib scikit-learn jieba torchsummary
```

---

## ▶️ 运行示例

克隆仓库：

```bash
git clone https://github.com/zhchris-hub/DL-learning.git
cd DL-learning
```

例如运行 Tensor 基础代码：

```bash
python "day01/01_张量的基本创建.py"
```

运行 CNN 案例：

```bash
python "day07/01_CNN案例_图像分类.py"
```

---

## ⚠️ 运行前注意

部分学习代码目前仍保留了本地 Windows 绝对路径，例如：

```text
D:/Project/DL_Project/...
```

如果在其他电脑或其他目录下运行，需要将数据集和模型路径修改为自己的路径。

后续更适合逐步改成基于当前项目目录的**相对路径**，这样仓库克隆后即可直接运行。

另外，仓库中的部分数据集和 `.pth` 模型文件主要用于个人学习与实验记录。

---

## 🎯 仓库目标

这个仓库不是一个单独的生产级项目，而是我的深度学习学习记录。

当前路线：

```text
PyTorch 基础
    ↓
神经网络基础
    ↓
ANN
    ↓
CNN
    ↓
RNN
    ↓
NLP / Transformer
    ↓
更完整的 Deep Learning Projects
```

后续将继续补充新的学习代码、实验和项目。

---

## 📌 Progress

- [x] PyTorch Tensor
- [x] Autograd
- [x] Activation Functions
- [x] Loss Functions
- [x] Optimizers
- [x] ANN
- [x] CNN Basics
- [x] CIFAR-10 Classification
- [x] Embedding
- [x] RNN Basics
- [x] RNN Text Generation
- [ ] LSTM / GRU
- [ ] Attention
- [ ] Transformer
- [ ] NLP Projects
- [ ] More Deep Learning Projects

---

持续学习，持续更新。🚀
