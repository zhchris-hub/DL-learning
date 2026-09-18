# Deep Learning 快速复习指南

这份文件不是新的课程，而是本仓库的 **快速复习入口**。

如果隔了一段时间忘记了深度学习基础，可以优先按下面的主线阅读，不需要把所有代码重新从头运行一遍。

## 1. PyTorch 与 Tensor

目标：重新熟悉深度学习代码中的基本数据结构和常用操作。

建议阅读：

1. [Tensor 基本创建](./day01/01_张量的基本创建.py)
2. [Tensor 与 NumPy 转换](./day02/01_张量和numpy数组之间相互转换.py)
3. [Tensor 基本运算](./day02/02_张量的基本运算.py)
4. [点乘与矩阵乘法](./day02/03_张量的点乘和矩阵乘法.py)
5. [索引操作](./day02/05_张量的索引操作.py)
6. [形状操作](./day02/06_张量的形状操作.py)

记住主线：

```text
数据 -> Tensor -> Shape / Dtype -> 运算 -> 神经网络
```

## 2. Autograd 与反向传播

目标：重新想起模型为什么能够“学习”。

建议阅读：

1. [自动微分入门](./day02/08_自动微分模块入门案例.py)
2. [自动微分案例](./day02/09_自动微分模块案例.py)
3. [detach()](./day03/01_自动微分_detach()函数介绍.py)
4. [自动微分真实应用](./day03/02_自动微分真实应用场景.py)
5. [PyTorch 线性回归](./day03/03_PyTorch框架_模拟线性回归.py)

核心链路：

```text
Forward
  ↓
Prediction
  ↓
Loss
  ↓
loss.backward()
  ↓
Gradient
  ↓
optimizer.step()
  ↓
参数更新
```

## 3. 神经网络基础

目标：看懂最常见的 PyTorch 模型定义和训练代码。

建议阅读：

1. [参数初始化](./day04/01_参数初始化介绍.py)
2. [神经网络搭建](./day04/02_神经网络搭建.py)
3. [多分类 CrossEntropyLoss](./day04/03_多分类任务交叉熵损失函数.py)
4. [二分类 Loss](./day04/04_二分类任务损失函数.py)
5. [回归 Loss](./day04/05_回归任务_损失函数介绍.py)

重点重新认识：

- `nn.Module`
- `__init__()`
- `forward()`
- `nn.Linear`
- Activation
- Loss Function
- Optimizer

## 4. 激活函数

如果只想快速回忆区别，按下面顺序扫一遍：

- [Sigmoid](./day03/04_激活函数_Sigmoid图解.py)
- [Tanh](./day03/05_激活函数_Tanh图解.py)
- [ReLU](./day03/06_激活函数_ReLU图解.py)
- [Softmax](./day03/07_激活函数_Softmax图解.py)

## 5. 优化与正则化

目标：重新理解“模型能训练”和“模型训练得好”之间的区别。

建议阅读：

1. [梯度下降与常见优化方法](./day05/02_梯度下降优化方法.py)
2. [学习率影响](./day05/03_演示学习率对梯度的影响_了解.py)
3. [学习率衰减](./day05/04_演示学习率衰减策略.py)
4. [Dropout](./day05/05_dropout随机失活.py)
5. [Batch Normalization](./day05/06_批量归一化.py)

关键词：

```text
SGD / Momentum / AdaGrad / RMSProp / Adam
Learning Rate
Dropout
BatchNorm
```

## 6. ANN：完整训练流程

重点阅读：

- [ANN 手机价格分类](./day05/07_ANN案例_手机价格分类案例.py)
- [ANN 优化版](./day06/02_ANN案例_手机价格分类案例_优化版.py)

这一部分最适合用来重新建立“一个深度学习项目到底怎么写”的整体感觉：

```text
Dataset
  ↓
DataLoader
  ↓
Model
  ↓
Loss
  ↓
Optimizer
  ↓
Train
  ↓
Evaluate
```

## 7. CNN

建议顺序：

1. [卷积层 API](./day06/04_卷积层API介绍.py)
2. [池化层 API](./day06/05_池化层API介绍.py)
3. [CIFAR-10 CNN 图像分类](./day07/01_CNN案例_图像分类.py)

核心概念：

```text
N, C, H, W
Kernel
Stride
Padding
Feature Map
Pooling
Flatten
Fully Connected
```

## 8. RNN 与 NLP 衔接

建议顺序：

1. [Embedding](./day07/02_词嵌入层演示.py)
2. [RNN 层](./day07/03_RNN层简介.py)
3. [RNN 歌词生成](./day07/04_RNN案例_AI歌词生成器.py)

主线：

```text
Text
 ↓
Token / Token ID
 ↓
Embedding
 ↓
RNN
 ↓
Hidden State
 ↓
Linear
 ↓
Next-token Prediction
```

继续学习时，可以自然衔接：

```text
RNN
 ↓
LSTM / GRU
 ↓
Seq2Seq
 ↓
Attention
 ↓
Self-Attention
 ↓
Transformer
```

---

## 最短复习路线

如果时间很紧，只读下面 8 个文件：

1. `day01/01_张量的基本创建.py`
2. `day02/08_自动微分模块入门案例.py`
3. `day03/03_PyTorch框架_模拟线性回归.py`
4. `day04/02_神经网络搭建.py`
5. `day05/02_梯度下降优化方法.py`
6. `day05/07_ANN案例_手机价格分类案例.py`
7. `day07/01_CNN案例_图像分类.py`
8. `day07/04_RNN案例_AI歌词生成器.py`

把这 8 个文件读懂，整个仓库的主干基本就重新连起来了。
