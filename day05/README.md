# Day 05 — Optimizer、正则化与 ANN

## 本章定位

这一章关注一个关键问题：

> 模型已经能训练了，怎样让它训练得更快、更稳，并减少过拟合？

最后通过 **手机价格分类** 把这些组件放进完整 ANN 项目。

## 建议阅读顺序

### Optimizer 与学习率

1. [01_演示指数移动加权平均.py](./01_演示指数移动加权平均.py)
2. [02_梯度下降优化方法.py](./02_梯度下降优化方法.py)
3. [03_演示学习率对梯度的影响_了解.py](./03_演示学习率对梯度的影响_了解.py)
4. [04_演示学习率衰减策略.py](./04_演示学习率衰减策略.py)

重点关键词：

```text
SGD
Momentum
AdaGrad
RMSProp
Adam
Learning Rate
Learning Rate Decay
```

### 正则化

5. [05_dropout随机失活.py](./05_dropout随机失活.py)
6. [06_批量归一化.py](./06_批量归一化.py)

重点区分：

- Dropout：训练时随机失活部分神经元
- BatchNorm：对中间特征进行归一化与可学习变换

### ANN 综合案例

7. [07_ANN案例_手机价格分类案例.py](./07_ANN案例_手机价格分类案例.py)

数据：

- [手机价格预测.csv](./data/手机价格预测.csv)

## ANN 案例主线

```text
CSV
 ↓
特征 / 标签
 ↓
Train / Test Split
 ↓
TensorDataset
 ↓
DataLoader
 ↓
MLP / ANN
 ↓
CrossEntropyLoss
 ↓
Optimizer
 ↓
Train + Evaluate
```

## 阅读时重点看什么

- 优化器和 Loss Function 是两个不同角色
- Learning Rate 为什么过大或过小都不好
- `model.train()` 与 `model.eval()` 为什么会影响 Dropout / BatchNorm
- 一个完整分类项目的训练和测试流程

## 下一章

继续阅读 [Day 06 — ANN 优化与 CNN 基础](../day06/README.md)。
