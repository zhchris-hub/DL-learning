# Day 04 — Neural Network 与 Loss Function

## 本章定位

这一章正式进入 PyTorch 神经网络建模：学习如何定义 `nn.Module`、初始化参数，以及如何根据任务选择 Loss Function。

## 建议阅读顺序

1. [01_参数初始化介绍.py](./01_参数初始化介绍.py)  
   学习常见权重 / 偏置初始化方法。

2. [02_神经网络搭建.py](./02_神经网络搭建.py)  
   重点文件：自定义类继承 `nn.Module`，并在 `forward()` 中定义前向传播。

3. [03_多分类任务交叉熵损失函数.py](./03_多分类任务交叉熵损失函数.py)  
   重点理解 `CrossEntropyLoss`。

4. [04_二分类任务损失函数.py](./04_二分类任务损失函数.py)  
   二分类问题对应的损失函数。

5. [05_回归任务_损失函数介绍.py](./05_回归任务_损失函数介绍.py)  
   MAE、MSE、Smooth L1 等回归损失。

## 神经网络代码骨架

```python
class Model(nn.Module):
    def __init__(self):
        super().__init__()
        # 定义网络层

    def forward(self, x):
        # 定义前向传播
        return x
```

## 阅读时重点看什么

- 为什么模型类要继承 `nn.Module`
- 网络层为什么在 `__init__()` 中定义
- 数据为什么在 `forward()` 中流动
- 分类任务与回归任务为什么使用不同 Loss
- 为什么使用 `CrossEntropyLoss` 时通常不需要手动加 Softmax

## 本章关键词

```text
nn.Module
forward
nn.Linear
parameter initialization
CrossEntropyLoss
BCELoss
MSELoss
MAE
SmoothL1
```

## 下一章

继续阅读 [Day 05 — Optimizer、正则化与 ANN](../day05/README.md)。
