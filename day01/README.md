# Day 01 — PyTorch Tensor 基础

## 本章定位

这一章是整个 PyTorch 学习的起点：先认识 **Tensor（张量）**，后面的神经网络输入、参数、梯度和输出，本质上都会以 Tensor 的形式存在。

## 建议阅读顺序

1. [01_张量的基本创建.py](./01_张量的基本创建.py)  
   `torch.tensor`、`torch.Tensor` 与不同类型 Tensor 的创建方式。

2. [02_创建线性张量和随机张量.py](./02_创建线性张量和随机张量.py)  
   `arange`、`linspace`、随机 Tensor、随机种子。

3. [03_创建全0_1_指定张量.py](./03_创建全0_1_指定张量.py)  
   `zeros`、`ones`、`full` 及对应的 `*_like` API。

4. [04_创建指定类型的张量.py](./04_创建指定类型的张量.py)  
   Tensor 的 dtype 与类型转换。

## 阅读时重点看什么

- Tensor 与普通 Python list / NumPy array 有什么区别
- shape 与 dtype 分别表示什么
- 为什么深度学习大量使用浮点 Tensor
- 随机种子为什么有助于实验复现

## 本章关键词

```text
Tensor
shape
dtype
torch.tensor
arange / linspace
rand / randn / randint
zeros / ones / full
manual_seed
```

## 下一章

继续阅读 [Day 02 — Tensor 运算与 Autograd](../day02/README.md)。
