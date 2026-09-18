# Day 02 — Tensor 运算与 Autograd

## 本章定位

这一章从“会创建 Tensor”进入“会操作 Tensor”，并第一次接触 PyTorch 最核心的能力之一：**自动微分 Autograd**。

## 建议阅读顺序

### Tensor 操作

1. [01_张量和numpy数组之间相互转换.py](./01_张量和numpy数组之间相互转换.py)
2. [02_张量的基本运算.py](./02_张量的基本运算.py)
3. [03_张量的点乘和矩阵乘法.py](./03_张量的点乘和矩阵乘法.py)
4. [04_张量的常用运算函数.py](./04_张量的常用运算函数.py)
5. [05_张量的索引操作.py](./05_张量的索引操作.py)
6. [06_张量的形状操作.py](./06_张量的形状操作.py)
7. [07_张量的拼接.py](./07_张量的拼接.py)

### 自动微分

8. [08_自动微分模块入门案例.py](./08_自动微分模块入门案例.py)
9. [09_自动微分模块案例.py](./09_自动微分模块案例.py)

## 这一章的主线

```text
Tensor
  ↓
运算 / 索引 / reshape
  ↓
计算结果
  ↓
Autograd 构建计算图
  ↓
backward()
  ↓
gradient
```

## 阅读时重点看什么

- NumPy 与 Tensor 转换是否共享内存
- 元素乘法和矩阵乘法的区别
- `reshape` / 形状变换为什么不改变元素总数
- `requires_grad=True` 的作用
- `loss.backward()` 做了什么
- 梯度为什么最终保存在参数的 `.grad` 中

## 本章关键词

```text
numpy()
from_numpy()
matmul / @
reshape
cat
requires_grad
grad
backward
Autograd
```

## 下一章

继续阅读 [Day 03 — Autograd、线性回归与激活函数](../day03/README.md)。
