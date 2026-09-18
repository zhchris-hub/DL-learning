# Day 03 — Autograd、线性回归与激活函数

## 本章定位

这一章开始把前面的 Tensor 与 Autograd 真正放进“模型训练”里，同时学习神经网络中常见的激活函数。

## 建议阅读顺序

### Autograd 深入

1. [01_自动微分_detach()函数介绍.py](./01_自动微分_detach()函数介绍.py)
2. [02_自动微分真实应用场景.py](./02_自动微分真实应用场景.py)

### 第一个完整训练案例

3. [03_PyTorch框架_模拟线性回归.py](./03_PyTorch框架_模拟线性回归.py)

这个文件非常重要，它把很多后续都会重复出现的组件第一次串了起来：

```text
Tensor
 ↓
TensorDataset
 ↓
DataLoader
 ↓
nn.Linear
 ↓
Loss
 ↓
Optimizer
 ↓
Training Loop
```

仓库中还保留了一份英文命名版本：

- [03_PyTorch框架_模拟线性回归_en.py](./03_PyTorch框架_模拟线性回归_en.py)

### 激活函数

4. [04_激活函数_Sigmoid图解.py](./04_激活函数_Sigmoid图解.py)
5. [05_激活函数_Tanh图解.py](./05_激活函数_Tanh图解.py)
6. [06_激活函数_ReLU图解.py](./06_激活函数_ReLU图解.py)
7. [07_激活函数_Softmax图解.py](./07_激活函数_Softmax图解.py)

## 阅读时重点看什么

- 什么情况下需要 `detach()`
- 为什么训练过程需要 DataLoader
- Loss 是怎样参与反向传播的
- `optimizer.zero_grad()`、`loss.backward()`、`optimizer.step()` 的顺序
- Sigmoid / Tanh / ReLU / Softmax 各自解决什么问题

## 最重要的训练模板

```text
预测
 ↓
计算 Loss
 ↓
梯度清零
 ↓
backward
 ↓
更新参数
```

## 下一章

继续阅读 [Day 04 — Neural Network 与 Loss Function](../day04/README.md)。
