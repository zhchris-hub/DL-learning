# Day 06 — ANN 优化与 CNN 基础

## 本章定位

这一章一边继续优化 ANN 案例，一边正式进入计算机视觉中的 **CNN（卷积神经网络）**。

## 建议阅读顺序

1. [02_ANN案例_手机价格分类案例_优化版.py](./02_ANN案例_手机价格分类案例_优化版.py)  
   对前一天 ANN 案例进一步优化。

2. [03_绘制图像.py](./03_绘制图像.py)  
   熟悉图像数据的读取与展示。

3. [04_卷积层API介绍.py](./04_卷积层API介绍.py)  
   CNN 核心：`nn.Conv2d` 与 Feature Map。

4. [05_池化层API介绍.py](./05_池化层API介绍.py)  
   最大池化、平均池化与降采样。

## CNN 的基本结构

```text
Image
 ↓
Convolution
 ↓
Feature Map
 ↓
Activation
 ↓
Pooling
 ↓
...
 ↓
Flatten
 ↓
Fully Connected
 ↓
Prediction
```

## 卷积层阅读重点

卷积输出尺寸：

```text
N = (W - F + 2P) / S + 1
```

重点重新认识：

- Channel
- Kernel / Filter
- Stride
- Padding
- Feature Map
- `N, C, H, W`

## 池化层阅读重点

- Max Pooling
- Average Pooling
- 池化通常改变 H/W，不改变通道数 C

## 注意

本章部分图像代码仍使用本机绝对路径，例如 `D:/Project/DL_Project/...`。在其他目录运行时需要自行调整。

## 下一章

继续阅读 [Day 07 — CNN 综合案例与 RNN](../day07/README.md)。
