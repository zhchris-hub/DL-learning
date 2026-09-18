# Day 07 — CNN 综合案例、Embedding 与 RNN

## 本章定位

这一章是当前仓库内容最综合的一章：

- 用 CNN 完成 CIFAR-10 图像分类
- 从 CV 转向序列数据
- 学习 Embedding
- 学习 RNN
- 完成一个简单的中文文本生成案例

## 建议阅读顺序

### CNN 综合案例

1. [01_CNN案例_图像分类.py](./01_CNN案例_图像分类.py)

使用 CIFAR-10：

```text
CIFAR-10
  ↓
DataLoader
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
Linear
  ↓
10-class Prediction
```

### 从神经网络进入 NLP

2. [02_词嵌入层演示.py](./02_词嵌入层演示.py)

主线：

```text
Word / Token
 ↓
Index
 ↓
Embedding
 ↓
Dense Vector
```

### RNN

3. [03_RNN层简介.py](./03_RNN层简介.py)

重点理解：

```text
当前输入 + 上一时刻 Hidden State
              ↓
          当前状态
```

### RNN 文本生成

4. [04_RNN案例_AI歌词生成器.py](./04_RNN案例_AI歌词生成器.py)

完整流程：

```text
文本语料
 ↓
Jieba 分词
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
预测下一个词
```

数据位于：

- `data/jaychou_lyrics.txt`
- `data/cifar-10-batches-py/`

## 阅读时重点看什么

### CNN

- 卷积 + 池化 + 全连接如何组合成分类网络
- 训练集与测试集怎么处理
- `model.train()` / `model.eval()`

### Embedding / RNN

- 为什么词不能直接输入神经网络
- Vocabulary 与 Token ID 的作用
- Embedding 层做了什么
- RNN 的 hidden state 是什么
- 为什么文本生成可以转换成“预测下一个 token”

## 后续学习方向

从这里继续往 NLP 前进：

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
 ↓
BERT / GPT
```

返回 [仓库主页](../README.md) 或查看 [快速复习指南](../REVIEW_GUIDE.md)。
