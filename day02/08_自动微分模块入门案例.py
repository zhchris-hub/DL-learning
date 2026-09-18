"""
案例:
    演示自动微分模块, 具体如何求导.

回顾:
    权重更新公式:
        W新 = W旧 - 学习率 * 梯度

        梯度 = 损失函数的导数

    关于损失函数的导数, 无需我们手动计算, 因为非常常用, 所以 PyTorch模块内置有 自动微分模块, 专门实现针对于 不同的损失函数求导,
    从而实现 结合 反向传播, 更新 权重参数w 和 偏置参数b

细节:
    只有标量张量才能求导, 且大多数底层操作的都是 浮点型, 记得转型.
"""
# 导包
import torch
import numpy as np


# 1 定义变量，记录：初始权重w(旧)
# 参1：初始值，参2：是否需要求导，参3：数据类型
w = torch.tensor(10, requires_grad=True, dtype=torch.float32)

# 2 定义loss变量，表示损失函数
loss = 2 * w ** 2       # loss = 2w**2 求导 -> 4w

# 3 打印梯度函数类型(了解)
print(f'梯度函数类型: {loss.grad_fn}')
print(loss)

# 4 计算梯度 梯度 = 损失函数的导数，计算完毕后，会记录到w.grad属性中
# loss.backward()           # 这里因为loss是一个标量, 所以直接调用backward()方法, 就可以得到w的梯度
loss.sum().backward()     # 保证最后的loss是标量

# 5 代入权重更新公式：W新 = W旧 - 学习率 * 梯度
w.data = w.data - 0.01 * w.grad

# 6 打印最终的结果
print(f'更新后的结果: {w}')         # 9.6
