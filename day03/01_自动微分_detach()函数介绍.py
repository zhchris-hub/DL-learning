"""
案例:
    演示 detach()函数的功能, 解决 自动微分的弊端.

回顾:
    自动微分 = 求导, 即: 基于损失函数, 计算梯度.
    结合权重更新公式: w新 = w旧 - 学习率 * 梯度, 来更新权重的.

问题:
    一个张量一旦设置了 自动微分, 这个张量就不能直接转成 numpy的 ndarray对象了, 需要通过 detach()函数解决.
"""

# 导包
import torch
import numpy as np

# 1 定义张量
# 参1: 初始值, 参2: 自动微分(求导), 参3: 数据类型, 浮点型.
t1 = torch.tensor([10,20],requires_grad=True, dtype=torch.float32)
print(f't1: {t1},type: {type(t1)}')

# 2 尝试把上述张量转化为 numpy的 ndarray对象
# n1 = t1.numpy()       # 报错  
# print(f'n1:{n1},n1.type: {type(n1)}')

# 3 通过detach()函数拷贝一份张量，再进行转换
t2 = t1.detach()
print(f't2:{t2},t2.type: {type(t2)}')

# 4 测试上述的t2 和t1是否共享同一份内存   两者共享空间
t1.data[0] = 100
print(f't1: {t1},type: {type(t1)}')
print(f't2: {t2},type: {type(t2)}')
print('-' * 30)

# 查看t1 t2谁可以自动微分
print(f't1:{t1.requires_grad}')         # true
print(f't2:{t2.requires_grad}')         # false
print('-' * 30)

# 6 把 t2 转化成numpy对象
n2 = t2.numpy()
print(f'n2:{n2},n2.type: {type(n2)}')
print('-' * 30)

# 7 最终版
n3 = t1.detach().numpy()
print(f'n3:{n3},n3.type: {type(n3)}')
print('-' * 30)