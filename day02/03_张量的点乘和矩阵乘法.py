"""
案例:
    演示张量的点乘 和 矩阵乘法操作.

点乘:
    要求: 两个张量的维度保持一致, 对应元素直接做 乘法操作.
    API:
        t1 * t2
        t1.mul(t2)          # multiply: 乘法

矩阵乘法:
    要求: 两个张量, 第一个张量 的列数, 等于 第二个张量 的行数(A列 = B行)
    结果: A行B列
    API:
        t1 @ t2
        t1.matmul(t2)
        t1.dot(t2)          扩展: 只针对于一维张量有效.
"""
# 导包
import torch
import numpy as np

# 1 定义函数 点乘
def dm01():
    # 1.创建张量 2行3类
    t1 = torch.tensor([[1,2,3],[4,5,6]])
    print(f't1: {t1}')
    print('-' * 30)
    # 2.创建张量 2行3列
    t2 = torch.tensor([[1,2,3],[4,5,6]])
    print(f't2: {t2}')
    print('-' * 30)
    # 3.点乘
    t3 = t1 * t2
    print(f't3: {t3}')
    print('-' * 30)
    # 4.点乘
    t4 = t1.mul(t2)
    print(f't4: {t4}')
    print('-' * 30)
    
# 2 定义函数 矩阵乘法 条件：A 列 = B 行   结果：A 行 B 列
def dm02():
    # 1.创建张量 2行3列
    t5 = torch.tensor([[1,2,3],[4,5,6]])
    print(f't5: {t5}')
    print('-' * 30)
    # 2.创建张量 3行3列
    t6 = torch.tensor([[1,2,3],[4,5,6],[7,8,9]])
    print(f't6: {t6}')
    print('-' * 30)
    # 3.矩阵乘法
    t7 = t5 @ t6
    print(f't7: {t7}')
    print('-' * 30)
    # 4.矩阵乘法
    t8 = t5.matmul(t6)
    print(f't8: {t8}')
    print('-' * 30)
def dm03():
    # 1.测试函数dot
    t1 = torch.tensor([1,2,3])
    t2 = torch.tensor([4,5,6])
    t3 = t1.dot(t2)
    t4 = torch.dot(t1,t2)
    print(f't3: {t3}')
    print(f't4: {t4}')
    print('-' * 30)



if __name__ == '__main__':
    # dm01()
    # dm02()
    dm03()