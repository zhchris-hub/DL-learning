"""
案例:
    演示张量常用的运算函数.
涉及到的 API(函数) 如下:
    sum(), max(), min(), mean()                     -> 都有 dim 参数, 0表示列, 1表示行
    pow(), sqrt(), exp(), log(), log2(), log10()    -> 没有dim参数
掌握的函数:
    sum(), max(), min(), mean(), pow()
"""
# 导包
import torch
import numpy as np

def dm01():
    # 1.定义张量 记录初值
    t1 = torch.tensor(
        [[1,2,3],
        [4,5,6]]
    )
    t1 = t1.type(torch.float32)
    print(f't1: {t1}')
    print('-' * 30)

    # 2.演示有dim参数的函数
    # sum 不加dim参数, 则对所有元素求和
    print(f't1.sum(): {t1.sum()}')
    print(f't1.sum(dim=0): {t1.sum(dim=0)}')   # 列求和
    print(f't1.sum(dim=1): {t1.sum(dim=1)}')   # 行求和
    print('-' * 30)


    # max 不加dim参数, 则对所有元素求最大值
    print(f't1.max(): {t1.max()}')
    print(f't1.max(dim=0): {t1.max(dim=0)}')   # 列求最大值
    print(f't1.max(dim=1): {t1.max(dim=1)}')   # 行求最大值
    print('-' * 30)


    # min 不加dim参数, 则对所有元素求最小值
    print(f't1.min(): {t1.min()}')
    print(f't1.min(dim=0): {t1.min(dim=0)}')   # 列求最小值
    print(f't1.min(dim=1): {t1.min(dim=1)}')   # 行求最小值
    print('-' * 30)


    # mean 不加dim参数, 则对所有元素求平均值
    print(f't1.mean(): {t1.mean()}')
    print(f't1.mean(dim=0): {t1.mean(dim=0)}')   # 列求平均值
    print(f't1.mean(dim=1): {t1.mean(dim=1)}')   # 行求平均值
    print('-' * 30)




    # 3.演示没有dim参数的函数
    # pow 不加dim参数, 则对所有元素求平方
    print(f't1.pow(2): {t1.pow(2)}')   # 按元素求平方 每个数的平方
    print(f't1 ** 2: {t1 ** 2}')   # 按元素求平方
    print(f't1.pow(0.5): {t1.pow(0.5)}')   # 按元素求平方根
    print('-' * 30)

    # sqrt 不加dim参数, 则对所有元素求平方根
    print(f't1.sqrt(): {t1.sqrt()}')
    print('-' * 30)

    # exp 不加dim参数, 则对所有元素求指数
    print(f't1.exp(): {t1.exp()}')
    print('-' * 30)

    # log 不加dim参数, 则对所有元素求对数
    print(f't1.log(): {t1.log()}')
    print(f't1.log10(): {t1.log10()}')
    print(f't1.log2(): {t1.log2()}')
    print('-' * 30)



if __name__ == '__main__':
    dm01()