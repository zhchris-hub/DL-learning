"""
案例:
    演示如何创建全0, 全1, 指定值的张量.

涉及到的函数如下:
    torch.ones 和 torch.ones_like 创建全1张量
    torch.zeros 和 torch.zeros_like 创建全0张量
    torch.full 和 torch.full_like 创建全为指定值张量

需要你掌握的函数:
    zeros(), full()
"""
# 导包
import torch
import numpy as np

def dm01():
    # 场景1：torch.ones() 和 torch.ones_like() 创建全1 张量
    t1 = torch.ones(2,3)    # 创建2行3列的全一张量
    print (f't1: {t1} ,type: {type(t1)} ')
    print('-' * 30)

    # t2:3行2列的张量
    t2 = torch.tensor([[1,2],[3,4],[5,6]])    # 创建3行2列的全一张量
    print (f't2: {t2} ,type: {type(t2)} ')
    print('-' * 30)

    # t3 -> 基于t2创建的全1张量
    t3 = torch.ones_like(t2)            # 3行2列的全1张量
    print (f't3: {t3} ,type: {type(t3)} ')
    print('-' * 30)


    # 场景2：torch.zeros() 和 torch.zeros_like() 创建全0 张量
    print('*' * 30)
    t4 = torch.zeros(2,3)    # 创建2行3列的全0张量
    print (f't4: {t4} ,type: {type(t4)} ')
    print('-' * 30)

    # t5:3行2列的张量
    t5 = torch.tensor([[1,2],[3,4],[5,6]])    # 创建3行2列的张量
    print (f't5: {t5} ,type: {type(t5)} ')
    print('-' * 30)

    # t6 -> 基于t5创建的全0张量
    t6 = torch.zeros_like(t5)            # 3行2列的全0张量
    print (f't6: {t6} ,type: {type(t6)} ')
    print('-' * 30)
    

    # 场景3：torch.full() 和 torch.full_like() 创建全为指定值张量
    print('*' * 30)
    t7 = torch.full(size = (2,3), fill_value = 255)    # 创建2行3列的全为指定值张量
    print (f't7: {t7} ,type: {type(t7)} ')
    print('-' * 30)

    # t8:3行2列的张量
    t8 = torch.tensor([[1,2],[3,4],[5,6]])    # 创建3行2列的张量
    print (f't8: {t8} ,type: {type(t8)} ')
    print('-' * 30)

    # t9 -> 基于t8创建的全为指定值张量
    t9 = torch.full_like(t8, fill_value = 255)            # 3行2列的全为指定值张量
    print (f't9: {t9} ,type: {type(t9)} ')
    print('-' * 30) 



if __name__ == '__main__':
    dm01()
    
