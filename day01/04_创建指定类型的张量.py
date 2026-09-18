"""
案例:
    创建指定类型的张量.

涉及到的函数:
    type(torch支持的数据类型)
    half()/double()/float()/short()/int()/long()

你要掌握的函数:
    type()
"""

# 导包
import torch
import numpy as np

def dm01():
    
    # 场景1 直接创建指定类型的张量
    t1 = torch.tensor([1,2,3,4,5], dtype = torch.float)  # 默认是float 32
    print(f't1: {t1} ,(元素)类型: {t1.dtype}, (张量)类型: {type(t1)} ')
    print('-' * 30)

    # 场景2 创建好张量之后再转类型
    # 思路1 type()函数，推荐掌握
    t2 = t1.type(torch.float64)
    print(f't2: {t2} ,(元素)类型: {t2.dtype}, (张量)类型: {type(t2)} ')
    print('-' * 30)

    # 思路2: half()/double()/float()/short()/int()/long()
    print(t1.half())                    # float16
    print(t1.double())                  # float64
    print(t1.float())                   # float32  (默认)
    print(t1.short())                   # int16
    print(t1.int())                     # int32
    print(t1.long())                    # int64  (默认)

if __name__ == '__main__':
    dm01()