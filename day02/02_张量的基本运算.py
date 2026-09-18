"""
案例:
    演示张量的基本运算.

涉及到的API:
    add(), sub(), mul(), div(), neg()       -> 加减乘除, 取反, substract, multiply, divide
    add_(), sub_(), mul_(), div_(), neg_()  -> 功能同上, 只不过可以修改源数据, 类似于 Pandas部分的 inplace = True

需要你记忆的:
    1. 可以用 +, -, *, / 符号来替代 上述的 加减乘除函数.
    2. 如果是张量 和 数值运算, 则: 该数值会和张量中的每个值依次进行 对应的运算.
"""

# 导包
import torch
import numpy as np
def dm01():
    # 1.创建张量
    t1 = torch.tensor([1,2,3,4,5])
    # 2.演示加法                 
    t2 = t1.add(100)            # 不修改源数据       
    # t2 = t1.add_(100)         # 修改源数据  inplace = True
    # t1+ = 100
    # t1.add_(100)       # 效果同上
    print(f't1: {t1}')
    print(f't2: {t2}')


    # 其他函数效果同上
    t3 = t1.sub(100)
    # t3 = t1 // 2       # 整除除法
    print(f't3: {t3}')
    t4 = t1.mul(2)
    print(f't4: {t4}')
    t5 = t1.div(2)
    print(f't5: {t5}')
    t6 = t1.neg()
    print(f't6: {t6}')


if __name__ == '__main__':
    dm01()
# 其实我觉得用符号比用函数更加方便, 因为: 符号更直接, 更符合数学的思维.
# 而函数则更像是一种封装, 用于重复使用.