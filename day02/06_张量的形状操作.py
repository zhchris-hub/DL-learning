"""
案例:
    演示张量的形状操作.

涉及到的API:
    reshape():      在不改变张量内容的前提下, 对其形状做改变.
    unsqueeze()     在指定的轴上增加一个(1)维度, 等价于: 升维.
    squeeze()       删除所有为1的维度, 等价于: 降维.
    transpose()     一次只能交换2个维度.
    permute()       一次可以同时交换多个维度.
    view()          只能修改连续的张量的形状,  连续张量 = 内存中存储顺序 和 在张量中显示的顺序相同.
    contiguous()    把不连续的张量 -> 连续的张量, 即: 基于张量中显示的顺序, 修改内存中的存储顺序.
    is_contiguous() 判断张量是否是连续的.

需要你掌握的函数:
    reshape(), unsqueeze(), permute(), view()
"""

# 导包
import torch
import numpy as np
torch.manual_seed(24)
# 1 定义函数 演示：reshape()函数 
def dm01():
    # 1 定义一个2行3列的张量
    t1 = torch.randint(1,10,(2,3))
    print(f't1: {t1}, t1.shape: {t1.shape}, row: {t1.shape[0]}, columns: {t1.shape[1]}')
    # 2 通过reshape函数把 t1 -> 3行2列 1行6列 6行1列 的张量
    t2 = t1.reshape(3,2)
    print(f't2: {t2}, t2.shape: {t2.shape}, row: {t2.shape[0]}, columns: {t2.shape[1]}')

    t3 = t1.reshape(1,6)
    print(f't3: {t3}, t3.shape: {t3.shape}, row: {t3.shape[0]}, columns: {t3.shape[1]}')

    t4 = t1.reshape(6,1)
    print(f't4: {t4}, t4.shape: {t4.shape}, row: {t4.shape[0]}, columns: {t4.shape[1]}')

    # t5 = t1.reshape(2,5)       # 报错，转之前只有2 * 3 6个元素，要转成2*5 10个元素  不够，报错
    # print(f't5: {t5}, t5.shape: {t5.shape}, row: {t5.shape[0]}, columns: {t5.shape[1]}')

    # t6 = t1.reshape(3,1)       # 报错，少了也不行
    # print(f't6: {t6}, t6.shape: {t6.shape}, row: {t6.shape[0]}, columns: {t6.shape[1]}')
# 2 定义函数 演示：unsqueeze()和squeeze()函数
def dm02():
    # 1 定义2行3列的张量
    t1 = torch.randint(1,10,(2,3))
    print(f't1: {t1}, t1.shape: {t1.shape}')
    # 2 在0维上 添加一个维度
    t2 = t1.unsqueeze(0)
    print(f't2: {t2}, t2.shape: {t2.shape}')
    # 3 在 1 维上添加一个维度
    t3 = t1.unsqueeze(1)
    print(f't3: {t3}, t3.shape: {t3.shape}')
    # 4 在 2 维上添加一个维度
    t4 = t1.unsqueeze(2)
    print(f't4: {t4}, t4.shape: {t4.shape}')
    # 5 在 3 维上添加一个维度
    # t5 = t1.unsqueeze(3)   # 越界
    # print(f't5: {t5}, t5.shape: {t5.shape}')
    
    # 6 删除所有为 1 的维度
    t6 = torch.randint(1,10,(2,1,3,1,1))
    print(f't6: {t6}, t6.shape: {t6.shape}')    # (2, 1, 3, 1, 1)
    t7 = t6.squeeze()
    print(f't7: {t7}, t7.shape: {t7.shape}')    # (2, 3)
    # 原始 (  2 , 3  ) 
    # 可以在 2 之前 添加一个维度 
    # 可以在 2 3 之间添加，
    # 也可以紧接着3添加维度，
    # 不能跨越3之后1位再添加维度

# 3 定义函数 演示：transpose()函数
def dm03():
    # 1 定义张量
    t1 = torch.randint(1,10,(2,3,4))
    print(f't1: {t1}, t1.shape: {t1.shape}')
    print(f'{'-' * 30}')
    # 2 改变维度从(2,3,4) -> (4,3,2)    
    t2 = t1.transpose(0,2)
    # t2 = t1.transpose(0,-1)         # 效果同上
    print(f't1: {t1}, t1.shape: {t1.shape}')
    print(f't2: {t2}, t2.shape: {t2.shape}')

    # 3 改变维度从(2,3,4)->(4,2,3)
    t3 = t1.permute(2,0,1)
    print(f't3: {t3}, t3.shape: {t3.shape}')
# 4. 定义函数, 演示: view()函数, contiguous()函数, is_contiguous()函数.
def dm04():
    # 思路 ： 演示：view()无法转不连续的张量的形状,可以通过is_contiguous()判断是否连续, 也可以通过contiguous() 把不连续的张量->连续的张量
    # 1 定义张量
    t1 = torch.randint(1,10,(2,3))
    
    # 2 判断张量是否连续 即 张量中的顺序和存储中的顺序是否连续
    print(f't1.is_contiguous(): {t1.is_contiguous()}')

    # 3 通过view() 修改上述张量的形状   从(2,3)->(3,2)
    t2 = t1.view(3,2)
    print(f't1: {t1}, t1.shape: {t1.shape}')
    print(f't2: {t2}, t2.shape: {t2.shape}')
    print(f't2.is_contiguous(): {t2.is_contiguous()}')
    print(f'{'-' * 30}')

    # 4 通过 transpose()交换维度 -> 交换之后，不连续了
    t3 = t1.transpose(0,1)
    print(f't3: {t3}, t3.shape: {t3.shape}')
    print(f't3.is_contiguous(): {t3.is_contiguous()}')      # False

    # 5 尝试把 t3 (3,2) -> (2,3)
    # t4 = t3.view(2,3)               # t3 不连续 view()转不了
    # print(f't4: {t4}, t4.shape: {t4.shape}')
    # print(f't4.is_contiguous(): {t4.is_contiguous()}')      # True
    # print(f'{'-' * 30}')

    # 6 可以通过 contiguous() 把 t3 不连续的张量 -> 连续的张量  再view() -> (2,3)
    t5 = t3.contiguous().view(2,3)
    print(f't5: {t5}, t5.shape: {t5.shape}')
    print(f't5.is_contiguous(): {t5.is_contiguous()}')      # True
    print(f'{'-' * 30}')

if __name__ == '__main__':
    # dm01()
    # dm02()
    # dm03()
    dm04()
