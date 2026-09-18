"""
案例:
    演示张量的拼接操作.

涉及到的API:
    cat()     不改变维度数, 拼接张量. 除了拼接的那个维度外, 其它维度数必须保持一致.
    stack()   会改变维度数, 拼接张量. 所有的维度都必须保持一致.
"""

# 导包
import torch

# 设置随机种子
torch.manual_seed(24)

def dm01():
    # 1 创建两个张量
    t1 = torch.randint(1,10,(2,3))
    print(f't1: {t1}')
    t2 = torch.randint(1,10,(2,3))
    print(f't2: {t2}')
    print(f'{'-' * 30}')

    # 2 演示张量的拼接
    # 思路1：cat() 拼接张量
    t3 = torch.cat([t1,t2],dim=0)               # (2, 3) + (2, 3) = (4, 3)
    print(f't3: {t3}',f't3.shape: {t3.shape}')
    print(f'{'-' * 30}')

    t4 = torch.cat([t1,t2],dim=1)               # (2, 3) + (2, 3) = (2, 6)
    print(f't4: {t4}',f't4.shape: {t4.shape}')
    print(f'{'-' * 30}')

    t5 = torch.cat([t1,t2],dim=-1)               # (2, 3) + (2, 3) = (2, 6) 效果同上
    print(f't5: {t5}',f't5.shape: {t5.shape}')
    print(f'{'-' * 30}')

    # t6 = torch.cat([t1,t2],dim=2)              # 越界 报错 cat拼接不会改变维度数
    # print(f't6: {t6}',f't6.shape: {t6.shape}')
    # print(f'{'-' * 30}')

    # 思路2：stack() 拼接张量   可以是新维度，但是无论是哪一个维度，两个张量维度必须保持一致
    t7 = torch.stack([t1,t2],dim=0)               # (2, 3) + (2, 3) = (2, 2, 3)
    print(f't7: {t7}',f't7.shape: {t7.shape}')
    print(f'{'-' * 30}')
    
    t8 = torch.stack([t1,t2],dim=1)               # (2, 3) + (2, 3) = (2, 2, 3)
    print(f't8: {t8}',f't8.shape: {t8.shape}')
    print(f'{'-' * 30}')

    t9 = torch.stack([t1,t2],dim=2)               # (2, 3) + (2, 3) = (2, 3, 2)
    print(f't9: {t9}',f't9.shape: {t9.shape}')
    print(f'{'-' * 30}')

if __name__ == '__main__':
    dm01()