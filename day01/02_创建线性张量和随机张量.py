"""
案例:
    演示PyTorch中如何创建 线性 和 随机张量.

涉及到的函数:
    torch.arange() 和 torch.linspace() 创建线性张量
    torch.random.initial_seed() 和 torch.random.manual_seed() 随机种子设置
    torch.rand/randn() 创建随机浮点类型张量
    torch.randint(low, high, size=()) 创建随机整数类型张量

要掌握的函数:
    arange(), linspace(), manual_seed(), randint()
"""

# 导包
import torch
import numpy as np 
    
# 定义函数 创建线性张量
def dm01():
    # 场景1 创建指定范围的线性张量
    # 参数1：起始值  参数2：结束值  参数3：步长
    t1 = torch.arange(0,10,2)
    print(f't1: {t1} ,type: {type(t1)} ')
    print('-' * 30)

    # 场景2 创建指定范围的随机张量
    # 参数1：起始值  参数2：结束值  参数3:元素个数
    t2 = torch.linspace(1,10,5)
    print(f't2: {t2} ,type: {type(t2)} ')
    print('-' * 30)

# 定义函数 创建随机张量
def dm02():
    # step1:设置随机种子
    # torch.initial_seed()   # 默认使用当前系统的时间戳作为随机种子
    torch.manual_seed(3)     # 括号类是种子号，种子设置之后，以后创建的值都是一样的


    # step2:创建随机张量
    # 场景1：0-1之间均匀的随机张量
    t1 = torch.rand(size = (2,3))
    print(f't1: {t1} ,type: {type(t1)} ')
    print('-' * 30)

    # 场景2：符合正态分布的随机张量
    t2 = torch.randn(size=(2,3))
    print(f't2: {t2} ,type: {type(t2)} ')
    print('-' * 30)

    # 场景3：创建随机整数张量
    t3 = torch.randint(low=0, high=10, size=(3,5), dtype=torch.int32)
    print(f't3: {t3} ,type: {type(t3)} ')
    print('-' * 30)
    

# 测试函数
if __name__ == '__main__':
    # dm01()
    dm02()