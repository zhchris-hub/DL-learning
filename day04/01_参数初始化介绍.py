"""
案例:
    演示参数初始化的 7 种方式.

参数初始化的目的:
    1. 防止梯度消失 或者 梯度爆炸.
    2. 提高收敛速度.
    3. 打破对称性.

参数初始化的方式:
    无法打破对称性的:
        全0, 全1, 固定值
    可以打破对称性的:
        随机初始化, 正态分布初始化, kaiming初始化, xavier初始化

总结:
    1. 记忆 kaiming初始化, xavier初始化, 全0初始化.
    2. 关于初始化的选择上:
        激活函数ReLU及其系列: 优先用 kaiming
        激活函数非ReLU: 优先用 xavier
        如果是浅层网络: 可以考虑使用 随机初始化
"""

# 导包
import torch
import torch.nn as nn       # nn 神经网络

# 1 均匀分布随机初始化
def dm01():
    # 1 创建 1 个线性层 输入维度5 输出维度3
    linear = nn.Linear(5, 3)
    # 2 对权重(W)进行随机初始化，从0-1均匀分布产生参数
    nn.init.uniform_(linear.weight)
    # 3 对偏执进行初始化 从0-1均匀分布产生偏置
    nn.init.uniform_(linear.bias)
    # 4 打印生成结果
    print(linear.weight.data)
    print(linear.bias.data)

# 2 固定初始值
def dm02():
    # 1 创建 1 个线性层 输入维度5 输出维度3
    linear = nn.Linear(5, 3)
    # 2 对权重(W)进行固定初始化，初始值为3
    nn.init.constant_(linear.weight, 3)
    # 3 对偏执进行初始化 固定初始值为 3
    nn.init.constant_(linear.bias, 3)
    # 4 打印生成结果
    print(linear.weight.data)
    print(linear.bias.data)
    
# 3 全0初始值
def dm03():
    # 1 创建 1 个线性层 输入维度5 输出维度3
    linear = nn.Linear(5, 3)
    # 2 对权重(W)进行固定初始化，初始值为0
    nn.init.zeros_(linear.weight)
    # 3 对偏执进行初始化 固定初始值为0
    nn.init.zeros_(linear.bias)
    # 4 打印生成结果
    print(linear.weight.data)
    print(linear.bias.data)
    

# 全1初始值
def dm04():
    # 1 创建 1 个线性层 输入维度5 输出维度3
    linear = nn.Linear(5, 3)
    # 2 对权重(W)进行固定初始化，初始值为1
    nn.init.ones_(linear.weight)
    # 3 对偏执进行初始化 固定初始值为1
    nn.init.ones_(linear.bias)
    # 4 打印生成结果
    print(linear.weight.data)
    print(linear.bias.data)

# 正态分布随机初始化
def dm05():
    # 1 创建 1 个线性层 输入维度5 输出维度3
    linear = nn.Linear(5, 3)
    # 2 对权重(W)进行随机初始化，从0-1正态分布产生参数
    nn.init.normal_(linear.weight)
    # 3 对偏执进行初始化 从0-1正态分布产生偏置
    nn.init.normal_(linear.bias)
    # 4 打印生成结果
    print(linear.weight.data)
    print(linear.bias.data)
    
# 6. kaiming 初始化
def dm06():
    # 1 创建 1 个线性层 输入维度5 输出维度3
    linear = nn.Linear(5, 3)
    # 2 对权重(W)进行kaiming初始化，从0-1正态分布产生参数
    # nn.init.kaiming_normal_(linear.weight)
    nn.init.kaiming_uniform_(linear.weight)

    # 4 打印生成结果
    print(linear.weight.data)


# 7. xavier 初始化
def dm07():
    # 1 创建 1 个线性层 输入维度5 输出维度3
    linear = nn.Linear(5, 3)
    # 2 对权重(W)进行xavier初始化，从0-1正态分布产生参数
    # nn.init.xavier_normal_(linear.weight)
    nn.init.xavier_uniform_(linear.weight)

    # 4 打印生成结果
    print(linear.weight.data)

    

# 测试
if __name__ == '__main__':
    # dm01()            # 均匀分布
    # dm02()              # 固定初始值
    # dm03()              # 全0初始值
    # dm04()              # 全1初始值
    # dm05()              # 正态分布随机初始化
    # dm06()              # kaiming 初始化
    dm07()              # xavier 初始化