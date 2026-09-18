"""
案例:
    演示神经网络搭建流程.

深度学习案例的4个步骤:
    1. 准备数据.
    2. 搭建神经网络
    3. 模型训练
    4. 模型测试

神经网络搭建流程:
    1. 定义一个类, 继承: nn.Module
    2. 在__init__()方法中, 搭建神经网络.
    3. 在 forward()方法中,完成: 前向传播.
"""

# 导包
import torch 
import torch.nn as nn       # nn 神经网络
from torchsummary import summary     # 计算模型参数，summary 查看模型结构
import sys
sys.stdout.reconfigure(encoding='utf-8')

# 1 todo: 1 搭建神经网络 即：自定义类继承：nn.Module
class ModuleDemo(nn.Module):
    # todo: 1.1 在init魔法方法中完成初始化: 父类成员，即神经网络搭建
    def __init__(self):
        # 1.1 初始化父类成员
        super().__init__()
        # 1.2 初始化神经网络 -> 隐藏层 + 输出层
        # 隐藏层1 输入特征 3 输出特征 3 激活函数 
        self.linear1 = nn.Linear(3, 3)
        # 隐藏层2 输入特征 3 输出特征 2 激活函数
        self.linear2 = nn.Linear(3, 2)
        # 输出层 输入特征 2 输出特征 2 激活函数 sigmoid
        self.output = nn.Linear(2, 2)

        # 1.3 对隐藏层进行参数初始化
        # 1.3.1 隐藏层1
        nn.init.xavier_normal_(self.linear1.weight)
        nn.init.zeros_(self.linear1.bias)

        # 1.3.2 隐藏层2
        nn.init.kaiming_normal_(self.linear2.weight)
        nn.init.zeros_(self.linear2.bias)

    # todo: 1.2 定义前向传播方法:输入层 -> 隐藏层1 -> 隐藏层2 -> 输出层
    def forward(self , x):
        # 分解版本
        # 1.1 第一层 隐藏层计算: 加权求和 -> 激活函数 
        # x = self.linear1(x)
        # x = torch.sigmoid(x)
        # # 1.1 第二层 隐藏层计算: 加权求和 -> 激活函数 
        # x = self.linear2(x)
        # x = torch.ReLU(x)
        # x = self.output(x)
        # x = torch.softmax(x)

        # 合并版本
        # 1.1 第一层 隐藏层计算: 加权求和 -> 激活函数 
        x = torch.sigmoid(self.linear1(x))
        # 1.1 第二层 隐藏层计算: 加权求和 -> 激活函数 
        x = torch.relu(self.linear2(x))
        # 1.3 输出层 输出层计算: 加权求和 -> 激活函数 
        # dim = -1  表示按行计算 一条样本一条样本的处理
        x = torch.softmax(self.output(x) , dim=-1)

        # 1.4 返回输出层结果  (预测值)
        return x

# todo: 2 模型训练
def train():
    # 1 创建模型对象
    my_model = ModuleDemo()
    print(my_model)
    
    # 2 创建数据集对象样本 随机生成
    data = torch.randn(size = (5,3),requires_grad=True)
    print(f'data: {data}')
    print(f'data.shape: {data.shape}')  
    print(f'data.requires_grad: {data.requires_grad}')

    # 3 调用神经网络模型。进行模型训练
    # 最终结果为 5 行 2 列              行数代表样本数 列数代表特征数
    output = my_model(data)         # 底层自动调用了 forward() 方法进行前向传播
    print(f'output: {output}')
    print(f'output.shape: {output.shape}')
    print(f'output.requires_grad: {output.requires_grad}')

    # 4 打印计算和查看模型参数
    print('===========================计算模型参数=============================')
    # summary函数:计算模型参数
    # 参1 神经网络模型对象 参2 输入数据维度5行3列
    summary(my_model, input_size = (5,3))

    print('===========================打印模型参数=============================')
    for name , param in my_model.named_parameters():
        print(f'{name}: {param}')
    
if __name__ == '__main__':
    train()