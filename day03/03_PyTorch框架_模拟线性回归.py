import torch
import numpy as np
import torch.nn as nn                             # nn模块中有平方损失函数和假设函数
from torch.utils.data import TensorDataset        # 张量数据集对象
from torch.utils.data import DataLoader           # 数据加载器对象
from torch import optim                           # 优化器对象
import matplotlib.pyplot as plt                   # 导入 matplotlib 库, 用于绘制图表
from sklearn.datasets import make_regression      # 创建线性回归模拟数据集对象
import sys
sys.stdout.reconfigure(encoding='utf-8')

        # numpy对象 -> 张量tensor -> 数据集对象TensorDataset -> 数据加载器对象DataLoader

       
plt.rcParams['font.sans-serif'] = ['SimHei']  # 用来正常显示中文标签
plt.rcParams['axes.unicode_minus'] = False  # 用来正常显示负号

# 1 定义函数 创建线性回归样本数据
def create_dataset():
    # 1 创建数据集对象
    x,y,coef= make_regression(
        n_samples=100,     # 100条样本
        n_features=1,      # 1个特征
        noise=10,        # 10个噪声特征，噪声越大，样本点数越散，噪声越小，样本越集中
        coef=True,          # 是否返回系数 默认为false 返回值为 false
        bias=14.5,           # 偏置项，默认值为0，偏置项越大，样本点离原点越远，偏置项越小，样本点离原点越近
        random_state=3     # 随机种子，用于复现结果
    )

    # 2 把上述numpy对象封装成tensor对象
    x = torch.tensor(x,dtype = torch.float32)
    y = torch.tensor(y,dtype = torch.float32)

    # 3 返回结果
    return x,y,coef

# 2 模型定义函数，表示模型训练
def train(x,y,coef):
    # 1 创建数据集对象 把 tensor -> 数据集对象 -> 数据加载器
    datasets = TensorDataset(x,y)

    # 2 创建数据加载对象
    # 参1 数据集对象，参2 批次大小，参3 是否打乱数据(训练集打乱，测试集不打乱)
    dataloader = DataLoader(datasets,batch_size=16,shuffle=True)    
    # 3 定义创建初始化的线性回归模型
    # 参1 输入特征维度 参2 输出特征维度
    model = nn.Linear(1,1)
    # 4 创建损失函数对象
    criterion = nn.MSELoss()
    # 5 创建优化器对象
    # 参1 模型参数  参2 学习率
    optimizer = optim.SGD(model.parameters(),lr=0.01)
    # 6 具体的训练过程
    # 6.1 定义变量 分别表示 训练轮数 每轮的(平均)损失值 训练总损失值 训练的样本数
    epochs,loss_list,total_loss,train_samples = 100,[],0.0,0
    # 6.2 开始训练  按轮训练
    for epoch in range(epochs):        # epoch的值:0,1,2...99
        # 6.3 每轮是分批次训练的，所以从数据加载器中 获取批次数据
        for train_x,train_y in dataloader: # 7 批(16,16,16,16,16,16,4)
            # 6.4 模型预测 
            y_pred = model(train_x)
            # 6.5 计算(每批的平均)损失值
            loss = criterion(y_pred,train_y.reshape(-1,1))  # -1 自动计算转化为多少行
            # 6.6 计算总损失 和 样本(批次)计算
            total_loss += loss.item()
            train_samples += 1
            # 6.7 梯度清零 + 反向传播 + 梯度更新
            optimizer.zero_grad()
            loss.sum().backward()
            optimizer.step()
        
        # 6.8 把本轮的(平均)损失值 添加到列表中
        loss_list.append(total_loss / train_samples)
        print(f'轮数:{epoch + 1}, 平均损失值:{total_loss / train_samples}')

    # 7 打印(最终)训练结果
    print(f'{epochs}轮的平均损失值:{loss_list}')    
    print(f'模型参数，权重:{model.weight}, 偏置项:{model.bias}')
    # 8 绘制曲线
    # 100轮       每轮的平均损失值
    plt.plot(range(epochs),loss_list)
    plt.title('损失值曲线变化图')
    plt.grid()      # 绘制网格线
    plt.show()      # 显示图表

    # 9. 绘制预测值和真实值的关系.
    # 9.1 绘制样本点分布情况.
    plt.scatter(x, y)
    # 9.2 绘制训练模型的预测值.
    # x: 100个样本点的特征.
    y_pred = torch.tensor(data = [v * model.weight + model.bias for v in x])
    # 9.3 计算真实值.
    y_true = torch.tensor(data = [v * coef + 14.5 for v in x])
    # 9.4 绘制预测值 和 真实值的 折线图.
    plt.plot(x, y_pred, color='red', label='预测值')
    plt.plot(x, y_true, color='green', label='真实值')
    # 9.5 图例, 网格.
    plt.legend()
    plt.grid()
    # 9.6 显示图像.
    plt.show()

# 3 测试
if __name__ == '__main__':
    # 3.1 创建数据集
    x,y,coef = create_dataset()

    # 3.2 模型训练
    train(x,y,coef)