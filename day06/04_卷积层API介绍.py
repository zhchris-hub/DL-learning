"""
案例:
    演示卷积层的API, 用于 提取图像的局部特征, 获取: 特征图(Feature Map)

卷积神经网络介绍:
    概述:
        全称叫: Convolutional neural network, 即: 包含卷积层的神经网络.
    组成:
        卷积层(Convolutional):
            用于提取图像的 局部特征, 结合 卷积核(每个卷积核 = 1个神经元) 实现, 处理后的结果叫: 特征图.
        池化层(Pooling):
            用于 降维, 降采样
        全连接层(Full Connected, fc, linear):
            用于 预测结果, 并输出结果的.
    特征图计算方式:
        N = (W - F + 2*P) / S   +  1
        W: 输入图像的大小
        F: 卷积核的大小
        P: 填充的大小
        S: 步长
        N: 输出图像的大小(特征图大小)
"""

# 导包
import torch
import torch.nn as nn
import matplotlib.pyplot as plt

# 1 定义函数 用于完成图像的加载 卷积 特征图可视化操作

def dm01():
    # 1 加载RGB真彩图
    img = plt.imread('D:/Project/DL_Project/day06/data/img.jpg')

    # 2 打印读取到的RGB真彩图信息
    # print(f'img: {img}')
    # print(f'img.shape: {img.shape}')

    # 3 把图像的形状从HWC -> CHW    思路: img -> 张量 -> CHW
    img2 = torch.tensor(img, dtype = torch.float32)
    img2 = img2.permute(2, 0, 1)
    # print(f'img2: {img2}')
    # print(f'img2.shape: {img2.shape}')

    # 4 因为这里只有1张图 所以我们给他增加 1 个维度 从CHW -> 1 C H W         1 张3通道的640*640的图像
    img3 = img2.unsqueeze(0)
    # print(f'img3: {img3}')
    # print(f'img3.shape: {img3.shape}')
    
    # 5 创建卷积层对象 提取特征图
    # 参1: 输入图像通道数  参2: 输出图像的通道数（几个特征图） 参3: 卷积核大小  参4: 步长  参5: 填充的大小P
    conv = nn.Conv2d(3 , 4 , 3 , 2 , 0)

    # 6 具体的卷积计算
    conv_img = conv(img3)

    # 7 打印卷积后的结果
    print(f'conv_img: {conv_img}')
    print(f'conv_img.shape: {conv_img.shape}')

    # 8 查看提取到的四个特征图
    img4 = conv_img[0]          # (4, 319, 319) -> CHW

    # 9 把上述图转化成 HWC
    img5 = img4.permute(1, 2, 0)     # (319, 319, 4) -> HWC
    # print(f'img5: {img5}')
    # print(f'img5.shape: {img5.shape}')

    # 10 可视化第一个通道的特征图
    feature1 = img5[:, :, 1].detach().numpy()           # 第0通道(即: 第1通道的)  (319, 319)像素图
    plt.imshow(feature1)
    plt.axis('off')
    plt.show()



# 2 测试
if __name__ == '__main__':
    dm01()