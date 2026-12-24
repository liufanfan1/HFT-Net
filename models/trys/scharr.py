import math
import torch
import torch.nn as nn
from typing import List
from torch import Tensor
import os
import copy
from mmcv.cnn import build_norm_layer
from math import log
import numpy
# import matplotlib.pyplot as plt

# 功能：Scharr边缘检测模块
class Scharr(nn.Module):
    def __init__(self, channel, norm_layer, act_layer):
        super(Scharr, self).__init__()
        # 1. 定义四个方向的Scharr滤波器
        # 垂直方向
        scharr_x = torch.tensor([[-3., 0., 3.],
                                 [-10., 0., 10.],
                                 [-3., 0., 3.]], dtype=torch.float32)
        # 横轴方向
        scharr_y = torch.tensor([[-3., -10., -3.],
                                 [ 0.,   0.,  0.],
                                 [ 3.,  10.,  3.]], dtype=torch.float32)

        # 45°方向（X和Y的组合）
        scharr_45 = (scharr_x + scharr_y) / torch.sqrt(torch.tensor(2.))
        # 135°方向（X和-Y组合）
        scharr_135 = (scharr_x - scharr_y) / torch.sqrt(torch.tensor(2.))

        # 2. 定义四个方向的深度卷积
        self.conv_x = nn.Conv2d(channel, channel, kernel_size=3, padding=1,
                                groups=channel, bias=False)
        self.conv_y = nn.Conv2d(channel, channel, kernel_size=3, padding=1,
                                groups=channel, bias=False)
        self.conv_45 = nn.Conv2d(channel, channel, kernel_size=3, padding=1,
                                 groups=channel, bias=False)
        self.conv_135 = nn.Conv2d(channel, channel, kernel_size=3, padding=1,
                                  groups=channel, bias=False)

        # 3. 权重初始化
        self.conv_x.weight.data = scharr_x.unsqueeze(0).unsqueeze(0).repeat(channel,1,1,1) * 0.1
        self.conv_y.weight.data = scharr_y.unsqueeze(0).unsqueeze(0).repeat(channel,1,1,1) * 0.1
        self.conv_45.weight.data = scharr_45.unsqueeze(0).unsqueeze(0).repeat(channel,1,1,1) * 0.1
        self.conv_135.weight.data = scharr_135.unsqueeze(0).unsqueeze(0).repeat(channel,1,1,1) * 0.1

        # 权重可训练
        for conv in [self.conv_x, self.conv_y, self.conv_45, self.conv_135]:
            conv.weight.requires_grad = True

        # 4. 归一化、激活和额外卷积
        self.norm = nn.InstanceNorm2d(channel)
        self.act = act_layer()
        self.conv_extra = Conv_Extra(channel, norm_layer, act_layer)
        self.stabilizer = GradientStabilizer(channel)

    def forward(self, x):
        # 输入稳定化
        x = torch.clamp(x, -20, 20)

        # 计算四个方向边缘特征
        edge_x = self.conv_x(x) * 0.5
        edge_y = self.conv_y(x) * 0.5
        edge_45 = self.conv_45(x) * 0.5
        edge_135 = self.conv_135(x) * 0.5

        # 融合四方向梯度幅值
        scharr_edge = torch.sqrt(
            edge_x.square() + edge_y.square() + edge_45.square() + edge_135.square() + 1e-6
        )

        # 梯度稳定
        scharr_edge = self.stabilizer(scharr_edge)

        # 归一化 + 激活
        scharr_edge = self.act(self.norm(scharr_edge))

        # 残差连接 + 额外卷积
        out = self.conv_extra(x + scharr_edge * 0.3)

        return out
    
# 功能：额外卷积特征提取模块
class Conv_Extra(nn.Module):
    def __init__(self, channel, norm_layer, act_layer):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channel, 64, 1),
            build_norm_layer(norm_layer, 64)[1],
            act_layer(),
            
            # 添加梯度稳定层
            GradientStabilizer(64),
            
            nn.Conv2d(64, 64, 3, stride=1, padding=1, dilation=1, bias=False),
            build_norm_layer(norm_layer, 64)[1],
            act_layer(),
            
            # 添加梯度稳定层
            GradientStabilizer(64),
            
            nn.Conv2d(64, channel, 1),
            build_norm_layer(norm_layer, channel)[1]
        )
        
    def forward(self, x):
        # 添加输入范围限制
        x = torch.clamp(x, -10, 10)
        return self.block(x)

class GradientStabilizer(nn.Module):
    """防止梯度爆炸的稳定层"""
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.BatchNorm2d(channels)
        
    def forward(self, x):
        # 限制输入范围
        x = torch.clamp(x, -20, 20)
        
        # 归一化处理
        x = self.norm(x)
        
        # 限制输出范围
        return torch.clamp(x, -10, 10)


def main():
    """测试Scharr类的输入输出
    
    输入：
        - 输入张量x: 形状为(batch_size, channels, height, width)的4D张量
        - channel: 输入通道数
        - norm_layer: 归一化层类型
        - act_layer: 激活函数类型
    
    输出：
        - 输出张量: 形状与输入相同的4D张量，包含边缘增强后的特征
    """
    print("=== Scharr边缘检测模块测试 ===")
    print()
    
    # 设置参数
    batch_size = 2
    channels = 3  # RGB图像
    height = 64
    width = 64
    
    print(f"输入参数：")
    print(f"  batch_size: {batch_size}")
    print(f"  channels: {channels}")
    print(f"  height: {height}")
    print(f"  width: {width}")
    print()
    
    # 创建测试输入数据
    # 输入形状: (batch_size, channels, height, width)
    input_tensor = torch.randn(batch_size, channels, height, width)
    print(f"输入张量形状: {input_tensor.shape}")
    print(f"输入张量数据类型: {input_tensor.dtype}")
    print(f"输入张量值范围: [{input_tensor.min():.4f}, {input_tensor.max():.4f}]")
    print()
    
    # 初始化Scharr模型
    norm_layer = dict(type='BN')  # 批归一化
    act_layer = nn.ReLU  # ReLU激活函数
    
    scharr_model = Scharr(channel=channels, norm_layer=norm_layer, act_layer=act_layer)
    scharr_model.eval()  # 设置为评估模式
    
    print("Scharr模型初始化完成")
    print(f"模型参数数量: {sum(p.numel() for p in scharr_model.parameters())}")
    print()
    
    # 前向传播
    with torch.no_grad():
        output_tensor = scharr_model(input_tensor)
    
    print("=== 输出结果 ===")
    print(f"输出张量形状: {output_tensor.shape}")
    print(f"输出张量数据类型: {output_tensor.dtype}")
    print(f"输出张量值范围: [{output_tensor.min():.4f}, {output_tensor.max():.4f}]")
    print()
    
    # 验证输入输出形状是否一致
    assert input_tensor.shape == output_tensor.shape, "输入输出形状不匹配！"
    print("✓ 输入输出形状验证通过")
    print()
    
    # 显示Scharr滤波器权重
    print("=== Scharr滤波器权重 ===")
    print("X方向滤波器:")
    print(scharr_model.conv_x.weight.data[0, 0].numpy())
    print()
    print("Y方向滤波器:")
    print(scharr_model.conv_y.weight.data[0, 0].numpy())
    print()
    
    # 测试不同输入尺寸
    print("=== 测试不同输入尺寸 ===")
    test_sizes = [(1, 1, 32, 32), (1, 3, 128, 128), (4, 6, 256, 256)]
    
    for i, (bs, ch, h, w) in enumerate(test_sizes):
        test_input = torch.randn(bs, ch, h, w)
        test_model = Scharr(channel=ch, norm_layer=norm_layer, act_layer=act_layer)
        test_output = test_model(test_input)
        
        print(f"测试 {i+1}: 输入形状 {test_input.shape} -> 输出形状 {test_output.shape}")
        assert test_input.shape == test_output.shape, f"测试 {i+1} 失败！"
    
    print("\n✓ 所有测试通过！")
    print()
    print("=== 总结 ===")
    print("Scharr类的输入输出格式：")
    print("  输入: torch.Tensor, shape=(batch_size, channels, height, width)")
    print("  输出: torch.Tensor, shape=(batch_size, channels, height, width)")
    print("  功能: 对输入图像进行Scharr边缘检测和特征增强")
    print("  特点: 保持输入输出形状不变，增强边缘特征")


if __name__ == "__main__":
    main()