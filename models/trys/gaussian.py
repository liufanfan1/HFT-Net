import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
from mmcv.cnn import build_norm_layer

# 高斯滤波模块
class Gaussian(nn.Module):
    """ 实现高斯模糊滤波
    可选择是否进行额外特征提取
    用于平滑图像和去除噪声
    这是EGA（边缘感知）功能的另一个核心实现 """
    def __init__(self, dim, size, sigma, norm_layer, act_layer, feature_extra=True):
        super().__init__()
        self.feature_extra = feature_extra
        # 生成高斯核并初始化卷积层
        gaussian = self.gaussian_kernel(size, sigma)
        gaussian = nn.Parameter(data=gaussian, requires_grad=False).clone()  # 固定高斯核，不参与训练
        self.gaussian = nn.Conv2d(
            dim, dim, kernel_size=size, stride=1, 
            padding=int(size // 2), groups=dim, bias=False  # 分组卷积，避免通道间干扰
        )
        self.gaussian.weight.data = gaussian.repeat(dim, 1, 1, 1)  # 适配多通道
        
        # 构建归一化层（mmcv要求输入配置字典）
        self.norm = build_norm_layer(norm_layer, dim)[1]
        # 初始化激活函数
        self.act = act_layer() if act_layer is not None else nn.Identity()
        
        # 额外特征提取模块（可选）
        if feature_extra:
            self.conv_extra = Conv_Extra(dim, norm_layer, act_layer)

    def forward(self, x):
        # 高斯滤波
        gaussian_out = self.gaussian(x)
        # 归一化 + 激活
        gaussian_out = self.act(self.norm(gaussian_out))
        # 可选：残差连接 + 额外特征提取
        if self.feature_extra:
            out = self.conv_extra(x + gaussian_out)  # 残差连接（输入x + 滤波后结果）
        else:
            out = gaussian_out
        return out
    
    def gaussian_kernel(self, size: int, sigma: float):
        """生成2D高斯核（和为1，确保滤波后亮度不变）"""
        # 计算高斯核数值
        kernel = torch.FloatTensor([
            [(1 / (2 * math.pi * sigma ** 2)) * math.exp(-(x ** 2 + y ** 2) / (2 * sigma ** 2))
             for x in range(-size // 2 + 1, size // 2 + 1)]  # 水平方向（x轴）
             for y in range(-size // 2 + 1, size // 2 + 1)   # 垂直方向（y轴）
        ]).unsqueeze(0).unsqueeze(0)  # 增加 batch 和 channel 维度（适配Conv2d输入）
        return kernel / kernel.sum()  # 归一化，确保核的和为1

# 额外卷积特征提取模块
class Conv_Extra(nn.Module):
    """ 包含三个卷积层的序列
    用于增强特征表达能力：1x1（降维）→ 3x3（提特征）→ 1x1（恢复维度） """
    def __init__(self, channel, norm_layer, act_layer):
        super(Conv_Extra, self).__init__()
        self.block = nn.Sequential(
            # 1x1卷积：调整通道数（从输入channel→64）
            nn.Conv2d(channel, 64, 1, bias=True),
            build_norm_layer(norm_layer, 64)[1],  # 归一化
            act_layer() if act_layer is not None else nn.Identity(),  # 激活
            
            # 3x3卷积：提取局部特征（保持通道数64）
            nn.Conv2d(64, 64, 3, stride=1, padding=1, dilation=1, bias=False),
            build_norm_layer(norm_layer, 64)[1],  # 归一化
            act_layer() if act_layer is not None else nn.Identity(),  # 激活
            
            # 1x1卷积：恢复原始通道数（64→输入channel）
            nn.Conv2d(64, channel, 1, bias=True),
            build_norm_layer(norm_layer, channel)[1]  # 归一化（无激活，避免截断特征）
        )

    def forward(self, x):
        return self.block(x)

# 特征提取
class ConvLayer(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, is_last=False):
        super(ConvLayer, self).__init__()
        self.reflection_padding = int(np.floor(kernel_size / 2))
        self.reflection_pad = nn.ReflectionPad2d(self.reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        self.is_last = is_last
        # 新增：记录关键参数，便于调试
        self.kernel_size = kernel_size
        self.stride = stride

    def forward(self, x):
        # 调试2：打印padding后尺寸
        x_padded = self.reflection_pad(x)
        
        # 调试3：打印卷积后尺寸
        x_conv = self.conv2d(x_padded)
        
        if self.is_last is False: 
            x_conv = F.leaky_relu(x_conv, inplace=True)
        return x_conv
""" 
    特征增强（可选）：
    若feature_extra=True：将原始输入x与滤波特征gaussian相加（残差连接，保留边缘），再通过Conv_Extra模块提取特征，输出最终结果。
    若feature_extra=False：直接输出滤波特征gaussian。 
"""
class BrightnessAdaptiveGaussian(nn.Module):
    """优化1：光照自适应高斯去噪（使用unfold实现）"""
    def __init__(self, in_channels, kernel_size=5):
        super().__init__()
        self.kernel_size = kernel_size
        self.in_channels = in_channels
        self.pad = kernel_size // 2
       

        self.brightness_pred = nn.Sequential(
            ConvLayer(in_channels, 1, kernel_size=3, stride=1, is_last=True),
            nn.BatchNorm2d(1, affine=True)
        )
        
        self.sigma_generator = nn.Sequential(
            nn.Linear(1, 8),
            nn.LeakyReLU(negative_slope=0.01),
            nn.Linear(8, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        batch, c, h, w = x.shape
        pad = self.pad
        
        # 步骤1：计算局部亮度
        if c == 3:
            gray = 0.299 * x[:, 0:1, ...] + 0.587 * x[:, 1:2, ...] + 0.114 * x[:, 2:3, ...]
        else:
            gray = x
        brightness = self.brightness_pred(gray)
        
        # 步骤2：生成sigma
        sigma = 0.3 + self.sigma_generator(brightness.view(batch, -1, 1)).view(batch, 1, h, w)
        sigma = sigma.unsqueeze(4)  # [batch,1,h,w,1]
        
        # 步骤3：生成1D高斯核
        kernel_1d = torch.linspace(-pad, pad, self.kernel_size, device=x.device)
        kernel_1d = kernel_1d.view(1, 1, 1, 1, self.kernel_size)  # [1,1,1,1,5]
        kernel = torch.exp(-0.5 * (kernel_1d ** 2) / (sigma ** 2 + 1e-6))  # [batch,1,h,w,5]
        kernel = kernel / kernel.sum(dim=4, keepdim=True)  # 归一化
        
        # -------------------------- Height方向卷积（使用unfold） --------------------------
        # 1. 高度方向padding
        x_padded_h = F.pad(x, (0, 0, pad, pad), mode='reflect')  # [batch, c, h+2pad, w]
        
        # 2. 提取高度方向邻域
        x_unfold_h = F.unfold(x_padded_h, kernel_size=(self.kernel_size, 1), padding=0, stride=1)
        x_unfold_h = x_unfold_h.view(batch, c, self.kernel_size, h, w)  # [batch, c, 5, h, w]
        x_unfold_h = x_unfold_h.permute(0, 1, 3, 4, 2)  # [batch, c, h, w, 5]
        
        # 3. 扩展核并计算加权和
        kernel_h = kernel.repeat(1, c, 1, 1, 1)  # [batch, c, h, w, 5]
        x_smoothed_h = (x_unfold_h * kernel_h).sum(dim=-1)  # [batch, c, h, w]
        
        # -------------------------- Width方向卷积（同理） --------------------------
        # 1. 宽度方向padding
        x_padded_w = F.pad(x_smoothed_h, (pad, pad, 0, 0), mode='reflect')  # [batch, c, h, w+2pad]
        
        # 2. 提取宽度方向邻域
        x_unfold_w = F.unfold(x_padded_w, kernel_size=(1, self.kernel_size), padding=0, stride=1)
        x_unfold_w = x_unfold_w.view(batch, c, self.kernel_size, h, w)  # [batch, c, 5, h, w]
        x_unfold_w = x_unfold_w.permute(0, 1, 3, 4, 2)  # [batch, c, h, w, 5]
        
        # 3. 扩展核并计算加权和
        kernel_w = kernel.repeat(1, c, 1, 1, 1)  # [batch, c, h, w, 5]
        x_smoothed_w = (x_unfold_w * kernel_w).sum(dim=-1)  # [batch, c, h, w]
        
        return x_smoothed_w