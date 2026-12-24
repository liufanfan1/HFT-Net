

import torch.nn.functional as F

from collections import OrderedDict

from math import exp
from ..trys.CDC import cdcconv
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import torch.nn.init as init
import os
import cv2
import numbers
from einops import rearrange
import numpy
import torch.nn.init as init
from ..trys.conv import DepthwiseSeparableConv
from ..trys.conv import UNetConvBlock
##基础组件
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

class DropBlock2d(nn.Module):
    """
    实现DropBlock2d正则化模块
    参考论文: "DropBlock: A regularization method for convolutional networks"
    """
    def __init__(self, drop_prob=0.1, block_size=3):
        super(DropBlock2d, self).__init__()
        self.drop_prob = drop_prob  # 丢弃概率
        self.block_size = block_size  # 块大小

    def forward(self, x):
        # 推理阶段不应用DropBlock
        if not self.training:
            return x
        
        # 计算gamma值，确保特征图上的丢弃率为drop_prob
        gamma = self.drop_prob / (self.block_size ** 2)
        
        # 获取输入特征图的形状
        batch_size, channels, height, width = x.shape
        
        # 生成掩码（伯努利分布）
        mask = torch.bernoulli(torch.full((batch_size, channels, height, width), gamma, device=x.device))
        
        # 将掩码扩展为block_size x block_size的块
        mask = 1 - F.max_pool2d(
            mask, 
            kernel_size=self.block_size, 
            stride=1, 
            padding=self.block_size // 2
        )
        
        # 确保掩码中的值为0或1
        mask = mask.clamp(0, 1)
        
        # 应用掩码并进行归一化（保持特征值的期望值不变）
        x = x * mask * mask.numel() / mask.sum()
        
        return x
##可逆变换
# 实现了可逆1×1卷积层的初始化，这是一种特殊的卷积操作
class InvertibleConv1x1(nn.Module):
    def __init__(self, num_channels, LU_decomposed):
        super().__init__()
        w_shape = [num_channels, num_channels]
        w_init = torch.linalg.qr(torch.randn(*w_shape), mode='reduced')[0]

        if not LU_decomposed:
            self.weight = nn.Parameter(torch.Tensor(w_init))
        else:
            p, lower, upper = torch.lu_unpack(*torch.linalg.lu_factor(w_init))  # 新代码
            s = torch.diag(upper)
            sign_s = torch.sign(s)
            log_s = torch.log(torch.abs(s))
            upper = torch.triu(upper, 1)
            l_mask = torch.tril(torch.ones(w_shape), -1)
            eye = torch.eye(*w_shape)

            self.register_buffer("p", p)
            self.register_buffer("sign_s", sign_s)
            self.lower = nn.Parameter(lower)
            self.log_s = nn.Parameter(log_s)
            self.upper = nn.Parameter(upper)
            self.l_mask = l_mask
            self.eye = eye

        self.w_shape = w_shape
        self.LU_decomposed = LU_decomposed

    def get_weight(self, input, reverse):
        b, c, h, w = input.shape

        if not self.LU_decomposed:
            dlogdet = torch.slogdet(self.weight)[1] * h * w
            if reverse:
                weight = torch.inverse(self.weight)
            else:
                weight = self.weight
        else:
            self.l_mask = self.l_mask.to(input.device)
            self.eye = self.eye.to(input.device)

            lower = self.lower * self.l_mask + self.eye

            u = self.upper * self.l_mask.transpose(0, 1).contiguous()
            u += torch.diag(self.sign_s * torch.exp(self.log_s))

            dlogdet = torch.sum(self.log_s) * h * w

            if reverse:
                u_inv = torch.inverse(u)
                l_inv = torch.inverse(lower)
                p_inv = torch.inverse(self.p)

                weight = torch.matmul(u_inv, torch.matmul(l_inv, p_inv))
            else:
                weight = torch.matmul(self.p, torch.matmul(lower, u))

        return weight.view(self.w_shape[0], self.w_shape[1], 1, 1), dlogdet

    def forward(self, input, logdet=None, reverse=False):
        """
        log-det = log|abs(|W|)| * pixels
        """
        weight, dlogdet = self.get_weight(input, reverse)

        if not reverse:
            z = F.conv2d(input, weight)
            if logdet is not None:
                logdet = logdet + dlogdet
            return z, logdet
        else:
            z = F.conv2d(input, weight)
            if logdet is not None:
                logdet = logdet - dlogdet
            return z, logdet
""" 该文件是可逆生成模型（如Flow模型）和高级特征处理的基础模块库，提供了从特征拆分、归一化、卷积到概率建模的全套工具，
核心目标是支持构建“可逆变换+概率分布估计”的端到端模型，适用于图像生成、超分辨率、特征融合等任务。 """
# 作用：可逆变换块（基于可逆卷积和子网函数）。用途：缓解深度网络梯度消失问题，支持特征双向映射。
class InvBlock(nn.Module):
    def __init__(self, subnet_constructor, channel_num, channel_split_num, clamp=0.8):
        super(InvBlock, self).__init__()
        # channel_num: 3
        # channel_split_num: 1

        self.split_len1 = channel_split_num  # 1
        self.split_len2 = channel_num - channel_split_num  # 2

        self.clamp = clamp

        self.F = subnet_constructor(self.split_len2, self.split_len1)
        self.G = subnet_constructor(self.split_len1, self.split_len2)
        self.H = subnet_constructor(self.split_len1, self.split_len2)

        in_channels = channel_num
        self.invconv = InvertibleConv1x1(in_channels, LU_decomposed=True)
        self.flow_permutation = lambda z, logdet, rev: self.invconv(z, logdet, rev)

    def forward(self, x, rev=False):
        # if not rev:
        # invert1x1conv
        x, logdet = self.flow_permutation(x, logdet=0, rev=False)

        # split to 1 channel and 2 channel.
        x1, x2 = (x.narrow(1, 0, self.split_len1), x.narrow(1, self.split_len1, self.split_len2))

        y1 = x1 + self.F(x2)  # 1 channel
        self.s = self.clamp * (torch.sigmoid(self.H(y1)) * 2 - 1)
        y2 = x2.mul(torch.exp(self.s)) + self.G(y1)  # 2 channel
        out = torch.cat((y1, y2), 1)

        return out    
# 作用：特征图维度转换（借助 einops.rearrange) 

##维度转换函数
# to_3d：将 4D 特征（b c h w）转为 3D（b (h w) c），适配层归一化输入；
def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

# to_4d：将 3D 特征转回 4D，恢复空间维度。
def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

## 层归一化模块
# 作用：自定义层归一化（LayerNorm），支持 4D 特征图,仅含缩放权重（无偏置）；
class BiasFree_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(BiasFree_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return x / torch.sqrt(sigma + 1e-5) * self.weight

# WithBias：含缩放权重和偏置。
class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias
# 作用：层归一化封装类，根据 LayerNorm_type 选择上述两种归一化方式。
class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


## 密集连接块
# 作用：密集连接块（DenseBlock），用于特征融合。特点：通过多个卷积层和残差连接，实现特征的有效传递和融合。
class DenseBlock(nn.Module):
    def __init__(self, channel_in, channel_out, init='xavier', gc=16, bias=True):
        super(DenseBlock, self).__init__()
        self.conv1 = UNetConvBlock(channel_in, gc)
        self.conv2 = UNetConvBlock(gc, gc)
        self.conv3 = nn.Conv2d(channel_in + 2 * gc, channel_out, 3, 1, 1, bias=bias)
        self.lrelu = nn.LeakyReLU(negative_slope=0.2, inplace=True)

        
        for layer in [self.conv1, self.conv2, self.conv3]:
            for m in layer.modules():
                if isinstance(m, nn.Conv2d):
                    if init == 'xavier':
                        torch.nn.init.xavier_uniform_(m.weight, gain=0.1)
                    else:
                        torch.nn.init.kaiming_uniform_(m.weight, mode='fan_in', nonlinearity='leaky_relu')
                    if m.bias is not None:
                        torch.nn.init.constant_(m.bias, 0)
                        
        # ========== 优化修改 ==========
        # 原因：原始代码未初始化BatchNorm参数，可能导致训练初期数值不稳定
        for m in self.modules():
            if isinstance(m, nn.BatchNorm2d):
                torch.nn.init.constant_(m.weight, 1)  # BatchNorm权重初始化为1
                torch.nn.init.constant_(m.bias, 0)    # BatchNorm偏置初始化为0
        

    def forward(self, x):
        x1 = self.lrelu(self.conv1(x))
        x2 = self.lrelu(self.conv2(x1))
        x3 = self.lrelu(self.conv3(torch.cat((x, x1, x2), 1)))

        return x3
    
    
    
#+++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++
# 作用：空间域高阶交互模块（可见光-红外特征融合）。
class spatialInteraction(nn.Module):
    def __init__(self, channelin, channelout):
        super(spatialInteraction, self).__init__()
        self.reflashFused1 = nn.Sequential(
                            nn.Conv2d(channelin, channelout, 3, 1, 1),
                            nn.ReLU(),
                            nn.Conv2d(channelout, channelout, 3, 1, 1)
                        )
        self.reflashFused2 = nn.Sequential(
                            nn.Conv2d(channelin, channelout, 3, 1, 1),
                            nn.ReLU(),
                            nn.Conv2d(channelout, channelout, 3, 1, 1)
                        )
        self.reflashFused3 = nn.Sequential(
                            nn.Conv2d(channelin, channelout, 3, 1, 1),
                            nn.ReLU(),
                            nn.Conv2d(channelout, channelout, 3, 1, 1)
                        )
        self.reflashInfrared1 = nn.Sequential(
                            nn.Conv2d(channelin, channelout, 3, 1, 1),
                            nn.ReLU(),
                            nn.Conv2d(channelout, channelout, 3, 1, 1)
                        )
        self.reflashInfrared2 = nn.Sequential(
                            nn.Conv2d(channelin, channelout, 3, 1, 1),
                            nn.ReLU(),
                            nn.Conv2d(channelout, channelout, 3, 1, 1)
                        )
        self.reflashInfrared3 = nn.Sequential(
                            nn.Conv2d(channelin, channelout, 3, 1, 1),
                            nn.ReLU(),
                            nn.Conv2d(channelout, channelout, 3, 1, 1)
                        )
        
        self.norm1 = LayerNorm(channelout, LayerNorm_type='WithBias')
        self.norm2 = LayerNorm(channelout, LayerNorm_type='WithBias')
        self.norm3 = LayerNorm(channelout, LayerNorm_type='WithBias')
        self.norm4 = LayerNorm(channelout, LayerNorm_type='WithBias')
        

    def forward(self, vis, inf, i, j):

        _, C, H, W = vis.size()

        vis_fft = torch.fft.rfft2(vis.float())
        inf_fft = torch.fft.rfft2(inf.float())

        atten = vis_fft * inf_fft
        atten = torch.fft.irfft2(atten, s=(H, W))
        atten = self.norm1(atten)
        fused_OneOrderSpa = atten * inf

        fused_OneOrderSpa = self.reflashFused1(fused_OneOrderSpa)
        fused_OneOrderSpa = self.norm2(fused_OneOrderSpa)
        infraredReflash1 = self.reflashInfrared1(inf)
        fused_twoOrderSpa = fused_OneOrderSpa * infraredReflash1

        fused_twoOrderSpa = self.reflashFused2(fused_twoOrderSpa)
        fused_twoOrderSpa = self.norm3(fused_twoOrderSpa)
        infraredReflash2 = self.reflashInfrared2(infraredReflash1)
        fused_threeOrderSpa = fused_twoOrderSpa * infraredReflash2

        fused_threeOrderSpa = self.reflashFused3(fused_threeOrderSpa)
        fused_threeOrderSpa = self.norm4(fused_threeOrderSpa)
        infraredReflash3 = self.reflashInfrared3(infraredReflash2)
        fused_fourOrderSpa = fused_threeOrderSpa * infraredReflash3

        fused = fused_fourOrderSpa + vis

        return fused, infraredReflash3
    
"""     “频域交互→空间注意力→多阶迭代精炼→残差融合”：

通过傅里叶变换捕捉跨模态频域相关性，生成空间注意力；
分4阶逐步融合注意力加权的红外特征与可见光特征，每阶均通过卷积块精炼特征细节；
最终通过残差连接保留可见光原始信息，输出增强后的空间融合特征。
该流程能有效融合红外的热强度信息与可见光的纹理细节，提升空间域特征的互补性 """
# 作用：通道域高阶交互模块。
#++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++++

class channelInteraction(nn.Module):
    def __init__(self, channelin, channelout):
        super(channelInteraction, self).__init__()
        self.chaAtten = nn.Sequential(nn.Conv2d(channelin * 2, channelout, kernel_size=1, padding=0, bias=True),
                                    nn.ReLU(),
                                    nn.Conv2d(channelout, channelin * 2, kernel_size=1, padding=0, bias=True))
        self.reflashChaAtten1 = nn.Sequential(nn.Conv2d(channelin * 2, channelout, kernel_size=1, padding=0, bias=True),
                                    nn.ReLU(),
                                    nn.Conv2d(channelout, channelin * 2, kernel_size=1, padding=0, bias=True))
        self.reflashChaAtten2 = nn.Sequential(nn.Conv2d(channelin * 2, channelout, kernel_size=1, padding=0, bias=True),
                                    nn.ReLU(),
                                    nn.Conv2d(channelout, channelin * 2, kernel_size=1, padding=0, bias=True))
        self.reflashChaAtten3 = nn.Sequential(nn.Conv2d(channelin * 2, channelout, kernel_size=1, padding=0, bias=True),
                                    nn.ReLU(),
                                    nn.Conv2d(channelout, channelin * 2, kernel_size=1, padding=0, bias=True))
        
        self.reflashFused1 = nn.Sequential(
                            nn.Conv2d(channelin * 2, channelout * 2, 3, 1, 1),
                            nn.ReLU(),
                            nn.Conv2d(channelout * 2, channelout * 2, 3, 1, 1)
                        )
        self.reflashFused2 = nn.Sequential(
                            nn.Conv2d(channelin * 2, channelout * 2, 3, 1, 1),
                            nn.ReLU(),
                            nn.Conv2d(channelout * 2, channelout * 2, 3, 1, 1)
                        )
        self.reflashFused3 = nn.Sequential(
                            nn.Conv2d(channelin * 2, channelout * 2, 3, 1, 1),
                            nn.ReLU(),
                            nn.Conv2d(channelout * 2, channelout * 2, 3, 1, 1)
                        )
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        
        self.postprocess = nn.Sequential(InvBlock(DenseBlock, 2 * channelin, channelout),
                                         nn.Conv2d(2*channelout, channelout, 1, 1, 0))
        
    def forward(self, vis, inf, i, j):

        vis_cat = torch.cat([vis, inf], 1)

        chanAtten = self.chaAtten(self.avgpool(vis_cat)).softmax(1)
        channel_response = self.chaAtten(self.avgpool(vis_cat))
        fused_OneOrderCha = vis_cat * chanAtten

        fused_OneOrderCha = self.reflashFused1(fused_OneOrderCha)
        chanAttenReflash1 = self.reflashChaAtten1(chanAtten).softmax(1)
        fused_twoOrderCha = fused_OneOrderCha * chanAttenReflash1

        fused_twoOrderCha = self.reflashFused2(fused_twoOrderCha)
        chanAttenReflash2 = self.reflashChaAtten2(chanAttenReflash1).softmax(1)
        fused_threeOrderCha = fused_twoOrderCha * chanAttenReflash2

        fused_threeOrderCha = self.reflashFused3(fused_threeOrderCha)
        chanAttenReflash3 = self.reflashChaAtten3(chanAttenReflash2).softmax(1)
        fused_fourOrderCha = fused_threeOrderCha * chanAttenReflash3

        fused_fourOrderCha = self.postprocess(fused_fourOrderCha)

        fused = fused_fourOrderCha + vis

        return fused, inf
"""     这一设计强制保留了可见光特征的基础信息（如纹理、细节等），
    使得融合结果在优化过程中始终以可见光特征为“基底”，红外特征（inf）仅作为补充信息被整合 """
# 调试8 新改进的频域交互模块？不行
# 调试9 改了参数，试一试 可以不？ 不行
# 调试10 继续改参数 还是不行更差
# 调试11 再一次更改呢 还是不行
class FrequencyInteraction(nn.Module):
    """专门的频域交互模块"""
    def __init__(self, channelin, channelout):
        super(FrequencyInteraction, self).__init__()
        
        self.freq_conv = nn.Sequential(
            nn.Conv2d(channelin * 2, channelout, 3, 1, 1),
            nn.LeakyReLU(0.1),
            nn.Conv2d(channelout, channelout, 3, 1, 1)
        )
        
    def forward(self, vis, inf):
        # 频域变换 解决警告，在FFT操作前转换为float32
        # vis_fft = torch.fft.rfft2(vis, norm='ortho')
        # inf_fft = torch.fft.rfft2(inf, norm='ortho')
        vis_fft = torch.fft.rfft2(vis.float(), norm='ortho')
        inf_fft = torch.fft.rfft2(inf.float(), norm='ortho')      
        # 频域融合
        fused_fft = 0.6 * vis_fft + 0.4 * inf_fft
        
        # 逆变换
        fused = torch.fft.irfft2(fused_fft, s=vis.shape[-2:], norm='ortho')
        # 确保输出与输入数据类型一致
        fused = fused.to(vis.dtype)
        
        # 特征精炼
        fused = self.freq_conv(torch.cat([vis, fused], dim=1))
        
        return fused, inf

    # 低频分量会集中在频域张量的中心区域，高频分量则分布在远离中心的边缘区域；
    # 频域张量的中心位置：对应空域的低频信息（比如图像里的大轮廓）；
    # 频域张量的边缘位置：对应空域的高频信息（比如图像里的小边缘）。  
# 改进的高阶交互模块 调试4：把高阶交互模块原来的并行改为串行：频域交互 → 空间交互 → 通道交互 这个不行，换过来呢。
# 调试5：频域交互 → 通道交互，不要空间，不行(SCD 和 MI 表现很好)
# 调试6：频域交互 → 通道交互 → 空间交互 ? 不行
# 调试7：不要通道交互呢，直接用并行的频域 + 空间 ？ 不行
class EnhancedHighOrderInteraction(nn.Module):
    """增强的高阶交互模块，结合频域和空间域信息"""
    def __init__(self, channelin, channelout):
        super(EnhancedHighOrderInteraction, self).__init__()
        
        # 频域交互
        self.frequency_interaction = FrequencyInteraction(channelin, channelout)
        
        self.spatial_interaction = spatialInteraction(channelin, channelout)
        self.channel_interaction = channelInteraction(channelin, channelout)
        # 自适应融合
        self.fusion_gate = nn.Sequential(
            nn.Conv2d(channelout * 3, channelout, 1),
            nn.Sigmoid()
        )
        
    def forward(self, vis_y, inf, i, j):
        # 频域交互 可见光
        vis_freq, inf_freq = self.frequency_interaction(vis_y, inf)
        
        # 空间交互
        vis_spa, inf_spa = self.spatial_interaction(vis_y, inf, i, j)
        
        # 通道交互
        vis_cha, inf_cha = self.channel_interaction(vis_y, inf, i, j)
        
        # 自适应融合
        vis_cat = torch.cat([vis_freq, vis_spa, vis_cha], dim=1)
        fusion_weights = self.fusion_gate(vis_cat)
        
        # 加权融合
        vis_fused = (vis_freq + vis_spa + vis_cha) * fusion_weights
        inf_fused = (inf_freq + inf_spa + inf_cha) * fusion_weights
        return vis_fused, inf_fused
        # 改进的串行处理流程
        # 频域狡猾
        # vis_freq,inf_freq = self.frequency_interaction(vis_y,inf)
      
        # # 通道交互
        # # vis_chan,inf_chan = self.channel_interaction(vis_freq,inf_freq,i,j)
        #   # 空间交互
        # vis_spat,inf_spat = self.spatial_interaction(vis_y,inf,i,j)
        # fusion_weight = self.fusion_gate(torch.cat([vis_freq,vis_freq],dim=1))
        # vis_fuse = (vis_freq + vis_spat) * fusion_weight
        # ir_fuse = (inf_freq + inf_spat) *  fusion_weight
        # return vis_fuse,ir_fuse
# 这种设计的优势在于：
# 频域捕捉全局关系：FFT能够捕获图像的全局频率特征
# 跨模态频域对齐：在频域进行可见光和红外特征的交互，能更好地处理不同模态间的频域差异
# 多尺度特征融合：不同频率分量对应不同的图像特征（低频=轮廓，高频=细节）
# 所以这是一个空间域+频域混合的处理方法，既利用了频域的全局信息，又保持了空间域的局部细节特征。

