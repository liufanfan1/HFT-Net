# MultiScaleResidualBlock多尺度特征提取增强 + NoLapResidualBlock + AdaptiveFeatureSelection子使用特征选择机制 + EnhancedHighOrderInteraction改进的高阶交互机制 +FrequencyInteraction频域交互机制
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.trys.gaussian import Gaussian
from models.trys.scharr import Scharr
from .highOrderInteraction import (
    spatialInteraction,
    channelInteraction,
    EnhancedHighOrderInteraction,
)
from ..trys.conv import DepthwiseSeparableConv
from ..trys.CDC import ResBlock_cdc,cdcconv
from utils.time import model_timer



class ConvLayer(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, is_last=False):
        super(ConvLayer, self).__init__()
        self.reflection_padding = int(np.floor(kernel_size / 2))
        self.reflection_pad = nn.ReflectionPad2d(self.reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        self.is_last = is_last

    def forward(self, x):
        out = self.reflection_pad(x)  
        out = self.conv2d(out)  
        if self.is_last is False: 
            out = F.leaky_relu(out, inplace=True)
        return out

class  Laplace(nn.Module):
    def __init__(self,channels, kernel_size=3, padding=1, stride=1, dilation=1):
        super(Laplace, self).__init__()
        # 1、定义标准的拉普拉斯核
        lap_filter = np.array([[0, 1, 0],
                                 [1, -4, 1],
                                 [0, 1, 0]],dtype=np.float32)
        lap_filter = np.tile(lap_filter[None, None, ...], (channels, 1, 1, 1))  # 扩展为 (C,1,3,3)
        
        # 3. 初始化卷积层，保持分组卷积（逐通道处理）
        self.convx = nn.Conv2d(
            in_channels=channels,
            out_channels=channels,
            kernel_size=kernel_size,
            padding=padding,
            stride=stride,
            dilation=dilation,
            groups=channels,  # 逐通道卷积
            bias=False
        )
        
        # 4. 正确赋值核权重（维度匹配）
        self.convx.weight.data.copy_(torch.from_numpy(lap_filter))
        
        # self.norm = nn.LayerNorm(channels)
        self.norm = nn.InstanceNorm2d(channels)  # 改用InstanceNorm
        self.scale = nn.Parameter(torch.tensor(0.1))  # 可学习缩放因子
        # 可选：让核可学习（适应红外图像特性），若需要固定则注释此行
        # self.convx.weight.requires_grad = True  # 默认是True，可省略

    def forward(self, x):
        laplacex = self.convx(x)
        # x=torch.abs(laplacex)
        # x = x.permute(0, 2, 3, 1)
        # x = self.norm(x)
        # x = x.permute(0, 3, 1, 2)
        x = torch.tanh(self.scale * laplacex)# 就改了一个这个
        return x

# 多尺度特征提取增强
class MultiScaleResidualBlock(nn.Module):
    """多尺度残差块，替代单一尺度的ResidualBlock"""
    def __init__(self, in_channels, out_channels, scales=[1, 2, 3]):
        super(MultiScaleResidualBlock, self).__init__()
        self.scales = scales
        
        # 多尺度卷积
        self.conv_1x1 = nn.Conv2d(in_channels, out_channels//4, 1)
        self.conv_3x3 = nn.Conv2d(in_channels, out_channels//4, 3, padding=1)
        self.conv_5x5 = nn.Conv2d(in_channels, out_channels//4, 5, padding=2)
        self.conv_dilated = nn.Conv2d(in_channels, out_channels//4, 3, padding=2, dilation=2)
        # 调试12，将空洞卷积核换成5X5的，结果如何？ 不行，原来是3X3的，padding=2，dilation=2
        # 特征融合
        self.fusion = nn.Sequential(
            nn.Conv2d(out_channels, out_channels, 1),
            nn.BatchNorm2d(out_channels),
            nn.LeakyReLU(0.1)
        )
        
        # 拉普拉斯边缘分支
        self.lap_edge = Laplace(in_channels)
        self.edge_conv = nn.Conv2d(in_channels, out_channels, 1)
        
    def forward(self, x):
        # 多尺度特征
        scale1 = self.conv_1x1(x)
        scale2 = self.conv_3x3(x)
        scale3 = self.conv_5x5(x)
        scale4 = self.conv_dilated(x)
        
        multi_scale = torch.cat([scale1, scale2, scale3, scale4], dim=1)
        multi_scale = self.fusion(multi_scale)
        
        # 边缘特征
        edge_feat = self.lap_edge(x)
        edge_feat = self.edge_conv(edge_feat)
        
        return multi_scale + edge_feat  
# 可见光
class NoLapResidualBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super(NoLapResidualBlock, self).__init__()
        self.conv1 = ConvLayer(in_channels, in_channels, kernel_size=3, stride=1, is_last=True)
        self.bn1 = nn.BatchNorm2d(in_channels, affine=True)
        self.conv1_relu = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        
        self.conv2 = ConvLayer(in_channels, out_channels, kernel_size=3, stride=1, is_last=True)
        self.bn2 = nn.BatchNorm2d(out_channels, affine=True)
        
        self.resconv = ConvLayer(in_channels, out_channels, kernel_size=1, stride=1, is_last=True)

        self.out_relu = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x):
        out = self.conv1_relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))

        residual = self.resconv(x)

        out = out + residual
        out = self.out_relu(out)
        return out
# 自适应特征选择机制，专门用于红外与可见光图像融合任务中的特征权重动态调整。
class AdaptiveFeatureSelection(nn.Module):
    """自适应特征选择，动态调整红外和可见光特征的权重"""
    def __init__(self, channels):
        super(AdaptiveFeatureSelection, self).__init__()
        self.channels = channels
        
        # 特征重要性评估
        self.importance_net = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(channels * 2, channels // 2, 1),
            nn.ReLU(),
            nn.Conv2d(channels // 2, 2, 1),
            nn.Softmax(dim=1)
        )
        
        # 空间注意力
        self.spatial_attention = nn.Sequential(
            nn.Conv2d(2, 1, 7, padding=3),
            nn.Sigmoid()
        )
        
    def forward(self, vis_feat, ir_feat):
   
        
        # 通道重要性权重
        feat_cat = torch.cat([vis_feat, ir_feat], dim=1)
        channel_weights = self.importance_net(feat_cat)
      
        
        # 空间注意力
        avg_pool = torch.mean(feat_cat, dim=1, keepdim=True)
        max_pool = torch.max(feat_cat, dim=1, keepdim=True)[0]
        spatial_weights = self.spatial_attention(torch.cat([avg_pool, max_pool], dim=1))
        
        
        # 自适应融合
        vis_weight = channel_weights[:, 0:1] * spatial_weights
        ir_weight = channel_weights[:, 1:2] * spatial_weights
        # print("可见光的自适应融合特征：",vis_weight,"红外的自适应融合特征权重为：",ir_weight)
        fused = vis_feat * vis_weight + ir_feat * ir_weight
        # 改进
      
        return fused
