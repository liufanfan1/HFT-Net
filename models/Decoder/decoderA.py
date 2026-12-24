from torch import nn
import torch
from torch.nn import functional as F
import numpy as np
from PIL import Image
import os
# MixDecoder--UnetDecoder--DecoderBlock
# 注意力机制的占位符类，目前实现为恒等映射（Identity Mapping），主要用于代码架构的扩展性设计。
class Attention(nn.Module):
    def __init__(self, name, **params):
        super().__init__()
        if name is None:
            # 关键逻辑：当name为None时，使用恒等映射
            self.attention = nn.Identity(** params)

    def forward(self, x):
        return self.attention(x)

class Conv2dReLU(nn.Sequential):
    def __init__(
            self,
            in_channels,
            out_channels,
            kernel_size,
            padding=0,
            stride=1,
            use_batchnorm=True,
    ):
        conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size,
            stride=stride,
            padding=padding,
            bias=not (use_batchnorm),
        )
        relu = nn.ReLU(inplace=True)
        bn = nn.InstanceNorm2d(out_channels) if use_batchnorm else nn.Identity()
        super(Conv2dReLU, self).__init__(conv, bn, relu)

class DecoderBlock(nn.Module):
    def __init__(
            self,
            in_channels,
            skip_channels,
            out_channels,
            use_batchnorm=True,
            attention_type=None,
    ):
        super().__init__()
        total_channels = in_channels + skip_channels
        self.conv1 = Conv2dReLU(total_channels, out_channels, 3, padding=1,
                               use_batchnorm=use_batchnorm)
        self.attention1 = Attention(attention_type, in_channels=total_channels)
        self.conv2 = Conv2dReLU(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1,
            use_batchnorm=use_batchnorm,
        )
        self.attention2 = Attention(attention_type, in_channels=out_channels)
        
    def forward(self, x, skip=None):
        # 添加断言确保skip不为None
        assert skip is not None, f"Expected skip connection but got None. in_channels: {x.shape[1]}"
        
        # 融合特征
        x = torch.cat([x, skip], dim=1)
        x = self.attention1(x)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.attention2(x)
        return x

class UnetDecoder(nn.Module):
    def __init__(self, encoder_channels, decoder_channels):
        super().__init__()
        self.encoder_channels = encoder_channels
        self.decoder_channels = decoder_channels
        self.num_layers = min(len(decoder_channels), len(encoder_channels) - 1)
        convs = dict()
        # encoder_channels = [16, 32, 48, 64]（从浅到深的编码器特征通道数）
        # decoder_channels = [48, 32, 16]（解码器各层的目标通道数）
        # DecoderBlock实例 有三个
        for d in range(self.num_layers):
            if d == 0:
                in_channels = encoder_channels[-1]  # 最深层特征通道
            else:
                # forward reads from the original feature list at each stage.
                in_channels = encoder_channels[-(d+1)]
            
            # 跳跃连接通道：编码器浅层特征（按顺序匹配）
            skip_channels = encoder_channels[-(d+2)]
            # 添加调试打印语句
            # print(f"调试:UnetDecoder layer {d}: in_channels={in_channels}, skip_channels={skip_channels}, decoder_channels[d]={decoder_channels[d]}")
            # 根据解码层数创建多个DecoderBlock实例
            convs[f"conv{d}"] = DecoderBlock(
                in_channels=in_channels,
                skip_channels=skip_channels,
                out_channels=decoder_channels[d]
            )
        self.convs = nn.ModuleDict(convs)
        self.final = nn.Conv2d(decoder_channels[-1], 3, 3, padding=1) # 最终输出层：定义3x3卷积层（self.final）将解码特征映射到3通道图像

    def forward(self, features):
        actual_features = features[:len(self.encoder_channels)]
        
        # 添加调试打印语句
        # print(f"UnetDecoder forward: features length={len(features)}, features shapes=")
        # for i, f in enumerate(features):
        #     print(f"  features[{i}].shape={f.shape}")
            
        # 解码过程：利用相同分辨率的特征进行融合
        for d in range(self.num_layers):
            # 确保索引不会越界
            if len(actual_features) >= d + 2:
                # 获取浅层特征（跳跃连接）和深层特征索引
                skip_idx = -(d + 2)  # 浅层特征索引
                deep_idx = skip_idx + 1 if d == 0 else skip_idx + 1  # 深层特征索引
            # 添加调试打印语句
            # print(f"Processing layer {d}: skip_idx={skip_idx}, deep_idx={deep_idx}")
            # print(f"  features[deep_idx].shape={features[deep_idx].shape}")
            # print(f"  features[skip_idx].shape={features[skip_idx].shape}")
            # 直接融合相同分辨率的深层和浅层特征
            features[skip_idx] = self.convs[f"conv{d}"](actual_features[deep_idx], actual_features[skip_idx])
        # 通过final卷积层处理顶层特征并返回结果
        output = self.final(actual_features[0])
        return output, actual_features[0]
        # output:3通道特征图
        # features[0]:原始特征表示
# 一个轻量级特征通道调整解码器，用于将编码器提取的多尺度特征直接映射到解码器所需的通道维度，不包含上采样或复杂融合操作。
class Identity(nn.Module):
    def __init__(
            self,
            encoder_channels,
            decoder_channels,
    ):
        super().__init__()
        convs = []
        # 为每个编码器通道创建对应的1x1卷积
        for ec, dc in zip(encoder_channels, decoder_channels):
            convs.append(nn.Conv2d(ec, dc, 1))
        self.convs = nn.ModuleList(convs)

    def forward(self, features):
        # 为每个编码器通道创建对应的1x1卷积
        return [c(f) for f, c in zip(features, self.convs)]
# 多路径混合解码器，通过融合全局上下文与局部细节特征实现高精度图像重建/融合。
class MixDecoder(nn.Module):
    def __init__(
            self,
            encoder_channels,# 编码器输出特征通道列表
            decoder_channels,# 解码器目标通道列表
            # ckpt=None # 预训练权重路径（用于全局解码器初始化）
    ):
        super().__init__()

        # 全局解码器初始化
        self.decoder = UnetDecoder(encoder_channels, decoder_channels)
        
        # 局部解码器（两个并行分支）
        self.local_decoder = UnetDecoder(encoder_channels, decoder_channels)
        self.local_decoder2 = UnetDecoder(encoder_channels, decoder_channels)
        # 参数独立初始化，可学习不同类型的局部特征模式（如边缘/纹理 vs 颜色/对比度）
        
        
        # 融合头保持不变（输出三通道）
        # 融合头1：恒等激活（线性输出）
        self.fuse_head = Local8x8_fuse_head(decoder_channels[-1], decoder_channels[-1], 
                                           activate=nn.Identity, out_channels=3)
        # 融合头2：Softplus激活（非线性输出，增强特征选择性）
        self.fuse_head2 = Local8x8_fuse_head(decoder_channels[-1], decoder_channels[-1], 
                                            activate=nn.Softplus, out_channels=3)

    # 输入：feature = (全局特征列表, 局部特征列表)（如来自编码器的不同层级特征） 输出：5个张量（2个融合结果 + 3个中间结果）
    # global_feat:红外特征 local_feat:可见光特征
    def forward(self, feature):
        global_feat, local_feat_ = feature
        
        # 全局解码器处理，全局特征深拷贝（防止原特征被修改）
        global_feat_copy = [f.clone() for f in global_feat]
        global_out, global_feat = self.decoder(global_feat_copy)
        """ global_out：全局解码器直接输出（低分辨率，含语义信息）
        global_feat：最终解码特征图（用于指导局部特征融合） """
        
        # 局部解码器1处理，局部特征深拷贝（两个分支独立复制）
        local_feat_copy1 = [f.clone() for f in local_feat_]
        local_out, local_feat = self.local_decoder(local_feat_copy1)
        fuse_out1 = self.fuse_head(local_feat, global_feat)
        
        # 局部解码器2处理
        # local_feat_copy2 = [f.clone() for f in local_feat_]
        local_out2, local_feat2 = self.local_decoder2(local_feat_copy1)
        fuse_out2 = self.fuse_head2(local_feat2, global_feat)
        
        return fuse_out1, fuse_out2, local_out, global_out
        # fuse_out1（主融合结果1）。作为主要融合结果，保留全局语义与局部细节的线性组合特征
        # fuse_out2（主融合结果2）。提供非线性融合结果，可用于捕捉更复杂的特征交互模式
        # local_out（局部解码器1原始输出）。可用于辅助训练（如局部特征损失计算）或多尺度特征融合
        # local_out2（局部解码器2原始输出）。提供特征多样性，增强模型对复杂场景的适应能力
        # global_out（全局解码器输出）。用途：作为全局上下文指导局部特征融合，避免过拟合
        # 输出通常会在训练时用于多目标损失计算（如融合损失+局部特征损失），推理时可选择性能最优的融合结果（如fuse_out1或fuse_out2）
        
# SFTLayer（空间特征变换层）通过全局特征动态调整局部特征的空间分布，实现跨尺度特征的自适应组合。
class SFTLayer(nn.Module):
    # 动态调制机制：通过全局特征指导局部特征的调整，实现特征对齐
    def __init__(self, head_channels):
        super(SFTLayer, self).__init__()
        # 缩放路径（scale）：SFT_scale_conv0 → ReLU → SFT_scale_conv1
        self.SFT_scale_conv0 = nn.Conv2d(head_channels, head_channels, 1) # 1X1卷积
        self.SFT_scale_conv1 = nn.Conv2d(head_channels, head_channels, 1) # 1X1卷积
        # 偏移路径（shift）：SFT_shift_conv0 → ReLU → SFT_shift_conv1 每组卷积均保持特征通道数不变（head_channels），使用1x1卷积核实现通道内特征调制。
        self.SFT_shift_conv0 = nn.Conv2d(head_channels, head_channels, 1)
        self.SFT_shift_conv1 = nn.Conv2d(head_channels, head_channels, 1)

    def forward(self, local_features, global_features):
        # 从全局特征学习缩放参数
        scale = self.SFT_scale_conv1(F.relu(self.SFT_scale_conv0(global_features), inplace=True))
        # 从全局特征学习偏移参数
        shift = self.SFT_shift_conv1(F.relu(self.SFT_shift_conv0(global_features), inplace=True))
        return local_features * (scale + 1) + shift # 返回的是调整过后的局部特征
    
    
# 是一个特征融合头模块，负责结合局部细节特征与全局上下文特征，输出最终的融合结果。它通过空间特征变换(SFT)机制实现跨尺度特征的自适应融合，主要用于高精度图像重建或融合任务。
class Local8x8_fuse_head(nn.Module):
    def __init__(self,
                 mla_channels=128,
                 mlahead_channels=128,
                 norm_layer=nn.BatchNorm2d,
                 activate=nn.Identity,
                 out_channels=3):
        super(Local8x8_fuse_head, self).__init__()
        self.channels = mla_channels
        self.head_channels = mlahead_channels
        self.BatchNorm = norm_layer
        self.activate = activate()

        self.SFT_head = SFTLayer(self.head_channels)# SFT_head：空间特征变换层，接收局部特征与全局特征作为输入，通过动态调整局部特征的空间分布实现特征对齐与融合
        self.edge_head = nn.Sequential(
            nn.Conv2d(self.head_channels, self.head_channels, 3, padding=1, bias=False),# 128→128通道卷积层（3x3核，ReLU激活）
            nn.BatchNorm2d(self.head_channels), nn.ReLU(),
            nn.Conv2d(self.head_channels, 64, 3, padding=1, bias=False),# 128→64通道卷积层（3x3核，ReLU激活）
            nn.BatchNorm2d(64), nn.ReLU(),
            nn.Conv2d(64, out_channels, 1)# 64→out_channels通道卷积层（1x1核，无激活）
        )

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, local_features, global_features):
        # SFT层融合局部与全局特征
        fuse_features = self.SFT_head(local_features, global_features)
        # 边缘特征提取与通道调整
        fuse_edge = self.edge_head(fuse_features)
        # 激活函数处理并返回
        return self.activate(fuse_edge)
