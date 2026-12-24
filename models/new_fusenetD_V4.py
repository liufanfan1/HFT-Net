# fusenetD_v4:MultiScaleResidualBlock + NoLapResidualBlock + EnhancedHighOrderInteraction + AdaptiveFeatureSelection + lll_ViT_v2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.Decoder.decoderA import MixDecoder, SFTLayer
from .Encoder.lll_ViT_v2 import lll_ViT
from einops import rearrange
from .Encoder.encoderV4 import MultiScaleResidualBlock, NoLapResidualBlock,AdaptiveFeatureSelection
from .Encoder.highOrderInteraction import EnhancedHighOrderInteraction
from .Decoder.decoder import ViTEnhancedDecoder,EnhancedFuseHead
class ConvLayer(torch.nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size, stride, is_last=False, use_bn=True):
        super(ConvLayer, self).__init__()
        self.reflection_padding = int(np.floor(kernel_size / 2))
        self.reflection_pad = nn.ReflectionPad2d(self.reflection_padding)
        self.conv2d = nn.Conv2d(in_channels, out_channels, kernel_size, stride)
        self.is_last = is_last
        self.use_bn = use_bn
        if self.use_bn:
            self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x):
        out = self.reflection_pad(x)  
        out = self.conv2d(out)
        if self.use_bn:
            out = self.bn(out)
        if self.is_last is False: 
            out = F.leaky_relu(out, inplace=True)
        return out


class FusionNet(nn.Module):
    def __init__(self):
        super(FusionNet, self).__init__()
        # 增大通道数，提取信息
        self.conv_in_ir = ConvLayer(1, 32, 1, 1)  
        self.conv_in_vis = ConvLayer(1, 32, 1, 1)   
        self.conv_in_down_ir = ConvLayer(32, 16, 1, 1)   
        self.conv_in_down_vis = ConvLayer(32, 16, 1, 1)   
        
        # 双分支提取模态特征
        self.residual_block_ir_1 = MultiScaleResidualBlock(in_channels=16,out_channels= 16)
        self.residual_block_ir_2 = MultiScaleResidualBlock(in_channels=32,out_channels= 16)
        self.residual_block_ir_3 = MultiScaleResidualBlock(in_channels=48,out_channels= 16)
        
        self.residual_block_vis_1 = NoLapResidualBlock(in_channels=16,out_channels= 16)
        self.residual_block_vis_2 = NoLapResidualBlock(in_channels=32,out_channels= 16)
        self.residual_block_vis_3 = NoLapResidualBlock(in_channels=48,out_channels= 16)
        
        self.highOrderInteraction_1 = EnhancedHighOrderInteraction(16,16)
        self.highOrderInteraction_2 = EnhancedHighOrderInteraction(16,16)
        self.highOrderInteraction_3 = EnhancedHighOrderInteraction(16,16)
        
        # 自适应特征选择机制
        self.adaptive_fusion_1 = AdaptiveFeatureSelection(16)
        self.adaptive_fusion_2 = AdaptiveFeatureSelection(16)
        self.adaptive_fusion_3 = AdaptiveFeatureSelection(16)
        # 减少特征数
        self.compress_ir_0 = ConvLayer(64, 32, 1, 1)
        self.compress_ir_1 = ConvLayer(32, 16, 1, 1)
        self.compress_ir_2 = ConvLayer(16, 8, 1, 1)
        self.compress_ir_3 = ConvLayer(8, 1, 1, 1)
        
        self.compress_vis_0 = ConvLayer(64, 32, 1, 1)
        self.compress_vis_1 = ConvLayer(32, 16, 1, 1)
        self.compress_vis_2 = ConvLayer(16, 8, 1, 1)
        self.compress_vis_3 = ConvLayer(8, 1, 1, 1)
       
        # lll_ViT
        self.attention = lll_ViT()
        
        self.vit_bn_vis = nn.BatchNorm2d(6) # 96 /16
        self.vit_bn_ir = nn.BatchNorm2d(6)
        
        self.vit_vis_channel_adjust = ConvLayer(6,64,1,1)
        self.vit_ir_channel_adjust = ConvLayer(6,64,1,1)
        # 动态设置BatchNorm通道数
        self.cat_bn = nn.BatchNorm2d(128)
        
        # 使用新的ViT增强解码器
        self.encoder_channels = [16, 1, 64]
        self.decoder_channels = [32, 16]
        
        self.vit_enhanced_decoder = ViTEnhancedDecoder(
            encoder_channels=self.encoder_channels,
            decoder_channels=self.decoder_channels,
            vit_patch_size=8,
            vit_num_heads=4,
            vit_depth=4  # 调试1，把vit的深度变为4---> 2，原来是6
        )
        
        # 特征融合模块
        self.fusion_conv_ir = nn.Sequential(
            # ConvLayer(64,64,3,1),
            ConvLayer(64,32,3,1),
            ConvLayer(32,16,3,1)
        )
        self.fusion_conv_vis = nn.Sequential(
            # ConvLayer(64,64,3,1),
            ConvLayer(64,32,3,1),
            ConvLayer(32,16,3,1)
        )
       
        # 通道调整层
        self.adjust_mixdecoder_channels = nn.Sequential(
            ConvLayer(3, 16, 1, 1),
            ConvLayer(16, 32, 1, 1),
            ConvLayer(32, 64, 1, 1)
        )
        
        # 输出层
        self.conv_out_0 = ConvLayer(128, 64, 3, 1,use_bn=True)
        self.conv_out_1 = ConvLayer(64, 32, 3, 1,use_bn=True)    
        self.conv_out_2 = ConvLayer(32, 16, 3, 1,use_bn=True)
        self.conv_out_3 = ConvLayer(16, 8, 3, 1,use_bn=True)
        self.conv_out_4 = ConvLayer(8, 1, 1, 1, is_last=True,use_bn=False)
    
    def prepare_mix_decoder_features(self, x_ir, x_vis, x_ir_m, x_vis_m ,x_ir_feature, x_vis_feature):
        """准备MixDecoder所需的特征列表"""
        # 全局特征（红外）
        global_feat = [
            self.fusion_conv_ir(x_ir),          # 浅层特征                  
            x_ir_m ,# 中层特征 
            x_ir_feature, # 深层特征
        ]
        
        # 局部特征（可见光）
        local_feat = [
            self.fusion_conv_vis(x_vis),        # 浅层特征
            x_vis_m ,                    # 中层特征
            x_ir_feature,                          # 深层特征
        ]
        
        return global_feat, local_feat
        
    def feature_fusion(self, f1, f2, g):
        """融合全局上下文和局部细节"""
        # 使用全局特征调制局部特征
        f1_modulated = f1 * torch.sigmoid(g)
        f2_modulated = f2 * torch.sigmoid(g)
        
        # 融合两种不同的局部特征表示
        fused_local = 0.6 * f1_modulated + 0.4 * f2_modulated
        
        # 添加残差连接
        return fused_local + f1

    def forward(self, vi, ir, return_features=False):
        vi = vi[:,:1,:,:] # 对可见光取Y通道
        H_img = vi.shape[2]
        W_img = vi.shape[3]
        
        H_patch = 4 # 修改原来为16
        W_patch = 4
        H_num = H_img // H_patch
        W_num = W_img // W_patch
        
        # 如果需要返回特征，初始化特征字典
        if return_features:
            features_dict = {}
    
        x_in_ir = self.conv_in_ir(ir)
        x_in_vis = self.conv_in_vis(vi)
        
        x_in_ir = self.conv_in_down_ir(x_in_ir)
        x_in_vis = self.conv_in_down_vis(x_in_vis)
        
        # 双分支提取模态特征
        double_branch_ir_1 = self.residual_block_ir_1(x_in_ir)
        double_branch_vis_1 = self.residual_block_vis_1(x_in_vis)
        
        # 第一层高阶交互
        double_branch_high_vis_1, double_branch_high_ir_1 = self.highOrderInteraction_1(
            double_branch_vis_1, double_branch_ir_1, 1, 1
        )
        
        # ==================== 添加自适应特征选择 ====================
        # 对第一层高阶交互的输出进行自适应融合
        double_branch_high_vis_1 = self.adaptive_fusion_1(
            double_branch_high_vis_1, # 主特征
            double_branch_high_ir_1 # 辅助特征
        )
        double_branch_high_ir_1 = self.adaptive_fusion_1(
            double_branch_high_ir_1, 
            double_branch_high_vis_1
        )
        # =========================================================
        
        double_branch_ir_2 = self.residual_block_ir_2(
            torch.cat([double_branch_ir_1, double_branch_high_ir_1], dim=1)
        )
        double_branch_vis_2 = self.residual_block_vis_2(
            torch.cat([double_branch_vis_1, double_branch_high_vis_1], dim=1)
        )
        
        # 第二层高阶交互
        double_branch_high_vis_2, double_branch_high_ir_2 = self.highOrderInteraction_2(
            double_branch_vis_2, double_branch_ir_2, 2, 2
        )
        
        # ==================== 添加自适应特征选择 ====================
        # 对第二层高阶交互的输出进行自适应融合
        double_branch_high_vis_2 = self.adaptive_fusion_2(
            double_branch_high_vis_2, 
            double_branch_high_ir_2
        )
        double_branch_high_ir_2 = self.adaptive_fusion_2(
            double_branch_high_ir_2, 
            double_branch_high_vis_2
        )
        # =========================================================
        
        double_branch_ir_3 = self.residual_block_ir_3(
            torch.cat([double_branch_ir_2, double_branch_high_ir_2, double_branch_ir_1], dim=1)
        )
        double_branch_vis_3 = self.residual_block_vis_3(
            torch.cat([double_branch_vis_2, double_branch_high_vis_2, double_branch_vis_1], dim=1)
        )
        
        # 第三层高阶交互
        double_branch_high_vis_3, double_branch_high_ir_3 = self.highOrderInteraction_3(
            double_branch_vis_3, double_branch_ir_3, 3, 3
        )
        
        # ==================== 添加自适应特征选择 ====================
        # 对第三层高阶交互的输出进行自适应融合
        double_branch_high_vis_3 = self.adaptive_fusion_3(
            double_branch_high_vis_3, 
            double_branch_high_ir_3
        )
        double_branch_high_ir_3 = self.adaptive_fusion_3(
            double_branch_high_ir_3, 
            double_branch_high_vis_3
        )
        # =========================================================
        
        # # 记录需要监控的特征
        # if return_features:
        #     features_dict['double_branch_high_vis_3'] = double_branch_high_vis_3
        #     features_dict['double_branch_high_ir_3'] = double_branch_high_ir_3
            
        # 特征拼接
        x_ir = torch.cat([
            double_branch_ir_3, double_branch_ir_2,
            double_branch_ir_1, double_branch_high_ir_3
        ], dim=1) # 16*4 = 64通道
        
        x_vis = torch.cat([
            double_branch_vis_3, double_branch_vis_2,
            double_branch_vis_1, double_branch_high_vis_3
        ], dim=1) # 16*4 = 64通道
        
        # 特征压缩
        x_ir_m = self.compress_ir_0(x_ir)  
        x_ir_m = self.compress_ir_1(x_ir_m)     
        x_ir_m = self.compress_ir_2(x_ir_m)    
        x_ir_m = self.compress_ir_3(x_ir_m)     
            
        x_vis_m = self.compress_vis_0(x_vis)     
        x_vis_m = self.compress_vis_1(x_vis_m)   
        x_vis_m = self.compress_vis_2(x_vis_m)   
        x_vis_m = self.compress_vis_3(x_vis_m)
        
        # # 在ViT处理前添加详细的数值监控
        # def detailed_monitor(tensor, name, stage):
        #     has_nan = torch.isnan(tensor).any()
        #     has_inf = torch.isinf(tensor).any()
        #     min_val = tensor.min().item()
        #     max_val = tensor.max().item()
        #     mean_val = tensor.mean().item()
            
        #     if has_nan or has_inf:
        #         print(f"🚨 {stage}: {name} - NaN: {has_nan}, Inf: {has_inf}, Range: [{min_val:.4f}, {max_val:.4f}], Mean: {mean_val:.4f}")
                
        #         # 修复数值问题
        #         tensor = torch.nan_to_num(tensor, nan=0.0, posinf=max(5.0, max_val), neginf=min(-5.0, min_val))
        #         tensor = torch.clamp(tensor, -10.0, 10.0)
            
        #     return tensor
        # # 监控关键节点
        # x_ir_m = detailed_monitor(x_ir_m, "x_ir_m", "ViT输入前")
        # x_vis_m = detailed_monitor(x_vis_m, "x_vis_m", "ViT输入前")
        
        # lll_ViT处理
        fusion_dict = {'q': x_ir_m, 'k': x_vis_m, 'v': x_vis_m}
        fusion_result = self.attention(fusion_dict) 
        
        x_vis_transformer = fusion_result["v"]
        x_ir_transformer = fusion_result["q"]
    
        # # 记录transformer特征
        # if return_features:
        #     features_dict['x_vis_transformer'] = x_vis_transformer
        #     features_dict['x_ir_transformer'] = x_ir_transformer
            
        # 重排和归一化
        x_vis_transformer = rearrange(
            x_vis_transformer, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)', 
            h=H_num, w=W_num, p1=H_patch, p2=W_patch
        )  
        x_ir_transformer = rearrange(
            x_ir_transformer, 'b (h w) (p1 p2 c) -> b c (h p1) (w p2)', 
            h=H_num, w=W_num, p1=H_patch, p2=W_patch
        ) 
        
        x_vis_transformer = self.vit_bn_vis(x_vis_transformer)
        x_ir_transformer = self.vit_bn_ir(x_ir_transformer)
        
        # 新增
        x_vis_transformer = self.vit_vis_channel_adjust(x_vis_transformer)
        x_ir_transformer = self.vit_ir_channel_adjust(x_ir_transformer)
        
        # 特征增强
        x_vis_feature = x_vis_transformer * x_vis  # 64通道
        x_ir_feature = x_ir_transformer * x_ir     # 64通道

        # # 记录激活前的特征
        # if return_features:
        #     features_dict['x_vis_feature'] = x_vis_feature
        #     features_dict['x_ir_feature'] = x_ir_feature
            
        x_vis_feature = F.leaky_relu(x_vis_feature, negative_slope=0.01, inplace=True)  # 64通道
        x_ir_feature = F.leaky_relu(x_ir_feature, negative_slope=0.01, inplace=True)    # 64通道
        
        # 准备MixDecoder输入特征，输入特征有重复问题。调试
        # global_feat, local_feat = self.prepare_mix_decoder_features(
        #     x_ir, x_vis, x_ir_feature, x_vis_feature, x_ir_m, x_vis_m
        # )
        # 通道数依次为：64、1、64
        global_feat, local_feat = self.prepare_mix_decoder_features(
            x_ir, x_vis, x_ir_m, x_vis_m ,x_ir_feature, x_vis_feature
        )
        
        # 使用ViT增强解码器进行特征融合
        fuse_out1, fuse_out2, local_out1, local_out2, global_out = self.vit_enhanced_decoder(
            (global_feat, local_feat)
        )
        
        # 多尺度特征融合
        final_feature = self.feature_fusion(fuse_out1, fuse_out2, global_out)  # 3通道
        
        # 调整MixDecoder输出通道数
        final_feature_adjusted = self.adjust_mixdecoder_channels(final_feature)  # 3 -> 64通道
        
            
        # 特征融合
        x_out = torch.cat([final_feature_adjusted, x_vis_feature], dim=1)  # 128通道
        x_out = self.cat_bn(x_out)
        
        # 输出处理
        x_out = self.conv_out_0(x_out)  # 128 -> 64        
        x_out = self.conv_out_1(x_out)  # 64 -> 32          
        x_out = self.conv_out_2(x_out)  # 32 -> 16          
        x_out = self.conv_out_3(x_out)  # 16 -> 8
        x_out = self.conv_out_4(x_out)  # 8 -> 1

        # 最终激活
        x_out = torch.sigmoid(x_out)
        
        # 根据参数决定返回内容
        if return_features:
            # 添加MixDecoder输出到特征字典
            features_dict.update({
                'fuse_out1': fuse_out1,
                'fuse_out2': fuse_out2,
                'local_out1': local_out1,
                'local_out2': local_out2,
                'global_out': global_out,
                'final_feature': final_feature,
                'final_feature_adjusted': final_feature_adjusted
            })
            return x_out, features_dict
        else:
            return x_out
