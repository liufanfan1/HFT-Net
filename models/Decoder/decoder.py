import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from models.Decoder.decoderA import MixDecoder, SFTLayer,UnetDecoder,Local8x8_fuse_head
from ..Encoder.lll_ViT_v2 import lll_ViT
from einops import rearrange
class ViTEnhancedDecoder(nn.Module):
    """
    结合MixDecoder和lll_ViT的新型特征融合解码器
    利用ViT的全局注意力机制增强特征融合能力
    """
    def __init__(
        self,
        encoder_channels,
        decoder_channels,
        vit_patch_size=4, # 8
        vit_num_heads=6,  # 4
        vit_depth=2, # 4
        vit_emb_size=None
    ):
        super(ViTEnhancedDecoder, self).__init__()
        
        self.encoder_channels = encoder_channels
        self.decoder_channels = decoder_channels
        
        # ViT参数
        self.vit_patch_size = vit_patch_size
        self.vit_num_heads = vit_num_heads
        self.vit_depth = vit_depth
        
        # 计算正确的输入通道数
        vit_in_channels = 2 * decoder_channels[-1]
        #vit_in_channels = decoder_channels[-1]
        
        # 如果未指定emb_size，则自动计算
        if vit_emb_size is None:
            vit_emb_size = vit_patch_size * vit_patch_size * decoder_channels[-1]
        
        # ViT注意力模块 - 用于增强特征融合
        self.vit_attention = lll_ViT(
            in_channels=vit_in_channels,
            patch_size=vit_patch_size,
            emb_size=vit_emb_size,
            num_heads=vit_num_heads,
            depth=vit_depth,
            drop_p=0.0, # 0.1
            forward_expansion=4
        )
        
        # 全局解码器分支
        self.global_decoder = self._build_unet_decoder()
        
        # 局部解码器分支（两个并行）
        self.local_decoder1 = self._build_unet_decoder()
        self.local_decoder2 = self._build_unet_decoder()
        
        # 增强的融合头，结合ViT输出
        self.enhanced_fuse_head1 = EnhancedFuseHead(
            mla_channels=decoder_channels[-1],
            mlahead_channels=decoder_channels[-1],
            vit_channels=decoder_channels[-1],
            out_channels=3
        )
        # 调试 换成其它得增强头
        # self.Local8x8_fuse_head1 = Local8x8_fuse_head(
        #     mla_channels=decoder_channels[-1],
        #     mlahead_channels=decoder_channels[-1],
        #     out_channels=3
        # )
        # self.Local8x8_fuse_head2 = Local8x8_fuse_head(
        #     mla_channels=decoder_channels[-1],
        #     mlahead_channels=decoder_channels[-1],
        #     out_channels=3
        # )
        self.enhanced_fuse_head2 = EnhancedFuseHead(
            mla_channels=decoder_channels[-1],
            mlahead_channels=decoder_channels[-1],
            vit_channels=decoder_channels[-1],
            out_channels=3,
            activate=nn.Softplus
        )
        
        # ViT后的特征调整层
        self.vit_feature_adjust = nn.Sequential(
            nn.Conv2d(decoder_channels[-1], decoder_channels[-1], 3, padding=1),
            nn.BatchNorm2d(decoder_channels[-1]),
            nn.ReLU(inplace=True)
        )
        
    def _build_unet_decoder(self):
        """构建类似UnetDecoder的结构"""
        from models.Decoder.decoderA import UnetDecoder
        return UnetDecoder(self.encoder_channels, self.decoder_channels)
    
    def apply_vit_attention(self, local_feat, global_feat):
        """
        应用ViT注意力机制增强特征融合
        """
        B, C, H, W = local_feat.shape
        
        # 确保尺寸是patch_size的倍数
        H_pad = (self.vit_patch_size - H % self.vit_patch_size) % self.vit_patch_size
        W_pad = (self.vit_patch_size - W % self.vit_patch_size) % self.vit_patch_size
        
        if H_pad > 0 or W_pad > 0:
            local_feat = F.pad(local_feat, (0, W_pad, 0, H_pad))
            global_feat = F.pad(global_feat, (0, W_pad, 0, H_pad))
            H_new, W_new = H + H_pad, W + W_pad
        else:
            H_new, W_new = H, W
        
        # 计算patch数量
        H_patches = H_new // self.vit_patch_size
        W_patches = W_new // self.vit_patch_size
        
        # 准备ViT输入
        vit_input = torch.cat([local_feat, global_feat], dim=1)  # 通道拼接
        vit_input = vit_input.reshape(B, -1, H_new, W_new)
        
        # 应用ViT注意力 调试 不行
        fusion_dict = {
            'q': vit_input, 
            'k': vit_input, 
            'v': vit_input
        }
        # 现在使用global_feat作为query，local_feat作为key和value
        # # 准备ViT输入
        # local_feat_reshaped = local_feat.reshape(B, -1, H_new, W_new)
        # global_feat_reshaped = global_feat.reshape(B, -1, H_new, W_new)
        
        # fusion_dict = {
        #     'q': global_feat_reshaped, # 红外
        #     'k': local_feat_reshaped, # 可见光
        #     'v': local_feat_reshaped
        # }
        vit_output = self.vit_attention(fusion_dict)
        
        # 提取增强后的特征
        enhanced_feat = vit_output["v"]
        
        # 重排回空间格式
        enhanced_feat = rearrange(
            enhanced_feat, 
            'b (h w) (p1 p2 c) -> b c (h p1) (w p2)',
            h=H_patches, w=W_patches, 
            p1=self.vit_patch_size, p2=self.vit_patch_size,
            c=C
        )
        
        # 裁剪回原始尺寸
        if H_pad > 0 or W_pad > 0:
            enhanced_feat = enhanced_feat[:, :, :H, :W]
        
        # 残差连接 调试 不行还是得恢复成之前得
        enhanced_feat = enhanced_feat + global_feat 
            
        return self.vit_feature_adjust(enhanced_feat)
    
    def forward(self, feature):
        """
        输入: feature = (global_feat, local_feat)
        global_feat: 红外特征列表
        local_feat: 可见光特征列表
        """
        global_feat, local_feat = feature
        
        # 全局解码器处理-为什么要复制特征，我直接用原始的特征不行吗
        #global_feat_copy = [f.clone() for f in global_feat]
        global_out, global_decoded = self.global_decoder(global_feat)
        
        # 局部解码器1处理
        local_feat_copy1 = [f.clone() for f in local_feat]
        local_out1, local_decoded1 = self.local_decoder1(local_feat_copy1)
        
        # 应用ViT注意力增强特征融合
        enhanced_local1 = self.apply_vit_attention(local_decoded1, global_decoded)
        # enhanced_local1 = self.apply_vit_attention(global_decoded, local_decoded1)
        # 局部解码器2处理
        local_feat_copy2 = [f.clone() for f in local_feat]
        local_out2, local_decoded2 = self.local_decoder2(local_feat_copy2)
        
        # 应用ViT注意力增强特征融合
        enhanced_local2 = self.apply_vit_attention(local_decoded2, global_decoded)
        # enhanced_local2 = self.apply_vit_attention(global_decoded, local_decoded2)
        # 使用增强的特征进行融合
        fuse_out1 = self.enhanced_fuse_head1(enhanced_local1, global_decoded)
        fuse_out2 = self.enhanced_fuse_head2(enhanced_local2, global_decoded)
        # fuse_out1 = self.Local8x8_fuse_head1(enhanced_local1, global_decoded)
        # fuse_out2 = self.Local8x8_fuse_head2(enhanced_local2, global_decoded)
        return fuse_out1, fuse_out2, local_out1, local_out2, global_out


class EnhancedFuseHead(nn.Module):
    """
    增强的融合头，结合ViT输出和传统SFT融合
    """
    def __init__(
        self,
        mla_channels=128,
        mlahead_channels=128,
        vit_channels=128,
        norm_layer=nn.BatchNorm2d,
        activate=nn.Identity,
        out_channels=3
    ):
        super(EnhancedFuseHead, self).__init__()
        self.channels = mla_channels
        self.head_channels = mlahead_channels
        self.vit_channels = vit_channels
        self.BatchNorm = norm_layer
        self.activate = activate()

        # 传统的SFT融合
        self.SFT_head = SFTLayer(self.head_channels)
        
        # ViT特征融合路径
        self.vit_fusion = nn.Sequential(
            nn.Conv2d(self.vit_channels, self.head_channels, 1),
            nn.BatchNorm2d(self.head_channels),
            nn.ReLU(inplace=True)
        )
        
        # 特征选择门控
        self.feature_gate = nn.Sequential(
            nn.Conv2d(self.head_channels * 2, self.head_channels, 1),
            nn.Sigmoid()
        )
        
        # 最终边缘提取
        self.edge_head = nn.Sequential(
            nn.Conv2d(self.head_channels, self.head_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(self.head_channels), 
            nn.ReLU(),
            nn.Conv2d(self.head_channels, 64, 3, padding=1, bias=False),
            nn.BatchNorm2d(64), 
            nn.ReLU(),
            nn.Conv2d(64, out_channels, 1)
        )

        # 初始化权重
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight.data)
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def forward(self, local_features, global_features, vit_features=None):
        # 传统的SFT融合
        sft_fused = self.SFT_head(local_features, global_features)
        
        # 如果有ViT特征，进行融合
        if vit_features is not None:
            vit_adjusted = self.vit_fusion(vit_features)
            
            # 特征门控融合
            combined = torch.cat([sft_fused, vit_adjusted], dim=1)
            gate_weights = self.feature_gate(combined)
            enhanced_fused = sft_fused * gate_weights + vit_adjusted * (1 - gate_weights)
        else:
            enhanced_fused = sft_fused
        
        # 边缘特征提取
        fuse_edge = self.edge_head(enhanced_fused)
        
        # 激活函数处理并返回
        return self.activate(fuse_edge)
