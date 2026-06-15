import torch
import torch.nn as nn
import torch.nn.functional as F

# 3×3的卷积块
class ConvBNAct(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, act=True):
        super().__init__()
        if padding is None:
            padding = kernel_size // 2
        self.conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            bias=False,
        )
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True) if act else nn.Identity()

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.act(x)
        return x

# 深度可分离卷积
class DepthwiseSeparableConv(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, act=True):
        super().__init__()
        padding = kernel_size // 2
        self.depthwise = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            groups=in_channels,
            bias=False,
        )
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True) if act else nn.Identity()

    def forward(self, x):
        x = self.depthwise(x)
        x = self.pointwise(x)
        x = self.bn(x)
        x = self.act(x)
        return x

# 基于深度可分离卷积的残差卷积块
class LiteResidualBlock(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.conv1 = DepthwiseSeparableConv(channels, channels, kernel_size=3, act=True)
        self.conv2 = DepthwiseSeparableConv(channels, channels, kernel_size=3, act=False)
        self.act = nn.LeakyReLU(negative_slope=0.1, inplace=True)

    def forward(self, x):
        out = self.conv1(x)
        out = self.conv2(out)
        out = self.act(out + x)
        return out

# SE 通道注意力机制
class SEBlock(nn.Module):
    def __init__(self, channels, reduction=4):
        super().__init__()
        hidden = max(channels // reduction, 4)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x):
        scale = self.pool(x)
        scale = F.leaky_relu(self.fc1(scale), negative_slope=0.1, inplace=True)
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale

# 下采样块
class DownsampleBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.block = nn.Sequential(
            DepthwiseSeparableConv(in_channels, out_channels, kernel_size=3, stride=2, act=True),
            LiteResidualBlock(out_channels),
        )

    def forward(self, x):
        return self.block(x)


# 学生网络内部的轻量区域生成器。
# 训练时它模仿冻结分割教师生成的 foreground/background/boundary 区域先验；
# 推理时不再依赖教师网络，而是由该分支独立生成三张区域图。
class RegionPriorHead(nn.Module):
    def __init__(self, in_channels, hidden_channels=16, num_priors=3):
        super().__init__()
        self.block = nn.Sequential(
            DepthwiseSeparableConv(in_channels, hidden_channels, kernel_size=3, stride=1, act=True),
            LiteResidualBlock(hidden_channels),
            nn.Conv2d(hidden_channels, num_priors, kernel_size=1),
        )

    def forward(self, x):
        prior_logits = self.block(x)
        prior_maps = torch.sigmoid(prior_logits)
        return prior_logits, prior_maps


# 交叉融合模块
class CrossModalFusion(nn.Module):
    def __init__(self, channels):
        super().__init__()
        # 红外门控 ——> 生成红外图像的注意力门控权重
        self.ir_gate = nn.Sequential(
            ConvBNAct(channels * 2, channels, kernel_size=1, padding=0, act=True),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        # 可见光门控 与红外门控完全堆成
        self.vis_gate = nn.Sequential(
            ConvBNAct(channels * 2, channels, kernel_size=1, padding=0, act=True),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        # 融合两路特征并进一步提取
        self.mix = nn.Sequential(
            ConvBNAct(channels * 2, channels, kernel_size=1, padding=0, act=True),
            LiteResidualBlock(channels),
            SEBlock(channels),
        )

    def forward(self, ir_feat, vis_feat, prior_maps=None):
        merged = torch.cat([ir_feat, vis_feat], dim=1)

        ir_gate = self.ir_gate(merged)
        vis_gate = self.vis_gate(merged)

        if prior_maps is not None:
            if prior_maps.shape[1] != 3:
                raise ValueError('prior_maps must have 3 channels: foreground/background/boundary.')
            if prior_maps.shape[2:] != ir_feat.shape[2:]:
                prior_maps = F.interpolate(
                    prior_maps,
                    size=ir_feat.shape[2:],
                    mode='bilinear',
                    align_corners=False,
                )
            fg = prior_maps[:, 0:1] # 前景目标区域
            bg = prior_maps[:, 1:2] # 背景目标区域
            bd = prior_maps[:, 2:3] # 边缘目标区域

            # foreground 偏向增强 IR 显著目标；background 偏向保留 VI 结构纹理；
            # boundary 同时增强两路边缘响应。这里仅做轻量软调制，避免引入重注意力模块。
            ir_gate = ir_gate * (1.0 + 0.5 * fg + 0.25 * bd)
            vis_gate = vis_gate * (1.0 + 0.5 * bg + 0.25 * bd)

        ir_feat = ir_feat * ir_gate + ir_feat

        vis_feat = vis_feat * vis_gate + vis_feat
        
        fused = self.mix(torch.cat([ir_feat, vis_feat], dim=1))
        
        return fused, ir_feat, vis_feat

# 全局内容融合模块
class GlobalContextBlock(nn.Module):
    def __init__(self, in_channels, out_channels):
        super().__init__()
        # 平均池化层，对特征图进行二倍下采样
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
        # 特征提取块
        self.block = nn.Sequential(
            DepthwiseSeparableConv(in_channels, out_channels, kernel_size=3, stride=1, act=True),
            LiteResidualBlock(out_channels),
            SEBlock(out_channels),
        )

    def forward(self, x):
        x = self.pool(x)
        x = self.block(x)
        x = F.interpolate(x, scale_factor=2, mode='bilinear', align_corners=False)
        return x

# 融合网络
class FusionNetLite(nn.Module):
    def __init__(self, stem_channels=16, fusion_channels=24, context_channels=32, decode_channels=24):
        super().__init__()
        # Early downsampling keeps most computation off the full-resolution grid.
        self.stem_ir = ConvBNAct(1, stem_channels, kernel_size=3, stride=2)
        self.stem_vis = ConvBNAct(1, stem_channels, kernel_size=3, stride=2)

        self.ir_encoder = DownsampleBlock(stem_channels, fusion_channels)
        self.vis_encoder = DownsampleBlock(stem_channels, fusion_channels)

        self.cross_fusion = CrossModalFusion(fusion_channels)
        self.global_context = GlobalContextBlock(fusion_channels, context_channels)
        self.prior_head_quarter = RegionPriorHead(fusion_channels * 2, hidden_channels=16)

        bottleneck_channels = fusion_channels * 3 + context_channels
        self.bottleneck = nn.Sequential(
            ConvBNAct(bottleneck_channels, decode_channels, kernel_size=1, padding=0, act=True),
            LiteResidualBlock(decode_channels),
            SEBlock(decode_channels),
        )

        self.decode_half = nn.Sequential(
            DepthwiseSeparableConv(decode_channels + stem_channels * 2 + 3, 16, kernel_size=3, stride=1, act=True),
            LiteResidualBlock(16),
        )
        self.prior_head_half = RegionPriorHead(16 + 3, hidden_channels=16)
        self.prior_refine_half = nn.Sequential(
            DepthwiseSeparableConv(16 + 3, 16, kernel_size=3, stride=1, act=True),
            LiteResidualBlock(16),
        )
        self.decode_full = nn.Sequential(
            DepthwiseSeparableConv(16, 8, kernel_size=3, stride=1, act=True),
            nn.Conv2d(8, 1, kernel_size=1),
        )
        
        self.aux_head_quarter = nn.Sequential(
            ConvBNAct(decode_channels,8,kernel_size=3,stride=1,act=True),
            nn.Conv2d(8,1,kernel_size=1),
        )
        self.aux_head_half = nn.Sequential(
            DepthwiseSeparableConv(16,8,kernel_size=3,stride=1,act=True),
            nn.Conv2d(8,1,kernel_size=1),
        )

    def forward(self, vi, ir,return_aux=False):
        vi = vi[:, :1]
        
        # 特征提取。红外与可见光特征提取
        ir_half = self.stem_ir(ir)
        vis_half = self.stem_vis(vi)
        # 编码器
        ir_quarter = self.ir_encoder(ir_half)
        vis_quarter = self.vis_encoder(vis_half)
        # 教师网络不会出现在该 forward 中；所有区域图都来自学生分支，
        # 这样训练后期和推理阶段保持同一条无教师路径。
        prior_logits_quarter, prior_quarter = self.prior_head_quarter(
            torch.cat([ir_quarter, vis_quarter], dim=1)
        )
        # 跨模态融合
        fused_quarter, ir_quarter, vis_quarter = self.cross_fusion(
            ir_quarter,
            vis_quarter,
            prior_maps=prior_quarter,
        )
        # 全局上下文建模
        context_quarter = self.global_context(fused_quarter)
        # 拼接所有特征
        bottleneck = torch.cat([ir_quarter, vis_quarter, fused_quarter, context_quarter], dim=1)
        bottleneck = self.bottleneck(bottleneck)
        
        aux_quarter = self.aux_head_quarter(bottleneck)
        
        # 解码器阶段,1/2分辨率
        prior_quarter_up = F.interpolate(
            prior_quarter,
            size=ir_half.shape[2:],
            mode='bilinear',
            align_corners=False,
        )
        decode_half = F.interpolate(bottleneck, size=ir_half.shape[2:], mode='bilinear', align_corners=False)
        decode_half = torch.cat([decode_half, ir_half, vis_half, prior_quarter_up], dim=1)
        decode_half = self.decode_half(decode_half)
        
        aux_half = self.aux_head_half(decode_half)

        prior_logits_half, prior_half = self.prior_head_half(
            torch.cat([decode_half, prior_quarter_up], dim=1)
        )
        decode_half = self.prior_refine_half(torch.cat([decode_half, prior_half], dim=1))
        
        
        # 再上采样2倍。
        decode_full = F.interpolate(decode_half, scale_factor=2, mode='bilinear', align_corners=False)
        out = self.decode_full(decode_full)
        if return_aux:
            return{
                'main':out,
                'aux_half':aux_half,
                'aux_quarter':aux_quarter,
                'prior_half':prior_half,
                'prior_quarter':prior_quarter,
                'prior_logits_half':prior_logits_half,
                'prior_logits_quarter':prior_logits_quarter,
            }
        return out


if __name__ == "__main__":
    model = FusionNetLite()
    vi = torch.randn(1, 3, 480, 640)
    ir = torch.randn(1, 1, 480, 640)
    out = model(vi, ir)
    print(out.shape)
    aux = model(vi, ir, return_aux=True)
    for key, value in aux.items():
        print(key, value.shape)
