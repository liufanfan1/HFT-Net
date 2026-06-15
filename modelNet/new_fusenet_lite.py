# /24085403037/24085403037/HitFusion/modelNet/new_fusenet_lite.py

import torch
import torch.nn as nn
import torch.nn.functional as F


# ============================================================
# 可见光可靠性与红外热显著性自适应模态调制模块
# ============================================================
class ReliabilityModulation(nn.Module):
    def __init__(self, local_kernel=31, lum_mu=0.5, lum_sigma=0.25, lum_min_rel=0.15, eps=1e-6):
        super().__init__()
        self.local_kernel = local_kernel
        self.lum_mu = float(lum_mu)
        self.lum_sigma = float(lum_sigma)
        self.lum_min_rel = float(lum_min_rel)
        self.eps = eps
        sobel_x_weight = torch.tensor([
            [[-1., 0., 1.],
             [-2., 0., 2.],
             [-1., 0., 1.]]
        ]).view(1, 1, 3, 3)
        sobel_y_weight = torch.tensor([
            [[-1., -2., -1.],
             [0., 0., 0.],
             [1., 2., 1.]]
        ]).view(1, 1, 3, 3)
        self.register_buffer('sobel_x_weight', sobel_x_weight)
        self.register_buffer('sobel_y_weight', sobel_y_weight)
        self.pool = nn.AvgPool2d(kernel_size=local_kernel, stride=1, padding=local_kernel // 2)

    def normalize(self, x, eps=None):
        eps = eps or self.eps
        b, c, h, w = x.shape
        x_flat = x.reshape(b, c, -1)
        x_min = x_flat.min(dim=-1, keepdim=True)[0]
        x_max = x_flat.max(dim=-1, keepdim=True)[0]
        denom = (x_max - x_min).clamp(min=eps)
        x_norm = (x_flat - x_min) / denom
        return x_norm.reshape(b, c, h, w)

    def sobel_response(self, x):
        x = F.pad(x, (1, 1, 1, 1), mode='reflect')
        grad_x = F.conv2d(x, self.sobel_x_weight).abs()
        grad_y = F.conv2d(x, self.sobel_y_weight).abs()
        return grad_x + grad_y

    def local_std(self, x):
        mean = self.pool(x)
        mean_sq = self.pool(x * x)
        var = (mean_sq - mean * mean).clamp(min=0.0)
        return torch.sqrt(var + self.eps)

    def forward(self, vi, ir):
        vi_gray = vi[:, :1] if vi.shape[1] > 1 else vi
        vi_gray = vi_gray.clamp(0.0, 1.0)
        ir = ir.clamp(0.0, 1.0)

        brightness = self.pool(vi_gray)
        sigma = max(self.lum_sigma, self.eps)
        R_lum = torch.exp(-((brightness - self.lum_mu) ** 2) / (2.0 * sigma * sigma))
        R_lum = self.lum_min_rel + (1.0 - self.lum_min_rel) * R_lum
        R_lum = R_lum.clamp(0.0, 1.0)
        R_edge = self.normalize(self.sobel_response(vi_gray))
        R_vi = (R_lum * R_edge).clamp(0.0, 1.0)

        local_ir = self.pool(ir)
        thermal_contrast = F.relu(ir - local_ir)
        S_ir = self.normalize(0.5 * ir + 0.5 * thermal_contrast)
        E_ir = self.normalize(self.sobel_response(ir))
        dark_score = 1.0 - vi_gray.mean(dim=[2, 3], keepdim=True)
        return R_vi, S_ir, R_edge, E_ir, R_lum, dark_score


class AdaptiveModalityModulator(nn.Module):
    def __init__(
        self,
        lambda_rel=0.5,
        gate_mode='conservative',
        use_dark_score=True,
        use_visible_reliability=True,
        use_infrared_saliency=True,
        semantic_bias=0.3,
        boundary_bias=0.5,
        min_modality_weight=0.1,
        eps=1e-6,
    ):
        super().__init__()
        self.lambda_rel = lambda_rel
        self.gate_mode = gate_mode
        self.use_dark_score = use_dark_score
        self.use_visible_reliability = use_visible_reliability
        self.use_infrared_saliency = use_infrared_saliency
        self.eps = eps
        self.semantic_bias = semantic_bias
        self.boundary_bias = boundary_bias
        self.min_modality_weight = min_modality_weight

    def forward(self, prior_maps, R_vi, S_ir, R_edge, E_ir, R_lum, dark_score):
        P_fg = prior_maps[:, 0:1]
        P_bg = prior_maps[:, 1:2]
        P_bd = prior_maps[:, 2:3]

        R_vi = R_vi.clamp(0.0, 1.0) if self.use_visible_reliability else torch.zeros_like(P_fg)
        R_edge = R_edge.clamp(0.0, 1.0) if self.use_visible_reliability else torch.zeros_like(P_fg)
        R_lum = R_lum.clamp(0.0, 1.0) if self.use_visible_reliability else torch.zeros_like(P_fg)
        S_ir = S_ir.clamp(0.0, 1.0) if self.use_infrared_saliency else torch.zeros_like(P_fg)
        E_ir = E_ir.clamp(0.0, 1.0) if self.use_infrared_saliency else torch.zeros_like(P_fg)

        vi_gate = P_bg * R_vi + P_bd * R_edge * R_lum
        ir_gate = P_fg * (1.0 + S_ir) + P_bd * E_ir + (1.0 - R_lum) * S_ir
        vi_gate = vi_gate.clamp_min(0.0)
        ir_gate = ir_gate.clamp_min(0.0)

        return {
            'ir_gate': ir_gate,
            'vi_gate': vi_gate,
            'ir_gate_prior': ir_gate,
            'vi_gate_prior': vi_gate,
            'R_ir': S_ir,
            'ir_score': ir_gate,
            'vi_score': vi_gate,
            'W_ir': ir_gate,
            'W_vi': vi_gate,
        }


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


# 学生网络内部的轻量区域生成器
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
    def __init__(
        self,
        channels,
        use_reliability=False,
        lambda_rel=0.5,
        gate_mode='conservative',
        use_dark_score=True,
        use_visible_reliability=True,
        use_infrared_saliency=True,
        semantic_bias=0.3,
        boundary_bias=0.5,
        min_modality_weight=0.1,
    ):
        super().__init__()
        self.use_reliability = use_reliability
        self.lambda_rel = lambda_rel
        self.ir_gate = nn.Sequential(
            ConvBNAct(channels * 2, channels, kernel_size=1, padding=0, act=True),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.vis_gate = nn.Sequential(
            ConvBNAct(channels * 2, channels, kernel_size=1, padding=0, act=True),
            nn.Conv2d(channels, channels, kernel_size=1),
            nn.Sigmoid(),
        )
        self.mix = nn.Sequential(
            ConvBNAct(channels * 2, channels, kernel_size=1, padding=0, act=True),
            LiteResidualBlock(channels),
            SEBlock(channels),
        )
        if use_reliability:
            self.modulator = AdaptiveModalityModulator(
                lambda_rel=lambda_rel,
                gate_mode=gate_mode,
                use_dark_score=use_dark_score,
                use_visible_reliability=use_visible_reliability,
                use_infrared_saliency=use_infrared_saliency,
                semantic_bias=semantic_bias,
                boundary_bias=boundary_bias,
                min_modality_weight=min_modality_weight,
            )

    def forward(self, ir_feat, vis_feat, prior_maps=None, R_vi=None, S_ir=None, E_vi=None, E_ir=None, R_lum=None, dark_score=None):
        ir_gate = self.ir_gate(torch.cat([ir_feat, vis_feat], dim=1))
        vis_gate = self.vis_gate(torch.cat([ir_feat, vis_feat], dim=1))

        if prior_maps is not None:
            if prior_maps.shape[1] != 3:
                raise ValueError('prior_maps must have 3 channels: foreground/background/boundary.')
            if prior_maps.shape[2:] != ir_feat.shape[2:]:
                prior_maps = F.interpolate(prior_maps, size=ir_feat.shape[2:], mode='bilinear', align_corners=False)
            fg = prior_maps[:, 0:1]
            bg = prior_maps[:, 1:2]
            bd = prior_maps[:, 2:3]

            if self.use_reliability and R_vi is not None and hasattr(self, 'modulator'):
                modulation = self.modulator(prior_maps, R_vi, S_ir, E_vi, E_ir, R_lum, dark_score)
                rel_ir_gate = modulation['ir_gate'].clamp_min(0.0)
                rel_vi_gate = modulation['vi_gate'].clamp_min(0.0)
                ir_gate = ir_gate * (1.0 + self.lambda_rel * rel_ir_gate)
                vis_gate = vis_gate * (1.0 + self.lambda_rel * rel_vi_gate)
            else:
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
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)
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
    def __init__(self, stem_channels=16, fusion_channels=24, context_channels=32, decode_channels=24,
                 use_reliability=False, reliability_kernel=31, lambda_rel=0.5,
                 reliability_gate_mode='conservative', reliability_use_dark_score=True,
                 reliability_use_visible_reliability=True, reliability_use_infrared_saliency=True,
                 reliability_semantic_bias=0.3, reliability_boundary_bias=0.5,
                 reliability_min_modality_weight=0.1,
                 reliability_lum_mu=0.5, reliability_lum_sigma=0.25, reliability_lum_min_rel=0.15,
                 use_mutual_distill=False):
        super().__init__()
        self.use_reliability = use_reliability
        self.use_mutual_distill = use_mutual_distill
        self.stem_ir = ConvBNAct(1, stem_channels, kernel_size=3, stride=2)
        self.stem_vis = ConvBNAct(1, stem_channels, kernel_size=3, stride=2)

        self.ir_encoder = DownsampleBlock(stem_channels, fusion_channels)
        self.vis_encoder = DownsampleBlock(stem_channels, fusion_channels)

        self.cross_fusion = CrossModalFusion(
            fusion_channels,
            use_reliability=use_reliability,
            lambda_rel=lambda_rel,
            gate_mode=reliability_gate_mode,
            use_dark_score=reliability_use_dark_score,
            use_visible_reliability=reliability_use_visible_reliability,
            use_infrared_saliency=reliability_use_infrared_saliency,
            semantic_bias=reliability_semantic_bias,
            boundary_bias=reliability_boundary_bias,
            min_modality_weight=reliability_min_modality_weight,
        )
        if use_reliability:
            self.reliability = ReliabilityModulation(
                local_kernel=reliability_kernel,
                lum_mu=reliability_lum_mu,
                lum_sigma=reliability_lum_sigma,
                lum_min_rel=reliability_lum_min_rel,
            )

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
        if use_mutual_distill:
            self.semantic_proj_mid = ConvBNAct(fusion_channels, 128, kernel_size=1, stride=1, padding=0, act=True)
            self.semantic_proj_high = ConvBNAct(decode_channels, 128, kernel_size=1, stride=1, padding=0, act=True)

    def forward(self, vi, ir, return_aux=False, return_reliability=False):
        vi_single = vi[:, :1]
        
        R_vi, S_ir, E_vi, E_ir, R_lum, dark_score = None, None, None, None, None, None
        if self.use_reliability and hasattr(self, 'reliability'):
            R_vi, S_ir, E_vi, E_ir, R_lum, dark_score = self.reliability(vi_single, ir)
        
        ir_half = self.stem_ir(ir)
        vis_half = self.stem_vis(vi_single)
        ir_quarter = self.ir_encoder(ir_half)
        vis_quarter = self.vis_encoder(vis_half)
        prior_logits_quarter, prior_quarter = self.prior_head_quarter(
            torch.cat([ir_quarter, vis_quarter], dim=1)
        )
        
        R_vi_q, S_ir_q, E_vi_q, E_ir_q, R_lum_q, dark_score_q = None, None, None, None, None, None
        if self.use_reliability and R_vi is not None:
            R_vi_q = F.interpolate(R_vi, size=ir_quarter.shape[2:], mode='bilinear', align_corners=False)
            S_ir_q = F.interpolate(S_ir, size=ir_quarter.shape[2:], mode='bilinear', align_corners=False)
            E_vi_q = F.interpolate(E_vi, size=ir_quarter.shape[2:], mode='bilinear', align_corners=False)
            E_ir_q = F.interpolate(E_ir, size=ir_quarter.shape[2:], mode='bilinear', align_corners=False)
            R_lum_q = F.interpolate(R_lum, size=ir_quarter.shape[2:], mode='bilinear', align_corners=False)
            dark_score_q = F.interpolate(dark_score, size=ir_quarter.shape[2:], mode='bilinear', align_corners=False)
        
        fused_quarter, ir_quarter, vis_quarter = self.cross_fusion(
            ir_quarter, vis_quarter, prior_maps=prior_quarter,
            R_vi=R_vi_q, S_ir=S_ir_q, E_vi=E_vi_q, E_ir=E_ir_q, R_lum=R_lum_q, dark_score=dark_score_q
        )
        context_quarter = self.global_context(fused_quarter)
        bottleneck = torch.cat([ir_quarter, vis_quarter, fused_quarter, context_quarter], dim=1)
        bottleneck = self.bottleneck(bottleneck)
        
        aux_quarter = self.aux_head_quarter(bottleneck)
        
        prior_quarter_up = F.interpolate(prior_quarter, size=ir_half.shape[2:], mode='bilinear', align_corners=False)
        decode_half = F.interpolate(bottleneck, size=ir_half.shape[2:], mode='bilinear', align_corners=False)
        decode_half = torch.cat([decode_half, ir_half, vis_half, prior_quarter_up], dim=1)
        decode_half = self.decode_half(decode_half)
        
        aux_half = self.aux_head_half(decode_half)

        prior_logits_half, prior_half = self.prior_head_half(
            torch.cat([decode_half, prior_quarter_up], dim=1)
        )
        decode_half = self.prior_refine_half(torch.cat([decode_half, prior_half], dim=1))
        semantic_mid = None
        semantic_high = None
        if self.use_mutual_distill:
            semantic_mid = self.semantic_proj_mid(fused_quarter)
            semantic_high = self.semantic_proj_high(bottleneck)
        
        decode_full = F.interpolate(decode_half, scale_factor=2, mode='bilinear', align_corners=False)
        out = self.decode_full(decode_full)

        reliability_payload = None
        if return_reliability and R_vi is not None:
            reliability_maps = {
                'r_vi': R_vi,
                's_ir': S_ir,
                'e_vi': E_vi,
                'e_ir': E_ir,
                'r_lum': R_lum,
                'dark_score': dark_score,
            }
            reliability_payload = {
                'R_vi': R_vi,
                'S_ir': S_ir,
                'E_vi': E_vi,
                'E_ir': E_ir,
                'R_lum': R_lum,
                'dark_score': dark_score,
                'reliability_maps': reliability_maps,
            }
        
        if return_aux:
            ret = {'main': out, 'aux_half': aux_half, 'aux_quarter': aux_quarter,
                   'prior_half': prior_half, 'prior_quarter': prior_quarter,
                   'prior_logits_half': prior_logits_half, 'prior_logits_quarter': prior_logits_quarter}
            if semantic_mid is not None:
                ret.update({'semantic_mid': semantic_mid, 'semantic_high': semantic_high})
            if reliability_payload is not None:
                ret.update(reliability_payload)
            return ret
        
        if reliability_payload is not None:
            ret = {
                'main': out,
            }
            ret.update(reliability_payload)
            if semantic_mid is not None:
                ret.update({'semantic_mid': semantic_mid, 'semantic_high': semantic_high})
            return ret
        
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
    
    print("\n=== Test with reliability enabled ===")
    model_rel = FusionNetLite(use_reliability=True)
    out_rel = model_rel(vi, ir, return_reliability=True)
    print(f"main: {out_rel['main'].shape}")
    print(f"R_vi range: [{out_rel['R_vi'].min():.3f}, {out_rel['R_vi'].max():.3f}]")
    print(f"S_ir range: [{out_rel['S_ir'].min():.3f}, {out_rel['S_ir'].max():.3f}]")
    print(f"dark_score: {out_rel['dark_score'].item():.3f}")
