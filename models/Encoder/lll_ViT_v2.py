# 加上频率
import torch
import torch.nn.functional as F
import torch.nn as nn
from einops import rearrange
from torch import Tensor
from einops.layers.torch import Rearrange
from utils.time import model_timer

# 输出图像的尺寸时198 x 198  原先
# vit_emb_size: int = 64        # 嵌入维度,每个图像块的编码难度，决定了特征表示能力。调大增强模型表示能力，但增加计算开销。调小，可以减小模型容量，但是可能无法充分提取跨模态特征。
# vit_num_heads: int = 4         # 多头注意力头数，多组独立的注意力机制，学习不同视角的特征关系。 调大可以提升模型捕捉复杂关系的能力，但增加计算复杂度。调小则降低计算需求，但可能限制模型表达能力。
# vit_patch_size: int = 8       # 图像分块大小（16×16）：将图像分割为块的大小，决定局部信息粒度。需要细节保留（可见光优势） → 调小（4）。需要热目标突出（红外优势） → 调大（16）
# vit_in_channels: int = 1       # 输入通道（单通道）：输入的是单通道灰度图，保持1，直接输入双模太，改为2.
# vit_depth: int = 6             # CAFFN多轮交互次数（×K中的K）：作用：特征提取的深度，决定感受野大小。根据数据集的大小来调整
# vit_forward_expansion = 4      # 前馈网络扩展倍数。作用：前馈网络的中间层维度扩展倍数（emb_size × expansion）。调大：增强非线性变换能力，能学习更复杂的融合函数。调小：减少参数，加快训练，可能欠拟合
# vit_forward_drop_p = 0.        # 前馈网络dropout概率：在前馈网络上应用Dropout。通常与vit_drop_p设置相同值，保持同步。
# vit_drop_p = 0.                # 注意力dropout概率：在注意力权重上应用Dropout，防止过拟合。调大：增加正则化，防止过拟合，但可能降低注意力学习效率。

# 方案 A:细节保留型（适合纹理丰富的场景）经与方案A和方案B比较发现方案A合适。
vit_emb_size: int = 96        # 嵌入维度
vit_num_heads: int = 6         # 多头注意力头数
vit_patch_size: int = 4       # 图像分块大小（16×16）
vit_in_channels: int = 1       # 输入通道（单通道）
vit_depth: int = 2             # CAFFN多轮交互次数（×K中的K）
vit_forward_expansion = 2      # 前馈网络扩展倍数
vit_forward_drop_p = 0.0        # 前馈网络dropout概率
vit_drop_p = 0.0                # 注意力dropout概率
# # 方案 B：热目标增强型（适合突出热目标）
# # vit_emb_size: int = 64        # 嵌入维度
# # vit_num_heads: int = 4         # 多头注意力头数
# # vit_patch_size: int = 8       # 图像分块大小（16×16）
# # vit_in_channels: int = 1       # 输入通道（单通道）
# # vit_depth: int = 4             # CAFFN多轮交互次数（×K中的K）
# # vit_forward_expansion = 4      # 前馈网络扩展倍数
# # vit_forward_drop_p = 0.05        # 前馈网络dropout概率
# # vit_drop_p = 0.05                # 注意力dropout概率
# # 方案 C：平衡通用型
# vit_emb_size: int = 64        # 嵌入维度
# vit_num_heads: int = 4         # 多头注意力头数
# vit_patch_size: int = 8       # 图像分块大小（16×16）
# vit_in_channels: int = 1       # 输入通道（单通道）
# vit_depth: int = 4             # CAFFN多轮交互次数（×K中的K）
# vit_forward_expansion = 4      # 前馈网络扩展倍数
# vit_forward_drop_p = 0.05        # 前馈网络dropout概率
# vit_drop_p = 0.05                # 注意力dropout概率
# 频域处理模块 - 确保输入输出维度一致
class FrequencyDomainProcessor(nn.Module):
    """频域处理模块：在频域增强特征表示"""
    def __init__(self, emb_size: int):
        super().__init__()
        self.emb_size = emb_size
        # 频域注意力权重
        self.freq_attention = nn.Sequential(
            nn.Linear(emb_size, emb_size // 2),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Linear(emb_size // 2, emb_size),
            nn.Sigmoid()
        )
        # 频域滤波器
        self.freq_filter = nn.Parameter(torch.ones(1, 1, emb_size))
        # 高频增强参数
        self.high_freq_boost = nn.Parameter(torch.tensor(1.0))
        
    def forward(self, x: Tensor) -> Tensor:
        """
        输入: x (B, N, E) - 空间域特征
        输出: 频域增强后的特征 (B, N, E) - 确保维度不变
        """
        B, N, E = x.shape
        
        # 检查输入维度
        if N <= 1:
            # 如果序列长度太小，跳过频域处理
            return x
            
        # 1. 空间域转频域 (沿序列维度做FFT)
        # 使用float32确保数值稳定性
        x_float = x.float()
        x_fft = torch.fft.fft(x_float, dim=1, norm='ortho')
        
        # 2. 分离幅度和相位
        magnitude = torch.abs(x_fft)
        phase = torch.angle(x_fft)
        
        # 3. 频域注意力机制
        freq_attn = self.freq_attention(magnitude)
        magnitude_enhanced = magnitude * freq_attn
        
        # 4. 频域滤波
        magnitude_filtered = magnitude_enhanced * self.freq_filter
        
        # 5. 高频增强 (对高频分量进行增强)
        # 创建高频掩码 (后半部分为高频)
        high_freq_mask = torch.linspace(0, 1, N, device=x.device).unsqueeze(0).unsqueeze(-1)
        magnitude_boosted = magnitude_filtered * (1 + self.high_freq_boost * high_freq_mask)
            
        # 6. 限制幅度范围，防止数值不稳定
        magnitude_boosted = torch.clamp(magnitude_boosted, 0.0, 10.0)
        
        # 7. 重建复数信号
        real = magnitude_boosted * torch.cos(phase)
        imag = magnitude_boosted * torch.sin(phase)
        
        # 安全地构建复数张量
        x_fft_enhanced = torch.view_as_complex(torch.stack([real, imag], dim=-1))
        
        # 8. 逆FFT回到空间域
        x_enhanced = torch.fft.ifft(x_fft_enhanced, dim=1, norm='ortho').real
        
        # 确保输出维度与输入一致
        if x_enhanced.shape != x.shape:
            print(f"[WARNING] FrequencyDomainProcessor: 维度不匹配, 输入 {x.shape}, 输出 {x_enhanced.shape}")
            # 如果维度不匹配，使用插值调整大小
            if x_enhanced.shape[1] < x.shape[1]:
                # 上采样
                x_enhanced = F.interpolate(x_enhanced.transpose(1, 2), size=x.shape[1], 
                                         mode='linear', align_corners=False).transpose(1, 2)
            else:
                # 下采样
                x_enhanced = F.interpolate(x_enhanced.transpose(1, 2), size=x.shape[1], 
                                         mode='linear', align_corners=False).transpose(1, 2)
        
        # 转换回原始数据类型
        x_enhanced = x_enhanced.to(x.dtype)
        
        # 9. 残差连接
        output = x + 0.1 * x_enhanced
        
        # 数值稳定性检查
        if torch.isnan(output).any() or torch.isinf(output).any():
            print(f"[WARNING] FrequencyDomainProcessor: 输出包含NaN/Inf值")
            output = torch.where(torch.isnan(output) | torch.isinf(output), torch.zeros_like(output), output)
            
        return output


# 简化的频域处理模块 - 避免维度问题
class SimpleFrequencyProcessor(nn.Module):
    """简化的频域处理：只在特征维度进行变换，避免序列长度变化"""
    def __init__(self, emb_size: int):
        super().__init__()
        self.emb_size = emb_size
        
        # 频域注意力
        self.freq_attention = nn.Sequential(
            nn.Linear(emb_size, emb_size // 2),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Linear(emb_size // 2, emb_size),
            nn.Sigmoid()
        )
        
    def forward(self, x: Tensor) -> Tensor:
        """
        在特征维度进行频域变换，保持序列长度不变
        """
        B, N, E = x.shape
        
        if E <= 1:
            return x
            
        # 在特征维度进行FFT
        x_float = x.float().transpose(1, 2)  # (B, E, N)
        x_fft = torch.fft.fft(x_float, dim=1, norm='ortho')  # 在特征维度
        
        # 分离幅度和相位
        magnitude = torch.abs(x_fft)
        phase = torch.angle(x_fft)
        
        # 频域注意力
        freq_attn = self.freq_attention(magnitude.transpose(1, 2)).transpose(1, 2)
        magnitude_enhanced = magnitude * freq_attn
        
        # 重建
        real = magnitude_enhanced * torch.cos(phase)
        imag = magnitude_enhanced * torch.sin(phase)
        x_fft_enhanced = torch.view_as_complex(torch.stack([real, imag], dim=-1))
        
        # 逆变换
        x_enhanced = torch.fft.ifft(x_fft_enhanced, dim=1, norm='ortho').real
        x_enhanced = x_enhanced.transpose(1, 2).to(x.dtype)  # (B, N, E)
        
        # 残差连接
        output = x + 0.1 * x_enhanced
        
        return output


# 功能：增强对正特征的响应，提升特征表达能力
class StarReLU(nn.Module):
    """StarReLU激活函数：增强对正特征的响应，提升特征表达能力"""
    def __init__(self, scale_value=1.0, bias_value=0.0,
                 scale_learnable=True, bias_learnable=True,
                 mode=None, inplace=False):
        super().__init__()
        self.inplace = inplace
        self.relu = nn.ReLU(inplace=inplace)
        self.scale = nn.Parameter(scale_value * torch.ones(1), requires_grad=scale_learnable)
        self.bias = nn.Parameter(bias_value * torch.ones(1), requires_grad=bias_learnable)

    def forward(self, x):
        # 数值稳定性处理
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"[WARNING] StarReLU: 输入包含NaN/Inf值")
            x = torch.where(torch.isnan(x) | torch.isinf(x), torch.zeros_like(x), x)
        
        x_clamped = torch.clamp(x, -100.0, 100.0)
        relu_x = self.relu(x_clamped)
        relu_x_clamped = torch.clamp(relu_x, 0.0, 100.0)
        squared = relu_x_clamped ** 2
        squared_clamped = torch.clamp(squared, 0.0, 10000.0)
        result = self.scale * squared_clamped + self.bias
        
        if torch.isnan(result).any() or torch.isinf(result).any():
            print(f"[WARNING] StarReLU: 输出包含NaN/Inf值")
            result = torch.where(torch.isnan(result) | torch.isinf(result), torch.zeros_like(result), result)
        
        return result


# 基础模块：图像分块嵌入（使用修复的频域处理）
class NaPatchEmbedding(nn.Module):
    def __init__(self, in_channels: int = 1, patch_size: int = 16, emb_size: int = 256, use_simple_freq: bool = True):
        self.patch_size = patch_size
        super().__init__()
        self.projection = nn.Sequential(
            nn.Conv2d(in_channels, emb_size, kernel_size=patch_size, stride=patch_size),
            Rearrange('b e (h) (w) -> b (h w) e'),
        )
        # 使用简化的频域处理避免维度问题
        if use_simple_freq:
            self.freq_processor = SimpleFrequencyProcessor(emb_size)
        else:
            self.freq_processor = FrequencyDomainProcessor(emb_size)

    def forward(self, dict):
        q_img = dict["q"]  
        _, _, H, W = q_img.shape
        H_patch = H // self.patch_size
        W_patch = W // self.patch_size
        
        q = self.projection(q_img)  
        v = self.projection(dict["v"])  
        k = v
        
        # 频域增强 - 添加维度检查
        q_original_shape = q.shape
        q = self.freq_processor(q)
        if q.shape != q_original_shape:
            print(f"[WARNING] NaPatchEmbedding: q 形状改变 {q_original_shape} -> {q.shape}")
            q = F.interpolate(q.transpose(1, 2), size=q_original_shape[1], mode='linear').transpose(1, 2)
        
        v_original_shape = v.shape
        v = self.freq_processor(v)
        if v.shape != v_original_shape:
            print(f"[WARNING] NaPatchEmbedding: v 形状改变 {v_original_shape} -> {v.shape}")
            v = F.interpolate(v.transpose(1, 2), size=v_original_shape[1], mode='linear').transpose(1, 2)
        
        k = v
        
        return {
            "q": q, "k": k, "v": v,
            "H_patch": H_patch, "W_patch": W_patch
        }


# 相关位置嵌入 --------------------------
class CorrPositionEmbedding(nn.Module):
    def __init__(self, emb_size: int, patch_size: int, use_simple_freq: bool = True):
        super().__init__()
        self.emb_size = emb_size
        self.patch_size = patch_size
        self.corr_linear = nn.Linear(1, emb_size)
        self.relu = nn.LeakyReLU(negative_slope=0.1)
        self.bias_ir = nn.Parameter(torch.randn(1, 1, emb_size))
        self.bias_vis = nn.Parameter(torch.randn(1, 1, emb_size))
        # 使用简化的频域处理
        if use_simple_freq:
            self.freq_processor = SimpleFrequencyProcessor(emb_size)
        else:
            self.freq_processor = FrequencyDomainProcessor(emb_size)

    def compute_patch_coords(self, H_patch: int, W_patch: int, device: torch.device):
        i = torch.arange(H_patch, device=device).unsqueeze(1).repeat(1, W_patch)
        j = torch.arange(W_patch, device=device).unsqueeze(0).repeat(H_patch, 1)
        x = i * self.patch_size + self.patch_size // 2
        y = j * self.patch_size + self.patch_size // 2
        return torch.stack([x.flatten(), y.flatten()], dim=-1)

    def compute_corr_matrix(self, coords: Tensor):
        coords_float = coords.float()
        dist = torch.cdist(coords_float, coords_float, p=2)
        # dist = torch.clamp(dist, min=1e-6)
        # return (1.0 / dist).unsqueeze(-1)
         # 关键修复：更安全的最小距离设置
        dist = torch.clamp(dist, min=1.0, max=1000.0)  # 大幅提高最小值
        
        # 使用指数衰减替代直接倒数，避免数值爆炸
        corr = torch.exp(-dist / 5.0)  # 使用指数函数，数值更稳定
        
        return corr.unsqueeze(-1)

    def forward(self, dict):
        q = dict["q"]
        v = dict["v"]
        # 在位置编码前添加严格的数值检查
        def safe_check(tensor, name):
            if torch.isnan(tensor).any() or torch.isinf(tensor).any():
                print(f"🚨 {name} 在位置编码前已包含NaN/Inf!")
                return torch.nan_to_num(tensor, nan=0.0, posinf=5.0, neginf=-5.0)
            return tensor
        q = safe_check(q, "q")
        v = safe_check(v, "v")
        
        H_patch, W_patch = dict["H_patch"], dict["W_patch"]
        B, N, _ = q.shape
        device = q.device

        coords = self.compute_patch_coords(H_patch, W_patch, device)
        corr = self.compute_corr_matrix(coords)
        corr = torch.clamp(corr, max=10.0)
        corr_emb = self.relu(self.corr_linear(corr))
        corr_emb = torch.clamp(corr_emb, min=-1.0, max=1.0)
        
        q_einsum = torch.einsum('bne, nme -> bme', q, corr_emb)
        q_einsum = torch.clamp(q_einsum, min=-5.0, max=5.0)
        q_pos = q + q_einsum + self.bias_ir
        
        v_einsum = torch.einsum('bne, nme -> bme', v, corr_emb)
        v_einsum = torch.clamp(v_einsum, min=-5.0, max=5.0)
        v_pos = v + v_einsum + self.bias_vis

        # 频域增强位置嵌入 - 添加维度检查
        q_original_shape = q_pos.shape
        q_pos = self.freq_processor(q_pos)
        if q_pos.shape != q_original_shape:
            print(f"[WARNING] CorrPositionEmbedding: q_pos 形状改变 {q_original_shape} -> {q_pos.shape}")
            q_pos = F.interpolate(q_pos.transpose(1, 2), size=q_original_shape[1], mode='linear').transpose(1, 2)
        
        v_original_shape = v_pos.shape
        v_pos = self.freq_processor(v_pos)
        if v_pos.shape != v_original_shape:
            print(f"[WARNING] CorrPositionEmbedding: v_pos 形状改变 {v_original_shape} -> {v_pos.shape}")
            v_pos = F.interpolate(v_pos.transpose(1, 2), size=v_original_shape[1], mode='linear').transpose(1, 2)

        if torch.isnan(q_pos).any() or torch.isinf(q_pos).any():
            print(f"[WARNING] CorrPositionEmbedding: q_pos包含NaN/Inf")
        return {
            "q": q_pos, "k": v_pos, "v": v_pos,
            "H_patch": H_patch, "W_patch": W_patch
        }


# DIB模块（使用修复的频域处理）
class DIB(nn.Module):
    def __init__(self, emb_size: int, num_heads: int, drop_p: float = 0., forward_expansion: int = 4, forward_drop_p: float = 0., use_simple_freq: bool = True):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        
        self.q_linear = nn.Linear(emb_size, emb_size)
        self.k_linear = nn.Linear(emb_size, emb_size)
        self.v_linear = nn.Linear(emb_size, emb_size)
        
        self.att_drop = nn.Dropout(drop_p)
        self.norm1 = nn.LayerNorm(emb_size)
        self.norm2 = nn.LayerNorm(emb_size)
        self.mlp = nn.Sequential(
            nn.Linear(emb_size, forward_expansion * emb_size),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(forward_drop_p),
            nn.Linear(forward_expansion * emb_size, emb_size),
        )
        # 使用简化的频域处理
        if use_simple_freq:
            self.freq_processor = SimpleFrequencyProcessor(emb_size)
        else:
            self.freq_processor = FrequencyDomainProcessor(emb_size)

    def forward(self, x: Tensor) -> Tensor:
        if torch.isnan(x).any() or torch.isinf(x).any():
            print(f"[WARNING] DIB: 输入包含NaN/Inf值")
            x = torch.where(torch.isnan(x) | torch.isinf(x), torch.zeros_like(x), x)
            
        residual1 = x
        x_norm = self.norm1(x)
        
        q = rearrange(self.q_linear(x_norm), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.k_linear(x_norm), "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(self.v_linear(x_norm), "b n (h d) -> b h n d", h=self.num_heads)
        
        d_k = self.emb_size // self.num_heads
        energy = torch.einsum('bhqd, bhkd -> bhqk', q, k)
        att = F.softmax(energy / (d_k ** 0.5), dim=-1)
        att = self.att_drop(att)
        
        out_att = torch.einsum('bhal, bhlv -> bhav', att, v)
        out_att = rearrange(out_att, "b h n d -> b n (h d)")
        out1 = out_att + residual1

        residual2 = out1
        out_mlp = self.mlp(self.norm2(out1))
        
        out_final = out_mlp + residual2
        
        # 频域增强 - 添加维度检查
        original_shape = out_final.shape
        out_final = self.freq_processor(out_final)
        if out_final.shape != original_shape:
            print(f"[WARNING] DIB: 输出形状改变 {original_shape} -> {out_final.shape}")
            out_final = F.interpolate(out_final.transpose(1, 2), size=original_shape[1], mode='linear').transpose(1, 2)
        
        return out_final


# CIIB模块（使用修复的频域处理）
class CIIB(nn.Module):
    def __init__(self, emb_size: int, num_heads: int, drop_p: float = 0., forward_expansion: int = 4, forward_drop_p: float = 0., use_simple_freq: bool = True):
        super().__init__()
        self.emb_size = emb_size
        self.num_heads = num_heads
        
        self.q_linear = nn.Linear(emb_size, emb_size)
        self.k_linear = nn.Linear(emb_size, emb_size)
        self.v_linear = nn.Linear(emb_size, emb_size)
        
        self.att_drop = nn.Dropout(drop_p)
        self.norm1 = nn.LayerNorm(emb_size)
        self.norm2 = nn.LayerNorm(emb_size)
        self.mlp = nn.Sequential(
            nn.Linear(emb_size, forward_expansion * emb_size),
            nn.LeakyReLU(negative_slope=0.1),
            nn.Dropout(forward_drop_p),
            nn.Linear(forward_expansion * emb_size, emb_size),
        )
        # 使用简化的频域处理
        if use_simple_freq:
            self.freq_processor = SimpleFrequencyProcessor(emb_size)
        else:
            self.freq_processor = FrequencyDomainProcessor(emb_size)

    def forward(self, q_A: Tensor, kv_B: Tensor) -> Tensor:
        if torch.isnan(q_A).any() or torch.isinf(q_A).any():
            print(f"[WARNING] CIIB: q_A包含NaN/Inf值")
            q_A = torch.where(torch.isnan(q_A) | torch.isinf(q_A), torch.zeros_like(q_A), q_A)
        if torch.isnan(kv_B).any() or torch.isinf(kv_B).any():
            print(f"[WARNING] CIIB: kv_B包含NaN/Inf值")
            kv_B = torch.where(torch.isnan(kv_B) | torch.isinf(kv_B), torch.zeros_like(kv_B), kv_B)
            
        residual1 = kv_B
        kv_B_norm = self.norm1(kv_B)
        
        q = rearrange(self.q_linear(q_A), "b n (h d) -> b h n d", h=self.num_heads)
        k = rearrange(self.k_linear(kv_B_norm), "b n (h d) -> b h n d", h=self.num_heads)
        v = rearrange(self.v_linear(kv_B_norm), "b n (h d) -> b h n d", h=self.num_heads)
        
        d_k = self.emb_size // self.num_heads
        energy = torch.einsum('bhqd, bhkd -> bhqk', q, k)
        att = F.softmax(energy / (d_k ** 0.5), dim=-1)
        att = self.att_drop(att)
        
        out_att = torch.einsum('bhal, bhlv -> bhav', att, v)
        out_att = rearrange(out_att, "b h n d -> b n (h d)")
        out1 = out_att + residual1

        residual2 = out1
        out_mlp = self.mlp(self.norm2(out1))
        
        out_final = out_mlp + residual2
        
        # 频域增强 - 添加维度检查
        original_shape = out_final.shape
        out_final = self.freq_processor(out_final)
        if out_final.shape != original_shape:
            print(f"[WARNING] CIIB: 输出形状改变 {original_shape} -> {out_final.shape}")
            out_final = F.interpolate(out_final.transpose(1, 2), size=original_shape[1], mode='linear').transpose(1, 2)
        
        return out_final


# CAFFN网络
class CAFFN(nn.Module):
    def __init__(self, emb_size: int, num_heads: int, depth: int, drop_p: float = 0., forward_expansion: int = 4, forward_drop_p: float = 0., use_simple_freq: bool = True):
        super().__init__()
        self.depth = depth
        self.ir_alpha = nn.Parameter(torch.tensor(0.5))
        self.vis_alpha = nn.Parameter(torch.tensor(0.3))
        # 调试 lll_vit_V2_CAFFN:将vis_beta换成sigmoid约束的per-channel门 没有之前全局标量好，但是会不会是损失函数没有调好呢,还是用全局标量权重参数
        # 全局标量权重参数，控制可见光特征在交叉注意力中的全局融合权重
        self.vis_beta = nn.Parameter(torch.tensor(0.5))
        #------------------
        # 通道级权重参数，为每个特征通道提供独立的融合权重
        # self.vis_beta_raw = nn.Parameter(torch.full((emb_size,), 0.0))
        # DIB自注意力
        self.dib_ir = DIB(emb_size, num_heads, drop_p, forward_expansion, forward_drop_p, use_simple_freq)
        self.dib_vis = DIB(emb_size, num_heads, drop_p, forward_expansion, forward_drop_p, use_simple_freq)
        # CIIB交叉注意力
        self.ciib_ir2vis = CIIB(emb_size, num_heads, drop_p, forward_expansion, forward_drop_p, use_simple_freq)
     
        self.ir_norm = nn.LayerNorm(emb_size)
        self.vis_norm = nn.LayerNorm(emb_size)
        self.ir_norm_step = nn.LayerNorm(emb_size)
        self.vis_norm_step = nn.LayerNorm(emb_size)
        self.ir_norm_cross = nn.LayerNorm(emb_size)
        self.vis_norm_cross = nn.LayerNorm(emb_size)
        
        # 使用简化的频域处理
        if use_simple_freq:
            self.global_freq_processor = SimpleFrequencyProcessor(emb_size) # 简化频域处理器
        else:
            self.global_freq_processor = FrequencyDomainProcessor(emb_size) # 完整频域处理器
        
    def forward(self, dict):
        ir = dict["q"]
        vis = dict["v"]
        H_patch, W_patch = dict["H_patch"], dict["W_patch"]
        
        # 计算受约束的门(广播到最后一维)
        # vis_beta = torch.sigmoid(self.vis_beta_raw)
        ir = self.ir_norm(ir)
        vis = self.vis_norm(vis)
        # 通道内自注意力多轮交互(DIB)
        for _ in range(self.depth):
            ir_residual = ir
            vis_residual = vis
            
            ir_dib = self.dib_ir(ir)
            vis_dib = self.dib_vis(vis)
            
            ir = ir_residual * (1 - self.ir_alpha) + ir_dib * self.ir_alpha
            vis = vis_residual * (1 - self.vis_alpha) + vis_dib * self.vis_alpha
            
            ir = self.ir_norm_step(ir)
            vis = self.vis_norm_step(vis)
            ir = torch.clamp(ir, -5.0, 5.0)
            vis = torch.clamp(vis, -5.0, 5.0)
        # 通道间交叉注意力多轮交互(CIIB)
        for _ in range(self.depth):
            ir_residual = ir
            vis_residual = vis
            # 用ir作为查询，vis作为键值，计算对vis的增强
            vis_ciib = self.ciib_ir2vis(q_A=ir, kv_B=vis)
            
            vis = vis_residual * (1 - self.vis_beta) + vis_ciib * self.vis_beta
            # vis = vis_residual * (1 - vis_beta) + vis_ciib * vis_beta
            
            ir = self.ir_norm_cross(ir)
            vis = self.vis_norm_cross(vis)
            ir = torch.clamp(ir, -5.0, 5.0)
            vis = torch.clamp(vis, -5.0, 5.0)
        
        # 全局频域增强 - 添加维度检查
        ir_original_shape = ir.shape
        ir = self.global_freq_processor(ir)
        if ir.shape != ir_original_shape:
            print(f"[WARNING] CAFFN: ir 形状改变 {ir_original_shape} -> {ir.shape}")
            ir = F.interpolate(ir.transpose(1, 2), size=ir_original_shape[1], mode='linear').transpose(1, 2)
            
        vis_original_shape = vis.shape
        vis = self.global_freq_processor(vis)
        if vis.shape != vis_original_shape:
            print(f"[WARNING] CAFFN: vis 形状改变 {vis_original_shape} -> {vis.shape}")
            vis = F.interpolate(vis.transpose(1, 2), size=vis_original_shape[1], mode='linear').transpose(1, 2)
        
        return {
            "q": ir, "k": vis, "v": vis,
            "H_patch": H_patch, "W_patch": W_patch
        }


# 最终模型
class lll_ViT(nn.Sequential):
    def __init__(self,
                 in_channels=vit_in_channels,
                 patch_size=vit_patch_size,
                 emb_size=vit_emb_size,
                 num_heads=vit_num_heads,
                 depth=vit_depth,
                 drop_p=vit_drop_p,
                 forward_expansion=vit_forward_expansion,
                 forward_drop_p=vit_forward_drop_p,
                 use_simple_freq: bool = False,  # 调试。使用复杂的频域处理 效果好。
                 **kwargs):
        super().__init__(
            NaPatchEmbedding(in_channels=in_channels, patch_size=patch_size, emb_size=emb_size, use_simple_freq=use_simple_freq),
            CorrPositionEmbedding(emb_size=emb_size, patch_size=patch_size, use_simple_freq=use_simple_freq),
            CAFFN(emb_size=emb_size, num_heads=num_heads, depth=depth,
                  drop_p=drop_p, forward_expansion=forward_expansion, forward_drop_p=forward_drop_p, use_simple_freq=use_simple_freq),
        )
# 🔥 红外特征处理优势
# 红外作为查询源（q_A=ir），利用其热目标检测优势引导融合
# 自注意力增强红外目标的显著性
# 🌟 可见光特征处理优势
# 可见光作为键值源（kv_B=vis），提供丰富的纹理和细节信息
# 通过交叉注意力将红外目标的引导信息与可见光细节结合
# ⚡ 频域增强的价值
# 在频域增强高频细节（可见光优势）
# 同时保持低频热目标信息（红外优势）
# 提升融合图像的质量和视觉效果
