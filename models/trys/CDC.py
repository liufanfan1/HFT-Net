import math
import torch
import torch.nn.functional as F
from torch import nn
from torch.nn import Parameter
from .gaussian import BrightnessAdaptiveGaussian
## 实现细节
# 是一个水平-垂直交叉方向卷积层，专门用于增强对图像中水平和垂直方向空间模式（如横向边缘、纵向纹理等）的捕捉能力。
class Conv2d_Hori_Veri_Cross(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=0.7):

        super(Conv2d_Hori_Veri_Cross, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 5), stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.theta = theta

    def forward(self, x):
        [C_out, C_in, H_k, W_k] = self.conv.weight.shape
        tensor_zeros = torch.FloatTensor(C_out, C_in, 1).fill_(0).cuda()
        # 1. 交叉形状卷积核的构建
        conv_weight = torch.cat((tensor_zeros, self.conv.weight[:, :, :, 0], tensor_zeros, self.conv.weight[:, :, :, 1],
                                 self.conv.weight[:, :, :, 2], self.conv.weight[:, :, :, 3], tensor_zeros,
                                 self.conv.weight[:, :, :, 4], tensor_zeros), 2)
        conv_weight = conv_weight.contiguous().view(C_out, C_in, 3, 3)
        # 交叉核结构：重组后的 3x3 卷积核呈现“十字形”
        # [0, w0, 0]
        # [w1, w2, w3]
        # [0, w4, 0] 这种结构使卷积操作更关注水平（中间行 w1-w3）和垂直（中间列 w0, w2, w4）方向的空间关联。
        out_normal = F.conv2d(input=x, weight=conv_weight, bias=self.conv.bias, stride=self.conv.stride,
                              padding=self.conv.padding)
        # 步骤2：特征差异增强（可选，由 theta 控制）
        if math.fabs(self.theta - 0.0) < 1e-8:
            return out_normal
        else:
            # pdb.set_trace()
            [C_out, C_in, kernel_size, kernel_size] = self.conv.weight.shape
            kernel_diff = self.conv.weight.sum(2).sum(2)
            kernel_diff = kernel_diff[:, :, None, None]
            out_diff = F.conv2d(input=x, weight=kernel_diff, bias=self.conv.bias, stride=self.conv.stride, padding=0,
                                groups=self.conv.groups)

            return out_normal - self.theta * out_diff # 同时通过 out_normal - theta*out_diff 增强不同区域的特征差异（类似边缘增强效果），提升对水平和垂直边缘、纹理的敏感度。

# 是一个对角线交叉方向卷积层，专门用于增强对图像中对角线方向空间模式（如斜向边缘、对角线纹理等）的捕捉能力。
class Conv2d_Diag_Cross(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=0.7):

        super(Conv2d_Diag_Cross, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=(1, 5), stride=stride, padding=padding,
                              dilation=dilation, groups=groups, bias=bias)
        self.theta = theta

    def forward(self, x):

        [C_out, C_in, H_k, W_k] = self.conv.weight.shape
        tensor_zeros = torch.FloatTensor(C_out, C_in, 1).fill_(0).cuda()
        # 对角线交叉核结构：重组后的 3x3 卷积核呈现“对角线十字形”
        # [w0, 0, w1]
        # [0, w2, 0]
        # [w3, 0, w4]
        conv_weight = torch.cat((self.conv.weight[:, :, :, 0], tensor_zeros, self.conv.weight[:, :, :, 1], tensor_zeros,
                                 self.conv.weight[:, :, :, 2], tensor_zeros, self.conv.weight[:, :, :, 3], tensor_zeros,
                                 self.conv.weight[:, :, :, 4]), 2)
        conv_weight = conv_weight.contiguous().view(C_out, C_in, 3, 3)

        out_normal = F.conv2d(input=x, weight=conv_weight, bias=self.conv.bias, stride=self.conv.stride,
                              padding=self.conv.padding)

        if math.fabs(self.theta - 0.0) < 1e-8:
            return out_normal
        else:
            # pdb.set_trace()
            [C_out, C_in, kernel_size, kernel_size] = self.conv.weight.shape
            kernel_diff = self.conv.weight.sum(2).sum(2)
            kernel_diff = kernel_diff[:, :, None, None]
            out_diff = F.conv2d(input=x, weight=kernel_diff, bias=self.conv.bias, stride=self.conv.stride, padding=0,
                                groups=self.conv.groups)
            #  输出 = 基础特征 - theta*差异特征（增强对角线方向特征的对比度）
            return out_normal - self.theta * out_diff

# 这是一个辅助函数，用于创建默认的卷积层，简化代码编写。
def default_conv(in_channels, out_channels, kernel_size,stride=1, bias=True):
    return nn.Conv2d(
        in_channels, out_channels, kernel_size,
        padding=(kernel_size//2),stride=stride, bias=bias)
    
    
    
    
## 实现模块
   
# 这是一个基于方向感知卷积的视觉增强模块，通过结合传统的CDC卷积和多方向交叉卷积来增强特征提取能力
# 设计目的：同时捕捉图像中的多种方向特征（水平、垂直和对角线），增强模型对边缘和纹理的感知能力
class cdc_vg(nn.Module):
    def __init__(self, mid_ch, theta=0.7):

        super(cdc_vg, self).__init__()

        self.cdc = Conv2d_cd(mid_ch, mid_ch, kernel_size=3, stride=1, padding=1, bias=False, theta= theta)
        self.cdc_bn = nn.BatchNorm2d(mid_ch)
        self.cdc_act = nn.PReLU()
        # 两个方向感知卷积层（水平-垂直交叉卷积 h_conv 和对角线交叉卷积 d_conv）
        self.h_conv = Conv2d_Hori_Veri_Cross(in_channels=mid_ch, out_channels=mid_ch, kernel_size=3, stride=1, padding=1, bias=False, theta=theta)
        self.d_conv = Conv2d_Diag_Cross(in_channels=mid_ch, out_channels=mid_ch, kernel_size=3, stride=1, padding=1, bias=False, theta=theta)
        self.vg_bn = nn.BatchNorm2d(mid_ch)
        self.vg_act = nn.PReLU()

        # self.HP_branch = Parameter(torch.FloatTensor(1))

    def forward(self, x):
        out_0 = self.cdc_act(self.cdc_bn(self.cdc(x)))

        out1 = self.h_conv(out_0)
        out2 = self.d_conv(out_0)
        out = self.vg_act(self.vg_bn(0.5 * out1 + 0.5 * out2))
        # out = out1 + out2
        return out + x


# cdcconv 是一个多方向交叉卷积融合模块，用于增强特征提取的方向感知能力，
# 核心功能是通过水平-垂直交叉卷积与对角线交叉卷积的动态融合，捕捉图像中的多方向空间模式（如边缘、纹理等），
class cdcconv(nn.Module):
    def __init__(self, in_channels, out_channels, theta=0.8):

        super(cdcconv, self).__init__()

        self.h_conv = Conv2d_Hori_Veri_Cross(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1, bias=False, theta=theta)
        self.d_conv = Conv2d_Diag_Cross(in_channels=in_channels, out_channels=out_channels, kernel_size=3, stride=1, padding=1, bias=False, theta=theta)
        # 2. 可学习的权重参数，用于动态平衡两个方向卷积的贡献
        self.HP_branch = Parameter(torch.FloatTensor(1)) # 可学习的权重参数，用于动态平衡两个方向卷积的贡献
         # 只有在通道数不匹配时才创建调整层
        self.adjust_channel = None
        if in_channels != out_channels:
            self.adjust_channel = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=1, padding=0, bias=False)

    def forward(self, x):
        out1 = self.h_conv(x) # 水平-垂直方向特征
        out2 = self.d_conv(x) # 对角线方向特征
        
        out = torch.sigmoid(self.HP_branch) * out1 + (1 - torch.sigmoid(self.HP_branch)) * out2# 动态加权融合
        # 通道数不匹配时使用调整层，否则直接添加
        if self.adjust_channel is not None:
            out = out + self.adjust_channel(x)
        else:
            out = out + x
        # out = out1 + out2
        return out

# 这是一个中心差分卷积层（Central Difference Convolution），用于增强特征的边缘感知能力。
# 工作原理：在标准卷积的基础上，添加了中心差分操作来增强特征的差异性
# 关键参数：theta 参数控制差分操作的强度，值为0时退化为普通卷积
class Conv2d_cd(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1,
                 padding=1, dilation=1, groups=1, bias=False, theta=0.7):

        super(Conv2d_cd, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding, dilation=dilation, groups=groups, bias=bias)
        self.theta = theta

    def forward(self, x):
        out_normal = self.conv(x)

        if math.fabs(self.theta - 0.0) < 1e-8:
            return out_normal
        else:
            #pdb.set_trace()
            [C_out,C_in, kernel_size,kernel_size] = self.conv.weight.shape
            kernel_diff = self.conv.weight.sum(2).sum(2)
            kernel_diff = kernel_diff[:, :, None, None]
            out_diff = F.conv2d(input=x, weight=kernel_diff, bias=self.conv.bias, stride=self.conv.stride, padding=0, groups=self.conv.groups)

            return out_normal - self.theta * out_diff
# 这是一个结合了 CDC 卷积的残差块，用于深层网络中的特征提取和增强。
class ResBlock_cdc(nn.Module):
    def __init__(
        self, conv, n_feats, kernel_size,
        bias=True, bn=False, act=nn.PReLU(), res_scale=1, theta=0.8):

        super(ResBlock_cdc, self).__init__()
        m = []
        for i in range(2):
            m.append(conv(n_feats, n_feats, kernel_size, bias=bias))
            if bn:
                m.append(nn.BatchNorm2d(n_feats))
            if i == 0:
                m.append(act)
                
        # 标准残差路径
        # 创建了一个由两层卷积组成的序列 self.body
        # 第一层：卷积 → (可选的批归一化) → 激活函数(PReLU)
        # 第二层：卷积 → (可选的批归一化)
        # 设置 res_scale 参数用于控制残差的缩放比例

        self.body = nn.Sequential(*m)
        self.res_scale = res_scale
        # 水平-垂直方向特征路径
        self.h_conv = Conv2d_Hori_Veri_Cross(in_channels=n_feats, out_channels=n_feats, kernel_size=3,
                                             stride=1, padding=1, bias=False, theta=theta)
        # 对角线方向特征路径
        self.d_conv = Conv2d_Diag_Cross(in_channels=n_feats, out_channels=n_feats, kernel_size=3, stride=1,
                                        padding=1, bias=False, theta=theta)
        self.gaussian_processor = BrightnessAdaptiveGaussian(in_channels=n_feats)
        # self.HP_branch = Parameter(torch.FloatTensor(1))

    def forward(self, x):
        # 标准残差路径处理
        res = self.body(x).mul(self.res_scale) # 主路径特征提取并缩放
        res += x # # 与原始输入进行残差连接
        
        x_vis = self.gaussian_processor(x)
        #  多方向特征提取
        out1 = self.h_conv(x_vis) # # 提取水平-垂直方向特征
        out2 = self.d_conv(x_vis) # 提取对角线方向特征
        # out = torch.sigmoid(self.HP_branch) * out1 + (1 - torch.sigmoid(self.HP_branch)) * out2
        out = out1 + out2

        res += x + out

        return res
    # 输入特征 x 同时进入三条处理路径：标准残差路径、水平-垂直方向路径和对角线方向路径

