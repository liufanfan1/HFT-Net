#!/usr/bin/python
# -*- encoding: utf-8 -*-
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from math import exp 
from torch.autograd import Variable
_reduction_modes = ['none', 'mean', 'sum']

# 高斯窗口相关函数
def gaussian(window_size, sigma):
    gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
    return gauss/gauss.sum()

def create_window(window_size, channel=1):
    _1D_window = gaussian(window_size, 1.5).unsqueeze(1)
    _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
    window = _2D_window.expand(channel, 1, window_size, window_size).contiguous()
    return window
# 结构相似性指数(SSIM)损失函数计算：衡量两张图像的结构相似性，值越高表示图像越相似
def ssim(img1, img2, window_size=11, window=None, size_average=True, full=False, val_range=None):
    if val_range is None:
        if torch.max(img1) > 128:
            max_val = 255
        else:
            max_val = 1
 
        if torch.min(img1) < -0.5:
            min_val = -1
        else:
            min_val = 0
        L = max_val - min_val
    else:
        L = val_range
 
    padd = window_size // 2
    (_, channel, height, width) = img1.size()
    if window is None:
        real_size = min(window_size, height, width)
        window = create_window(real_size, channel=channel).to(img1.device)
 
    window = window.to(img1.device)

    mu1 = F.conv2d(img1, window, padding=padd, groups=channel)
    mu2 = F.conv2d(img2, window, padding=padd, groups=channel)
 
    mu1_sq = mu1.pow(2)
    mu2_sq = mu2.pow(2)
    mu1_mu2 = mu1 * mu2
 
    sigma1_sq = F.conv2d(img1 * img1, window, padding=padd, groups=channel) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, window, padding=padd, groups=channel) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, window, padding=padd, groups=channel) - mu1_mu2
 
    C1 = (0.01 * L) ** 2
    C2 = (0.03 * L) ** 2
 
    v1 = 2.0 * sigma12 + C2
    v2 = sigma1_sq + sigma2_sq + C2
    cs = torch.mean(v1 / v2)  
 
    ssim_map = ((2 * mu1_mu2 + C1) * v1) / ((mu1_sq + mu2_sq + C1) * v2)
 
    if size_average:
        ret = ssim_map.mean()
    else:
        ret = ssim_map.mean(1).mean(1).mean(1)
 
    if full:
        return ret, cs
    return ret # cs：反映了两张图像在对比度上的相似程度。ret：代表了完整的结构相似性指数，综合考虑了亮度、对比度、和结构信息的相似性。
# SSIM损失函数，封装
class SSIM(torch.nn.Module):
    def __init__(self, window_size=11, size_average=True, val_range=None):
        super(SSIM, self).__init__()
        self.window_size = window_size
        self.size_average = size_average
        self.val_range = val_range
        self.channel = 1
        self.window = create_window(window_size)
 
    def forward(self, img1, img2):
        (_, channel, _, _) = img1.size()
 
        if channel == self.channel and self.window.dtype == img1.dtype:
            window = self.window
        else:
            window = create_window(self.window_size, channel).to(img1.device).type(img1.dtype)
            self.window = window
            self.channel = channel
 
        return ssim(img1, img2, window=window, window_size=self.window_size, size_average=self.size_average)
# 计算图像的标准差，使用高斯窗口卷积计算图像的标准差
def std(img,  window_size=9):

    padd = window_size // 2
    (_, channel, height, width) = img.size()
    window = create_window(window_size, channel=channel).to(img.device)
    mu = F.conv2d(img, window, padding=padd, groups=channel)
    mu_sq = mu.pow(2)
    sigma1 = F.conv2d(img * img, window, padding=padd, groups=channel) - mu_sq

    return sigma1
# 融合损失函数
class Fusionloss(nn.Module):
    def __init__(self):
        super(Fusionloss, self).__init__()
        self.lapconv=Laplace()  
        self.ssim=SSIM()   

    def final_ssim(self, img_ir, img_vis, img_fuse):
        # 计算基础SSIM值
        ssim_ir = self.ssim(img_ir, img_fuse)
        ssim_vi = self.ssim(img_vis, img_fuse)
        # 计算局部标准差
        std_ir = std(img_ir)
        std_vi = std(img_vis)
        # 生成动态权重映射
        zero = torch.zeros_like(std_ir)
        one = torch.ones_like(std_vi)

        map1 = torch.where((std_ir - std_vi) > 0, one, zero)
        map2 = torch.where((std_ir - std_vi) >= 0, zero, one)
        # 加权融合SSIM
        ssim = map1 * ssim_ir + map2 * ssim_vi
        return ssim.mean()

    def forward(self,image_vis,image_ir,generate_img):
        
        image_y=image_vis[:,:1,:,:] #  提取可见光图像的Y通道(亮度分量)
        # 计算输入损失(L1损失)：通过保留输入图像中的显著特征（最大值）作为监督信号，确保融合图像不丢失关键信息。
            
        x_in_max=torch.max(image_y,image_ir) # # 取可见光亮度通道与红外图像的最大值
        
            
        loss_in=F.l1_loss(x_in_max,generate_img) # # 计算最大值图像与融合图像的L1损失
        
            
        # 计算结构相似性损失(SSIM损失)
        loss_ssim = self.final_ssim(image_ir, image_y, generate_img)
        loss_ssim = 1 - loss_ssim
        
        # 计算梯度损失
        # 提取输入图像和融合图像的梯度特征
        y_grad=self.lapconv(image_y)
        ir_grad=self.lapconv(image_ir) 
        generate_img_grad=self.lapconv(generate_img)

            
        x_grad_joint=torch.max(y_grad,ir_grad)
        loss_grad=F.l1_loss(x_grad_joint,generate_img_grad)
         
        # 梯度损失权重最高（10倍），表明模型训练优先保证边缘细节保留，其次是结构相似性和输入信息保留。
        loss_total=loss_in*0.5 + loss_grad + loss_ssim*5
        
        return loss_total,loss_in,loss_grad,loss_ssim
# 拉普拉斯算子，用于提取图像的边缘信息，计算梯度损失以保留边缘细节
class Laplace(nn.Module):
    def __init__(self):
        super(Laplace, self).__init__()
        lap_filter = [[0, 1, 0],
                    [1, -4, 1],
                    [0, 1, 0]]
        lap_filter = torch.FloatTensor(lap_filter).unsqueeze(0).unsqueeze(0)
        self.lap_filter = nn.Parameter(data=lap_filter, requires_grad=False).cuda()
    # 对输入的图像数据 x 应用拉普拉斯卷积核，进行卷积操作，然后取卷积结果的绝对值。通过这种方式提取图像的边缘信息，拉普拉斯算子对图像中的灰度突变较为敏感，能有效突出边缘部分。
    def forward(self,x):
        lap = F.conv2d(x, self.lap_filter, padding=1)
        return torch.sigmoid(lap)


class SSIMFusionLoss(nn.Module):
    def __init__(self, window_size=11, size_average=True, loss_weight=1.0, reduction='mean'):
        super(SSIMFusionLoss, self).__init__()
        if reduction not in ['none', 'mean', 'sum']:
            raise ValueError(f'Unsupported reduction mode: {reduction}. Supported ones are: {_reduction_modes}')

        self.window_size = window_size
        self.size_average = size_average
        self.loss_weight = loss_weight
        self.reduction = reduction

    def gaussian(self, window_size, sigma):
        gauss = torch.Tensor([exp(-(x - window_size//2)**2/float(2*sigma**2)) for x in range(window_size)])
        return gauss/gauss.sum()

    def create_window(self, window_size, channel):
        _1D_window = self.gaussian(window_size, 1.5).unsqueeze(1)
        _2D_window = _1D_window.mm(_1D_window.t()).float().unsqueeze(0).unsqueeze(0)
        window = Variable(_2D_window.expand(channel, 1, window_size, window_size).contiguous())
        return window

    def _ssim(self, img1, img2, window, window_size, channel, size_average = True):
        mu1 = F.conv2d(img1, window, padding = window_size//2, groups = channel)
        mu2 = F.conv2d(img2, window, padding = window_size//2, groups = channel)

        mu1_sq = mu1.pow(2)
        mu2_sq = mu2.pow(2)
        mu1_mu2 = mu1*mu2

        sigma1_sq = F.conv2d(img1*img1, window, padding = window_size//2, groups = channel) - mu1_sq
        sigma2_sq = F.conv2d(img2*img2, window, padding = window_size//2, groups = channel) - mu2_sq
        sigma12 = F.conv2d(img1*img2, window, padding = window_size//2, groups = channel) - mu1_mu2

        C1 = 0.01**2
        C2 = 0.03**2

        ssim_map = ((2*mu1_mu2 + C1)*(2*sigma12 + C2))/((mu1_sq + mu2_sq + C1)*(sigma1_sq + sigma2_sq + C2))

        if size_average:
            return ssim_map.mean()
        else:
            return ssim_map.mean(1).mean(1).mean(1)

    def ssim(self, img1, img2, window_size = 11, size_average = True):
        (_, channel, _, _) = img1.size()
        window = self.create_window(window_size, channel)

        if img1.is_cuda:
            window = window.cuda(img1.get_device())
        window = window.type_as(img1)

        return self._ssim(img1, img2, window, window_size, channel, size_average)

    def forward(self,images_vis_ycrcb, images_ir, logits):
        image_y = images_vis_ycrcb[:, :1, :, :]
        generate_img_y = logits[:, :1, :, :]

        return self.loss_weight * (1-self.ssim(generate_img_y, image_y, self.window_size, self.size_average)) + self.loss_weight * (1-self.ssim(generate_img_y, images_ir, self.window_size, self.size_average))

# 最大值融合损失
class MaxFusionloss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(MaxFusionloss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def forward(self,images_vis_ycrcb, images_ir, logits):
        image_y = images_vis_ycrcb[:, :1, :, :]# 从可见光图像的YCrCb色彩空间中提取Y通道（亮度分量）
        generate_img_y = logits[:, :1, :, :] # 从生成的融合图像中提取Y通道

        return self.loss_weight * F.l1_loss(generate_img_y, torch.max(image_y, images_ir))

# 梯度融合损失
class GradientFusionloss(nn.Module):
    def __init__(self, loss_weight=1.0, reduction='mean'):
        super(GradientFusionloss, self).__init__()
        self.loss_weight = loss_weight
        self.reduction = reduction

    def gradient(self, input):
        """
        求图像梯度, sobel算子
        :param input:
        :return:
        """

        filter1 = nn.Conv2d(kernel_size=3, in_channels=1, out_channels=1, bias=False, padding=1, stride=1)
        filter2 = nn.Conv2d(kernel_size=3, in_channels=1, out_channels=1, bias=False, padding=1, stride=1)
        filter1.weight.data = torch.tensor([
            [-1., 0., 1.],
            [-2., 0., 2.],
            [-1., 0., 1.]
        ]).reshape(1, 1, 3, 3).cuda()
        filter2.weight.data = torch.tensor([
            [1., 2., 1.],
            [0., 0., 0.],
            [-1., -2., -1.]
        ]).reshape(1, 1, 3, 3).cuda()

        g1 = filter1(input)
        g2 = filter2(input)
        image_gradient = torch.abs(g1) + torch.abs(g2)

        return image_gradient

    def forward(self,image_vis, image_ir, generate_img):
        image_y = image_vis[:, :1, :, :]
        generate_img_y = generate_img[:, :1, :, :]

        gradient_generated_y = self.gradient(generate_img_y)
        gradient_image_y = self.gradient(image_y)
        gradient_ir = self.gradient(image_ir)

        return self.loss_weight * F.l1_loss(gradient_generated_y, torch.max(gradient_image_y, gradient_ir))

class FusionLoss_1(nn.Module):
    def __init__(self, weights=None):
        super(FusionLoss_1, self).__init__()
        # 设置默认权重（可根据需要调整）
        if weights is None:
            weights = {# 原先是6，2，3，调试更改,8,1,2会导致lossscd更高。
                'ssim':6,    # SSIM损失权重较高，强调结构保持：SSIM指标
                'max': 2,     # 最大值损失，确保保留显著特征：EN、MI指标
                'gradient': 3 #  梯度损失，保持边缘细节： SF、AG、SD指标
            }
        
        self.ssim_loss = SSIMFusionLoss(loss_weight=weights['ssim'])
        self.max_loss = MaxFusionloss(loss_weight=weights['max'])
        self.gradient_loss = GradientFusionloss(loss_weight=weights['gradient'])
        
    def forward(self, images_vis_ycrcb, images_ir, logits):
        """
        计算综合融合损失
        
        参数:
            image_vis: 可见光图像 [B, C, H, W]
            image_ir: 红外图像 [B, C, H, W]  
            generate_img: 生成的融合图像 [B, C, H, W]
            
        返回:
            total_loss: 总损失
            loss_ssim: SSIM损失
            loss_max: 最大值损失
            loss_gradient: 梯度损失
        """
        # 计算各项损失
        loss_ssim = self.ssim_loss(images_vis_ycrcb, images_ir, logits)
        loss_max = self.max_loss(images_vis_ycrcb, images_ir, logits)
        loss_gradient = self.gradient_loss(images_vis_ycrcb, images_ir, logits)
        
        # 总损失
        total_loss = loss_ssim + loss_max + loss_gradient
        
        return total_loss, loss_ssim, loss_max, loss_gradient
        
if __name__ == '__main__':
    pass

