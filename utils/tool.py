import numpy as np
import torch
import cv2
import torch.nn.functional as F
import math
from utils.evaluator import Evaluator

from pathlib import Path  # 添加Path导入
from sklearn.metrics import mutual_info_score
# 计算图像融合指标"""计算融合图像与两个源图像之间的评价指标"""
# 修改 tool.py 中的 calculate_metrics 函数
def calculate_metrics(fuse_y, vi_y, ir):
    """
    计算融合图像与两个源图像之间的评价指标
    所有输入都应该是单通道的Y通道或红外图像
    Args:
        fuse_y: 融合图像的Y通道 [H, W]
        vi_y: 可见光图像的Y通道 [H, W] 
        ir: 红外图像 [H, W]
    """
    evaluator = Evaluator()
    metrics = {}
    
    # 初始化指标列表
    metric_keys = ['EN', 'SD', 'SF', 'MI', 'SCD', 'VIFF', 'Qabf', 'SSIM']
    for key in metric_keys:
        metrics[key] = []
    
    # 计算批次中每张图像的指标
    if len(fuse_y.shape) == 2 and len(vi_y.shape) == 2 and len(ir.shape) == 2:
        try:
            # 确保输入在合适的范围内 [0, 255]
            fuse_y = np.clip(fuse_y, 0, 255)
            vi_y = np.clip(vi_y, 0, 255)
            ir = np.clip(ir, 0, 255)
            
            # 逐个处理每个指标，单独捕获错误
            # 熵(EN)
            try:
                metrics['EN'].append(evaluator.EN(fuse_y)) 
            except Exception as e:
                print(f"计算EN指标出错: {e}")
            
            # 标准差(SD)
            try:
                metrics['SD'].append(evaluator.SD(fuse_y))
            except Exception as e:
                print(f"计算SD指标出错: {e}")
            
            # 空间频率(SF)
            try:
                metrics['SF'].append(evaluator.SF(fuse_y))
            except Exception as e:
                print(f"计算SF指标出错: {e}")
            
            # 互信息(MI)
            try:
                metrics['MI'].append(evaluator.MI(fuse_y, vi_y, ir))
            except Exception as e:
                print(f"计算MI指标出错: {e}")
            
            # 空间相关系数(SCD)
            try:

                metrics['SCD'].append(evaluator.SCD(fuse_y, vi_y, ir))

            except Exception as e:
                print(f"计算SCD指标出错: {e}")
            
            # 视觉信息保真度(VIFF)
            try:

                metrics['VIFF'].append(evaluator.VIFF(fuse_y, vi_y, ir))

            except Exception as e:
                print(f"计算VIFF指标出错: {e}")
            
            # 无参考评估指标(Qabf)
            try:

                metrics['Qabf'].append(evaluator.Qabf(fuse_y, vi_y, ir))

            except Exception as e:
                print(f"计算Qabf指标出错: {e}")
            
            # 结构相似性(SSIM)
            try:

                metrics['SSIM'].append(evaluator.SSIM(fuse_y, vi_y, ir))

            except Exception as e:
                print(f"计算SSIM指标出错: {e}")
                
        except Exception as e:
            print(f"处理单张图像时发生整体错误: {e}")
            
    # 计算批次平均指标
    for key in metrics:
        metrics[key] = np.mean(metrics[key]) if metrics[key] else 0.0
    return metrics

        
def RGB2YCrCb(img: torch.Tensor) -> torch.Tensor:
    """
    将 RGB 图像 (B,3,H,W) 转换为 YCrCb 图像 (B,3,H,W)，要求输入已归一化到 [0,1].
    """
    assert img.shape[1] == 3, "输入应为 (B,3,H,W) 格式的 RGB 图像"
    B, C, H, W = img.shape
    img = img.permute(0, 2, 3, 1)  # (B,H,W,3)
    R, G, Bc = img[..., 0], img[..., 1], img[..., 2]

    # 计算 Y、Cr、Cb
    Y = 0.299 * R + 0.587 * G + 0.114 * Bc
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (Bc - Y) * 0.564 + 0.5

    out = torch.stack([Y, Cr, Cb], dim=-1)  # (B,H,W,3)
    out = out.permute(0, 3, 1, 2)          # (B,3,H,W)
    return out.to(img.device)

def YCrCb2RGB(img: torch.Tensor) -> torch.Tensor:
    """
    将 YCrCb 图像 (B,3,H,W) 转换为 RGB (B,3,H,W)，输入范围 Y∈[0,1], Cr,Cb∈[0,1].
    """
    assert img.shape[1] == 3, "输图像入应为 (B,3,H,W) 格式的 YCrCb "
    device = img.device
    img = img.permute(0, 2, 3, 1)  # (B,H,W,3)
    Y, Cr, Cb = img[..., 0], img[..., 1], img[..., 2]

    # 去偏置
    Cr = Cr - 0.5
    Cb = Cb - 0.5

    # 计算 R,G,B
    R = Y + 1.403 * Cr
    G = Y - 0.714 * Cr - 0.344 * Cb
    B = Y + 1.773 * Cb

    out = torch.stack([R, G, B], dim=-1)  # (B,H,W,3)
    out = out.permute(0, 3, 1, 2)         # (B,3,H,W)
    return out.clamp(0.0, 1.0).to(device)  # 限制到 [0,1] 避免溢出