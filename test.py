#!/usr/bin/python
# -*- encoding: utf-8 -*-
# 单数据集测试版
"""用途：加载 HFT-Net 权重，保存彩色融合图并计算原版指标。
用法：python test.py --model_path weights/hftnet.pth --test_ir_path datasets/MSRS/test/ir --test_vi_path datasets/MSRS/test/vi
"""

import os
import argparse
import time
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from PIL import Image
import os.path as osp
import cv2
import json
from datetime import datetime
import logging

# 导入模型和工具
from models.new_fusenetD_V4  import FusionNet
from data.TaskFusion_dataset import Fusion_dataset
from utils.tool import RGB2YCrCb, YCrCb2RGB, calculate_metrics

# 动态路径生成函数
def generate_session_path(model_name):
    """生成基于模型名称和当前时间的会话路径"""
    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_name = f"{model_name}_{current_time}"
    return session_name

# 配置参数类
class TestConfig:
    # 测试配置
    test_batch_size = 1
    num_workers = 4
    pin_memory = True
    
    # 测试集路径
    test_ir_path = 'datasets/MSRS/test/ir'
    test_vi_path = 'datasets/MSRS/test/vi'
    test_model_path = 'weights/hftnet.pth'
    gpu_device = 0
    # 动态生成会话名称和路径
    model_name = "HFT-Net"
    session_name = generate_session_path(model_name)
    
    # 输出路径 - 使用动态会话路径
    fused_dir = f'./test_results/{session_name}'
    model_dir = './model/Fusion'  # 保持原有模型路径
    log_dir = f'./logs/test/{session_name}'
    
    @classmethod
    def print_config(cls, logger=None):
        config_info = [
            "\n【测试配置信息】",
            f"批处理大小: {cls.test_batch_size}",
            f"工作进程数: {cls.num_workers}",
            f"测试集IR路径: {cls.test_ir_path}",
            f"测试集VI路径: {cls.test_vi_path}",
            f"融合结果保存路径: {cls.fused_dir}",
            f"模型路径: {cls.model_dir}",
            f"日志路径: {cls.log_dir}",
            f"会话名称: {cls.session_name}",
            "=" * 50
        ]
        
        if logger:
            for info in config_info:
                logger.info(info)
        else:
            for info in config_info:
                print(info)
# 多数据集测试配置类

# 设置日志函数
def setup_logger(log_dir):
    os.makedirs(log_dir, exist_ok=True)
    log_file = osp.join(log_dir, f'test_{time.strftime("%Y%m%d_%H%M%S")}.log')
    
    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    
    # 文件处理器
    file_handler = logging.FileHandler(log_file)
    file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    
    # 控制台处理器
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    
    return logger

def create_comparison_image(vis_img, ir_img, fused_img, title="Comparison", scale_factor=2.5):
    """创建对比图像"""
    # 转换为numpy并调整维度
    vis_np = vis_img.cpu().numpy().transpose(1, 2, 0)
    ir_np = ir_img.cpu().numpy().transpose(1, 2, 0)
    fused_np = fused_img.cpu().numpy().transpose(1, 2, 0)
    
    # 检查并统一维度
    if len(ir_np.shape) == 2:
        ir_np = np.stack([ir_np] * 3, axis=-1)
    elif len(ir_np.shape) == 3 and ir_np.shape[2] == 1:
        ir_np = np.repeat(ir_np, 3, axis=2)
    
    # 归一化到[0, 255]
    vis_np = (vis_np - np.min(vis_np)) / (np.max(vis_np) - np.min(vis_np)) * 255
    ir_np = (ir_np - np.min(ir_np)) / (np.max(ir_np) - np.min(ir_np)) * 255
    fused_np = (fused_np - np.min(fused_np)) / (np.max(fused_np) - np.min(fused_np)) * 255
    
    vis_np = np.uint8(vis_np)
    ir_np = np.uint8(ir_np)
    fused_np = np.uint8(fused_np)
    
    # 调整尺寸
    h, w = vis_np.shape[:2]
    new_h, new_w = int(h * scale_factor), int(w * scale_factor)
    
    vis_resized = cv2.resize(vis_np, (new_w, new_h))
    ir_resized = cv2.resize(ir_np, (new_w, new_h))
    fused_resized = cv2.resize(fused_np, (new_w, new_h))
    
    # 水平拼接
    comparison = np.hstack([vis_resized, ir_resized, fused_resized])
    
    # 添加标题
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(comparison, "Visible", (10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(comparison, "Infrared", (new_w + 10, 30), font, 1, (255, 255, 255), 2)
    cv2.putText(comparison, "Fused", (2*new_w + 10, 30), font, 1, (255, 255, 255), 2)
    
    return comparison

def load_model_with_robust_checking(model_path, logger):
    """增强的模型加载函数"""
    try:
        fusion_model = FusionNet().cuda()
        checkpoint = torch.load(model_path, map_location='cpu', weights_only=True)
        
        logger.info(f"检查点键值: {list(checkpoint.keys())}")
        
        # 获取模型状态字典
        if 'state_dict' in checkpoint:
            state_dict = checkpoint['state_dict']
            logger.info(" 使用state_dict加载模型")
        elif 'model_state_dict' in checkpoint:
            state_dict = checkpoint['model_state_dict']
            logger.info(" 使用model_state_dict加载模型")
        else:
            state_dict = checkpoint
            logger.info("直接使用checkpoint加载模型")
        
        fusion_model.load_state_dict(state_dict, strict=True)
        fusion_model.eval()
        
        logger.info("模型权重已严格匹配")
        return fusion_model
        
    except Exception as e:
        logger.error(f" 模型加载失败: {e}")
        raise

def calculate_average_metrics(all_metrics, logger):
    """计算所有图像指标的平均值"""
    if not all_metrics:
        logger.warning("没有可计算的指标数据")
        return {}
    
    # 收集所有指标
    metric_names = list(all_metrics.values())[0].keys()
    avg_metrics = {}
    std_metrics = {}
    
    for metric_name in metric_names:
        values = [metrics[metric_name] for metrics in all_metrics.values() if metric_name in metrics]
        if values:
            avg_metrics[metric_name] = float(np.mean(values))
            std_metrics[metric_name] = float(np.std(values))
        else:
            avg_metrics[metric_name] = 0.0
            std_metrics[metric_name] = 0.0
    
    return avg_metrics, std_metrics

def test_model(model_path, args, logger):
    """测试融合模型并计算平均指标"""
    logger.info(f" 开始测试模型: {model_path}")
    
    # 创建输出目录
    os.makedirs(TestConfig.fused_dir, exist_ok=True)
    comparison_dir = osp.join(TestConfig.fused_dir, 'comparisons')
    os.makedirs(comparison_dir, exist_ok=True)
    
    # 记录会话信息
    logger.info(f" 当前会话: {TestConfig.session_name}")
    logger.info(f" 结果保存路径: {TestConfig.fused_dir}")
    
    # 加载模型
    fusion_model = load_model_with_robust_checking(model_path, logger)
    
    # 创建测试数据集
    test_dataset = Fusion_dataset('test', TestConfig.test_ir_path, TestConfig.test_vi_path)
    test_loader = DataLoader(
        test_dataset,
        batch_size=TestConfig.test_batch_size,
        shuffle=False,
        num_workers=TestConfig.num_workers,
        pin_memory=TestConfig.pin_memory,
        drop_last=False
    )
    
    logger.info(f" 测试数据集: {len(test_dataset)} 对图像")
    logger.info(f" 批处理数量: {len(test_loader)}")
    
    # 初始化变量
    all_metrics = {}
    total_time = 0
    processed_count = 0
    
    with torch.no_grad():
        for i, (images_vis, images_ir, names) in enumerate(tqdm(test_loader, desc="测试进度")):
            # 记录开始时间
            batch_start_time = time.time()
            
            # 处理图像尺寸（确保能被16整除）
            image_shape = images_vis.shape
            image_h = image_shape[2]
            image_w = image_shape[3]
            
            # 计算填充尺寸
            pad_h = 16 - image_h % 16 if image_h % 16 != 0 else 0
            pad_w = 16 - image_w % 16 if image_w % 16 != 0 else 0
            
            # 填充图像
            if pad_h > 0 or pad_w > 0:
                images_vis = F.pad(images_vis, (0, pad_w, 0, pad_h), mode='reflect')
                images_ir = F.pad(images_ir, (0, pad_w, 0, pad_h), mode='reflect')
            
            # 数据传输到GPU
            images_vis = images_vis.cuda(non_blocking=True)
            images_ir = images_ir.cuda(non_blocking=True)
            
            # 转换为YCbCr颜色空间
            images_vis_ycrcb = RGB2YCrCb(images_vis)
            
            # 模型推理
            logits = fusion_model(images_vis_ycrcb, images_ir)
            
            # 重建融合图像
            fusion_ycrcb = torch.cat(
                (logits, images_vis_ycrcb[:, 1:2, :, :], images_vis_ycrcb[:, 2:, :, :]),
                dim=1,
            )
            fusion_ycrcb[:, 0:1, :, :] = torch.sigmoid(fusion_ycrcb[:, 0:1, :, :])
            fusion_image = YCrCb2RGB(fusion_ycrcb)
            
            # 裁剪回原始尺寸
            fusion_image = fusion_image[:, :, 0:image_h, 0:image_w]
            
            # 确保图像在有效范围内
            fusion_image = torch.clamp(fusion_image, 0, 1)
            
            # 转换为numpy并保存
            fused_image_np = fusion_image.cpu().numpy()
            fused_image_np = fused_image_np.transpose((0, 2, 3, 1))
            
            # 保存单个融合图像并计算指标
            for k in range(len(names)):
                # 归一化到[0, 255]
                image_data = fused_image_np[k]
                span = np.ptp(image_data)
                if span > 0:
                    image_data = (image_data - np.min(image_data)) / span
                image_data = np.uint8(255.0 * image_data)
                
                # 保存为PNG
                image_pil = Image.fromarray(image_data)
                save_path = osp.join(TestConfig.fused_dir, names[k] + '.png')
                image_pil.save(save_path)
                
                # 计算评价指标（使用Y通道）
                try:
                    # 获取Y通道数据
                    fuse_y = logits[k].cpu().squeeze().detach().numpy()
                    fuse_y = (fuse_y * 255).astype(np.float32)
                    
                    vis_y = images_vis_ycrcb[k, 0, :, :].cpu().detach().numpy()
                    vis_y = (vis_y * 255).astype(np.float32)
                    
                    ir = images_ir[k].cpu().squeeze().detach().numpy()
                    ir = (ir * 255).astype(np.float32)
                    
                    # 计算指标
                    metrics = calculate_metrics(fuse_y, vis_y, ir)
                    
                    # 保存指标
                    all_metrics[names[k]] = metrics
                    
                except Exception as e:
                    logger.warning(f" 计算图像 {names[k]} 指标时出错: {e}")
                
                # # 创建对比图像（每10张保存一张）
                # if k == 0 and i % 10 == 0:
                #     try:
                #         comparison_img = create_comparison_image(
                #             images_vis[k], images_ir[k], fusion_image[k],
                #             title=f"Test Sample - {names[k]}",
                #             scale_factor=2.5
                #         )
                #         comparison_path = osp.join(comparison_dir, f"comparison_{names[k]}.png")
                #         cv2.imwrite(comparison_path, comparison_img)
                #         logger.info(f"📸 已保存对比图像: {comparison_path}")
                #     except Exception as e:
                #         logger.warning(f"⚠️  保存对比图像失败: {e}")
            
            # 计算处理时间
            batch_time = time.time() - batch_start_time
            total_time += batch_time
            processed_count += len(names)
            
            # 每处理10个批次输出一次进度
            # if (i + 1) % 10 == 0:
            #     avg_time = total_time / processed_count
            #     logger.info(f" 进度: {i+1}/{len(test_loader)}批次, 已处理{processed_count}张图像, 平均时间: {avg_time:.4f}秒/张")
            
            # 清理内存
            del images_vis, images_ir, images_vis_ycrcb, logits, fusion_ycrcb, fusion_image
            torch.cuda.empty_cache()
    
    # 输出统计信息
    avg_time_per_image = total_time / processed_count if processed_count > 0 else 0
    
    logger.info(f"\n 测试完成统计:")
    logger.info(f" 处理图像数量: {processed_count}")
    logger.info(f" 总处理时间: {total_time:.2f} 秒")
    logger.info(f" 平均每张图像处理时间: {avg_time_per_image:.4f} 秒")
    logger.info(f" 结果保存路径: {TestConfig.fused_dir}")
    
    # 计算并输出平均指标
    if all_metrics:
        avg_metrics, std_metrics = calculate_average_metrics(all_metrics, logger)
        
        logger.info(f"\n【所有图像平均评价指标】")
        logger.info(f" 统计图像数量: {len(all_metrics)}")
        logger.info("=" * 60)
        
        # 信息量指标
        logger.info("   信息量指标:")
        logger.info(f"   EN (信息熵): {avg_metrics.get('EN', 0):.4f} ± {std_metrics.get('EN', 0):.4f}")
        logger.info(f"   SD (标准差): {avg_metrics.get('SD', 0):.4f} ± {std_metrics.get('SD', 0):.4f}")
        logger.info(f"   SF (空间频率): {avg_metrics.get('SF', 0):.4f} ± {std_metrics.get('SF', 0):.4f}")
        
        logger.info("    融合质量指标:")
        logger.info(f"   MI (互信息): {avg_metrics.get('MI', 0):.4f} ± {std_metrics.get('MI', 0):.4f}")
        logger.info(f"   Qabf (融合质量): {avg_metrics.get('Qabf', 0):.4f} ± {std_metrics.get('Qabf', 0):.4f}")
        logger.info(f"   VIFF (视觉信息保真度): {avg_metrics.get('VIFF', 0):.4f} ± {std_metrics.get('VIFF', 0):.4f}")
    
        logger.info("  结构保持指标:")
        logger.info(f"   SCD (结构一致性): {avg_metrics.get('SCD', 0):.4f} ± {std_metrics.get('SCD', 0):.4f}")
        logger.info(f"   SSIM (结构相似性): {avg_metrics.get('SSIM', 0):.4f} ± {std_metrics.get('SSIM', 0):.4f}")
        
         # 保存平均指标到文件 - 确保所有值都是JSON可序列化的
        metrics_save_path = osp.join(TestConfig.fused_dir, 'average_metrics.json')
        metrics_data = {
            'average_metrics': convert_to_serializable(avg_metrics),
            'std_metrics': convert_to_serializable(std_metrics),
            'total_images': len(all_metrics),
            'test_time': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            'model_path': model_path
        }
        with open(metrics_save_path, 'w') as f:
            json.dump(metrics_data, f, indent=4, ensure_ascii=False)
        logger.info(f"💾 平均指标已保存至: {metrics_save_path}")
    else:
        logger.warning("⚠️  未计算出任何评价指标")
    
    return all_metrics, avg_metrics if all_metrics else {}, avg_time_per_image

def convert_to_serializable(data):
    """将数据转换为JSON可序列化的格式"""
    if isinstance(data, dict):
        return {key: convert_to_serializable(value) for key, value in data.items()}
    elif isinstance(data, list):
        return [convert_to_serializable(item) for item in data]
    elif isinstance(data, (np.float32, np.float64)):
        return float(data)
    elif isinstance(data, (np.int32, np.int64)):
        return int(data)
    elif isinstance(data, (str, int, float, bool)) or data is None:
        return data
    else:
        return str(data)  # 对于其他类型，转换为字符串
    
def main():
    """主函数"""
    
    # 解析命令行参数
    parser = argparse.ArgumentParser(description='测试融合模型')
    parser.add_argument('--model_path', '-m', type=str, default=TestConfig.test_model_path,help='模型文件路径（推荐使用训练保存的最佳模型）')
    parser.add_argument('--batch_size', '-b', type=int, default=TestConfig.test_batch_size,
                       help='批处理大小')
    parser.add_argument('--gpu', '-g', type=int, default=TestConfig.gpu_device,
                       help='GPU设备ID')
    parser.add_argument('--test_ir_path', type=str, default=TestConfig.test_ir_path,
                       help='测试集红外图像路径')
    parser.add_argument('--test_vi_path', type=str, default=TestConfig.test_vi_path,
                       help='测试集可见光图像路径')
    parser.add_argument('--session_name', type=str, default=TestConfig.session_name,
                       help='自定义会话名称（可选）')
    parser.add_argument('--num-workers', type=int, default=TestConfig.num_workers)
    args = parser.parse_args()
    if args.batch_size < 1 or args.num_workers < 0:
        parser.error('batch size must be positive and num-workers nonnegative')
    
    # 设置GPU
    os.environ['CUDA_VISIBLE_DEVICES'] = str(args.gpu)
    
    # 更新配置
    TestConfig.test_batch_size = args.batch_size
    TestConfig.test_ir_path = args.test_ir_path
    TestConfig.test_vi_path = args.test_vi_path
    TestConfig.num_workers = args.num_workers
    TestConfig.model_dir = args.model_path
    
    # 如果提供了自定义会话名称，则使用它
    if args.session_name:
        TestConfig.session_name = args.session_name
        # 更新相关路径
        TestConfig.fused_dir = f'./test_results/{TestConfig.session_name}'
        TestConfig.log_dir = f'./logs/test/{TestConfig.session_name}'

    # 打印配置信息
    logger = setup_logger(TestConfig.log_dir)
    TestConfig.print_config(logger)
    
    # 检查GPU可用性
    if not torch.cuda.is_available():
        logger.error(" 错误: 未检测到可用的GPU设备!")
        raise SystemExit(1)
    
    logger.info(f"  使用设备: {torch.cuda.get_device_name(0)}")
    logger.info(f"  CUDA版本: {torch.version.cuda}")
    
    # 检查模型文件是否存在
    if not os.path.exists(args.model_path):
        logger.error(f" 错误: 模型文件不存在: {args.model_path}")
        raise SystemExit(1)
    
    # 运行测试
    start_time = time.time()
    try:
        _, _, avg_processing_time = test_model(args.model_path, args, logger)
        end_time = time.time()
        logger.info(f"\n 测试完成! 总耗时: {end_time - start_time:.2f} 秒")
        logger.info(f" 平均每张图像处理时间: {avg_processing_time:.4f} 秒")
            
    except Exception as e:
        logger.error(f" 测试过程中发生错误: {e}")
        import traceback
        logger.error(traceback.format_exc())
        raise

if __name__ == '__main__':
    main()
