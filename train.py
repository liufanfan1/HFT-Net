#!/usr/bin/python
# -*- encoding: utf-8 -*-
"""用途：使用配准的红外和可见光图像对训练 HFT-Net。
用法：python train.py --train-ir datasets/MSRS/train/ir --train-vi datasets/MSRS/train/vi
"""
import argparse
import datetime
import time
import logging
import os.path as osp
import os
import cv2
import torch
import numpy as np
from PIL import Image
import math
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
from models.new_fusenetD_V4 import FusionNet
from data.TaskFusion_dataset import Fusion_dataset

from utils.loss import FusionLoss_1
from utils.tool import RGB2YCrCb, YCrCb2RGB
from utils.time import model_timer
from tqdm import tqdm
from logger import setup_logger
from models.trys.lr_scheduler import CosineAnnealingRestartLR
from utils.img_read_save import image_read_cv2, img_save
from utils.feature_visualizer import FeatureVisualizer
import matplotlib

import wandb

matplotlib.use('Agg')  # 使用非交互式后端
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['font.sans-serif'] = ['DejaVu Sans', 'Arial', 'Helvetica']
plt.rcParams['axes.unicode_minus'] = False
# 设置随机种子
torch.manual_seed(3407)

# 动态路径生成函数
def generate_session_path(model_name):
    """生成基于模型名称和当前时间的会话路径"""
    current_time = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    session_name = f"{model_name}_{current_time}"
    return session_name

# 配置参数
class Config:
    # 根据系统资源自动设置最优值
    cpu_count = os.cpu_count()
    # 必须包含模型网络名字
    model_name = "HFT-Net"
    
    # 动态生成会话名称和路径
    session_name = generate_session_path(model_name)
    
    # ==================== W&B 配置 ====================
    use_wandb = False
    wandb_project = "HFT-Net"
    wandb_entity = None  # 如果使用团队，填写团队名称
    # ===================================================
    
    # 数据加载配置
    num_workers = 2  # worker数量
    prefetch_factor = 4  
    persistent_workers = True
    pin_memory = True
    
    # 批处理大小
    fuse_batch_size = 10
    
     
    # 训练参数
    fuse_epochs = 70
    fuse_lr = 0.0001# 确定改
    # 余弦退火重启调度器参数
    # lr_periods = [12, 12, 12, 14]  # 总周期和需等于fuse_epochs
    # lr_restart_weights = [1.0, 0.5, 0.5, 0.3]  # 每次重启的学习率缩放权重
    # lr_eta_min = 1e-7  # 最小学习率
    # 渐进式学习器
    lr_periods = [70]  # 周期逐渐延长
    lr_restart_weights = [1.0]  # 学习率逐渐降低
    lr_eta_min = 1e-8
    # 数据集路径配置
    
    
    # 训练集路径
    train_ir_path = 'datasets/MSRS/train/ir'
    train_vi_path = 'datasets/MSRS/train/vi'
    
    # 主数据根目录 
    data_root = 'datasets'
    
    # 模型保存路径 - 使用动态会话路径
    model_dir = f'./model/{session_name}'
    save_dir = f'./model/{session_name}/fusion_test/'
    # 日志和输出路径 - 使用动态会话路径
    log_dir = f'./logs/{session_name}/'
    fused_dir = f'./model/{session_name}/Fusion'
    
    # 混合精度训练
    use_amp = True
    
    # 特征可视化配置
    enable_feature_visualization = False # 默认关闭，需要时开启
    feature_visualization_interval = 5
    
   # ==================== W&B 高级配置 ====================
    log_gradients = True  # 是否记录梯度
    log_parameters = True  # 是否记录参数
    log_freq = 10  # 记录频率（每多少步记录一次）
    # ======================================================


    @classmethod
    def print_config(cls, logger):
        # 系统配置部分 - 添加表情符号
        logger.info("\n【硬件 & 运行参数】")
        logger.info(f"  CPU核心数: {cls.cpu_count} 核")
        logger.info(f"  数据加载工作进程数: {cls.num_workers} ")
        logger.info(f"  预取因子: {cls.prefetch_factor} 倍速度")
        logger.info(f"  批处理大小: 融合{cls.fuse_batch_size}张")
        logger.info(f"  混合精度训练: {'✅ 已启用' if cls.use_amp else '❌ 未启用'}")
        
        # 路径配置部分 - 添加路径相关的图标
        logger.info("\n【数据 & 存储路径】")
        logger.info(f" 主数据根目录: {cls.data_root}")
        logger.info(f" 训练集IR路径: {cls.train_ir_path}")
        logger.info(f" 训练集VI路径: {cls.train_vi_path}")
        logger.info(f" 模型保存路径: {cls.model_dir}")
        logger.info(f" 日志路径: {cls.log_dir}")
        logger.info(f"  融合图像保存路径: {cls.fused_dir}")
        logger.info(f" 会话名称: {cls.session_name}")
        
        # 结尾的装饰
        logger.info("\n 配置信息已加载完毕，准备训练！")
# ==================== W&B 管理器 ====================
class WandBManager:
    def __init__(self, config, model=None):
        self.config = config
        self.model = model
        self.initialized = False
        
    def initialize(self, logger=None):
        """初始化 W&B"""
        if not self.config.use_wandb:
            return False
            
        try:
            # 初始化 W&B 运行
            wandb.init(
                project=self.config.wandb_project,
                model="offline",
                entity=self.config.wandb_entity,
                name=self.config.session_name,
                config={
                    "epochs": self.config.fuse_epochs,
                    "batch_size": self.config.fuse_batch_size,
                    "learning_rate": self.config.fuse_lr,
                    "model_name": self.config.model_name,
                    "use_amp": self.config.use_amp,
                }
            )
            
            # 监控模型（如果提供了模型）
            if self.model is not None and self.config.log_parameters:
                wandb.watch(
                    self.model, 
                    log="all" if self.config.log_gradients else "parameters",
                    log_freq=self.config.log_freq
                )
            
            self.initialized = True
            if logger:
                logger.info("✅ W&B 初始化成功！")
            return True
            
        except Exception as e:
            if logger:
                logger.warning(f"❌ W&B 初始化失败: {e}，将继续不使用 W&B")
            return False
    
    def log_metrics(self, metrics, step=None, commit=True):
        """记录指标到 W&B"""
        if not self.initialized:
            return
            
        try:
            if step is not None:
                wandb.log(metrics, step=step, commit=commit)
            else:
                wandb.log(metrics, commit=commit)
        except Exception as e:
            logging.warning(f"W&B 记录失败: {e}")
    
    def log_images(self, images_dict, step=None, commit=False):
        """记录图像到 W&B"""
        if not self.initialized:
            return
            
        try:
            # 转换图像为 W&B 格式
            wandb_images = {}
            for name, image in images_dict.items():
                if isinstance(image, np.ndarray):
                    # 确保图像是 HWC 格式
                    if len(image.shape) == 3 and image.shape[0] in [1, 3]:
                        image = image.transpose(1, 2, 0)
                    wandb_images[name] = wandb.Image(image)
            
            if wandb_images:
                self.log_metrics(wandb_images, step=step, commit=commit)
        except Exception as e:
            logging.warning(f"W&B 图像记录失败: {e}")
    
    def finish(self):
        """结束 W&B 运行"""
        if self.initialized:
            wandb.finish()
            self.initialized = False
# ====================================================

# 特征可视化管理器
class FeatureVisualizationManager:
    def __init__(self,save_dir = "./training_features"):
        self.visualizer = FeatureVisualizer(save_dir = save_dir)
        self.enabled = Config.enable_feature_visualization
        self.registered_layers = [ 
            # 编码器输出层
            'conv_in_ir', 'conv_in_vis', 'conv_in_down_ir', 'conv_in_down_vis',
            
            # 残差块输出层
            'residual_block_ir_1', 'residual_block_ir_2', 'residual_block_ir_3',
            'residual_block_vis_1', 'residual_block_vis_2', 'residual_block_vis_3',
            
            # 高阶特征
            'double_branch_high_vis_3', 'double_branch_high_ir_3',
            'x_vis_transformer', 'x_ir_transformer',
            'x_vis_feature', 'x_ir_feature',
            
            # 特征压缩层
            'compress_ir_0', 'compress_ir_1', 'compress_ir_2', 'compress_ir_3',
            'compress_vis_0', 'compress_vis_1', 'compress_vis_2', 'compress_vis_3',
            
            # 解码器输出层
            'conv_out_1', 'conv_out_2', 'conv_out_3', 'conv_out_4',
                                  ]

    def register_model(self, model):
        """注册模型到特征可视化器"""
        if self.enabled:
            self.visualizer.register_hooks(model, layer_names=self.registered_layers)
            return True
        return False
    
    def visualize_features(self, model, images_vis_ycrcb, images_ir, epoch, batch_idx, names):
        """执行特征可视化"""
        if not self.enabled:
            return
            
        if epoch % Config.feature_visualization_interval == 0 and batch_idx == 0:
            logging.getLogger().info(f"进行特征可视化 - Epoch {epoch}")
            
            with torch.no_grad():
                logits, features_dict = model(images_vis_ycrcb, images_ir, return_features=True)
                
            self.visualizer.visualize_combined_features(
                model, images_vis_ycrcb, images_ir, epoch, batch_idx, names
            )
            
            # 可选：生成特征统计图
            self.visualizer.visualize_feature_statistics(
                model, images_vis_ycrcb, images_ir, epoch
            )
    
    def remove_hooks(self):
        """移除钩子"""
        if self.enabled:
            self.visualizer.remove_hooks()

# 模型保存管理器
class ModelCheckpointManager:
    def __init__(self, model_dir):
        self.model_dir = model_dir
        self.best_train_loss = float('inf')
        self.best_train_epoch = 0
        
    def save_checkpoint(self, model, optimizer, epoch, train_loss, checkpoint_type="regular"):
        """保存检查点"""
        if checkpoint_type == "final":
            # 最终模型只保存权重
            checkpoint = {'state_dict': model.state_dict()}
            checkpoint_path = osp.join(self.model_dir, f'fusion_model_final.pth')
        else:
            # 其他检查点保存完整信息
            checkpoint = {
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'train_loss': train_loss,
            }
            # 如果有优化器，保存优化器状态
            if optimizer is not None:
                checkpoint['optimizer_state_dict'] = optimizer.state_dict()
        
        if checkpoint_type == "regular":
            checkpoint_path = osp.join(self.model_dir, f'fusion_checkpoint_phase_epoch{epoch}.pth')
        elif checkpoint_type == "best_train":
            checkpoint_path = osp.join(self.model_dir, f'fusion_best_train_checkpoint.pth')
        
        torch.save(checkpoint, checkpoint_path)
        return checkpoint_path
    
    def update_best_models(self, model, optimizer, epoch, train_loss, logger):
        """更新最佳模型"""
        checkpoint_saved = False
        
        # 更新最佳训练损失模型
        if train_loss < self.best_train_loss:
            self.best_train_loss = train_loss
            self.best_train_epoch = epoch
            checkpoint_path = self.save_checkpoint(model, optimizer, epoch, train_loss, "best_train")
            logger.info(f"🎯 最佳训练模型已更新: {checkpoint_path} (训练损失: {train_loss:.4f})")
            checkpoint_saved = True
            
        return checkpoint_saved

# 训练融合模型
def train_fusion(logger=None):
    logger.info(f"===== 训练开始 =====")
    
    # 初始化融合模型
    fusion_model = FusionNet().cuda()
    fusion_model.train()
    
    # ==================== 初始化 W&B 管理器 ====================
    wandb_manager = WandBManager(Config, fusion_model)
    wandb_initialized = wandb_manager.initialize(logger)
    # ===========================================================
    
    # 初始化特征可视化管理器
    feature_manager = FeatureVisualizationManager()
    feature_manager.register_model(fusion_model)
    
    # 初始化模型检查点管理器
    checkpoint_manager = ModelCheckpointManager(Config.model_dir)
    
    # AdamW优化器
    optimizer = torch.optim.AdamW(
        fusion_model.parameters(),
        lr=Config.fuse_lr,
        weight_decay=0.0001,
        betas=(0.9, 0.999),
        eps=1e-8
    )
    
    # 初始化外部学习率调度器
    scheduler = CosineAnnealingRestartLR(
        optimizer=optimizer,
        periods=Config.lr_periods,
        restart_weights=Config.lr_restart_weights,
        eta_min=Config.lr_eta_min,
        last_epoch=-1
    )

    # 混合精度训练
    scaler = GradScaler(enabled=Config.use_amp)
    
    # 损失函数
    fusion_criterion = FusionLoss_1()
    
    # 训练集
    model_timer.start("载入数据")
    train_dataset = Fusion_dataset(
        'train', 
        Config.train_ir_path,
        Config.train_vi_path
    )
    if len(train_dataset) < Config.fuse_batch_size:
        raise ValueError('Not enough image pairs for one batch; reduce --batch-size.')
    train_loader = DataLoader(
        train_dataset,
        batch_size=Config.fuse_batch_size,
        shuffle=True,
        num_workers=Config.num_workers,
        pin_memory=Config.pin_memory,
        drop_last=True,
        prefetch_factor=Config.prefetch_factor,
        persistent_workers=Config.persistent_workers
    )
    model_timer.end("载入数据")
    
    # 训练循环配置
    total_iterations = Config.fuse_epochs * len(train_loader)
    logger.info(f"总迭代次数: {total_iterations}")
    
    # 早停配置
    patience = 50
    no_improve = 0
    
    # 损失记录变量
    train_losses = []
    train_loss_fusion = []
    train_loss_max = []
    train_loss_gradient = []
    train_loss_ssim = []
    epochs_list = []
    
    # 开始训练
    start_time = time.time()
    global_step = 0
    
    for epoch in range(Config.fuse_epochs):
        logger.info(f"\n=== Epoch {epoch+1}/{Config.fuse_epochs} ===")
        
        # 训练一个epoch
        avg_train_loss, avg_train_loss_fusion, avg_train_loss_ssim, avg_train_loss_max, avg_train_loss_gradient = train_epoch(
            fusion_model, train_loader, optimizer, scaler, fusion_criterion, 
            epoch, logger, start_time, total_iterations, model_timer, 
            feature_manager, wandb_manager, global_step
        )
        
        # 记录损失
        train_losses.append(avg_train_loss)
        train_loss_fusion.append(avg_train_loss_fusion)
        train_loss_ssim.append(avg_train_loss_ssim)
        train_loss_max.append(avg_train_loss_max)
        train_loss_gradient.append(avg_train_loss_gradient)
        epochs_list.append(epoch)
        
        # 更新学习率
        current_lr = scheduler.get_last_lr()[0]
        scheduler.step()
        
        # 记录到W&B
        if wandb_initialized:
            wandb_manager.log_metrics({
                'train/loss': avg_train_loss,
                'train/loss_fusion': avg_train_loss_fusion,
                'train/loss_ssim': avg_train_loss_ssim,
                'train/loss_max': avg_train_loss_max,
                'train/loss_gradient': avg_train_loss_gradient,
                'train/learning_rate': current_lr,
            }, step=epoch)
        
        # 更新最佳模型（只基于训练损失）
        checkpoint_saved = checkpoint_manager.update_best_models(
            fusion_model, optimizer, epoch, avg_train_loss, logger
        )
        
        if checkpoint_saved:
            no_improve = 0  # 重置早停计数器
        else:
            no_improve += 1
            
        # 早停判断   
        if no_improve >= patience:
            logger.info(f"训练损失无下降,已连续{no_improve}个epoch")
            break
        
        # 定期保存检查点
        if epoch % 2 == 0 or epoch == Config.fuse_epochs - 1:
            checkpoint_path = checkpoint_manager.save_checkpoint(
                fusion_model, optimizer, epoch, avg_train_loss, "regular"
            )
            logger.info(f"检查点已保存至: {checkpoint_path}")
            
            # 保存到W&B
            if wandb_initialized and checkpoint_saved:
                try:
                    artifact = wandb.Artifact(
                        f"model-epoch-{epoch+1}", 
                        type="model",
                        description=f"Fusion model checkpoint at epoch {epoch+1}"
                    )
                    artifact.add_file(checkpoint_path)
                    wandb.log_artifact(artifact)
                except Exception as e:
                    logger.warning(f"W&B 模型保存失败: {e}")
    
    # 保存最终模型
    final_model_path = checkpoint_manager.save_checkpoint(
        fusion_model, optimizer, Config.fuse_epochs, avg_train_loss, "final"
    )
    logger.info(f"最终融合模型保存至: {final_model_path}")
    
    # 保存最终模型到W&B
    if wandb_initialized:
        try:
            artifact = wandb.Artifact(
                "final-model", 
                type="model",
                description="Final trained fusion model"
            )
            artifact.add_file(final_model_path)
            wandb.log_artifact(artifact)
        except Exception as e:
            logger.warning(f"W&B 最终模型保存失败: {e}")
    
    # 训练总结
    logger.info("🎉 融合模型训练完成! 🎉\n")
    logger.info("Training Summary Report")
    logger.info(f"最佳训练模型在 Epoch {checkpoint_manager.best_train_epoch+1} 获得")
    logger.info(f"最佳训练损失: {checkpoint_manager.best_train_loss:.4f}")
    logger.info(f"最终学习率: {current_lr:.6f}")
    
    # 绘制损失曲线（只绘制训练损失）
    if len(train_losses) > 0:
        plot_loss_curves(epochs_list, train_losses, train_loss_fusion, train_loss_max, 
                        train_loss_gradient, train_loss_ssim, Config.model_dir, logger)
    
    # 移除特征可视化器的钩子
    feature_manager.remove_hooks()
    return fusion_model

def train_epoch(fusion_model, train_loader, optimizer, scaler, fusion_criterion, 
                epoch, logger, start_time, total_iterations, model_timer,feature_manager = None, wandb_manager=None, global_step=0):
    """执行单个epoch的训练"""
    fusion_model.train()
    epoch_train_loss = 0.0
    epoch_train_loss_fusion = 0.0  # 初始化总损失
    epoch_train_loss_max = 0.0      # 初始化输入损失
    epoch_train_loss_gradient = 0.0    # 初始化梯度损失
    epoch_train_loss_ssim = 0.0    # 初始化相似结构性损失
    
    # 使用tqdm包装train_loader，添加进度条
    with tqdm(total=len(train_loader), desc=f'Epoch [{epoch+1}/{Config.fuse_epochs}]', unit='batch') as pbar:
        for i, batch in enumerate(train_loader):
            # 解包数据
            model_timer.start("数据传输")
            images_vis, images_ir, name, = batch
            
            # 数据传输到GPU
            images_vis = images_vis.cuda(non_blocking=True)
            images_ir = images_ir.cuda(non_blocking=True)
            
            # 转换为YCbCr
            images_vis_ycrcb = RGB2YCrCb(images_vis)
            model_timer.end("数据传输")
            
            with autocast(enabled=Config.use_amp):
                logits = fusion_model(images_vis_ycrcb, images_ir)
                
                if torch.isnan(logits).any():
                    logger.warning(f"训练过程中,融合logits图像包含NaN值")
                
                # 重建融合图像
                fusion_ycrcb = torch.cat(
                    (logits, images_vis_ycrcb[:, 1:2, :, :], images_vis_ycrcb[:, 2:, :, :]),
                    dim=1,
                )

                if torch.isnan(fusion_ycrcb).any():
                    logger.warning(f"训练过程中,融合YCbCr图像包含NaN值")
                
                # 激活与归一化
                fusion_ycrcb[:, 0:1, :, :] = torch.sigmoid(fusion_ycrcb[:, 0:1, :, :])
                fusion_image = YCrCb2RGB(fusion_ycrcb)
                fusion_image = torch.clamp(fusion_image, 0, 1)
                
                # 保存融合图像示例（每epoch第一个batch）
                if i == 0:
                    save_fusion_example(images_vis, images_ir, fusion_image, epoch, Config.model_dir, logger)
                    
                # 计算损失
                model_timer.start("计算损失")
                loss_fusion, loss_ssim,loss_max,loss_gradient = fusion_criterion(
                    images_vis_ycrcb[:, :1, :, :], images_ir, logits
                )
                total_loss = loss_fusion
                model_timer.end("计算损失")
            
            # 反向传播
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(total_loss).backward()
            scaler.step(optimizer)
            scaler.update()

            # 记录损失
            epoch_train_loss += total_loss.item()
            epoch_train_loss_fusion += loss_fusion.item()
            epoch_train_loss_ssim += loss_ssim.item()
            epoch_train_loss_max += loss_max.item()
            epoch_train_loss_gradient += loss_gradient.item()
               
            # 更新进度条
            pbar.update(1)
            # 设置进度条后缀，显示当前损失值
            pbar.set_postfix({'loss': f"{total_loss.item():.4f}", 'avg_loss': f"{epoch_train_loss/(i+1):.4f}"})
            
            # 训练日志
            if (i + 1) % 100 == 0:
                elapsed = time.time() - start_time
                iter_per_sec = (epoch * len(train_loader) + i + 1) / elapsed
                remaining = (total_iterations - (epoch * len(train_loader) + i + 1)) / iter_per_sec
                
                logger.info(
                    f"Epoch [{epoch+1}/{Config.fuse_epochs}]\t"
                    f"Iter [{i+1}/{len(train_loader)}]\t"
                    f"Train Loss: {total_loss.item():.4f}\t"
                    f"Speed: {iter_per_sec:.2f} iter/s\t"
                    f"ETA: {str(datetime.timedelta(seconds=remaining))}\t"
                    f"loss_ssim: {loss_ssim.item():.4f}\t"
                    f"loss_max: {loss_max.item():.4f}\t"
                    f"loss_gradient: {loss_gradient.item():.4f}\t"
                )
                model_timer.summary()  # 打印模块时间消耗
            
            # 内存清理
            if i % 20 == 0:
                torch.cuda.synchronize()
                torch.cuda.empty_cache()
                
            global_step += 1   
       
        # 计算平均训练损失
        avg_train_loss = epoch_train_loss / len(train_loader)
        avg_train_loss_fusion = epoch_train_loss_fusion / len(train_loader)
        avg_train_loss_ssim = epoch_train_loss_ssim / len(train_loader)
        avg_train_loss_max = epoch_train_loss_max / len(train_loader)
        avg_train_loss_gradient = epoch_train_loss_gradient / len(train_loader)
        
        logger.info(f"\nEpoch [{epoch+1}/{Config.fuse_epochs}] 平均训练损失: {avg_train_loss:.4f}")
        logger.info(f"训练总损失: {avg_train_loss_fusion:.4f}, 输入损失: {avg_train_loss_ssim:.4f}, 梯度损失: {avg_train_loss_max:.4f}, 相似结构性损失: {avg_train_loss_gradient:.4f}")
    
        return avg_train_loss, avg_train_loss_fusion, avg_train_loss_ssim, avg_train_loss_max,avg_train_loss_gradient

def plot_loss_curves(epochs, train_losses, train_loss_fusion, train_loss_max, 
                    train_loss_gradient, train_loss_ssim, save_dir, logger):
    """绘制训练损失曲线"""
    try:
        plt.figure(figsize=(15, 10))
        
        # 总损失曲线
        plt.subplot(2, 3, 1)
        plt.plot(epochs, train_losses, 'b-', label='Train Loss')
        plt.title('Total Training Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        # 各项损失曲线
        plt.subplot(2, 3, 2)
        plt.plot(epochs, train_loss_fusion, 'r-', label='Fusion Loss')
        plt.title('Fusion Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(2, 3, 3)
        plt.plot(epochs, train_loss_ssim, 'g-', label='SSIM Loss')
        plt.title('SSIM Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(2, 3, 4)
        plt.plot(epochs, train_loss_max, 'c-', label='Max Loss')
        plt.title('Max Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.subplot(2, 3, 5)
        plt.plot(epochs, train_loss_gradient, 'm-', label='Gradient Loss')
        plt.title('Gradient Loss')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        
        plt.tight_layout()
        loss_plot_path = osp.join(save_dir, 'training_loss_curves.png')
        plt.savefig(loss_plot_path, dpi=300, bbox_inches='tight')
        plt.close()
        
        logger.info(f"训练损失曲线已保存至: {loss_plot_path}")
        
    except Exception as e:
        logger.warning(f"绘制损失曲线时出错: {e}")

def save_fusion_example(images_vis, images_ir, fusion_image, epoch, save_dir, logger):
    """保存融合图像示例"""
    try:
        os.makedirs(save_dir, exist_ok=True)
        
        # 转换为numpy并保存
        vis_img = images_vis[0].cpu().numpy().transpose(1, 2, 0)
        ir_img = images_ir[0].cpu().numpy().transpose(1, 2, 0)
        fuse_img = fusion_image[0].detach().cpu().numpy().transpose(1, 2, 0)
        
        # 保存图像
        cv2.imwrite(osp.join(save_dir, f'epoch_{epoch+1}_vis.png'), (vis_img * 255).astype(np.uint8))
        cv2.imwrite(osp.join(save_dir, f'epoch_{epoch+1}_ir.png'), (ir_img * 255).astype(np.uint8))
        cv2.imwrite(osp.join(save_dir, f'epoch_{epoch+1}_fuse.png'), (fuse_img * 255).astype(np.uint8))
        
    except Exception as e:
        logger.warning(f"保存融合图像示例时出错: {e}")

def main():
    """主函数"""
    parser = argparse.ArgumentParser(description='Train HFT-Net')
    parser.add_argument('--train-ir', default=Config.train_ir_path)
    parser.add_argument('--train-vi', default=Config.train_vi_path)
    parser.add_argument('--epochs', type=int, default=Config.fuse_epochs)
    parser.add_argument('--batch-size', type=int, default=Config.fuse_batch_size)
    parser.add_argument('--wandb', action='store_true')
    parser.add_argument('--no-amp', action='store_true')
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1:
        parser.error('epochs and batch size must be positive')
    if not torch.cuda.is_available():
        parser.error('CUDA is required')
    Config.train_ir_path, Config.train_vi_path = args.train_ir, args.train_vi
    Config.fuse_epochs, Config.fuse_batch_size = args.epochs, args.batch_size
    Config.lr_periods = [args.epochs]
    Config.use_wandb = args.wandb
    Config.use_amp = not args.no_amp
    # 创建日志目录
    os.makedirs(Config.log_dir, exist_ok=True)
    os.makedirs(Config.model_dir, exist_ok=True)
    
    # 设置日志
    logger = setup_logger(Config.log_dir)
    
    # 打印配置信息
    Config.print_config(logger)
    
    # 开始训练
    try:
        trained_model = train_fusion(logger)
        logger.info("训练成功完成！")
    except Exception as e:
        logger.error(f"训练过程中出现错误: {e}")
        raise

if __name__ == '__main__':
    main()
