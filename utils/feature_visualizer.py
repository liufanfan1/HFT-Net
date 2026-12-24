import torch
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import cv2
from datetime import datetime

class FeatureVisualizer:
    """特征可视化工具类，用于在训练过程中监控模型特征提取效果"""
    
    def __init__(self, save_dir="./feature_visualizations", max_channels=24):
        """
        初始化特征可视化器
        
        Args:
            save_dir: 可视化结果保存目录
            max_channels: 最大显示通道数
        """
        self.save_dir = save_dir
        self.max_channels = max_channels
        os.makedirs(save_dir, exist_ok=True)
        
    def register_hooks(self, model, layer_names=None):
        """
        为模型注册前向传播钩子，捕获中间层特征
        
        Args:
            model: 要监控的模型
            layer_names: 要监控的层名称列表，如果为None则监控所有卷积层
        """
        self.features = {}
        self.hooks = []
        
        def get_feature_hook(name):
            def hook(module, input, output):
                # 处理返回元组的情况（如highOrderInteraction返回(vis, ir)）
                if isinstance(output, tuple):
                    # 保存元组中的所有张量，使用不同的键名
                    for i, tensor in enumerate(output):
                        if hasattr(tensor, 'detach'):
                            # 为每个张量创建唯一的键名，如 "highOrderInteraction_3_vis" 和 "highOrderInteraction_3_ir"
                            tensor_key = f"{name}_output_{i}"
                            self.features[tensor_key] = tensor.detach()
                # 处理返回字典的情况（如lll_ViT返回{"q": q, "k": k, "v": v}）
                elif isinstance(output, dict):
                    # 保存字典中的所有张量，使用不同的键名
                    for key, tensor in output.items():
                        if hasattr(tensor, 'detach'):
                            # 为每个张量创建唯一的键名，如 "attention_q", "attention_k", "attention_v"
                            tensor_key = f"{name}_{key}"
                            self.features[tensor_key] = tensor.detach()
                elif hasattr(output, 'detach'):
                    # 如果是单个张量，正常处理
                    self.features[name] = output.detach()
                else:
                    print(f"警告: {name} 的输出类型无法处理: {type(output)}")
            return hook
        
        # 如果未指定层名，自动查找所有卷积层
        if layer_names is None:
            layer_names = []
            for name, module in model.named_modules():
                if isinstance(module, (torch.nn.Conv2d, torch.nn.ConvTranspose2d)):
                    layer_names.append(name)
        
        # 注册钩子
        for name, module in model.named_modules():
            if name in layer_names:
                hook = module.register_forward_hook(get_feature_hook(name))
                self.hooks.append(hook)
                print(f"注册特征监控钩子: {name}")
    
    def remove_hooks(self):
        """移除所有钩子"""
        for hook in self.hooks:
            hook.remove()
        self.hooks.clear()
    
    def visualize_epoch_features(self, model, input_vis, input_ir, epoch, batch_idx=0):
        """
        作用：可视化当前epoch第一个batch的特征图，按通道展开显示
            特点：
            每个通道单独显示在一个子图中
            使用网格布局（默认6列）
            适合详细分析每个通道的特征响应
            保存到统一的保存目录
            调用_visualize_single_layer实现具体可视化
        """
        if not self.features:
            print("未注册特征监控钩子，请先调用register_hooks()")
            return
        
        # 执行前向传播以捕获特征
        with torch.no_grad():
            _ = model(input_vis, input_ir)
        
        # 为每个监控的层创建可视化
        for layer_name, feature in self.features.items():
            self._visualize_single_layer(feature, layer_name, epoch, batch_idx)
        
        # 清理特征缓存
        self.features.clear()
    
    def visualize_combined_features(self, model, input_vis, input_ir, epoch, batch_idx=0,image_names = None):
        """
        作用：可视化全部通道合在一起的特征图，同时显示源图
            特点：
            创建按epoch分组的文件夹
            调用_visualize_combined_layer实现具体可视化
            按epoch分组保存
            适合整体观察特征分布
        """
        if not self.hooks:
            print("未注册特征监控钩子，请先调用register_hooks()")
            return
        
        # 创建按epoch分组的文件夹
        epoch_dir = os.path.join(self.save_dir, f"epoch_{epoch:03d}")
        os.makedirs(epoch_dir, exist_ok=True)
        
        # 执行前向传播以捕获特征
        with torch.no_grad():
            _ = model(input_vis, input_ir)
        
        # 为每个监控的层创建组合可视化
        for layer_name, feature in self.features.items():
            self._visualize_combined_layer(feature, layer_name, epoch, batch_idx, input_vis, input_ir, epoch_dir,image_names)
        
        # 清理特征缓存
        self.features.clear()
    
    def _visualize_combined_layer(self, feature_tensor, layer_name, epoch, batch_idx, input_vis, input_ir, epoch_dir, image_names=None):
        """
        可视化单个层的全部通道合在一起的特征图，同时显示源图、每个通道特征图和统计信息
        
        Args:
            feature_tensor: 特征张量 [B, C, H, W]
            layer_name: 层名称
            epoch: 当前epoch
            batch_idx: batch索引
            input_vis: 可见光输入
            input_ir: 红外输入
            epoch_dir: 按epoch分组的保存目录
            image_names: 图像文件名列表
        """
        # 只处理第一个样本
        feature = feature_tensor[0]  # [C, H, W]
        
        # 转换到CPU和numpy
        feature_cpu = feature.cpu()
        feature_map = feature_cpu.numpy()
        
        # 获取原始图像（第一个样本）
        vis_img = input_vis[0, 0].cpu().numpy()  # 可见光Y通道
        ir_img = input_ir[0, 0].cpu().numpy()    # 红外图像
        
        # 获取图像文件名（如果提供）
        image_filename = "Unknown"
        if image_names is not None and len(image_names) > 0:
            image_filename = image_names[0] if isinstance(image_names[0], str) else str(image_names[0])
        
        # 计算全部通道合在一起的特征图（通道平均）
        combined_feature = np.mean(feature_map, axis=0)  # [H, W]
        
        # 获取通道数，限制最大显示通道数
        num_channels = min(feature_map.shape[0], self.max_channels)
        
        # 计算布局：顶部2行（源图+合并特征图+统计信息），底部为通道特征图网格
        # 顶部：2行 x 3列 = 6个子图
        # 底部：通道特征图网格
        top_rows = 2
        top_cols = 3
        channel_cols = 6
        channel_rows = (num_channels + channel_cols - 1) // channel_cols
        
        # 总行数 = 顶部行数 + 通道行数
        total_rows = top_rows + channel_rows
        
        # 创建图形，动态调整高度
        fig = plt.figure(figsize=(20, 4 + channel_rows * 3))
        fig.suptitle(f'Epoch {epoch} - Layer: {layer_name} - Complete Feature Visualization\nImage: {image_filename}', 
                    fontsize=16, y=0.98, fontweight='bold')
        
        # 创建网格布局
        gs = gridspec.GridSpec(total_rows, max(top_cols, channel_cols), figure=fig)
        
        # === 顶部区域：源图 + 合并特征图 + 统计信息 ===
        
        # 1. 显示原始可见光图像
        ax_vis = fig.add_subplot(gs[0, 0])
        im_vis = ax_vis.imshow(vis_img, cmap='gray')
        ax_vis.set_title(f'Visible (Y) - Source Image\n{image_filename}', fontsize=12, fontweight='bold')
        ax_vis.axis('off')
        plt.colorbar(im_vis, ax=ax_vis, fraction=0.046, pad=0.04)
        
        # 2. 显示原始红外图像
        ax_ir = fig.add_subplot(gs[0, 1])
        im_ir = ax_ir.imshow(ir_img, cmap='hot')
        ax_ir.set_title(f'Infrared - Source Image\n{image_filename}', fontsize=12, fontweight='bold')
        ax_ir.axis('off')
        plt.colorbar(im_ir, ax=ax_ir, fraction=0.046, pad=0.04)
        
        # 3. 显示全部通道合在一起的特征图
        ax_combined = fig.add_subplot(gs[0, 2])
        combined_normalized = (combined_feature - combined_feature.min()) / (combined_feature.max() - combined_feature.min() + 1e-8)
        im_combined = ax_combined.imshow(combined_normalized, cmap='viridis')
        ax_combined.set_title(f'Combined Feature Map\n({feature_map.shape[0]} channels averaged)', 
                             fontsize=12, fontweight='bold')
        ax_combined.axis('off')
        plt.colorbar(im_combined, ax=ax_combined, fraction=0.046, pad=0.04)
        
        # 4. 显示特征统计信息（占用第二行的全部3列）
        ax_stats = fig.add_subplot(gs[1, :])
        
        # 计算统计信息
        feature_flat = feature_map.reshape(-1)
        stats_text = f"""
Feature Statistics for {layer_name}:
- Image File: {image_filename}
- Shape: {feature_map.shape}
- Total Channels: {feature_map.shape[0]}
- Min Value: {feature_flat.min():.6f}
- Max Value: {feature_flat.max():.6f}
- Mean Value: {feature_flat.mean():.6f}
- Std Value: {feature_flat.std():.6f}
- Combined Min: {combined_feature.min():.6f}
- Combined Max: {combined_feature.max():.6f}
- Combined Mean: {combined_feature.mean():.6f}
"""
        
        ax_stats.text(0.02, 0.98, stats_text, fontsize=10, fontfamily='monospace', 
                     verticalalignment='top', transform=ax_stats.transAxes,
                     bbox=dict(boxstyle="round,pad=0.3", facecolor="lightgray", alpha=0.7))
        ax_stats.set_title('Feature Statistics', fontsize=12, fontweight='bold')
        ax_stats.axis('off')
        
        # === 底部区域：每个通道的特征图 ===
        
        # 绘制每个通道的特征图
        for c in range(num_channels):
            row = top_rows + (c // channel_cols)
            col = c % channel_cols
            ax_channel = fig.add_subplot(gs[row, col])
            
            # 获取单个通道的特征图
            channel_map = feature_map[c]
            
            # 归一化到[0,1]以便显示
            channel_map_normalized = (channel_map - channel_map.min()) / (channel_map.max() - channel_map.min() + 1e-8)
            
            # 显示特征图
            im_channel = ax_channel.imshow(channel_map_normalized, cmap='viridis')
            ax_channel.set_title(f'Channel {c}', fontsize=10)
            ax_channel.axis('off')
            
            # 添加颜色条（缩小尺寸以适应网格）
            plt.colorbar(im_channel, ax=ax_channel, fraction=0.046, pad=0.02)
        
        # 隐藏多余的子图
        total_channel_plots = channel_rows * channel_cols
        for c in range(num_channels, total_channel_plots):
            row = top_rows + (c // channel_cols)
            col = c % channel_cols
            if row < total_rows and col < max(top_cols, channel_cols):
                ax_empty = fig.add_subplot(gs[row, col])
                ax_empty.axis('off')
        
        # 调整布局
        plt.tight_layout()
        plt.subplots_adjust(top=0.95, hspace=0.3, wspace=0.3)
        
        # 保存图像到按epoch分组的文件夹
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        # 使用图像文件名作为保存文件名的一部分
        safe_filename = image_filename.replace('/', '_').replace('\\', '_')[:50]  # 限制长度并处理路径分隔符
        filename = f"complete_epoch_{epoch:03d}_batch_{batch_idx:03d}_{layer_name.replace('.', '_')}_{safe_filename}_{timestamp}.png"
        save_path = os.path.join(epoch_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"完整特征可视化图已保存: {save_path}")
        print(f"处理的图像文件: {image_filename}")
    
    def _visualize_single_layer(self, feature_tensor, layer_name, epoch, batch_idx):
        """
        作用：实现单个层的按通道展开可视化
        特点：
            每个通道单独显示
            使用网格布局显示多个通道
            限制最大显示通道数（避免图像过大）
            适合详细分析每个通道
        """
        # 只处理第一个样本
        feature = feature_tensor[0]  # [C, H, W]
        
        # 转换到CPU和numpy
        feature_cpu = feature.cpu()
        feature_map = feature_cpu.numpy()
        
        # 获取通道数，限制最大显示通道数
        num_channels = min(feature_map.shape[0], self.max_channels)
        
        # 计算子图布局
        cols = 6
        rows = (num_channels + cols - 1) // cols
        
        # 创建图形
        fig, axes = plt.subplots(rows, cols, figsize=(cols*3, rows*3))
        fig.suptitle(f'Epoch {epoch} - Layer: {layer_name} - Feature Maps', fontsize=16, y=1.02)
        
        # 如果只有一行，确保axes是二维数组
        if rows == 1:
            axes = axes.reshape(1, -1)
        
        # 绘制每个通道的特征图
        for c in range(num_channels):
            row = c // cols
            col = c % cols
            ax = axes[row, col]
            
            # 获取单个通道的特征图
            channel_map = feature_map[c]
            
            # 归一化到[0,1]以便显示
            channel_map_normalized = (channel_map - channel_map.min()) / (channel_map.max() - channel_map.min() + 1e-8)
            
            # 显示特征图
            im = ax.imshow(channel_map_normalized, cmap='viridis')
            ax.set_title(f'Ch {c}')
            ax.axis('off')
            
            # 添加颜色条
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        
        # 隐藏多余的子图
        for c in range(num_channels, rows * cols):
            row = c // cols
            col = c % cols
            axes[row, col].axis('off')
        
        # 调整布局
        plt.tight_layout()
        
        # 保存图像
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"epoch_{epoch:03d}_batch_{batch_idx:03d}_{layer_name.replace('.', '_')}_{timestamp}.png"
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"特征图已保存: {save_path}")
    
    def visualize_feature_statistics(self, model, input_vis, input_ir, epoch):
        """
        作用：可视化特征统计信息（均值、标准差等）
            特点：
            显示四个统计图表：均值、标准差、最大值、最小值
            按层索引显示统计趋势
            适合分析训练过程中特征的变化规律
            特征均值:0-1范围
            特征标准差:0-1范围
        """
        if not self.hooks:
            print("未注册特征监控钩子，请先调用register_hooks()")
            return
        
        with torch.no_grad():
            _ = model(input_vis, input_ir)
        
        stats_data = []
        layer_names = []
        
        for layer_name, feature in self.features.items():
            # 计算统计信息
            feature_flat = feature.reshape(feature.size(0), -1)  # [B, C*H*W]
            mean_vals = feature_flat.mean(dim=1).cpu().numpy()  # 每个样本的均值
            std_vals = feature_flat.std(dim=1).cpu().numpy()    # 每个样本的标准差
            
            stats_data.append({
                'mean': mean_vals.mean(),
                'std': std_vals.mean(),
                'max': feature.max().item(),
                'min': feature.min().item()
            })
            layer_names.append(layer_name)
        
        # 创建统计图
        fig, ((ax1, ax2), (ax3, ax4)) = plt.subplots(2, 2, figsize=(20, 12))  # 增大图形尺寸
        fig.suptitle(f'Epoch {epoch} - Feature Statistics', fontsize=16)
        
        # 绘制均值
        means = [stat['mean'] for stat in stats_data]
        ax1.plot(range(len(means)), means, 'b-o', linewidth=2, markersize=4)
        ax1.set_title('Feature Means')
        ax1.set_xlabel('Layer Name')
        ax1.set_ylabel('Mean Activation')
        ax1.grid(True, alpha=0.3)
        # 设置x轴标签为层名，并旋转45度避免重叠
        ax1.set_xticks(range(len(layer_names)))
        ax1.set_xticklabels(layer_names, rotation=45, ha='right')
        
        # 绘制标准差
        stds = [stat['std'] for stat in stats_data]
        ax2.plot(range(len(stds)), stds, 'r-o', linewidth=2, markersize=4)
        ax2.set_title('Feature Standard Deviations')
        ax2.set_xlabel('Layer Name')
        ax2.set_ylabel('Std Activation')
        ax2.grid(True, alpha=0.3)
        ax2.set_xticks(range(len(layer_names)))
        ax2.set_xticklabels(layer_names, rotation=45, ha='right')
        
        # 绘制最大值
        maxs = [stat['max'] for stat in stats_data]
        ax3.plot(range(len(maxs)), maxs, 'g-o', linewidth=2, markersize=4)
        ax3.set_title('Feature Maximum Values')
        ax3.set_xlabel('Layer Name')
        ax3.set_ylabel('Max Value')
        ax3.grid(True, alpha=0.3)
        ax3.set_xticks(range(len(layer_names)))
        ax3.set_xticklabels(layer_names, rotation=45, ha='right')
        
        # 绘制最小值
        mins = [stat['min'] for stat in stats_data]
        ax4.plot(range(len(mins)), mins, 'm-o', linewidth=2, markersize=4)
        ax4.set_title('Feature Minimum Values')
        ax4.set_xlabel('Layer Name')
        ax4.set_ylabel('Min Value')
        ax4.grid(True, alpha=0.3)
        ax4.set_xticks(range(len(layer_names)))
        ax4.set_xticklabels(layer_names, rotation=45, ha='right')
        
        plt.tight_layout()
        
        # 保存统计图
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f"epoch_{epoch:03d}_statistics_{timestamp}.png"
        save_path = os.path.join(self.save_dir, filename)
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        plt.close()
        
        print(f"特征统计图已保存: {save_path}")
        # 打印层名对应关系，方便调试
        print("监控层对应关系:")
        for i, name in enumerate(layer_names):
            print(f"  索引 {i}: {name}")
        
        self.features.clear()

