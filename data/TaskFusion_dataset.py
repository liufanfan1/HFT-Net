# coding:utf-8
import os

from torch.utils.data.dataset import Dataset

from PIL import Image

import os
from torchvision import transforms
# 用于准备数据集文件路径的辅助函数
""" 定义支持的图像格式（.bmp, .tif, .jpg, .png）
遍历指定目录，只收集符合支持格式的图像文件路径
按照文件名（不含路径）进行排序，确保数据加载的一致性
提取文件名（不含路径和后缀） """
def prepare_data_path(dataset_path):
    """ 
    第一个返回值data：图像文件的完整路径列表
    第二个返回值filenames：不含路径和扩展名的文件名列表 
    """
    # 支持的图像格式（统一用tuple更简洁）
    img_extensions = ('.bmp', '.tif', '.jpg', '.png')
    # 只收集指定格式的文件路径，避免非图像文件
    data = [
        os.path.join(dataset_path, f) 
        for f in os.listdir(dataset_path) 
        if f.lower().endswith(img_extensions)
    ]
    # 按文件名排序（而非完整路径，更稳定）
    data.sort(key=lambda x: os.path.basename(x))
    # 提取文件名（不含路径和后缀）
    filenames = [os.path.splitext(os.path.basename(p))[0] for p in data]
    return data, filenames

# 1. prepare_data_path 函数用于收集指定目录下指定格式的图像文件路径，按文件名排序，并提取不含路径和后缀的文件名；
# 2. Fusion_dataset 类是一个继承自Dataset的数据集类，用于加载和预处理融合任务所需的可见光和红外图像数据，支持训练、验证和测试三种模式；
# 3. 类初始化时会加载原始图像路径，并设置预处理变换（调整大小和转换为张量并归一化到[0,1]范围）；
# 4. __getitem__ 方法负责根据索引加载可见光和红外图像，进行预处理，并返回处理后的图像张量、文件名和原始路径；
# 5. __len__ 方法返回数据集的长度（可见光和红外图像数量的较小值）。整体作用是为图像融合任务提供标准化的数据加载和预处理功能。
class Fusion_dataset(Dataset):
    def __init__(self, split, ir_path=None, vi_path=None, target_size=(128, 128)):
        super(Fusion_dataset, self).__init__()
        assert split in ['train', 'val', 'test'], 'split must be "train"|"val"|"test"'
        
        self.target_size = target_size  # 目标尺寸，默认为128X128
        
        # 简化的预处理流程：只进行缩放和转换为张量
        self.transform_vis = transforms.Compose([
            transforms.Resize(target_size, interpolation=Image.BILINEAR),  # 缩放可见光图像到256x256
            transforms.ToTensor()  # 自动归一化到[0,1]，转换为float32
        ])
        
        self.transform_ir = transforms.Compose([
            transforms.Resize(target_size, interpolation=Image.BILINEAR),  # 缩放红外图像到256x256
            transforms.ToTensor()  # 自动归一化到[0,1]，转换为float32
        ])
        
        # 保存原始图像路径，用于评价指标计算
        self.original_vis_paths, self.filenames_vis = prepare_data_path(vi_path)
        self.original_ir_paths, self.filenames_ir = prepare_data_path(ir_path)
        vis = dict(zip(self.filenames_vis, self.original_vis_paths))
        ir = dict(zip(self.filenames_ir, self.original_ir_paths))
        if len(vis) != len(self.filenames_vis) or len(ir) != len(self.filenames_ir):
            raise ValueError('Duplicate image stems in IR or VIS directory.')
        if vis.keys() != ir.keys():
            raise ValueError(
                f'Unmatched pairs: missing VIS={sorted(ir.keys() - vis.keys())[:5]}, '
                f'missing IR={sorted(vis.keys() - ir.keys())[:5]}'
            )
        if not vis:
            raise ValueError('No paired images found.')
        self.filenames_vis = sorted(vis)
        self.original_vis_paths = [vis[name] for name in self.filenames_vis]
        self.original_ir_paths = [ir[name] for name in self.filenames_vis]
        self.length = len(vis)
        
        # 添加调试信息
        print(f"数据集初始化完成: {split}模式")
        print(f"目标图像尺寸: {target_size}")
        print(f"可见光图像数量: {len(self.filenames_vis)}")
        print(f"红外图像数量: {len(self.filenames_ir)}")
        print(f"实际使用数量: {self.length}")
    
    def __getitem__(self, index):
        vis_path = self.original_vis_paths[index]
        ir_path = self.original_ir_paths[index]
        
        # 使用PIL加载图像并应用预处理
        image_vis = Image.open(vis_path).convert('RGB')  # 可见光图像转为RGB三通道
        image_ir = Image.open(ir_path).convert('L')       # 灰度图
        name = self.filenames_vis[index]
        
        # 记录原始尺寸用于调试
        original_size_vis = image_vis.size
        original_size_ir = image_ir.size
        
        # 应用预处理变换（归一化到[0,1]）
        image_vis = self.transform_vis(image_vis)  # [0,1]范围，float32
        image_ir = self.transform_ir(image_ir)    # [0,1]范围，float32
        
        # 验证输出尺寸
        assert image_vis.shape[1:] == self.target_size[::-1], f"可见光图像尺寸错误: {image_vis.shape[1:]} != {self.target_size[::-1]}"
        assert image_ir.shape[1:] == self.target_size[::-1], f"红外图像尺寸错误: {image_ir.shape[1:]} != {self.target_size[::-1]}"
        
        # 打印第一个样本的调试信息
        # if index == 0:
        #     print(f"第一个样本处理完成:")
        #     print(f"  文件名: {name}")
        #     print(f"  原始尺寸 - 可见光: {original_size_vis}, 红外: {original_size_ir}")
        #     print(f"  处理后尺寸 - 可见光: {image_vis.shape}, 红外: {image_ir.shape}")
        
        return (
            image_vis,  # RGB三通道可见光图像张量，float32，尺寸为target_size
            image_ir,   # 灰度图红外图像张量，float32，尺寸为target_size
            name,       # 图像文件名（用于标识）
        )
       
    # 返回数据集的长度
    def __len__(self):
        return self.length
