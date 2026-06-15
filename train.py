#!/usr/bin/python
# -*- encoding: utf-8 -*-
from cgi import print_arguments
from PIL import Image
import numpy as np
from torch.autograd import Variable
from modelNet.new_fusenet import FusionNet

from data.TaskFusion_dataset import Fusion_dataset
import argparse
import copy
import datetime
import math
import time
import logging
import os.path as osp
import os
import yaml
from tqdm import tqdm
from utils.logger import setup_logger
from modelNet.model_TII import BiSeNet
from data.cityscapes import CityScapes
from utils.loss import OhemCELoss, Fusionloss, DarkContrastLoss  #, NewFusionloss
from utils.optimizer import Optimizer
import torch
import torch.nn.functional as F

# OhemCELoss 在线难例挖掘交叉熵损失，用于训练分割模型和第二阶段语义引导融合
# Fusionloss 是基础融合损失；第二阶段在它的基础上叠加分割损失来引导融合模型
torch.manual_seed(3407)

from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings('ignore')

os.environ.setdefault("CUDA_VISIBLE_DEVICES", '0')
os.environ.setdefault('CUDA_LAUNCH_BLOCKING', '0')

fuse_batch_size = 5   
test_batch_size = 6
seg_batch_size = 6  

fuse_num_workers = 4
test_num_workers = 4
seg_num_workers = 2  

PROJECT_ROOT = osp.dirname(osp.abspath(__file__))
# 整个训练脚本的默认配置模板。你 yaml 里没写的项，会从这里补默认值。
DEFAULT_CONFIG = {
    'seed': 3407,
    'cuda': {
        'visible_devices': '0',
        'launch_blocking': '0',
        'gpu': 0,
        'map_location': 'cuda:0',
    },
    'logging': {
        'log_dir': 'logs',
    },
    'model': {
        'method': 'Fusion',
        'output_dir': 'model',
        'n_classes': 9,
        'segmentation_model_file': 'model_final.pth',
        'fusion_stage1_file': 'fusion_model_1.pth',
        'fusion_stage2_file': 'fusion_model_2.pth',
        'resnet18_path': None,
        'pretrained_seg_path': 'model/model_final.pth',
        'load_pretrained_seg': False,
        'reliability': {
            'enabled': False,
            'local_kernel': 31,
            'lambda_rel': 0.5,
            'gate_mode': 'conservative',
            'use_dark_score': True,
            'use_visible_reliability': True,
            'use_infrared_saliency': True,
            'semantic_bias': 0.3,
            'boundary_bias': 0.5,
            'min_modality_weight': 0.1,
        },
    },
    'data': {
        'dataset_name': 'MSRS',
        'fusion': {
            'train': {
                'vi_dir': 'dataSet/MSRS/train/vi',
                'ir_dir': 'dataSet/MSRS/train/ir',
                'label_dir': 'dataSet/MSRS/train/Segmentation_labels',
            },
            'val': {
                'vi_dir': 'dataSet/MSRS/val/vi',
                'ir_dir': 'dataSet/MSRS/val/ir',
                'label_dir': 'dataSet/MSRS/val/Segmentation_labels',
            },
        },
        'segmentation': {
            'mode': 'train',
            'image_root': 'MSRS/Fusion/train',
            'label_root': 'dataSet/MSRS/train/Segmentation_labels',
        },
        'fused_output_root': 'MSRS/Fusion',
    },
    'training': {
        'fusion': {
            'batch_size': fuse_batch_size,
            'test_batch_size': test_batch_size,
            'num_workers': fuse_num_workers,
            'test_num_workers': test_num_workers,
            'lr_start': 0.001,
            'lr_start_stage1': None,
            'lr_start_stage2': None,
            'lr_decay': 0.75,
            'lr_scheduler': {
                'stage1': {
                    'mode': 'exp',
                    'decay': 0.75,
                    'hold_epochs': 0,
                    'min_lr': 0.0,
                    'plateau_factor': 0.5,
                    'plateau_patience': 5,
                    'plateau_threshold': 1e-3,
                    'plateau_cooldown': 0,
                },
                'stage2': {
                    'mode': 'late_decay',
                    'decay': 0.95,
                    'hold_epochs': 10,
                    'min_lr': 5e-5,
                    'plateau_factor': 0.5,
                    'plateau_patience': 5,
                    'plateau_threshold': 1e-3,
                    'plateau_cooldown': 0,
                },
            },
            'epochs': 10,
            'log_interval': 100,
            'split_without_seg': 'val',
            'split_with_seg': 'train',
            'seg_loss_weight': 1.0,
            'seg_n_min_divisor': 8,
            'task_guidance': {
                'enabled': False,
                'joint_update_seg': False,
                'seg_lr': 1e-5,
                'seg_model_path': None,
                'seg_save_file': 'task_guided_segmentation_model.pth',
                'train_seg_model': False,
            },
            'fusion_loss': {
                'intensity_weight': 1.0,
                'gradient_weight': 10.0,
                'ssim_weight': 1.0,
                'multiscale': {
                    'enabled': False,
                    'half_weight': 0.0,
                    'quarter_weight': 0.0,
                },
            },
            'adaptive_loss': {
                'enabled': False,
                'ir_intensity_gain': 0.5,
                'vi_intensity_decay': 0.4,
                'grad_gain': 0.5,
                'contrast_gain': 0.5,
                'contrast_weight': 0.05,
                'contrast_kernel': 9,
            },
            'mutual_distill': {
                'enabled': False,
                'weight': 0.05,
                'mid_weight': 0.5,
                'high_weight': 1.0,
                'joint_update_seg': False,
                'seg_lr': 1e-4,
                'weighted': False,
                'use_teacher_confidence': True,
                'use_reliability_weight': True,
                'fg_weight': 1.0,
                'bd_weight': 0.7,
                'bg_weight': 0.3,
                'ir_hard_weight': 0.5,
                'weight_clip': 3.0,
            },
            'aux_seg': {
                'enabled': False,
                'main_weight': 1.0,
                'half_weight': 0.3,
                'quarter_weight': 0.1,
            },
            'prior_distill': {
                'enabled': False,
                'source': 'teacher',
                'key_class_ids': [1, 2, 3, 5],
                'weight': 1.0,
                'seg_weak_weight': 0.25,
                'foreground_weight': 1.0,
                'background_weight': 1.0,
                'half_weight': 0.7,
                'quarter_weight': 0.3,
                'boundary_weight': 0.5,
                'teacher_input': 'aux_half',
                'target_mode': 'soft',
                'foreground_threshold': 0.5,
                'boundary_kernel_size': 3,
                'visualization': {
                    'enabled': False,
                    'interval': 10,
                    'split': 'val',
                    'output_dir': None,
                    'save_on_best_only': True,
                },
            },
        },
        'segmentation': {
            'batch_size': seg_batch_size,
            'num_workers': seg_num_workers,
            'cropsize': [640, 480],
            'ignore_idx': 255,
            'score_thres': 0.7,
            'momentum': 0.9,
            'weight_decay': 5e-4,
            'lr_start': 1e-2,
            'max_iter': 80000,
            'power': 0.9,
            'warmup_steps': 1000,
            'warmup_start_lr': 1e-5,
            'iter_start_per_stage': 20000,
            'iter_nums': 20000,
            'msg_iter': 200,
            'n_min_divisor': 16,
        },
    },
    'validation': {
        'fusion': {
            'enabled': True,
            'split': 'val',
            'batch_size': 1,
            'num_workers': test_num_workers,
            'save_last': True,
        },
        'segmentation': {
            'enabled': True,
            'mode': 'val',
            'image_root': None,
            'label_root': None,
            'batch_size': 1,
            'num_workers': seg_num_workers,
            'save_last': True,
        },
    },
    'workflow': {
        'fusion_output_split': 'train',
    },
}

# 递归合并配置字典。
# 作用：把用户 yaml 配置覆盖到 DEFAULT_CONFIG 上。
def deep_update(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base

# 读取 yaml，然后和 DEFAULT_CONFIG 合并，得到最终 config。
def load_config(config_path):
    cfg = copy.deepcopy(DEFAULT_CONFIG)
    if config_path:
        config_path = resolve_path(config_path)
        with open(config_path, 'r') as fr:
            user_cfg = yaml.safe_load(fr) or {}
        deep_update(cfg, user_cfg)
    return cfg

# 按 "a.b.c" 这种路径，从配置里取值。取不到就返回默认值。
def get_cfg(config, path, default=None):
    cur = config
    for key in path.split('.'):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur

# 把相对路径转成项目根目录下的绝对路径。
def resolve_path(path):
    if path is None or osp.isabs(str(path)):
        return path
    return osp.join(PROJECT_ROOT, str(path))

# 先从 config 取路径，再自动做 resolve_path()。
def cfg_path(config, path, default=None):
    return resolve_path(get_cfg(config, path, default))

# 把命令行参数再覆盖到 config 里，比如 --gpu、--batch_size。
def apply_cli_overrides(config, args):
    if args.model_name:
        config['model']['method'] = args.model_name
    if args.batch_size is not None:
        config['training']['fusion']['batch_size'] = args.batch_size
    if args.num_workers is not None:
        config['training']['fusion']['num_workers'] = args.num_workers
    if args.gpu is not None:
        config['cuda']['gpu'] = args.gpu
        config['cuda']['map_location'] = 'cuda:{}'.format(args.gpu)
    return config

# 设置运行环境
def setup_runtime(config):
    os.environ["CUDA_VISIBLE_DEVICES"] = str(get_cfg(config, 'cuda.visible_devices', '0'))
    os.environ['CUDA_LAUNCH_BLOCKING'] = str(get_cfg(config, 'cuda.launch_blocking', '0'))
    torch.manual_seed(int(get_cfg(config, 'seed', 3407)))

# 得到当前实验方法对应的模型目录
def get_model_dir(config):
    return osp.join(
        cfg_path(config, 'model.output_dir', 'model'),
        get_cfg(config, 'model.method', 'Fusion'),
    )

# 根据阶段返回融合模型权重路径
def get_fusion_model_path(config, stage):
    model_dir = get_model_dir(config)
    if stage == 1:
        filename = get_cfg(config, 'model.fusion_stage1_file', 'fusion_model_1.pth')
    elif stage == 2:
        filename = get_cfg(config, 'model.fusion_stage2_file', 'fusion_model_2.pth')
    else:
        filename = 'fusion_model_{}.pth'.format(stage)
    return osp.join(model_dir, filename)


def resolve_fusion_segmentation_model_path(config):
    task_cfg = get_task_guidance_cfg(config)
    if task_cfg['seg_model_path']:
        return task_cfg['seg_model_path']

    pretrained_path = cfg_path(config, 'model.pretrained_seg_path')
    if pretrained_path:
        return pretrained_path

    model_dir = get_model_dir(config)
    filename = get_cfg(config, 'model.segmentation_model_file', 'model_final.pth')
    return osp.join(model_dir, filename)


def get_task_guided_segmentation_model_path(config):
    return osp.join(get_model_dir(config), get_task_guidance_cfg(config)['seg_save_file'])

# 构造融合任务数据集 Fusion_dataset
def make_fusion_dataset(config, split):
    split_cfg = get_cfg(config, 'data.fusion.{}'.format(split), {})
    return Fusion_dataset(
        split,
        ir_path=resolve_path(split_cfg.get('ir_dir')),
        vi_path=resolve_path(split_cfg.get('vi_dir')),
        label_path=resolve_path(split_cfg.get('label_dir')),
    )

# 把 xxx.pth 变成 xxx_last.pth。
def get_last_checkpoint_path(model_path):
    root, ext = osp.splitext(model_path)
    return root + '_last' + ext

# 如果模型被 DataParallel 包了，就取内部真正的 state_dict()
def get_state_dict(model):
    return model.module.state_dict() if hasattr(model, 'module') else model.state_dict()

# 保存模型权重
def save_model_state(model, save_path):
    torch.save(get_state_dict(model), save_path)


def get_training_curve_dir(config):
    curve_dir = osp.join(get_model_dir(config), 'training_curves')
    os.makedirs(curve_dir, mode=0o777, exist_ok=True)
    return curve_dir


def save_training_history_csv(history, csv_path, fieldnames):
    if not history:
        return
    import csv

    os.makedirs(osp.dirname(csv_path) or '.', exist_ok=True)
    with open(csv_path, 'w', newline='') as fw:
        writer = csv.DictWriter(fw, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({key: row.get(key, '') for key in fieldnames})


def save_loss_curve(history, png_path, x_key, series, title, logger=None):
    if not history:
        return False
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
    except Exception as exc:
        if logger is not None:
            logger.warning('Skip saving loss curve, matplotlib unavailable: {}'.format(exc))
        return False

    os.makedirs(osp.dirname(png_path) or '.', exist_ok=True)
    xs = [row.get(x_key) for row in history]
    plt.figure(figsize=(9, 5))
    plotted = False
    for key, label in series:
        ys = [row.get(key) for row in history]
        points = [(x, y) for x, y in zip(xs, ys) if x not in (None, '') and y not in (None, '')]
        if not points:
            continue
        px, py = zip(*points)
        plt.plot(px, py, marker='o', markersize=2, linewidth=1.5, label=label)
        plotted = True
    if not plotted:
        plt.close()
        return False
    plt.title(title)
    plt.xlabel(x_key)
    plt.ylabel('loss')
    plt.grid(True, linestyle='--', alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=200)
    plt.close()
    return True

# 给融合任务建 DataLoade
def build_fusion_loader(config, split, batch_size, num_workers, shuffle=False, drop_last=False):
    dataset = make_fusion_dataset(config, split)
    loader = DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=drop_last,
    )
    loader.n_iter = len(loader)
    return dataset, loader

# 得到融合图保存目录
def get_fused_split_dir(config, split):
    return osp.join(
        cfg_path(config, 'data.fused_output_root', 'MSRS/Fusion'),
        get_cfg(config, 'model.method', 'Fusion'),
        split,
        get_cfg(config, 'data.dataset_name', 'MSRS'),
    )

# 专门给融合模型验证阶段建 val loader
def get_validation_fusion_loader(config):
    if not get_cfg(config, 'validation.fusion.enabled', True):
        return None, None
    split = get_cfg(config, 'validation.fusion.split', 'val')
    batch_size = int(get_cfg(config, 'validation.fusion.batch_size', 1))
    num_workers = int(get_cfg(config, 'validation.fusion.num_workers', test_num_workers))
    return build_fusion_loader(config, split, batch_size, num_workers, shuffle=False, drop_last=False)

# 得到分割验证时要读的
def get_segmentation_val_paths(config):
    val_mode = get_cfg(config, 'validation.segmentation.mode', 'val')
    image_root = cfg_path(config, 'validation.segmentation.image_root')
    if image_root is None:
        image_root = get_fused_split_dir(config, val_mode)
    label_root = cfg_path(config, 'validation.segmentation.label_root')
    if label_root is None:
        label_root = resolve_path(get_cfg(config, 'data.fusion.{}.label_dir'.format(val_mode)))
    return image_root, label_root

# 专门给分割模型验证建 loader
def build_segmentation_val_loader(config):
    if not get_cfg(config, 'validation.segmentation.enabled', True):
        return None, None
    mode = get_cfg(config, 'validation.segmentation.mode', 'val')
    image_root, label_root = get_segmentation_val_paths(config)
    dataset = CityScapes(
        './MSRS/',
        cropsize=get_cfg(config, 'training.segmentation.cropsize', [640, 480]),
        mode=mode,
        Method=get_cfg(config, 'model.method', 'Fusion'),
        image_root=image_root,
        label_root=label_root,
    )
    loader = DataLoader(
        dataset,
        batch_size=int(get_cfg(config, 'validation.segmentation.batch_size', 1)),
        shuffle=False,
        num_workers=int(get_cfg(config, 'validation.segmentation.num_workers', seg_num_workers)),
        pin_memory=True,
        drop_last=False,
    )
    return dataset, loader

# 把累计的 loss/metric 求平均
def summarize_mean(metric_sums, num_batches):
    if num_batches == 0:
        return {}
    return {key: value / num_batches for key, value in metric_sums.items()}

# 更新混淆矩阵，算 mIoU 时要用
def update_confusion_matrix(confmat, logits, labels, n_classes, ignore_idx):
    preds = torch.argmax(logits, dim=1)
    mask = labels != ignore_idx
    if not mask.any():
        return
    labels = labels[mask]
    preds = preds[mask]
    indices = labels * n_classes + preds
    confmat += torch.bincount(indices, minlength=n_classes * n_classes).reshape(n_classes, n_classes)

# 根据混淆矩阵计算 mIoU
def compute_mean_iou(confmat):
    intersection = torch.diag(confmat)
    union = confmat.sum(dim=1) + confmat.sum(dim=0) - intersection
    valid = union > 0
    if not valid.any():
        return 0.0
    iou = intersection[valid].float() / union[valid].float()
    return iou.mean().item()

# 判断是否启用中间层辅助语义监督
def use_aux_seg_supervision(config, use_seg_loss):
    return bool(use_seg_loss and get_cfg(config, 'training.fusion.aux_seg.enabled', False))

# 读取 main/half/quarter 这三个辅助语义损失权重。
def get_aux_seg_weights(config):
    return {
        'main': float(get_cfg(config, 'training.fusion.aux_seg.main_weight', 1.0)),
        'half': float(get_cfg(config, 'training.fusion.aux_seg.half_weight', 0.3)),
        'quarter': float(get_cfg(config, 'training.fusion.aux_seg.quarter_weight', 0.1)),
    }


def get_fusion_loss_weights(config):
    return {
        'intensity': float(get_cfg(config, 'training.fusion.fusion_loss.intensity_weight', 1.0)),
        'gradient': float(get_cfg(config, 'training.fusion.fusion_loss.gradient_weight', 10.0)),
        'ssim': float(get_cfg(config, 'training.fusion.fusion_loss.ssim_weight', 1.0)),
    }


def get_multiscale_fusion_weights(config):
    return {
        'enabled': bool(get_cfg(config, 'training.fusion.fusion_loss.multiscale.enabled', False)),
        'half': float(get_cfg(config, 'training.fusion.fusion_loss.multiscale.half_weight', 0.0)),
        'quarter': float(get_cfg(config, 'training.fusion.fusion_loss.multiscale.quarter_weight', 0.0)),
    }


def get_reliability_cfg(config):
    return {
        'enabled': bool(get_cfg(config, 'model.reliability.enabled', False)),
        'local_kernel': int(get_cfg(config, 'model.reliability.local_kernel', 31)),
        'lambda_rel': float(get_cfg(config, 'model.reliability.lambda_rel', 0.5)),
        'gate_mode': str(get_cfg(config, 'model.reliability.gate_mode', 'conservative')).lower(),
        'use_dark_score': bool(get_cfg(config, 'model.reliability.use_dark_score', True)),
        'use_visible_reliability': bool(get_cfg(config, 'model.reliability.use_visible_reliability', True)),
        'use_infrared_saliency': bool(get_cfg(config, 'model.reliability.use_infrared_saliency', True)),
    }


def use_reliability_features(config):
    return get_reliability_cfg(config)['enabled']


def get_adaptive_loss_cfg(config):
    return {
        'enabled': bool(get_cfg(config, 'training.fusion.adaptive_loss.enabled', False)),
        'ir_intensity_gain': float(get_cfg(config, 'training.fusion.adaptive_loss.ir_intensity_gain', 0.5)),
        'vi_intensity_decay': float(get_cfg(config, 'training.fusion.adaptive_loss.vi_intensity_decay', 0.4)),
        'grad_gain': float(get_cfg(config, 'training.fusion.adaptive_loss.grad_gain', 0.5)),
        'contrast_gain': float(get_cfg(config, 'training.fusion.adaptive_loss.contrast_gain', 0.5)),
        'contrast_weight': float(get_cfg(config, 'training.fusion.adaptive_loss.contrast_weight', 0.05)),
        'contrast_kernel': int(get_cfg(config, 'training.fusion.adaptive_loss.contrast_kernel', 9)),
    }


def use_adaptive_fusion_loss(config):
    adaptive_cfg = get_adaptive_loss_cfg(config)
    return adaptive_cfg['enabled']


def get_mutual_distill_cfg(config):
    return {
        'enabled': bool(get_cfg(config, 'training.fusion.mutual_distill.enabled', False)),
        'weight': float(get_cfg(config, 'training.fusion.mutual_distill.weight', 0.05)),
        'mid_weight': float(get_cfg(config, 'training.fusion.mutual_distill.mid_weight', 0.5)),
        'high_weight': float(get_cfg(config, 'training.fusion.mutual_distill.high_weight', 1.0)),
        'joint_update_seg': bool(get_cfg(config, 'training.fusion.mutual_distill.joint_update_seg', False)),
        'seg_lr': float(get_cfg(config, 'training.fusion.mutual_distill.seg_lr', 1e-4)),
        'weighted': bool(get_cfg(config, 'training.fusion.mutual_distill.weighted', False)),
        'use_teacher_confidence': bool(
            get_cfg(config, 'training.fusion.mutual_distill.use_teacher_confidence', True)
        ),
        'use_reliability_weight': bool(
            get_cfg(config, 'training.fusion.mutual_distill.use_reliability_weight', True)
        ),
        'fg_weight': float(get_cfg(config, 'training.fusion.mutual_distill.fg_weight', 1.0)),
        'bd_weight': float(get_cfg(config, 'training.fusion.mutual_distill.bd_weight', 0.7)),
        'bg_weight': float(get_cfg(config, 'training.fusion.mutual_distill.bg_weight', 0.3)),
        'ir_hard_weight': float(get_cfg(config, 'training.fusion.mutual_distill.ir_hard_weight', 0.5)),
        'weight_clip': float(get_cfg(config, 'training.fusion.mutual_distill.weight_clip', 3.0)),
    }


def use_mutual_distill(config, use_seg_loss=False):
    return bool(use_seg_loss and get_mutual_distill_cfg(config)['enabled'])


def get_task_guidance_cfg(config):
    return {
        'enabled': bool(get_cfg(config, 'training.fusion.task_guidance.enabled', False)),
        'joint_update_seg': bool(get_cfg(config, 'training.fusion.task_guidance.joint_update_seg', False)),
        'seg_lr': float(get_cfg(config, 'training.fusion.task_guidance.seg_lr', 1e-5)),
        'seg_model_path': cfg_path(config, 'training.fusion.task_guidance.seg_model_path'),
        'seg_save_file': str(
            get_cfg(config, 'training.fusion.task_guidance.seg_save_file', 'task_guided_segmentation_model.pth')
        ),
        'train_seg_model': bool(get_cfg(config, 'training.fusion.task_guidance.train_seg_model', False)),
    }


def use_task_guidance(config, use_seg_loss=False):
    return bool(use_seg_loss and get_task_guidance_cfg(config)['enabled'])


def build_fusion_criterion(config):
    weights = get_fusion_loss_weights(config)
    return Fusionloss(
        intensity_weight=weights['intensity'],
        gradient_weight=weights['gradient'],
        ssim_weight=weights['ssim'],
    )


def build_dark_contrast_criterion(config):
    adaptive_cfg = get_adaptive_loss_cfg(config)
    return DarkContrastLoss(kernel_size=adaptive_cfg['contrast_kernel'])


def need_reliability_outputs(config, use_mutual_for_loss=None):
    mutual_cfg = get_mutual_distill_cfg(config)
    if use_mutual_for_loss is None:
        use_mutual_for_loss = mutual_cfg['enabled']
    mutual_needs_reliability = (
        use_mutual_for_loss
        and mutual_cfg['weighted']
        and mutual_cfg['use_reliability_weight']
    )
    return use_reliability_features(config) and (use_adaptive_fusion_loss(config) or mutual_needs_reliability)


def build_fusion_loss_overrides(config, outputs):
    adaptive_cfg = get_adaptive_loss_cfg(config)
    if not adaptive_cfg['enabled']:
        return None

    dark_score = outputs.get('dark_score')
    if dark_score is None:
        return None

    dark_scalar = float(dark_score.detach().mean().item())
    base_weights = get_fusion_loss_weights(config)
    return {
        'adaptive_intensity': True,
        'intensity_ir_weight': base_weights['intensity'] * (1.0 + adaptive_cfg['ir_intensity_gain'] * dark_scalar),
        'intensity_vi_weight': base_weights['intensity'] * max(0.0, 1.0 - adaptive_cfg['vi_intensity_decay'] * dark_scalar),
        'gradient_weight': base_weights['gradient'] * (1.0 + adaptive_cfg['grad_gain'] * dark_scalar),
        'ssim_weight': base_weights['ssim'],
    }


def compute_dark_contrast_loss(config, contrast_criterion, image_vis_ycrcb, image_ir, logits, outputs):
    adaptive_cfg = get_adaptive_loss_cfg(config)
    if not adaptive_cfg['enabled'] or adaptive_cfg['contrast_weight'] <= 0.0:
        return torch.zeros((), device=logits.device)
    dark_score = outputs.get('dark_score')
    dark_scalar = float(dark_score.detach().mean().item()) if dark_score is not None else 0.0
    contrast_loss = contrast_criterion(image_vis_ycrcb, image_ir, logits)
    contrast_weight = adaptive_cfg['contrast_weight'] * (1.0 + adaptive_cfg['contrast_gain'] * dark_scalar)
    return contrast_weight * contrast_loss


def resize_fusion_inputs(image_vis_ycrcb, image_ir, target_size):
    if image_vis_ycrcb.shape[2:] == target_size and image_ir.shape[2:] == target_size:
        return image_vis_ycrcb, image_ir
    return (
        F.interpolate(image_vis_ycrcb, size=target_size, mode='bilinear', align_corners=False),
        F.interpolate(image_ir, size=target_size, mode='bilinear', align_corners=False),
    )


def compute_multiscale_fusion_loss(criteria_fusion, image_vis_ycrcb, image_ir, outputs, config):
    weights = get_multiscale_fusion_weights(config)
    device = outputs['main'].device
    zero = torch.zeros((), device=device)
    metrics = {
        'multiscale_fusion_loss': zero,
        'fusion_loss_half': zero,
        'fusion_loss_quarter': zero,
    }
    if not weights['enabled']:
        return metrics

    aux_half = outputs.get('aux_half')
    if aux_half is not None and weights['half'] > 0.0:
        vis_half, ir_half = resize_fusion_inputs(image_vis_ycrcb, image_ir, aux_half.shape[2:])
        fusion_loss_half, _, _ = criteria_fusion(vis_half, ir_half, None, aux_half, 0)
        metrics['fusion_loss_half'] = fusion_loss_half
        metrics['multiscale_fusion_loss'] = metrics['multiscale_fusion_loss'] + weights['half'] * fusion_loss_half

    aux_quarter = outputs.get('aux_quarter')
    if aux_quarter is not None and weights['quarter'] > 0.0:
        vis_quarter, ir_quarter = resize_fusion_inputs(image_vis_ycrcb, image_ir, aux_quarter.shape[2:])
        fusion_loss_quarter, _, _ = criteria_fusion(vis_quarter, ir_quarter, None, aux_quarter, 0)
        metrics['fusion_loss_quarter'] = fusion_loss_quarter
        metrics['multiscale_fusion_loss'] = metrics['multiscale_fusion_loss'] + weights['quarter'] * fusion_loss_quarter

    return metrics

# 判断是否启用 prior distillation。
def use_prior_distillation(config, use_seg_loss):
    return bool(use_seg_loss and get_cfg(config, 'training.fusion.prior_distill.enabled', False))


def get_prior_distill_source(config):
    source = str(get_cfg(config, 'training.fusion.prior_distill.source', 'teacher')).lower()
    if source in ('gt', 'label', 'labels', 'gt_region', 'gt_regions'):
        return 'gt'
    return 'teacher'


def requires_segmentation_teacher_for_fusion(config, use_seg_loss):
    if not use_seg_loss:
        return False

    use_aux_seg = use_aux_seg_supervision(config, use_seg_loss)
    use_prior = use_prior_distillation(config, use_seg_loss)
    use_mutual = use_mutual_distill(config, use_seg_loss)
    use_task = use_task_guidance(config, use_seg_loss)
    prior_weights = get_prior_distill_weights(config)
    seg_loss_weight = get_cfg(config, 'training.fusion.seg_loss_weight', 0.0)
    if seg_loss_weight == 'stage':
        seg_loss_weight = 1.0
    needs_task_guidance = use_task and float(seg_loss_weight) > 0.0
    needs_seg_guidance = use_aux_seg or needs_task_guidance or (use_prior and prior_weights['seg_weak_weight'] > 0.0)
    needs_teacher_prior = use_prior and get_prior_distill_source(config) == 'teacher'
    return needs_seg_guidance or needs_teacher_prior or use_mutual


def should_train_segmentation_model_for_fusion(config, use_seg_loss):
    if not requires_segmentation_teacher_for_fusion(config, use_seg_loss):
        return False
    task_cfg = get_task_guidance_cfg(config)
    if use_task_guidance(config, use_seg_loss) and task_cfg['seg_model_path']:
        return task_cfg['train_seg_model']
    return True

# 把融合模型输出统一整理成字典格式。
def normalize_fusion_outputs(outputs):
    if isinstance(outputs, dict):
        return outputs
    return {
        'main': outputs,
        'aux_half': None,
        'aux_quarter': None,
        'prior_half': None,
        'prior_quarter': None,
        'prior_logits_half': None,
        'prior_logits_quarter': None,
        'semantic_mid': None,
        'semantic_high': None,
    }

# 调用融合模型，并返回标准化后的字典输出。
def get_fusion_output_dict(fusionmodel, image_vis_ycrcb, image_ir, with_aux=False, return_reliability=False):
    if with_aux:
        outputs = fusionmodel(
            image_vis_ycrcb,
            image_ir,
            return_aux=True,
            return_reliability=return_reliability,
        )
    else:
        outputs = fusionmodel(
            image_vis_ycrcb,
            image_ir,
            return_reliability=return_reliability,
        )
    return normalize_fusion_outputs(outputs)

# 在上面基础上，只取常用的三个：
def get_fusion_outputs(fusionmodel, image_vis_ycrcb, image_ir, with_aux=False):
    outputs = get_fusion_output_dict(fusionmodel, image_vis_ycrcb, image_ir, with_aux=with_aux)
    return outputs['main'], outputs.get('aux_half'), outputs.get('aux_quarter')


def build_fusion_model_from_config(config):
    return FusionNet()


# 按 stage 读取学习率
def get_fusion_stage_lr_start(config, stage):
    stage_lr = get_cfg(config, 'training.fusion.lr_start_stage{}'.format(stage))
    if stage_lr is None:
        stage_lr = get_cfg(config, 'training.fusion.lr_start', 0.001)
    return float(stage_lr)


def get_fusion_stage_scheduler_cfg(config, stage, stage_lr_start=None):
    default_mode = 'exp' if stage == 1 else 'late_decay'
    stage_cfg = copy.deepcopy(
        get_cfg(config, 'training.fusion.lr_scheduler.stage{}'.format(stage), {}) or {}
    )
    mode = str(stage_cfg.get('mode', default_mode)).lower()
    valid_modes = {'constant', 'exp', 'late_decay', 'plateau'}
    if mode not in valid_modes:
        mode = default_mode

    decay = stage_cfg.get('decay')
    if decay is None:
        decay = get_cfg(config, 'training.fusion.lr_decay', 0.75)
    decay = float(decay)
    if decay <= 0.0 or decay > 1.0:
        decay = float(get_cfg(config, 'training.fusion.lr_decay', 0.75))

    min_lr = max(0.0, float(stage_cfg.get('min_lr', 0.0)))
    if stage_lr_start is not None:
        min_lr = min(min_lr, float(stage_lr_start))

    plateau_factor = float(stage_cfg.get('plateau_factor', 0.5))
    if plateau_factor <= 0.0 or plateau_factor >= 1.0:
        plateau_factor = 0.5

    return {
        'mode': mode,
        'decay': decay,
        'hold_epochs': max(0, int(stage_cfg.get('hold_epochs', 0))),
        'min_lr': min_lr,
        'plateau_factor': plateau_factor,
        'plateau_patience': max(0, int(stage_cfg.get('plateau_patience', 5))),
        'plateau_threshold': max(0.0, float(stage_cfg.get('plateau_threshold', 1e-3))),
        'plateau_cooldown': max(0, int(stage_cfg.get('plateau_cooldown', 0))),
    }


def describe_fusion_stage_scheduler(scheduler_cfg):
    mode = scheduler_cfg['mode']
    if mode == 'plateau':
        return (
            'plateau(factor={factor:.3f}, patience={patience}, threshold={threshold:.4f}, '
            'cooldown={cooldown}, min_lr={min_lr:.6f})'
        ).format(
            factor=scheduler_cfg['plateau_factor'],
            patience=scheduler_cfg['plateau_patience'],
            threshold=scheduler_cfg['plateau_threshold'],
            cooldown=scheduler_cfg['plateau_cooldown'],
            min_lr=scheduler_cfg['min_lr'],
        )
    if mode == 'late_decay':
        return 'late_decay(hold_epochs={}, decay={:.4f}, min_lr={:.6f})'.format(
            scheduler_cfg['hold_epochs'],
            scheduler_cfg['decay'],
            scheduler_cfg['min_lr'],
        )
    if mode == 'constant':
        return 'constant(lr fixed)'
    return 'exp(decay={:.4f}, min_lr={:.6f})'.format(
        scheduler_cfg['decay'],
        scheduler_cfg['min_lr'],
    )


def get_optimizer_lr(optimizer):
    if not optimizer.param_groups:
        return 0.0
    return float(optimizer.param_groups[0]['lr'])


def set_optimizer_lr(optimizer, lr_value):
    for param_group in optimizer.param_groups:
        param_group['lr'] = lr_value


def apply_fusion_stage_epoch_lr(optimizer, stage_lr_start, scheduler_cfg, epoch_idx):
    mode = scheduler_cfg['mode']
    if mode == 'plateau':
        return get_optimizer_lr(optimizer)

    if mode == 'constant':
        lr_this_epo = stage_lr_start
    elif mode == 'late_decay':
        hold_epochs = scheduler_cfg['hold_epochs']
        if hold_epochs <= 0:
            decay_epoch = epoch_idx
        else:
            decay_epoch = max(0, epoch_idx - hold_epochs + 1)
        lr_this_epo = stage_lr_start * (scheduler_cfg['decay'] ** decay_epoch)
    else:
        lr_this_epo = stage_lr_start * (scheduler_cfg['decay'] ** epoch_idx)

    lr_this_epo = max(float(lr_this_epo), scheduler_cfg['min_lr'])
    set_optimizer_lr(optimizer, lr_this_epo)
    return lr_this_epo


def build_fusion_stage_plateau_scheduler(optimizer, scheduler_cfg):
    if scheduler_cfg['mode'] != 'plateau':
        return None
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode='min',
        factor=scheduler_cfg['plateau_factor'],
        patience=scheduler_cfg['plateau_patience'],
        threshold=scheduler_cfg['plateau_threshold'],
        cooldown=scheduler_cfg['plateau_cooldown'],
        min_lr=scheduler_cfg['min_lr'],
    )


def step_fusion_stage_plateau_scheduler(
    optimizer,
    plateau_scheduler,
    metric_value,
    stage,
    epoch_idx,
    logger=None,
):
    if plateau_scheduler is None or metric_value is None:
        return get_optimizer_lr(optimizer)

    prev_lr = get_optimizer_lr(optimizer)
    plateau_scheduler.step(float(metric_value))
    new_lr = get_optimizer_lr(optimizer)
    if logger is not None and abs(new_lr - prev_lr) > 1e-12:
        logger.info(
            'Fusion stage {} plateau scheduler - epoch: {}, monitor: {:.4f}, lr: {:.6f} -> {:.6f}'.format(
                stage,
                epoch_idx + 1,
                float(metric_value),
                prev_lr,
                new_lr,
            )
        )
    return new_lr

# 读取 prior 蒸馏相关权重
def get_prior_distill_weights(config):
    return {
        'weight': float(get_cfg(config, 'training.fusion.prior_distill.weight', 1.0)),
        'seg_weak_weight': float(get_cfg(config, 'training.fusion.prior_distill.seg_weak_weight', 0.25)),
        'foreground': float(get_cfg(config, 'training.fusion.prior_distill.foreground_weight', 1.0)),
        'background': float(get_cfg(config, 'training.fusion.prior_distill.background_weight', 1.0)),
        'half': float(get_cfg(config, 'training.fusion.prior_distill.half_weight', 0.7)),
        'quarter': float(get_cfg(config, 'training.fusion.prior_distill.quarter_weight', 0.3)),
        'boundary': float(get_cfg(config, 'training.fusion.prior_distill.boundary_weight', 0.5)),
    }


def get_prior_visualization_cfg(config):
    output_dir = cfg_path(config, 'training.fusion.prior_distill.visualization.output_dir')
    split = get_cfg(config, 'training.fusion.prior_distill.visualization.split', 'val')
    if output_dir is None:
        output_dir = osp.join(
            PROJECT_ROOT,
            'Fusion_results',
            get_cfg(config, 'model.method', 'Fusion'),
            'prior_visualization',
            'stage2',
            split,
        )
    return {
        'enabled': bool(get_cfg(config, 'training.fusion.prior_distill.visualization.enabled', False)),
        'interval': max(1, int(get_cfg(config, 'training.fusion.prior_distill.visualization.interval', 10))),
        'split': split,
        'output_dir': output_dir,
        'save_on_best_only': bool(
            get_cfg(config, 'training.fusion.prior_distill.visualization.save_on_best_only', True)
        ),
    }

# 读取并清洗 key_class_ids，保证类别 id 合法
def get_prior_key_class_ids(config, n_classes):
    ids = get_cfg(config, 'training.fusion.prior_distill.key_class_ids', [1, 2, 3, 5])
    ids = [int(idx) for idx in ids]
    return [idx for idx in ids if 0 <= idx < n_classes]

# 从前景概率图里提取“软边界”图。
def soft_boundary_from_region(region_map):
    max_region = F.max_pool2d(region_map, kernel_size=3, stride=1, padding=1)
    min_region = -F.max_pool2d(-region_map, kernel_size=3, stride=1, padding=1)
    return torch.clamp(max_region - min_region, 0.0, 1.0)


def morph_boundary_from_region(region_map, kernel_size=3):
    kernel_size = max(3, int(kernel_size))
    if kernel_size % 2 == 0:
        kernel_size += 1
    pad = kernel_size // 2
    dilated = F.max_pool2d(region_map, kernel_size=kernel_size, stride=1, padding=pad)
    eroded = 1.0 - F.max_pool2d(1.0 - region_map, kernel_size=kernel_size, stride=1, padding=pad)
    return torch.clamp(dilated - eroded, 0.0, 1.0)


def build_prior_maps_from_mask(foreground_mask, config=None):
    foreground_mask = torch.clamp(foreground_mask.float(), 0.0, 1.0)
    target_mode = get_cfg(config, 'training.fusion.prior_distill.target_mode', 'soft') if config else 'soft'

    if target_mode == 'soft':
        foreground = foreground_mask
        background = torch.clamp(1.0 - foreground, 0.0, 1.0)
        boundary = soft_boundary_from_region(foreground)
    else:
        boundary_kernel_size = int(get_cfg(config, 'training.fusion.prior_distill.boundary_kernel_size', 3))
        boundary = morph_boundary_from_region(foreground_mask, boundary_kernel_size)
        foreground = torch.clamp(foreground_mask * (1.0 - boundary), 0.0, 1.0)
        background = torch.clamp(1.0 - foreground - boundary, 0.0, 1.0)

    return torch.cat([foreground, background, boundary], dim=1)


def build_ir_teacher_rgb(image_ir, target_size=None):
    if target_size is not None and image_ir.shape[2:] != target_size:
        image_ir = F.interpolate(
            image_ir,
            size=target_size,
            mode='bilinear',
            align_corners=False,
        )
    return image_ir.repeat(1, 3, 1, 1)


# 把教师分割网络输出变成 3 张 prior 图：
def build_teacher_prior_maps(seg_logits, key_class_ids, config=None):
    probs = torch.softmax(seg_logits, dim=1)
    if key_class_ids:
        foreground = probs[:, key_class_ids, :, :].sum(dim=1, keepdim=True)
    else:
        foreground = torch.zeros_like(probs[:, :1, :, :])
    foreground = torch.clamp(foreground, 0.0, 1.0)

    target_mode = get_cfg(config, 'training.fusion.prior_distill.target_mode', 'soft') if config else 'soft'
    if target_mode == 'hard_morph':
        boundary_kernel_size = int(get_cfg(config, 'training.fusion.prior_distill.boundary_kernel_size', 3))
        pred = torch.argmax(seg_logits, dim=1, keepdim=True)
        foreground_mask = torch.zeros_like(foreground)
        for class_id in key_class_ids:
            foreground_mask = torch.maximum(foreground_mask, (pred == class_id).float())
        return build_prior_maps_from_mask(foreground_mask, config)
    elif target_mode == 'prob_morph':
        foreground_threshold = float(get_cfg(config, 'training.fusion.prior_distill.foreground_threshold', 0.5))
        foreground_mask = (foreground >= foreground_threshold).float()
        return build_prior_maps_from_mask(foreground_mask, config)
    else:
        background = 1.0 - foreground
        boundary = soft_boundary_from_region(foreground)
    return torch.cat([foreground, background, boundary], dim=1)


def build_teacher_confidence(seg_logits, eps=1e-8):
    prob = torch.softmax(seg_logits, dim=1)
    conf = prob.max(dim=1, keepdim=True)[0]
    entropy = -(prob * torch.log(prob + eps)).sum(dim=1, keepdim=True)
    entropy = entropy / math.log(prob.shape[1])
    teacher_conf = conf * (1.0 - entropy)
    return teacher_conf.clamp(0.0, 1.0)


def build_gt_prior_maps(label_map, config=None, target_size=None):
    if label_map is None:
        raise ValueError('GT prior distillation requires segmentation labels.')

    if label_map.dim() == 3:
        label_map = label_map.unsqueeze(1)
    if label_map.dim() != 4:
        raise ValueError('label_map must have shape [B,H,W] or [B,1,H,W], got {}'.format(label_map.shape))

    if target_size is not None and label_map.shape[2:] != target_size:
        label_map = F.interpolate(label_map.float(), size=target_size, mode='nearest').long()
    else:
        label_map = label_map.long()

    n_classes = int(get_cfg(config, 'model.n_classes', 9))
    key_class_ids = get_prior_key_class_ids(config, n_classes)
    ignore_idx = int(get_cfg(config, 'training.segmentation.ignore_idx', 255))

    foreground_mask = torch.zeros_like(label_map, dtype=torch.float32)
    for class_id in key_class_ids:
        foreground_mask = torch.maximum(foreground_mask, (label_map == class_id).float())

    valid_mask = (label_map != ignore_idx).float()
    foreground_mask = foreground_mask * valid_mask
    prior_maps = build_prior_maps_from_mask(foreground_mask, config)
    return prior_maps * valid_mask

# 决定拿哪一路融合输出去喂教师分割网络
def select_prior_teacher_y(outputs, teacher_input):
    teacher_input = str(teacher_input).lower()
    if teacher_input in ('main', 'fusion', 'fused'):
        return outputs['main']
    if teacher_input in ('aux_quarter', 'quarter') and outputs.get('aux_quarter') is not None:
        return outputs['aux_quarter']
    if teacher_input in ('aux_half', 'half') and outputs.get('aux_half') is not None:
        return outputs['aux_half']
    return outputs.get('aux_half') if outputs.get('aux_half') is not None else outputs['main']


def build_prior_teacher_rgb(image_vis_ycrcb, image_ir, outputs, config):
    teacher_input = get_cfg(config, 'training.fusion.prior_distill.teacher_input', 'aux_half')
    if teacher_input == 'ir':
        return build_ir_teacher_rgb(image_ir, target_size=outputs['main'].shape[2:])
    teacher_y = select_prior_teacher_y(outputs, teacher_input)
    return build_rgb_from_y(teacher_y, image_vis_ycrcb, target_size=outputs['main'].shape[2:])

# 用冻结的分割教师或 GT 标签生成蒸馏目标，并缩放到： half 分辨率和quarter分辨率
def make_prior_distill_targets(segmodel, image_vis_ycrcb, image_ir, outputs, config, label_map=None):
    source = get_prior_distill_source(config)
    teacher_conf = None
    if source == 'gt':
        teacher_prior = build_gt_prior_maps(label_map, config, target_size=outputs['main'].shape[2:])
        interp_mode = 'nearest'
    else:
        n_classes = int(get_cfg(config, 'model.n_classes', 9))
        key_class_ids = get_prior_key_class_ids(config, n_classes)
        was_training = segmodel.training
        if was_training:
            segmodel.eval()
        try:
            with torch.no_grad():
                teacher_rgb = build_prior_teacher_rgb(image_vis_ycrcb, image_ir, outputs, config)
                teacher_logits, _ = segmodel(teacher_rgb)
                teacher_prior = build_teacher_prior_maps(teacher_logits, key_class_ids, config)
                teacher_conf = build_teacher_confidence(teacher_logits)
        finally:
            if was_training:
                segmodel.train()
        interp_mode = 'bilinear'

    targets = {
        'full': teacher_prior,
    }
    if teacher_conf is not None:
        targets['teacher_conf'] = teacher_conf
    if outputs.get('prior_logits_half') is not None:
        interp_kwargs = {'mode': interp_mode}
        if interp_mode != 'nearest':
            interp_kwargs['align_corners'] = False
        targets['half'] = F.interpolate(
            teacher_prior,
            size=outputs['prior_logits_half'].shape[2:],
            **interp_kwargs
        )
    if outputs.get('prior_logits_quarter') is not None:
        interp_kwargs = {'mode': interp_mode}
        if interp_mode != 'nearest':
            interp_kwargs['align_corners'] = False
        targets['quarter'] = F.interpolate(
            teacher_prior,
            size=outputs['prior_logits_quarter'].shape[2:],
            **interp_kwargs
        )
    return targets

# 算 prior 分支的 BCE loss，并给边界通道额外权重。
def weighted_prior_bce_with_logits(logits, target, foreground_weight, background_weight, boundary_weight):
    channel_weights = logits.new_tensor(
        [foreground_weight, background_weight, boundary_weight]
    ).view(1, 3, 1, 1)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    return (loss * channel_weights).mean()

# 把 half 和 quarter 两路 prior loss 按权重加起来。
def compute_prior_distill_loss(outputs, targets, config):
    weights = get_prior_distill_weights(config)
    device = outputs['main'].device
    prior_loss = torch.zeros((), device=device)
    prior_loss_half = torch.zeros((), device=device)
    prior_loss_quarter = torch.zeros((), device=device)

    if outputs.get('prior_logits_half') is not None and 'half' in targets:
        prior_loss_half = weighted_prior_bce_with_logits(
            outputs['prior_logits_half'],
            targets['half'],
            weights['foreground'],
            weights['background'],
            weights['boundary'],
        )
        prior_loss = prior_loss + weights['half'] * prior_loss_half
    if outputs.get('prior_logits_quarter') is not None and 'quarter' in targets:
        prior_loss_quarter = weighted_prior_bce_with_logits(
            outputs['prior_logits_quarter'],
            targets['quarter'],
            weights['foreground'],
            weights['background'],
            weights['boundary'],
        )
        prior_loss = prior_loss + weights['quarter'] * prior_loss_quarter

    return {
        'prior_loss': prior_loss,
        'prior_loss_half': prior_loss_half,
        'prior_loss_quarter': prior_loss_quarter,
    }


PRIOR_CHANNEL_NAMES = ['foreground', 'background', 'boundary']


def save_prior_map_set(prior_maps, save_root, image_name, target_size=None):
    if prior_maps is None:
        return

    if prior_maps.dim() == 3:
        prior_maps = prior_maps.unsqueeze(0)
    if target_size is not None and prior_maps.shape[2:] != target_size:
        prior_maps = F.interpolate(
            prior_maps,
            size=target_size,
            mode='bilinear',
            align_corners=False,
        )

    prior_maps = torch.clamp(prior_maps.detach().cpu(), 0.0, 1.0)
    stem = osp.splitext(osp.basename(str(image_name)))[0]
    for channel_idx, channel_name in enumerate(PRIOR_CHANNEL_NAMES):
        channel_dir = osp.join(save_root, channel_name)
        os.makedirs(channel_dir, exist_ok=True)
        channel_img = np.uint8(prior_maps[0, channel_idx].numpy() * 255.0)
        Image.fromarray(channel_img, mode='L').save(osp.join(channel_dir, stem + '.png'))


def save_prior_visualizations_for_split(fusionmodel, segmodel, config, logger=None):
    vis_cfg = get_prior_visualization_cfg(config)
    if not vis_cfg['enabled']:
        return
    source = get_prior_distill_source(config)

    split = vis_cfg['split']
    _, loader = build_fusion_loader(
        config,
        split,
        batch_size=1,
        num_workers=int(get_cfg(config, 'training.fusion.test_num_workers', test_num_workers)),
        shuffle=False,
        drop_last=False,
    )
    output_root = vis_cfg['output_dir']
    os.makedirs(output_root, exist_ok=True)

    was_training = fusionmodel.training
    seg_was_training = segmodel.training if segmodel is not None else False
    fusionmodel.eval()
    if segmodel is not None:
        segmodel.eval()

    with torch.no_grad():
        save_bar = tqdm(loader, desc='Saving prior maps', unit='img')
        for image_idx, batch in enumerate(save_bar, start=1):
            if image_idx % vis_cfg['interval'] != 0:
                continue

            if len(batch) == 4:
                image_vis, image_ir, label, name = batch
            else:
                image_vis, image_ir, name = batch
                label = None

            image_vis = Variable(image_vis).cuda()
            image_ir = Variable(image_ir).cuda()
            if label is not None:
                label = Variable(label).cuda()
            if source == 'gt' and label is None:
                continue
            image_vis_ycrcb = RGB2YCrCb(image_vis)
            outputs = get_fusion_output_dict(
                fusionmodel,
                image_vis_ycrcb,
                image_ir,
                with_aux=True,
            )
            prior_targets = make_prior_distill_targets(
                segmodel,
                image_vis_ycrcb,
                image_ir,
                outputs,
                config,
                label_map=torch.squeeze(label, 1) if label is not None else None,
            )

            teacher_full = prior_targets.get('full')
            target_size = teacher_full.shape[2:] if teacher_full is not None else outputs['main'].shape[2:]

            image_name = name[0]
            save_prior_map_set(
                teacher_full,
                osp.join(output_root, 'teacher_full'),
                image_name,
            )
            save_prior_map_set(
                outputs.get('prior_half'),
                osp.join(output_root, 'student_half'),
                image_name,
                target_size=target_size,
            )
            save_prior_map_set(
                outputs.get('prior_quarter'),
                osp.join(output_root, 'student_quarter'),
                image_name,
                target_size=target_size,
            )
            save_bar.set_postfix_str(image_name)

    if was_training:
        fusionmodel.train()
    if segmodel is not None and seg_was_training:
        segmodel.train()

    if logger is not None:
        logger.info('Saved prior visualizations for split {} to: {}'.format(split, output_root))


# 融合模型的验证函数。如果use_seg_loss = False,只看融合损失，如果为true，则会算seg loss 和 prior loss一起算进去
def evaluate_fusion_epoch(fusionmodel, config, use_seg_loss=False, segmodel=None):
    _, val_loader = get_validation_fusion_loader(config)
    if val_loader is None:
        return None

    criteria_fusion = build_fusion_criterion(config)
    contrast_criterion = build_dark_contrast_criterion(config)
    ignore_idx = int(get_cfg(config, 'training.segmentation.ignore_idx', 255))
    score_thres = float(get_cfg(config, 'training.segmentation.score_thres', 0.7))
    cropsize = get_cfg(config, 'training.segmentation.cropsize', [640, 480])
    seg_n_min_divisor = int(get_cfg(config, 'training.fusion.seg_n_min_divisor', 8))
    val_batch_size = int(get_cfg(config, 'validation.fusion.batch_size', 1))
    n_min = val_batch_size * cropsize[0] * cropsize[1] // seg_n_min_divisor
    criteria_p = OhemCELoss(thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx) if use_seg_loss else None
    criteria_16 = OhemCELoss(thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx) if use_seg_loss else None
    seg_loss_weight = float(get_cfg(config, 'training.fusion.seg_loss_weight', 1.0))
    use_aux_seg = use_aux_seg_supervision(config, use_seg_loss)
    use_prior = use_prior_distillation(config, use_seg_loss)
    use_mutual = use_mutual_distill(config, use_seg_loss)
    use_task = use_task_guidance(config, use_seg_loss)
    use_multiscale_fusion = get_multiscale_fusion_weights(config)['enabled']
    aux_weights = get_aux_seg_weights(config)
    prior_weights = get_prior_distill_weights(config)
    cur_seg_loss_weight = prior_weights['seg_weak_weight'] if use_prior else seg_loss_weight
    compute_seg_guidance = use_seg_loss and (use_task or use_aux_seg or use_prior) and cur_seg_loss_weight > 0.0

    was_training = fusionmodel.training
    seg_was_training = segmodel.training if segmodel is not None else False
    fusionmodel.eval()
    if segmodel is not None:
        segmodel.eval()
    metric_sums = {
        'fusion_loss': 0.0,
        'fusion_loss_main': 0.0,
        'fusion_loss_half': 0.0,
        'fusion_loss_quarter': 0.0,
        'multiscale_fusion_loss': 0.0,
        'loss_in': 0.0,
        'loss_grad': 0.0,
        'loss_contrast': 0.0,
        'mutual_loss': 0.0,
        'mutual_mid_loss': 0.0,
        'mutual_high_loss': 0.0,
        'seg_loss': 0.0,
        'seg_loss_main': 0.0,
        'seg_loss_half': 0.0,
        'seg_loss_quarter': 0.0,
        'prior_loss': 0.0,
        'prior_loss_half': 0.0,
        'prior_loss_quarter': 0.0,
        'total_loss': 0.0,
    }
    num_batches = 0

    with torch.no_grad():
        for batch in val_loader:
            if len(batch) != 4:
                raise ValueError('Fusion validation requires labels. Please set data.fusion.{}.label_dir.'.format(
                    get_cfg(config, 'validation.fusion.split', 'val')
                ))
            image_vis, image_ir, label, _ = batch
            image_vis = Variable(image_vis).cuda()
            image_vis_ycrcb = RGB2YCrCb(image_vis)
            image_ir = Variable(image_ir).cuda()
            label = Variable(label).cuda()
            lb = torch.squeeze(label, 1)

            outputs = get_fusion_output_dict(
                fusionmodel,
                image_vis_ycrcb,
                image_ir,
                with_aux=use_aux_seg or use_prior or use_multiscale_fusion or use_mutual,
                return_reliability=need_reliability_outputs(config, use_mutual_for_loss=use_mutual),
            )
            logits = outputs['main']
            aux_half = outputs.get('aux_half')
            aux_quarter = outputs.get('aux_quarter')
            loss_overrides = build_fusion_loss_overrides(config, outputs)
            fusion_loss_main, loss_in, loss_grad = criteria_fusion(
                image_vis_ycrcb, image_ir, label, logits, 0, weight_overrides=loss_overrides
            )
            multiscale_metrics = compute_multiscale_fusion_loss(
                criteria_fusion, image_vis_ycrcb, image_ir, outputs, config
            )
            contrast_loss = compute_dark_contrast_loss(
                config, contrast_criterion, image_vis_ycrcb, image_ir, logits, outputs
            )
            fusion_loss = fusion_loss_main + multiscale_metrics['multiscale_fusion_loss'] + contrast_loss
            total_loss = fusion_loss
            seg_loss_value = 0.0
            seg_loss_main = 0.0
            seg_loss_half = 0.0
            seg_loss_quarter = 0.0
            prior_loss_value = 0.0
            prior_loss_half = 0.0
            prior_loss_quarter = 0.0
            mutual_loss = torch.zeros((), device=logits.device)
            mutual_mid_loss = torch.zeros((), device=logits.device)
            mutual_high_loss = torch.zeros((), device=logits.device)
            seg_features_main = None
            teacher_logits_main = None
            prior_targets = None

            if compute_seg_guidance or use_mutual:
                seg_metrics = summarize_semantic_guidance(
                    segmodel,
                    image_vis_ycrcb,
                    logits,
                    lb,
                    criteria_p,
                    criteria_16,
                    aux_half=aux_half if use_aux_seg else None,
                    aux_quarter=aux_quarter if use_aux_seg else None,
                    aux_weights=aux_weights if use_aux_seg else {'main': 1.0, 'half': 0.0, 'quarter': 0.0},
                    return_features=use_mutual,
                )
                seg_loss = seg_metrics['seg_loss']
                seg_loss_main = seg_metrics['seg_loss_main']
                seg_loss_half = seg_metrics['seg_loss_half'] if seg_metrics['seg_loss_half'] is not None else 0.0
                seg_loss_quarter = seg_metrics['seg_loss_quarter'] if seg_metrics['seg_loss_quarter'] is not None else 0.0
                seg_features_main = seg_metrics.get('seg_features_main')
                teacher_logits_main = seg_metrics.get('seg_logits_main')

            if compute_seg_guidance:
                seg_loss_value = seg_loss.item()
                total_loss = fusion_loss + cur_seg_loss_weight * seg_loss

            if use_prior:
                prior_targets = make_prior_distill_targets(
                    segmodel,
                    image_vis_ycrcb,
                    image_ir,
                    outputs,
                    config,
                    label_map=lb,
                )
                prior_metrics = compute_prior_distill_loss(outputs, prior_targets, config)
                prior_loss = prior_metrics['prior_loss']
                prior_loss_half = prior_metrics['prior_loss_half']
                prior_loss_quarter = prior_metrics['prior_loss_quarter']
                prior_loss_value = prior_loss.item()
                total_loss = total_loss + prior_weights['weight'] * prior_loss

            if use_mutual:
                mutual_metrics = compute_mutual_distill_loss(
                    outputs,
                    seg_features_main,
                    config,
                    prior_targets=prior_targets,
                    teacher_logits=teacher_logits_main,
                )
                mutual_loss = mutual_metrics['mutual_loss']
                mutual_mid_loss = mutual_metrics['mutual_mid_loss']
                mutual_high_loss = mutual_metrics['mutual_high_loss']
                total_loss = total_loss + mutual_loss

            metric_sums['fusion_loss'] += fusion_loss.item()
            metric_sums['fusion_loss_main'] += fusion_loss_main.item()
            metric_sums['fusion_loss_half'] += multiscale_metrics['fusion_loss_half'].item()
            metric_sums['fusion_loss_quarter'] += multiscale_metrics['fusion_loss_quarter'].item()
            metric_sums['multiscale_fusion_loss'] += multiscale_metrics['multiscale_fusion_loss'].item()
            metric_sums['loss_in'] += loss_in.item()
            metric_sums['loss_grad'] += loss_grad.item()
            metric_sums['loss_contrast'] += contrast_loss.item()
            metric_sums['mutual_loss'] += mutual_loss.item()
            metric_sums['mutual_mid_loss'] += mutual_mid_loss.item()
            metric_sums['mutual_high_loss'] += mutual_high_loss.item()
            metric_sums['seg_loss'] += seg_loss_value
            metric_sums['seg_loss_main'] += float(seg_loss_main) if not isinstance(seg_loss_main, torch.Tensor) else seg_loss_main.item()
            metric_sums['seg_loss_half'] += float(seg_loss_half) if not isinstance(seg_loss_half, torch.Tensor) else seg_loss_half.item()
            metric_sums['seg_loss_quarter'] += float(seg_loss_quarter) if not isinstance(seg_loss_quarter, torch.Tensor) else seg_loss_quarter.item()
            metric_sums['prior_loss'] += prior_loss_value
            metric_sums['prior_loss_half'] += float(prior_loss_half) if not isinstance(prior_loss_half, torch.Tensor) else prior_loss_half.item()
            metric_sums['prior_loss_quarter'] += float(prior_loss_quarter) if not isinstance(prior_loss_quarter, torch.Tensor) else prior_loss_quarter.item()
            metric_sums['total_loss'] += total_loss.item()
            num_batches += 1

    if was_training:
        fusionmodel.train()
    if segmodel is not None and seg_was_training:
        segmodel.train()

    return summarize_mean(metric_sums, num_batches)

# 分割模型的验证函数。
def evaluate_seg_epoch(net, config):
    _, val_loader = build_segmentation_val_loader(config)
    if val_loader is None:
        return None

    ignore_idx = int(get_cfg(config, 'training.segmentation.ignore_idx', 255))
    score_thres = float(get_cfg(config, 'training.segmentation.score_thres', 0.7))
    n_classes = int(get_cfg(config, 'model.n_classes', 9))
    val_batch_size = int(get_cfg(config, 'validation.segmentation.batch_size', 1))
    cropsize = get_cfg(config, 'training.segmentation.cropsize', [640, 480])
    n_min_divisor = int(get_cfg(config, 'training.segmentation.n_min_divisor', 16))
    n_min = val_batch_size * cropsize[0] * cropsize[1] // n_min_divisor

    criteria_p = OhemCELoss(thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)
    criteria_16 = OhemCELoss(thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)

    was_training = net.training
    net.eval()
    confmat = torch.zeros((n_classes, n_classes), dtype=torch.int64)
    metric_sums = {
        'loss': 0.0,
        'main_loss': 0.0,
        'aux_loss': 0.0,
    }
    num_batches = 0

    with torch.no_grad():
        for im, lb, _ in val_loader:
            im = im.cuda()
            lb = lb.cuda()
            lb = torch.squeeze(lb, 1)
            out, mid = net(im)
            lossp = criteria_p(out, lb)
            loss2 = criteria_16(mid, lb)
            loss = lossp + 0.75 * loss2

            metric_sums['loss'] += loss.item()
            metric_sums['main_loss'] += lossp.item()
            metric_sums['aux_loss'] += loss2.item()
            update_confusion_matrix(confmat, out.cpu(), lb.cpu(), n_classes, ignore_idx)
            num_batches += 1

    if was_training:
        net.train()

    metrics = summarize_mean(metric_sums, num_batches)
    metrics['miou'] = compute_mean_iou(confmat)
    return metrics

# 一个很简单的占位函数，现在基本没实际作用
def parse_args():
    parse = argparse.ArgumentParser()
    return parse.parse_args()

def RGB2YCrCb(input_im):
    im_flat = input_im.transpose(1, 3).transpose(
        1, 2).reshape(-1, 3) 
    R = im_flat[:, 0]
    G = im_flat[:, 1]
    B = im_flat[:, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5
    Y = torch.unsqueeze(Y, 1)
    Cr = torch.unsqueeze(Cr, 1)
    Cb = torch.unsqueeze(Cb, 1)
    temp = torch.cat((Y, Cr, Cb), dim=1).cuda()
    out = (
        temp.reshape(
            list(input_im.size())[0],
            list(input_im.size())[2],
            list(input_im.size())[3],
            3,
        )
        .transpose(1, 3)
        .transpose(2, 3)
    )
    return out

def YCrCb2RGB(input_im):
    im_flat = input_im.transpose(1, 3).transpose(1, 2).reshape(-1, 3)
    mat = torch.tensor(
        [[1.0, 1.0, 1.0], [1.403, -0.714, 0.0], [0.0, -0.344, 1.773]]
    ).cuda()
    bias = torch.tensor([0.0 / 255, -0.5, -0.5]).cuda()
    temp = (im_flat + bias).mm(mat)
    out = (
        temp.reshape(
            list(input_im.size())[0],
            list(input_im.size())[2],
            list(input_im.size())[3],
            3,
        )
        .transpose(1, 3)
        .transpose(2, 3)
    )
    return out


def train_seg(i=0, logger=None, config=None):
    config = config or copy.deepcopy(DEFAULT_CONFIG)

    load_path = cfg_path(config, 'model.pretrained_seg_path')
    Method = get_cfg(config, 'model.method', 'Fusion')
    modelpth = get_model_dir(config)
    os.makedirs(modelpth, mode=0o777, exist_ok=True)

    n_classes = int(get_cfg(config, 'model.n_classes', 9))
    n_img_per_gpu = int(get_cfg(config, 'training.segmentation.batch_size', seg_batch_size))

    cropsize = get_cfg(config, 'training.segmentation.cropsize', [640, 480])
    seg_mode = get_cfg(config, 'data.segmentation.mode', 'train')

    image_root = cfg_path(config, 'data.segmentation.image_root')
    if image_root is None:
        image_root = get_fused_split_dir(config, seg_mode)

    ds = CityScapes(
        './MSRS/',
        cropsize=cropsize,
        mode=seg_mode,
        Method=Method,
        image_root=image_root,
        label_root=cfg_path(config, 'data.segmentation.label_root'),
    )
    dl = DataLoader(
        ds,
        batch_size=n_img_per_gpu,
        shuffle=False,
        num_workers=int(get_cfg(config, 'training.segmentation.num_workers', seg_num_workers)),
        pin_memory=True,
        drop_last=True,
    )

    ignore_idx = int(get_cfg(config, 'training.segmentation.ignore_idx', 255))
    net = BiSeNet(n_classes=n_classes, resnet18_path=cfg_path(config, 'model.resnet18_path'))  

    if get_cfg(config, 'model.load_pretrained_seg', False):
        net.load_state_dict(
            torch.load(load_path, map_location=get_cfg(config, 'cuda.map_location', 'cuda:0'))
        )
        logger.info('Load Pre-trained Segmentation Model:{}!'.format(load_path))
    else:
        logger.info('Train Segmentation Model from scratch.')

    net.cuda()
    net.train()   

    score_thres = float(get_cfg(config, 'training.segmentation.score_thres', 0.7))
    n_min_divisor = int(get_cfg(config, 'training.segmentation.n_min_divisor', 16))
    n_min = n_img_per_gpu * cropsize[0] * cropsize[1] // n_min_divisor

    criteria_p = OhemCELoss(
        thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)
    criteria_16 = OhemCELoss(
        thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)

    momentum = float(get_cfg(config, 'training.segmentation.momentum', 0.9))
    weight_decay = float(get_cfg(config, 'training.segmentation.weight_decay', 5e-4))
    lr_start = float(get_cfg(config, 'training.segmentation.lr_start', 1e-2))
    max_iter = int(get_cfg(config, 'training.segmentation.max_iter', 80000))
    power = float(get_cfg(config, 'training.segmentation.power', 0.9))
    warmup_steps = int(get_cfg(config, 'training.segmentation.warmup_steps', 1000))
    warmup_start_lr = float(get_cfg(config, 'training.segmentation.warmup_start_lr', 1e-5))
    it_start = i * int(get_cfg(config, 'training.segmentation.iter_start_per_stage', 20000))
    iter_nums = int(get_cfg(config, 'training.segmentation.iter_nums', 20000))

    optim = Optimizer(
        model=net,
        lr0=lr_start,
        momentum=momentum,
        wd=weight_decay,
        warmup_steps=warmup_steps,
        warmup_start_lr=warmup_start_lr,
        max_iter=max_iter,
        power=power,
        it=it_start,
    )

    save_pth = osp.join(modelpth, get_cfg(config, 'model.segmentation_model_file', 'model_final.pth'))
    save_last = bool(get_cfg(config, 'validation.segmentation.save_last', True))
    best_val_miou = None
    best_metrics = None

    msg_iter = int(get_cfg(config, 'training.segmentation.msg_iter', 200))
    loss_avg = []
    history = []
    st = glob_st = time.time()
    diter = iter(dl)   
    epoch = 0
    for it in range(iter_nums):
        try:
            im, lb, _ = next(diter)
            if not im.size()[0] == n_img_per_gpu:
                raise StopIteration
        except StopIteration:
            epoch += 1
            diter = iter(dl)
            im, lb, _ = next(diter)
        im = im.cuda()   
        lb = lb.cuda()   
        lb = torch.squeeze(lb, 1)

        optim.zero_grad()
        out, mid = net(im)  
        lossp = criteria_p(out, lb)
        loss2 = criteria_16(mid, lb)
        loss = lossp + 0.75 * loss2
        loss.backward()
        optim.step()

        loss_avg.append(loss.item())  
        if (it + 1) % msg_iter == 0:
            loss_avg_value = sum(loss_avg) / len(loss_avg) 

            lr = optim.lr
            ed = time.time()
            t_intv, glob_t_intv = ed - st, ed - glob_st
            eta = int((max_iter - it) * (glob_t_intv / it))
            eta = str(datetime.timedelta(seconds=eta))
            date = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
            msg = ', '.join(
                [
                    'it: {it}/{max_it}',
                    'lr: {lr:4f}',
                    'loss: {loss:.4f}',
                    'eta: {eta}',
                    'time: {time:.4f}',
                    'date: {date}',
                ]
            ).format(
                it=it_start+it + 1, max_it=max_iter, lr=lr, loss=loss_avg_value, time=t_intv, eta=eta, date=date
            )
            logger.info(msg)
            history_row = {
                'iteration': it_start + it + 1,
                'epoch': epoch,
                'lr': lr,
                'train_loss': loss_avg_value,
            }
            if get_cfg(config, 'validation.segmentation.enabled', True):
                val_metrics = evaluate_seg_epoch(net, config)
                history_row.update({
                    'val_loss': val_metrics['loss'],
                    'val_main_loss': val_metrics['main_loss'],
                    'val_aux_loss': val_metrics['aux_loss'],
                    'val_miou': val_metrics['miou'],
                })
                logger.info(
                    'Segmentation val - loss: {:.4f}, main_loss: {:.4f}, aux_loss: {:.4f}, mIoU: {:.4f}'.format(
                        val_metrics['loss'],
                        val_metrics['main_loss'],
                        val_metrics['aux_loss'],
                        val_metrics['miou'],
                    )
                )
                if best_val_miou is None or val_metrics['miou'] > best_val_miou:
                    best_val_miou = val_metrics['miou']
                    best_metrics = val_metrics
                    save_model_state(net, save_pth)
                    logger.info(
                        'Save best segmentation model to: {} (mIoU={:.4f})'.format(
                            save_pth, best_val_miou
                        )
                    )
                if save_last:
                    save_model_state(net, get_last_checkpoint_path(save_pth))
            history.append(history_row)
            loss_avg = []
            st = ed

    if not get_cfg(config, 'validation.segmentation.enabled', True):
        save_model_state(net, save_pth)
        logger.info(
            'Segmentation Model Training done~, The Model is saved to: {}'.format(
                save_pth)
        )
        logger.info('\n')
    elif best_metrics is None:
        val_metrics = evaluate_seg_epoch(net, config)
        best_val_miou = val_metrics['miou']
        best_metrics = val_metrics
        save_model_state(net, save_pth)
        if save_last:
            save_model_state(net, get_last_checkpoint_path(save_pth))
        logger.info(
            'Segmentation validation ran only at the end, best model saved to: {} (mIoU={:.4f})'.format(
                save_pth, best_val_miou
            )
        )
        logger.info('\n')
    else:
        logger.info(
            'Segmentation Model Training done~, Best model saved to: {} (mIoU={:.4f})'.format(
                save_pth, best_val_miou
            )
        )
        logger.info('\n')

    save_pth_bak = osp.join(modelpth, f'model_final_bak_{i}.pth')
    save_model_state(net, save_pth_bak)
    logger.info(
        'Segmentation Model Training done~, The backup model is saved to: {}'.format(
            save_pth_bak)
    )
    curve_dir = get_training_curve_dir(config)
    csv_path = osp.join(curve_dir, 'segmentation_loss.csv')
    png_path = osp.join(curve_dir, 'segmentation_loss.png')
    save_training_history_csv(
        history,
        csv_path,
        ['iteration', 'epoch', 'lr', 'train_loss', 'val_loss', 'val_main_loss', 'val_aux_loss', 'val_miou'],
    )
    if save_loss_curve(
        history,
        png_path,
        'iteration',
        [('train_loss', 'train_loss'), ('val_loss', 'val_loss')],
        'Segmentation Loss',
        logger=logger,
    ):
        logger.info('Segmentation loss curve saved to: {}'.format(png_path))
    if history:
        logger.info('Segmentation loss history saved to: {}'.format(csv_path))
    logger.info('\n')

# 将输出logits_y与可见光亮度信息拼接，返回RGB图像
def build_rgb_from_y(logits_y,image_vis_ycrcb,target_size=None):
    if target_size is not None:
        logits_y = F.interpolate(logits_y,size=target_size,mode='bilinear',align_corners=False)
    fusion_ycrcb = torch.cat(
        (logits_y,image_vis_ycrcb[:,1:2,:,:],image_vis_ycrcb[:,2:,:,:]),dim=1,
    )
    fusion_image = YCrCb2RGB(fusion_ycrcb)
    fusion_image = torch.clamp(fusion_image,0.0,1.0)
    return fusion_image


def forward_segmodel_outputs(segmodel, image_rgb, lb=None, criteria_p=None, criteria_16=None, return_features=False):
    if return_features:
        out, mid, features = segmodel(image_rgb, return_features=True)
    else:
        out, mid = segmodel(image_rgb)
        features = None

    loss = None
    if lb is not None and criteria_p is not None and criteria_16 is not None:
        lossp = criteria_p(out, lb)
        loss2 = criteria_16(mid, lb)
        loss = lossp + 0.1 * loss2

    return {
        'out': out,
        'mid': mid,
        'features': features,
        'loss': loss,
    }


# 计算分割损失
def compute_seg_loss(segmodel,image_rgb,lb,criteria_p,criteria_16):
    return forward_segmodel_outputs(
        segmodel,
        image_rgb,
        lb=lb,
        criteria_p=criteria_p,
        criteria_16=criteria_16,
        return_features=False,
    )['loss']


def cosine_feature_alignment_loss(fusion_feat, seg_feat):
    fusion_feat = F.normalize(fusion_feat, dim=1)
    seg_feat = F.normalize(seg_feat, dim=1)
    return 1.0 - torch.sum(fusion_feat * seg_feat, dim=1).mean()


def weighted_cosine_feature_alignment_loss(fusion_feat, seg_feat, weight=None, eps=1e-6):
    fusion_feat = F.normalize(fusion_feat, dim=1)
    seg_feat = F.normalize(seg_feat, dim=1)
    loss_map = 1.0 - torch.sum(fusion_feat * seg_feat, dim=1, keepdim=True)

    if weight is None:
        return loss_map.mean()

    weight = F.interpolate(
        weight,
        size=loss_map.shape[-2:],
        mode='bilinear',
        align_corners=False,
    )
    weight = weight.clamp(min=0.0)
    return (loss_map * weight).sum() / (weight.sum() + eps)


def resize_mutual_weight_map(weight_map, target_size):
    if weight_map is None:
        return None
    weight_map = weight_map.detach()
    if weight_map.shape[2:] != target_size:
        weight_map = F.interpolate(
            weight_map,
            size=target_size,
            mode='bilinear',
            align_corners=False,
        )
    return weight_map


def build_mutual_distill_weight(
    p_fg,
    p_bg,
    p_bd,
    teacher_conf=None,
    r_lum=None,
    r_vi=None,
    s_ir=None,
    fg_weight=1.0,
    bd_weight=0.7,
    bg_weight=0.3,
    ir_hard_weight=0.5,
    weight_clip=3.0,
    eps=1e-6,
):
    target_size = p_fg.shape[2:]
    p_fg = resize_mutual_weight_map(p_fg, target_size).clamp(0.0, 1.0)
    p_bg = resize_mutual_weight_map(p_bg, target_size).clamp(0.0, 1.0)
    p_bd = resize_mutual_weight_map(p_bd, target_size).clamp(0.0, 1.0)
    teacher_conf = resize_mutual_weight_map(teacher_conf, target_size)
    r_lum = resize_mutual_weight_map(r_lum, target_size)
    r_vi = resize_mutual_weight_map(r_vi, target_size)
    s_ir = resize_mutual_weight_map(s_ir, target_size)

    weight = fg_weight * p_fg + bd_weight * p_bd
    if r_vi is not None:
        weight = weight + bg_weight * p_bg * r_vi.clamp(0.0, 1.0)
    else:
        weight = weight + bg_weight * p_bg

    if r_lum is not None and s_ir is not None:
        weight = weight + ir_hard_weight * (1.0 - r_lum.clamp(0.0, 1.0)) * s_ir.clamp(0.0, 1.0)

    if teacher_conf is not None:
        weight = weight * teacher_conf.clamp(0.0, 1.0)

    mean = weight.mean(dim=[2, 3], keepdim=True)
    weight = weight / (mean + eps)
    return weight.clamp(0.0, weight_clip)


def get_mutual_prior_maps(outputs, prior_targets=None):
    if prior_targets is not None and prior_targets.get('full') is not None:
        return prior_targets['full']
    if outputs.get('prior_half') is not None:
        return outputs['prior_half']
    if outputs.get('prior_quarter') is not None:
        return outputs['prior_quarter']
    return None


def get_reliability_map(outputs, lower_key, upper_key):
    reliability_maps = outputs.get('reliability_maps')
    if isinstance(reliability_maps, dict):
        value = reliability_maps.get(lower_key)
        if value is not None:
            return value
    return outputs.get(upper_key)


def get_mutual_teacher_conf(prior_targets=None, teacher_logits=None):
    if prior_targets is not None and prior_targets.get('teacher_conf') is not None:
        return prior_targets['teacher_conf']
    if teacher_logits is not None:
        return build_teacher_confidence(teacher_logits.detach())
    return None


def compute_mutual_distill_loss(outputs, seg_features, config, prior_targets=None, teacher_logits=None):
    mutual_cfg = get_mutual_distill_cfg(config)
    device = outputs['main'].device
    zero = torch.zeros((), device=device)

    fusion_mid = outputs.get('semantic_mid')
    fusion_high = outputs.get('semantic_high')
    if fusion_mid is None or fusion_high is None or seg_features is None:
        return {
            'mutual_loss': zero,
            'mutual_mid_loss': zero,
            'mutual_high_loss': zero,
        }

    seg_mid = F.interpolate(
        seg_features['context_8'],
        size=fusion_mid.shape[2:],
        mode='bilinear',
        align_corners=False,
    )
    seg_high = F.interpolate(
        seg_features['context_16'],
        size=fusion_high.shape[2:],
        mode='bilinear',
        align_corners=False,
    )

    mutual_weight = None
    if mutual_cfg['weighted']:
        prior_maps = get_mutual_prior_maps(outputs, prior_targets)
        if prior_maps is not None and prior_maps.shape[1] >= 3:
            teacher_conf = None
            r_lum = None
            r_vi = None
            s_ir = None
            if mutual_cfg['use_teacher_confidence']:
                teacher_conf = get_mutual_teacher_conf(prior_targets, teacher_logits)
            if mutual_cfg['use_reliability_weight']:
                r_lum = get_reliability_map(outputs, 'r_lum', 'R_lum')
                r_vi = get_reliability_map(outputs, 'r_vi', 'R_vi')
                s_ir = get_reliability_map(outputs, 's_ir', 'S_ir')
            mutual_weight = build_mutual_distill_weight(
                p_fg=prior_maps[:, 0:1],
                p_bg=prior_maps[:, 1:2],
                p_bd=prior_maps[:, 2:3],
                teacher_conf=teacher_conf,
                r_lum=r_lum,
                r_vi=r_vi,
                s_ir=s_ir,
                fg_weight=mutual_cfg['fg_weight'],
                bd_weight=mutual_cfg['bd_weight'],
                bg_weight=mutual_cfg['bg_weight'],
                ir_hard_weight=mutual_cfg['ir_hard_weight'],
                weight_clip=mutual_cfg['weight_clip'],
            )

    mutual_mid_loss = weighted_cosine_feature_alignment_loss(fusion_mid, seg_mid, mutual_weight)
    mutual_high_loss = weighted_cosine_feature_alignment_loss(fusion_high, seg_high, mutual_weight)
    mutual_loss = mutual_cfg['weight'] * (
        mutual_cfg['mid_weight'] * mutual_mid_loss
        + mutual_cfg['high_weight'] * mutual_high_loss
    )
    return {
        'mutual_loss': mutual_loss,
        'mutual_mid_loss': mutual_mid_loss,
        'mutual_high_loss': mutual_high_loss,
    }

# 总结分割指引损失
# 用冻结的分割模型，给融合模型算“语义监督损失”
# main:表示最终的输出； half:表示解码器1/2处分辨率时候的输出；quarter:表示解码器1/4处解码器的输出
def summarize_semantic_guidance(
    segmodel,
    image_vis_ycrcb,
    logits,
    lb,
    criteria_p,
    criteria_16,
    aux_half=None,
    aux_quarter=None,
    aux_weights=None,
    return_features=False,
):
    aux_weights = aux_weights or {'main': 1.0, 'half': 0.3, 'quarter': 0.1}
    main_rgb = build_rgb_from_y(logits, image_vis_ycrcb)
    main_outputs = forward_segmodel_outputs(
        segmodel,
        main_rgb,
        lb=lb,
        criteria_p=criteria_p,
        criteria_16=criteria_16,
        return_features=return_features,
    )
    seg_loss_main = main_outputs['loss']
    seg_loss_half = None
    seg_loss_quarter = None

    seg_loss = aux_weights['main'] * seg_loss_main
    
    if aux_half is not None:
        aux_half_rgb = build_rgb_from_y(aux_half, image_vis_ycrcb, target_size=logits.shape[2:])
        seg_loss_half = compute_seg_loss(segmodel, aux_half_rgb, lb, criteria_p, criteria_16)
        seg_loss = seg_loss + aux_weights['half'] * seg_loss_half
    if aux_quarter is not None:
        aux_quarter_rgb = build_rgb_from_y(aux_quarter, image_vis_ycrcb, target_size=logits.shape[2:])
        seg_loss_quarter = compute_seg_loss(segmodel, aux_quarter_rgb, lb, criteria_p, criteria_16)
        seg_loss = seg_loss + aux_weights['quarter'] * seg_loss_quarter

    return {
        'seg_loss': seg_loss,
        'seg_loss_main': seg_loss_main,
        'seg_loss_half': seg_loss_half,
        'seg_loss_quarter': seg_loss_quarter,
        'seg_features_main': main_outputs['features'],
        'seg_logits_main': main_outputs['out'],
    }
# 先把融合模型的主输出 logits 转成 RGB 图
# 这里调用了 build_rgb_from_y(...)，把融合出来的亮度 Y 和原可见光的色度 Cr/Cb 拼回 RGB，见 train.py (line 914)。
# 用冻结的分割模型 segmodel 去分这张 RGB 融合图
# 然后通过 compute_seg_loss(...) 算分割损失，见 train.py (line 915)。
# 如果有中间输出 aux_half / aux_quarter
# 也分别转成 RGB，再各算一次分割损失。
# 按权重加起来

# 训练融合模型
def train_fusion(num=0, logger=None, config=None, use_seg_loss=None, load_fusion_model=False):
    config = config or copy.deepcopy(DEFAULT_CONFIG)
    if use_seg_loss is None:
        use_seg_loss = False

    modelpth = get_model_dir(config)
    os.makedirs(modelpth, mode=0o777, exist_ok=True)
    
    stage = num + 1
    
    stage_lr_start = get_fusion_stage_lr_start(config, stage)
    stage_scheduler_cfg = get_fusion_stage_scheduler_cfg(config, stage, stage_lr_start)

    fusionmodel = build_fusion_model_from_config(config)
    fusion_model_file = get_fusion_model_path(config, stage)
    if load_fusion_model:
        load_fusion_model_file = get_fusion_model_path(config, stage - 1)
        if not osp.isfile(load_fusion_model_file):
            raise FileNotFoundError('Fusion model checkpoint does not exist: {}'.format(load_fusion_model_file))
        fusionmodel.load_state_dict(
            torch.load(load_fusion_model_file, map_location=get_cfg(config, 'cuda.map_location', 'cuda:0'))
        )
        if logger is not None:
            logger.info('Load Fusion Model from: {}'.format(load_fusion_model_file))
        print('Load Fusion Model {} Sucessfully'.format(load_fusion_model_file))
    fusionmodel.cuda()
    fusionmodel.train()
    optimizer = torch.optim.Adam(fusionmodel.parameters(), lr=stage_lr_start)
    plateau_scheduler = build_fusion_stage_plateau_scheduler(optimizer, stage_scheduler_cfg)

    # 导入数据路径
    # 有分割模型与没有分割模型载入的数据集是一样的
    if use_seg_loss:
        train_split = get_cfg(config, 'training.fusion.split_with_seg', 'train')
        train_dataset = make_fusion_dataset(config, train_split)

        print("the training dataset is length:{}".format(train_dataset.length))
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=int(get_cfg(config, 'training.fusion.batch_size', fuse_batch_size)),
            shuffle=True,
            num_workers=int(get_cfg(config, 'training.fusion.num_workers', fuse_num_workers)),
            pin_memory=True,
            drop_last=True,
        )
        train_loader.n_iter = len(train_loader)
    else:
        train_split = get_cfg(config, 'training.fusion.split_without_seg', 'train')
        train_dataset = make_fusion_dataset(config, train_split)

        print("the training dataset is length:{}".format(train_dataset.length))
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=int(get_cfg(config, 'training.fusion.batch_size', fuse_batch_size)),
            shuffle=True,
            num_workers=int(get_cfg(config, 'training.fusion.num_workers', fuse_num_workers)),
            pin_memory=True,
            drop_last=True,
        )
        train_loader.n_iter = len(train_loader)
    # 导入分割参数的各种值
    if use_seg_loss:
        score_thres = float(get_cfg(config, 'training.segmentation.score_thres', 0.7))
        ignore_idx = int(get_cfg(config, 'training.segmentation.ignore_idx', 255))
        cropsize = get_cfg(config, 'training.segmentation.cropsize', [640, 480])
        seg_n_min_divisor = int(get_cfg(config, 'training.fusion.seg_n_min_divisor', 8))
        batch_size = int(get_cfg(config, 'training.fusion.batch_size', fuse_batch_size))
        n_min = batch_size * cropsize[0] * cropsize[1] // seg_n_min_divisor
        # 同样的损失设置用于给两个输出用的，即主输出和辅助输出
        criteria_p = OhemCELoss(
            thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)
        criteria_16 = OhemCELoss(
            thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)
    # 导入训练时各种参数
    epoch = int(get_cfg(config, 'training.fusion.epochs', 200))
    log_interval = int(get_cfg(config, 'training.fusion.log_interval', 100))
    save_last = bool(get_cfg(config, 'validation.fusion.save_last', True))
    val_enabled = bool(get_cfg(config, 'validation.fusion.enabled', True))
    best_val_loss = None
    
    use_aux_seg = use_aux_seg_supervision(config, use_seg_loss)
    use_prior = use_prior_distillation(config, use_seg_loss)
    use_mutual = use_mutual_distill(config, use_seg_loss)
    use_task = use_task_guidance(config, use_seg_loss)
    mutual_cfg = get_mutual_distill_cfg(config)
    task_cfg = get_task_guidance_cfg(config)
    use_multiscale_fusion = get_multiscale_fusion_weights(config)['enabled']
    aux_weights = get_aux_seg_weights(config)
    prior_weights = get_prior_distill_weights(config)
    prior_vis_cfg = get_prior_visualization_cfg(config) if use_prior else {'enabled': False}
    need_segmodel = requires_segmentation_teacher_for_fusion(config, use_seg_loss)
    joint_update_seg = (
        (use_task and task_cfg['joint_update_seg'])
        or (use_mutual and mutual_cfg['joint_update_seg'])
    )

    segmodel = None
    seg_optimizer = None
    if need_segmodel:
        n_classes = int(get_cfg(config, 'model.n_classes', 9))
        segmodel = BiSeNet(n_classes=n_classes, resnet18_path=cfg_path(config, 'model.resnet18_path'))
        save_pth = resolve_fusion_segmentation_model_path(config)
        if logger == None:
            logger = logging.getLogger()
            setup_logger(modelpth)
        segmodel.load_state_dict(
            torch.load(save_pth,  map_location=get_cfg(config, 'cuda.map_location', 'cuda:0'))
        )
        segmodel.cuda()
        if joint_update_seg:
            segmodel.train()
            for p in segmodel.parameters():
                p.requires_grad = True
            seg_lr = task_cfg['seg_lr'] if use_task else mutual_cfg['seg_lr']
            seg_optimizer = torch.optim.Adam(segmodel.parameters(), lr=seg_lr)
            if logger is not None:
                logger.info('Task segmentation branch joint update enabled, seg_lr={:.8f}'.format(seg_lr))
        else:
            segmodel.eval()
            for p in segmodel.parameters():
                p.requires_grad = False
        print('Load Segmentation Model {} Sucessfully'.format(save_pth))
    elif logger is not None and use_prior:
        logger.info('Prior distillation uses GT region targets; skip loading segmentation teacher.')
    
    st = glob_st = time.time()
    logger.info('Training Fusion Model start')
    logger.info(
        'Fusion stage {} optimizer init lr: {:.6f}, scheduler: {}'.format(
            stage,
            stage_lr_start,
            describe_fusion_stage_scheduler(stage_scheduler_cfg),
        )
    )
    history = []

    # 使用了分割模型该怎么做
    if use_seg_loss:
        criteria_fusion = build_fusion_criterion(config)
        contrast_criterion = build_dark_contrast_criterion(config)
        for epo in range(0, epoch):
            lr_this_epo = apply_fusion_stage_epoch_lr(
                optimizer, stage_lr_start, stage_scheduler_cfg, epo
            )
            epoch_loss_total_sum = 0.0
            epoch_batch_count = 0
            for it, (image_vis, image_ir, label, name) in enumerate(train_loader):
                fusionmodel.train()
                if segmodel is not None:
                    if joint_update_seg:
                        segmodel.train()
                    else:
                        segmodel.eval()
                image_vis = Variable(image_vis).cuda()
                image_vis_ycrcb = RGB2YCrCb(image_vis)
                image_ir = Variable(image_ir).cuda()
                label = Variable(label).cuda()
                outputs = get_fusion_output_dict(
                    fusionmodel,
                    image_vis_ycrcb,
                    image_ir,
                    with_aux=use_aux_seg or use_prior or use_multiscale_fusion or use_mutual,
                    return_reliability=need_reliability_outputs(config, use_mutual_for_loss=use_mutual),
                )
                
                logits = outputs['main']
                aux_half = outputs.get('aux_half')
                aux_quarter = outputs.get('aux_quarter')
                
                lb = torch.squeeze(label, 1)
                optimizer.zero_grad()
                if seg_optimizer is not None:
                    seg_optimizer.zero_grad()
                loss_overrides = build_fusion_loss_overrides(config, outputs)

                loss_fusion_main, loss_in, loss_grad = criteria_fusion(
                    image_vis_ycrcb, image_ir, label, logits, num, weight_overrides=loss_overrides
                )
                multiscale_metrics = compute_multiscale_fusion_loss(
                    criteria_fusion, image_vis_ycrcb, image_ir, outputs, config
                )
                loss_contrast = compute_dark_contrast_loss(
                    config, contrast_criterion, image_vis_ycrcb, image_ir, logits, outputs
                )
                loss_fusion = loss_fusion_main + multiscale_metrics['multiscale_fusion_loss'] + loss_contrast
                seg_loss_weight = get_cfg(config, 'training.fusion.seg_loss_weight', 'stage')
                if seg_loss_weight == 'stage':
                    seg_loss_weight = num
                    
                if use_prior:
                    seg_loss_weight = prior_weights['seg_weak_weight']
                seg_loss_weight = float(seg_loss_weight)

                seg_loss = torch.zeros((), device=logits.device)
                seg_metrics = {
                    'seg_loss': seg_loss,
                    'seg_loss_main': seg_loss,
                    'seg_loss_half': None,
                    'seg_loss_quarter': None,
                    'seg_features_main': None,
                }
                if (((use_task or use_aux_seg or use_prior) and seg_loss_weight > 0.0) or use_mutual):
                    seg_metrics = summarize_semantic_guidance(
                        segmodel,
                        image_vis_ycrcb,
                        logits,
                        lb,
                        criteria_p,
                        criteria_16,
                        aux_half=aux_half if use_aux_seg else None,
                        aux_quarter=aux_quarter if use_aux_seg else None,
                        aux_weights=aux_weights if use_aux_seg else {'main': 1.0, 'half': 0.0, 'quarter': 0.0},
                        return_features=use_mutual,
                    )
                seg_loss = seg_metrics['seg_loss']
                seg_features_main = seg_metrics.get('seg_features_main')

                prior_loss = torch.zeros((), device=logits.device)
                prior_loss_half = torch.zeros((), device=logits.device)
                prior_loss_quarter = torch.zeros((), device=logits.device)
                mutual_loss = torch.zeros((), device=logits.device)
                mutual_mid_loss = torch.zeros((), device=logits.device)
                mutual_high_loss = torch.zeros((), device=logits.device)
                prior_targets = None
                if use_prior:
                    prior_targets = make_prior_distill_targets(
                        segmodel,
                        image_vis_ycrcb,
                        image_ir,
                        outputs,
                        config,
                        label_map=lb,
                    )
                    prior_metrics = compute_prior_distill_loss(outputs, prior_targets, config)
                    prior_loss = prior_metrics['prior_loss']
                    prior_loss_half = prior_metrics['prior_loss_half']
                    prior_loss_quarter = prior_metrics['prior_loss_quarter']

                # 串行任务引导时，真实分割标签通过 SegNet 的计算图回传到融合图，
                # 使 FusionNet 学习生成更适合分割的任务友好融合结果。
                loss_total = loss_fusion + seg_loss_weight * seg_loss
                if use_mutual:
                    mutual_metrics = compute_mutual_distill_loss(
                        outputs,
                        seg_features_main,
                        config,
                        prior_targets=prior_targets,
                        teacher_logits=seg_metrics.get('seg_logits_main'),
                    )
                    mutual_loss = mutual_metrics['mutual_loss']
                    mutual_mid_loss = mutual_metrics['mutual_mid_loss']
                    mutual_high_loss = mutual_metrics['mutual_high_loss']
                    loss_total = loss_total + mutual_loss
                if use_prior:
                    loss_total = loss_total + prior_weights['weight'] * prior_loss

                loss_total.backward()
                optimizer.step()
                if seg_optimizer is not None:
                    seg_optimizer.step()
                epoch_loss_total_sum += loss_total.item()
                epoch_batch_count += 1

                ed = time.time()
                t_intv, glob_t_intv = ed - st, ed - glob_st
                now_it = train_loader.n_iter * epo + it + 1
                eta = int((train_loader.n_iter * epoch - now_it)
                        * (glob_t_intv / (now_it)))
                eta = str(datetime.timedelta(seconds=eta))
                date = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                if now_it % log_interval == 0:
                    loss_seg = seg_loss.item()
                    loss_seg_main = seg_metrics['seg_loss_main'].item()
                    loss_seg_half = seg_metrics['seg_loss_half'].item() if seg_metrics['seg_loss_half'] is not None else 0.0
                    loss_seg_quarter = seg_metrics['seg_loss_quarter'].item() if seg_metrics['seg_loss_quarter'] is not None else 0.0
                    loss_prior = prior_loss.item()
                    loss_prior_half = prior_loss_half.item()
                    loss_prior_quarter = prior_loss_quarter.item()
                    loss_fusion_main_item = loss_fusion_main.item()
                    loss_fusion_half = multiscale_metrics['fusion_loss_half'].item()
                    loss_fusion_quarter = multiscale_metrics['fusion_loss_quarter'].item()
                    loss_fusion_multiscale = multiscale_metrics['multiscale_fusion_loss'].item()
                    loss_contrast_item = loss_contrast.item()
                    loss_mutual = mutual_loss.item()
                    loss_mutual_mid = mutual_mid_loss.item()
                    loss_mutual_high = mutual_high_loss.item()
                    msg = ', '.join(
                        [
                            'step: {it}/{max_it}',
                            'loss_total: {loss_total:.4f}',
                            'loss_fusion: {loss_fusion:.4f}',
                            'loss_fusion_main: {loss_fusion_main:.4f}',
                            'loss_fusion_half: {loss_fusion_half:.4f}',
                            'loss_fusion_quarter: {loss_fusion_quarter:.4f}',
                            'loss_fusion_multiscale: {loss_fusion_multiscale:.4f}',
                            'loss_contrast: {loss_contrast:.4f}',
                            'loss_mutual: {loss_mutual:.4f}',
                            'loss_mutual_mid: {loss_mutual_mid:.4f}',
                            'loss_mutual_high: {loss_mutual_high:.4f}',
                            'loss_in: {loss_in:.4f}',
                            'loss_grad: {loss_grad:.4f}',
                            'loss_seg: {loss_seg:.4f}',
                            'loss_seg_main: {loss_seg_main:.4f}',
                            'loss_seg_half: {loss_seg_half:.4f}',
                            'loss_seg_quarter: {loss_seg_quarter:.4f}',
                            'loss_prior: {loss_prior:.4f}',
                            'loss_prior_half: {loss_prior_half:.4f}',
                            'loss_prior_quarter: {loss_prior_quarter:.4f}',
                            'eta: {eta}',
                            'time: {time:.4f}',
                            'date:{date}'
                        ]
                    ).format(
                        it=now_it,
                        max_it=train_loader.n_iter * epoch,
                        loss_total=loss_total.item(),
                        loss_fusion=loss_fusion.item(),
                        loss_fusion_main=loss_fusion_main_item,
                        loss_fusion_half=loss_fusion_half,
                        loss_fusion_quarter=loss_fusion_quarter,
                        loss_fusion_multiscale=loss_fusion_multiscale,
                        loss_contrast=loss_contrast_item,
                        loss_mutual=loss_mutual,
                        loss_mutual_mid=loss_mutual_mid,
                        loss_mutual_high=loss_mutual_high,
                        loss_in=loss_in.item(),
                        loss_grad=loss_grad.item(),
                        loss_seg=loss_seg,
                        loss_seg_main=loss_seg_main,
                        loss_seg_half=loss_seg_half,
                        loss_seg_quarter=loss_seg_quarter,
                        loss_prior=loss_prior,
                        loss_prior_half=loss_prior_half,
                        loss_prior_quarter=loss_prior_quarter,
                        time=t_intv,
                        eta=eta,
                        date=date,
                    )
                    logger.info(msg)
                    st = ed

            scheduler_metric = None
            train_epoch_loss = epoch_loss_total_sum / epoch_batch_count if epoch_batch_count > 0 else None
            history_row = {
                'epoch': epo + 1,
                'lr': lr_this_epo,
                'train_loss': train_epoch_loss,
            }
            if val_enabled:
                val_metrics = evaluate_fusion_epoch(
                    fusionmodel, config, use_seg_loss=True, segmodel=segmodel
                )
                history_row.update({
                    'val_total_loss': val_metrics['total_loss'],
                    'val_fusion_loss': val_metrics['fusion_loss'],
                    'val_fusion_main': val_metrics['fusion_loss_main'],
                    'val_loss_in': val_metrics['loss_in'],
                    'val_loss_grad': val_metrics['loss_grad'],
                    'val_seg_loss': val_metrics['seg_loss'],
                    'val_prior_loss': val_metrics.get('prior_loss', 0.0),
                    'val_mutual_loss': val_metrics['mutual_loss'],
                })
                logger.info(
                    'Fusion stage {} val - total_loss: {:.4f}, fusion_loss: {:.4f}, fusion_loss_main: {:.4f}, fusion_loss_half: {:.4f}, fusion_loss_quarter: {:.4f}, multiscale_fusion_loss: {:.4f}, loss_contrast: {:.4f}, mutual_loss: {:.4f}, mutual_mid_loss: {:.4f}, mutual_high_loss: {:.4f}, loss_in: {:.4f}, loss_grad: {:.4f}, seg_loss: {:.4f}, seg_loss_main: {:.4f}, seg_loss_half: {:.4f}, seg_loss_quarter: {:.4f}, prior_loss: {:.4f}, prior_loss_half: {:.4f}, prior_loss_quarter: {:.4f}'.format(
                        stage,
                        val_metrics['total_loss'],
                        val_metrics['fusion_loss'],
                        val_metrics['fusion_loss_main'],
                        val_metrics['fusion_loss_half'],
                        val_metrics['fusion_loss_quarter'],
                        val_metrics['multiscale_fusion_loss'],
                        val_metrics['loss_contrast'],
                        val_metrics['mutual_loss'],
                        val_metrics['mutual_mid_loss'],
                        val_metrics['mutual_high_loss'],
                        val_metrics['loss_in'],
                        val_metrics['loss_grad'],
                        val_metrics['seg_loss'],
                        val_metrics['seg_loss_main'],
                        val_metrics['seg_loss_half'],
                        val_metrics['seg_loss_quarter'],
                        val_metrics.get('prior_loss', 0.0),
                        val_metrics.get('prior_loss_half', 0.0),
                        val_metrics.get('prior_loss_quarter', 0.0),
                    )
                )
                if best_val_loss is None or val_metrics['total_loss'] < best_val_loss:
                    best_val_loss = val_metrics['total_loss']
                    save_model_state(fusionmodel, fusion_model_file)
                    if seg_optimizer is not None:
                        save_model_state(segmodel, get_task_guided_segmentation_model_path(config))
                    logger.info(
                        'Save best fusion stage {} model to: {} (val_total_loss={:.4f})'.format(
                            stage, fusion_model_file, best_val_loss
                        )
                    )
                    if prior_vis_cfg['enabled'] and prior_vis_cfg['save_on_best_only']:
                        save_prior_visualizations_for_split(fusionmodel, segmodel, config, logger=logger)
                if save_last:
                    save_model_state(fusionmodel, get_last_checkpoint_path(fusion_model_file))
                    if seg_optimizer is not None:
                        save_model_state(segmodel, get_last_checkpoint_path(get_task_guided_segmentation_model_path(config)))
                if prior_vis_cfg['enabled'] and not prior_vis_cfg['save_on_best_only']:
                    save_prior_visualizations_for_split(fusionmodel, segmodel, config, logger=logger)
                scheduler_metric = val_metrics['total_loss']
            elif epoch_batch_count > 0:
                scheduler_metric = train_epoch_loss
            history.append(history_row)

            step_fusion_stage_plateau_scheduler(
                optimizer,
                plateau_scheduler,
                scheduler_metric,
                stage,
                epo,
                logger=logger,
            )
    
    else:
        # criteria_fusion = NewFusionloss()  # 用FusionLoss去代替 NEWFusionloss()
        criteria_fusion = build_fusion_criterion(config)
        contrast_criterion = build_dark_contrast_criterion(config)
        multiscale_cfg = get_multiscale_fusion_weights(config)
        for epo in range(0, epoch):
            lr_this_epo = apply_fusion_stage_epoch_lr(
                optimizer, stage_lr_start, stage_scheduler_cfg, epo
            )
            epoch_loss_total_sum = 0.0
            epoch_batch_count = 0
            for it,batch in enumerate(train_loader):
                if(len(batch) == 4):
                    image_vis,image_ir,label,name = batch
                else:
                    image_vis,image_ir,name = batch
                    label = "default"
                
                fusionmodel.train()
                image_vis = Variable(image_vis).cuda()
                image_vis_ycrcb = RGB2YCrCb(image_vis)
                image_ir = Variable(image_ir).cuda()
                if multiscale_cfg['enabled']:
                    outputs = get_fusion_output_dict(
                        fusionmodel,
                        image_vis_ycrcb,
                        image_ir,
                        with_aux=True,
                        return_reliability=need_reliability_outputs(config, use_mutual_for_loss=False),
                    )
                    logits = outputs['main']
                else:
                    outputs = get_fusion_output_dict(
                        fusionmodel,
                        image_vis_ycrcb,
                        image_ir,
                        with_aux=False,
                        return_reliability=need_reliability_outputs(config, use_mutual_for_loss=False),
                    )
                    logits = outputs['main']

                fusion_ycrcb = torch.cat(
                    (logits, image_vis_ycrcb[:, 1:2, :, :],
                    image_vis_ycrcb[:, 2:, :, :]),
                    dim=1,
                )
                fusion_image = YCrCb2RGB(fusion_ycrcb)

                ones = torch.ones_like(fusion_image)
                zeros = torch.zeros_like(fusion_image)
                fusion_image = torch.where(fusion_image > ones, ones, fusion_image)
                fusion_image = torch.where(
                    fusion_image < zeros, zeros, fusion_image)
                optimizer.zero_grad()
                loss_overrides = build_fusion_loss_overrides(config, outputs)
               
                loss_fusion_main, loss_in, loss_grad = criteria_fusion(
                    image_vis_ycrcb, image_ir, label, logits, num, weight_overrides=loss_overrides
                )
                multiscale_metrics = compute_multiscale_fusion_loss(
                    criteria_fusion,
                    image_vis_ycrcb,
                    image_ir,
                    outputs,
                    config,
                )
                loss_contrast = compute_dark_contrast_loss(
                    config, contrast_criterion, image_vis_ycrcb, image_ir, logits, outputs
                )
                loss_fusion = loss_fusion_main + multiscale_metrics['multiscale_fusion_loss'] + loss_contrast

                loss_total = loss_fusion

                loss_total.backward()
                optimizer.step()
                epoch_loss_total_sum += loss_total.item()
                epoch_batch_count += 1

                ed = time.time()
                t_intv, glob_t_intv = ed - st, ed - glob_st
                now_it = train_loader.n_iter * epo + it + 1
                eta = int((train_loader.n_iter * epoch - now_it)
                        * (glob_t_intv / (now_it)))
                eta = str(datetime.timedelta(seconds=eta))
                date = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

                if now_it % log_interval == 0:
                    loss_seg = 0
                    loss_fusion_half = multiscale_metrics['fusion_loss_half'].item()
                    loss_fusion_quarter = multiscale_metrics['fusion_loss_quarter'].item()
                    loss_fusion_multiscale = multiscale_metrics['multiscale_fusion_loss'].item()
                    loss_contrast_item = loss_contrast.item()
                    msg = ', '.join(
                        [
                            'step: {it}/{max_it}',
                            'loss_total: {loss_total:.4f}',
                            'loss_fusion: {loss_fusion:.4f}',
                            'loss_fusion_main: {loss_fusion_main:.4f}',
                            'loss_fusion_half: {loss_fusion_half:.4f}',
                            'loss_fusion_quarter: {loss_fusion_quarter:.4f}',
                            'loss_fusion_multiscale: {loss_fusion_multiscale:.4f}',
                            'loss_contrast: {loss_contrast:.4f}',
                            'loss_in: {loss_in:.4f}',
                            'loss_grad: {loss_grad:.4f}',
                            'loss_seg: {loss_seg:.4f}',
                            'eta: {eta}',
                            'time: {time:.4f}',
                            'date:{date}'
                        ]
                    ).format(
                        it=now_it,
                        max_it=train_loader.n_iter * epoch,
                        loss_total=loss_total.item(),
                        loss_fusion=loss_fusion.item(),
                        loss_fusion_main=loss_fusion_main.item(),
                        loss_fusion_half=loss_fusion_half,
                        loss_fusion_quarter=loss_fusion_quarter,
                        loss_fusion_multiscale=loss_fusion_multiscale,
                        loss_contrast=loss_contrast_item,
                        loss_in=loss_in.item(),
                        loss_grad=loss_grad.item(),
                        loss_seg=loss_seg,
                        time=t_intv,
                        eta=eta,
                        date=date,
                    )
                    logger.info(msg)
                    st = ed

            scheduler_metric = None
            train_epoch_loss = epoch_loss_total_sum / epoch_batch_count if epoch_batch_count > 0 else None
            history_row = {
                'epoch': epo + 1,
                'lr': lr_this_epo,
                'train_loss': train_epoch_loss,
            }
            if val_enabled:
                val_metrics = evaluate_fusion_epoch(
                    fusionmodel, config, use_seg_loss=False, segmodel=None
                )
                history_row.update({
                    'val_fusion_loss': val_metrics['fusion_loss'],
                    'val_fusion_main': val_metrics['fusion_loss_main'],
                    'val_loss_in': val_metrics['loss_in'],
                    'val_loss_grad': val_metrics['loss_grad'],
                })
                logger.info(
                    'Fusion stage {} val - fusion_loss: {:.4f}, fusion_loss_main: {:.4f}, fusion_loss_half: {:.4f}, fusion_loss_quarter: {:.4f}, multiscale_fusion_loss: {:.4f}, loss_contrast: {:.4f}, loss_in: {:.4f}, loss_grad: {:.4f}'.format(
                        stage,
                        val_metrics['fusion_loss'],
                        val_metrics['fusion_loss_main'],
                        val_metrics['fusion_loss_half'],
                        val_metrics['fusion_loss_quarter'],
                        val_metrics['multiscale_fusion_loss'],
                        val_metrics['loss_contrast'],
                        val_metrics['loss_in'],
                        val_metrics['loss_grad'],
                    )
                )
                if best_val_loss is None or val_metrics['fusion_loss'] < best_val_loss:
                    best_val_loss = val_metrics['fusion_loss']
                    save_model_state(fusionmodel, fusion_model_file)
                    logger.info(
                        'Save best fusion stage {} model to: {} (val_fusion_loss={:.4f})'.format(
                            stage, fusion_model_file, best_val_loss
                        )
                    )
                if save_last:
                    save_model_state(fusionmodel, get_last_checkpoint_path(fusion_model_file))
                scheduler_metric = val_metrics['fusion_loss']
            elif epoch_batch_count > 0:
                scheduler_metric = train_epoch_loss
            history.append(history_row)

            step_fusion_stage_plateau_scheduler(
                optimizer,
                plateau_scheduler,
                scheduler_metric,
                stage,
                epo,
                logger=logger,
            )

    if not val_enabled:
        save_model_state(fusionmodel, fusion_model_file)
        logger.info("Fusion Model Save to: {}".format(fusion_model_file))
    elif best_val_loss is None:
        val_metrics = evaluate_fusion_epoch(
            fusionmodel, config, use_seg_loss=use_seg_loss, segmodel=segmodel if use_seg_loss else None
        )
        best_val_loss = val_metrics['total_loss'] if use_seg_loss else val_metrics['fusion_loss']
        save_model_state(fusionmodel, fusion_model_file)
        if save_last:
            save_model_state(fusionmodel, get_last_checkpoint_path(fusion_model_file))
        logger.info(
            'Fusion validation ran only at the end, best model saved to: {} (val_loss={:.4f})'.format(
                fusion_model_file, best_val_loss
            )
        )
    else:
        logger.info(
            'Fusion stage {} training done~, best model saved to: {} (val_loss={:.4f})'.format(
                stage, fusion_model_file, best_val_loss
            )
        )
    curve_dir = get_training_curve_dir(config)
    csv_path = osp.join(curve_dir, 'fusion_stage{}_loss.csv'.format(stage))
    png_path = osp.join(curve_dir, 'fusion_stage{}_loss.png'.format(stage))
    save_training_history_csv(
        history,
        csv_path,
        [
            'epoch',
            'lr',
            'train_loss',
            'val_total_loss',
            'val_fusion_loss',
            'val_fusion_main',
            'val_loss_in',
            'val_loss_grad',
            'val_seg_loss',
            'val_prior_loss',
            'val_mutual_loss',
        ],
    )
    if use_seg_loss:
        curve_series = [
            ('train_loss', 'train_loss'),
            ('val_total_loss', 'val_total_loss'),
            ('val_fusion_loss', 'val_fusion_loss'),
            ('val_prior_loss', 'val_prior_loss'),
            ('val_mutual_loss', 'val_mutual_loss'),
        ]
    else:
        curve_series = [
            ('train_loss', 'train_loss'),
            ('val_fusion_loss', 'val_fusion_loss'),
        ]
    if save_loss_curve(
        history,
        png_path,
        'epoch',
        curve_series,
        'Fusion Stage {} Loss'.format(stage),
        logger=logger,
    ):
        logger.info('Fusion stage {} loss curve saved to: {}'.format(stage, png_path))
    if history:
        logger.info('Fusion stage {} loss history saved to: {}'.format(stage, csv_path))
    logger.info('\n')
# 用训练的融合模型生成融合图像
def run_fusion(type='train', config=None, stage=1):
    config = config or copy.deepcopy(DEFAULT_CONFIG)

    fusion_model_path = get_fusion_model_path(config, stage)
    fused_dir = get_fused_split_dir(config, type)
    os.makedirs(fused_dir, mode=0o777, exist_ok=True)
    fusionmodel = build_fusion_model_from_config(config)
    fusionmodel.eval()                                        
    fusionmodel.cuda()
    fusionmodel.load_state_dict(
        torch.load(fusion_model_path, map_location=get_cfg(config, 'cuda.map_location', 'cuda:0'))
    )
    print('done!')

    test_dataset = make_fusion_dataset(config, type)
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=int(get_cfg(config, 'training.fusion.test_batch_size', test_batch_size)),
        shuffle=False,
        num_workers=int(get_cfg(config, 'training.fusion.test_num_workers', test_num_workers)),
        pin_memory=True,
        drop_last=False,
    )
    test_loader.n_iter = len(test_loader)               
    with torch.no_grad(),tqdm(total=len(test_dataset),desc='Fusion images',unit='img') as pbar:
        for it, batch in enumerate(test_loader):
            if len(batch) == 4:
                images_vis, images_ir, labels, name = batch
            else:
                images_vis, images_ir, name = batch
                labels = None
            images_vis = Variable(images_vis)
            images_ir = Variable(images_ir)
            if labels is not None:
                labels = Variable(labels)
            gpu_id = int(get_cfg(config, 'cuda.gpu', 0))
            if gpu_id >= 0:
                images_vis = images_vis.cuda(gpu_id)
                images_ir = images_ir.cuda(gpu_id)
                if labels is not None:
                    labels = labels.cuda(gpu_id)
            images_vis_ycrcb = RGB2YCrCb(images_vis)
            logits = fusionmodel(images_vis_ycrcb, images_ir)
            logits = normalize_fusion_outputs(logits)['main']
            fusion_ycrcb = torch.cat(
                (logits, images_vis_ycrcb[:, 1:2, :,
                 :], images_vis_ycrcb[:, 2:, :, :]),
                dim=1,
            )
            fusion_image = YCrCb2RGB(fusion_ycrcb)

            ones = torch.ones_like(fusion_image)
            zeros = torch.zeros_like(fusion_image)
            fusion_image = torch.where(fusion_image > ones, ones, fusion_image)
            fusion_image = torch.where(
                fusion_image < zeros, zeros, fusion_image)
            fused_image = fusion_image.cpu().numpy()
            fused_image = fused_image.transpose((0, 2, 3, 1))
            fused_image = (fused_image - np.min(fused_image)) / (
                np.max(fused_image) - np.min(fused_image)
            )
            fused_image = np.uint8(255.0 * fused_image)
            for k in range(len(name)):
                image = fused_image[k, :, :, :]
                image = image.squeeze()
                image = Image.fromarray(image)
                save_path = os.path.join(fused_dir, name[k])
                image.save(save_path)
                
                pbar.set_postfix_str(name[k])
                pbar.update(1)

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Train with pytorch')
    parser.add_argument('--config', '-C', type=str, default='configs/fusion_msrs.yaml')
    parser.add_argument('--model_name', '-M', type=str, default=None)
    parser.add_argument('--batch_size', '-B', type=int, default=None)
    parser.add_argument('--gpu', '-G', type=int, default=None)
    parser.add_argument('--num_workers', '-j', type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    config = apply_cli_overrides(config, args)
    setup_runtime(config)

    logpath = cfg_path(config, 'logging.log_dir', 'logs')
    logger = logging.getLogger()
    setup_logger(logpath)

    start_total = time.time()

    fusion_output_split = get_cfg(config, 'workflow.fusion_output_split', 'train')

    # Stage 1: train the fusion model with only the image fusion loss, then
    # generate fused images used to train the segmentation teacher.
    # 阶段1，仅用图像融合损失来训练融合模型，然后是生成的融合图像来训练分割模型
    i = 0
    fuse_start = time.time()
    train_fusion(i, logger, config, use_seg_loss=False, load_fusion_model=False)
    print("|{0} Train Fusion Model Sucessfully".format(i + 1))
    fuse_end = time.time()
    fuse_time = time.strftime(
        "%H:%M:%S", time.gmtime(fuse_end - fuse_start))
    print("|{0} Train Fusion Model Time: {1} s".format(i + 1, fuse_time))
    logger.info(f'第一阶段训练融合模型时间：{fuse_time}\n\n')

    fusion_start = time.time()
    run_fusion(fusion_output_split, config, stage=1)
    print("|{0} Fusion Image Sucessfully".format(i + 1))
    fusion_end = time.time()
    fusion_time = time.strftime(
        "%H:%M:%S", time.gmtime(fusion_end - fusion_start))
    print("|{0} Fusion Image Time: {1} s".format(i + 1, fusion_time))
    logger.info(f'第一阶段生成融合图像时间：{fusion_time}\n\n')

    if get_cfg(config, 'validation.segmentation.enabled', True):
        seg_val_split = get_cfg(config, 'validation.segmentation.mode', 'val')
        if seg_val_split != fusion_output_split:
            seg_val_start = time.time()
            run_fusion(seg_val_split, config, stage=1)
            seg_val_end = time.time()
            seg_val_time = time.strftime("%H:%M:%S", time.gmtime(seg_val_end - seg_val_start))
            print("|{0} Fusion Val Image Time: {1} s".format(i + 1, seg_val_time))
            logger.info(f'第一阶段生成分割验证融合图像时间：{seg_val_time}\n\n')

    if should_train_segmentation_model_for_fusion(config, use_seg_loss=True):
        seg_start = time.time()
        train_seg(i, logger, config)
        print("|{0} Train Segmentation Model Sucessfully".format(i + 1))
        seg_end = time.time()
        seg_time = time.strftime("%H:%M:%S", time.gmtime(seg_end - seg_start))
        print("|{0} Train Segmentation Model Time: {1} s".format(i + 1, seg_time))
        logger.info(f'训练分割模型时间：{seg_time}\n\n')
    elif requires_segmentation_teacher_for_fusion(config, use_seg_loss=True):
        logger.info('使用已有分割权重作为任务分支初始化，跳过分割模型训练。\n\n')

    # Stage 2: freeze the segmentation model and use its segmentation loss to
    # guide the fusion model. Only the fusion model is updated in this stage.
    # 冻结分割模型，并使用分割损失去指导融合模型，仅有融合模型在这个阶段更新参数。
    i = 1
    fuse_start = time.time()
    train_fusion(i, logger, config, use_seg_loss=True, load_fusion_model=True)
    print("|{0} Train Fusion Model Sucessfully".format(i + 1))
    fuse_end = time.time()
    fuse_time = time.strftime(
        "%H:%M:%S", time.gmtime(fuse_end - fuse_start))
    print("|{0} Train Fusion Model Time: {1} s".format(i + 1, fuse_time))
    logger.info(f'第二阶段语义引导训练融合模型时间：{fuse_time}\n\n')

    # fusion_start = time.time()
    # run_fusion(fusion_output_split, config, stage=2)
    # print("|{0} Fusion Image Sucessfully".format(i + 1))
    # fusion_end = time.time()
    # fusion_time = time.strftime(
    #     "%H:%M:%S", time.gmtime(fusion_end - fusion_start))
    # print("|{0} Fusion Image Time: {1} s".format(i + 1, fusion_time))
    # logger.info(f'第二阶段生成最终融合图像时间：{fusion_time}\n\n')

    end_total = time.time()
    total_time = time.strftime(
        "%H:%M:%S", time.gmtime(end_total - start_total))
    print("Total Time: {0} s".format(total_time))
    logger.info(f'总时间：{total_time}\n\n')

    print("training Done!")
    
    
