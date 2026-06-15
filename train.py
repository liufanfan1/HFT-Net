#!/usr/bin/python
# -*- encoding: utf-8 -*-
from cgi import print_arguments
from PIL import Image
import numpy as np
from torch.autograd import Variable
from new_fusenet import FusionNet

from TaskFusion_dataset import Fusion_dataset
import argparse
import datetime
import time
import logging
import os.path as osp
import os
from logger import setup_logger
from model_TII import BiSeNet
from cityscapes import CityScapes
from loss import OhemCELoss, Fusionloss, NewFusionloss
from optimizer import Optimizer
import torch

torch.manual_seed(3407)

from torch.utils.data import DataLoader
import warnings
warnings.filterwarnings('ignore')

os.environ["CUDA_VISIBLE_DEVICES"] = '4' 
os.environ['CUDA_LAUNCH_BLOCKING'] = '1'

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
            'epochs': 10,
            'log_interval': 100,
            'split_without_seg': 'val',
            'split_with_seg': 'train',
            'seg_loss_weight': 1.0,
            'seg_n_min_divisor': 8,
            'aux_seg': {
                'enabled': False,
                'main_weight': 1.0,
                'half_weight': 0.3,
                'quarter_weight': 0.1,
            },
            'prior_distill': {
                'enabled': False,
                'key_class_ids': [1, 2, 3, 5],
                'weight': 1.0,
                'seg_weak_weight': 0.25,
                'half_weight': 0.7,
                'quarter_weight': 0.3,
                'boundary_weight': 0.5,
                'teacher_input': 'aux_half',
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


def get_state_dict(model):
    return model.module.state_dict() if hasattr(model, 'module') else model.state_dict()


def save_model_state(model, save_path):
    torch.save(get_state_dict(model), save_path)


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


def get_fused_split_dir(config, split):
    return osp.join(
        cfg_path(config, 'data.fused_output_root', 'MSRS/Fusion'),
        get_cfg(config, 'model.method', 'Fusion'),
        split,
        get_cfg(config, 'data.dataset_name', 'MSRS'),
    )


def get_validation_fusion_loader(config):
    if not get_cfg(config, 'validation.fusion.enabled', True):
        return None, None
    split = get_cfg(config, 'validation.fusion.split', 'val')
    batch_size = int(get_cfg(config, 'validation.fusion.batch_size', 1))
    num_workers = int(get_cfg(config, 'validation.fusion.num_workers', test_num_workers))
    return build_fusion_loader(config, split, batch_size, num_workers, shuffle=False, drop_last=False)


def get_segmentation_val_paths(config):
    val_mode = get_cfg(config, 'validation.segmentation.mode', 'val')
    image_root = get_fused_split_dir(config, val_mode)
    label_root = resolve_path(get_cfg(config, 'data.fusion.{}.label_dir'.format(val_mode)))
    return image_root, label_root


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


def summarize_mean(metric_sums, num_batches):
    if num_batches == 0:
        return {}
    return {key: value / num_batches for key, value in metric_sums.items()}


def update_confusion_matrix(confmat, logits, labels, n_classes, ignore_idx):
    preds = torch.argmax(logits, dim=1)
    mask = labels != ignore_idx
    if not mask.any():
        return
    labels = labels[mask]
    preds = preds[mask]
    indices = labels * n_classes + preds
    confmat += torch.bincount(indices, minlength=n_classes * n_classes).reshape(n_classes, n_classes)


def compute_mean_iou(confmat):
    intersection = torch.diag(confmat)
    union = confmat.sum(dim=1) + confmat.sum(dim=0) - intersection
    valid = union > 0
    if not valid.any():
        return 0.0
    iou = intersection[valid].float() / union[valid].float()
    return iou.mean().item()


def use_aux_seg_supervision(config, use_seg_loss):
    return bool(use_seg_loss and get_cfg(config, 'training.fusion.aux_seg.enabled', False))


def get_aux_seg_weights(config):
    return {
        'main': float(get_cfg(config, 'training.fusion.aux_seg.main_weight', 1.0)),
        'half': float(get_cfg(config, 'training.fusion.aux_seg.half_weight', 0.3)),
        'quarter': float(get_cfg(config, 'training.fusion.aux_seg.quarter_weight', 0.1)),
    }


def use_prior_distillation(config, use_seg_loss):
    return bool(use_seg_loss and get_cfg(config, 'training.fusion.prior_distill.enabled', False))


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
    }


def get_fusion_output_dict(fusionmodel, image_vis_ycrcb, image_ir, with_aux=False):
    outputs = fusionmodel(image_vis_ycrcb, image_ir, return_aux=True) if with_aux else fusionmodel(image_vis_ycrcb, image_ir)
    return normalize_fusion_outputs(outputs)


def get_fusion_outputs(fusionmodel, image_vis_ycrcb, image_ir, with_aux=False):
    outputs = get_fusion_output_dict(fusionmodel, image_vis_ycrcb, image_ir, with_aux=with_aux)
    return outputs['main'], outputs.get('aux_half'), outputs.get('aux_quarter')


def get_fusion_stage_lr_start(config, stage):
    stage_lr = get_cfg(config, 'training.fusion.lr_start_stage{}'.format(stage))
    if stage_lr is None:
        stage_lr = get_cfg(config, 'training.fusion.lr_start', 0.001)
    return float(stage_lr)


def get_prior_distill_weights(config):
    return {
        'weight': float(get_cfg(config, 'training.fusion.prior_distill.weight', 1.0)),
        'seg_weak_weight': float(get_cfg(config, 'training.fusion.prior_distill.seg_weak_weight', 0.25)),
        'half': float(get_cfg(config, 'training.fusion.prior_distill.half_weight', 0.7)),
        'quarter': float(get_cfg(config, 'training.fusion.prior_distill.quarter_weight', 0.3)),
        'boundary': float(get_cfg(config, 'training.fusion.prior_distill.boundary_weight', 0.5)),
    }


def get_prior_key_class_ids(config, n_classes):
    ids = get_cfg(config, 'training.fusion.prior_distill.key_class_ids', [1, 2, 3, 5])
    ids = [int(idx) for idx in ids]
    return [idx for idx in ids if 0 <= idx < n_classes]


def soft_boundary_from_region(region_map):
    max_region = F.max_pool2d(region_map, kernel_size=3, stride=1, padding=1)
    min_region = -F.max_pool2d(-region_map, kernel_size=3, stride=1, padding=1)
    return torch.clamp(max_region - min_region, 0.0, 1.0)


def build_teacher_prior_maps(seg_logits, key_class_ids):
    probs = torch.softmax(seg_logits, dim=1)
    if key_class_ids:
        foreground = probs[:, key_class_ids, :, :].sum(dim=1, keepdim=True)
    else:
        foreground = torch.zeros_like(probs[:, :1, :, :])
    foreground = torch.clamp(foreground, 0.0, 1.0)
    background = 1.0 - foreground
    boundary = soft_boundary_from_region(foreground)
    return torch.cat([foreground, background, boundary], dim=1)


def select_prior_teacher_y(outputs, teacher_input):
    if teacher_input == 'main':
        return outputs['main']
    if teacher_input == 'aux_quarter' and outputs.get('aux_quarter') is not None:
        return outputs['aux_quarter']
    return outputs.get('aux_half') if outputs.get('aux_half') is not None else outputs['main']


def make_prior_distill_targets(segmodel, image_vis_ycrcb, outputs, config):
    n_classes = int(get_cfg(config, 'model.n_classes', 9))
    key_class_ids = get_prior_key_class_ids(config, n_classes)
    teacher_input = get_cfg(config, 'training.fusion.prior_distill.teacher_input', 'aux_half')
    teacher_y = select_prior_teacher_y(outputs, teacher_input)
    teacher_rgb = build_rgb_from_y(teacher_y, image_vis_ycrcb, target_size=outputs['main'].shape[2:])
    with torch.no_grad():
        teacher_logits, _ = segmodel(teacher_rgb)
        teacher_prior = build_teacher_prior_maps(teacher_logits, key_class_ids)

    targets = {}
    if outputs.get('prior_logits_half') is not None:
        targets['half'] = F.interpolate(
            teacher_prior,
            size=outputs['prior_logits_half'].shape[2:],
            mode='bilinear',
            align_corners=False,
        )
    if outputs.get('prior_logits_quarter') is not None:
        targets['quarter'] = F.interpolate(
            teacher_prior,
            size=outputs['prior_logits_quarter'].shape[2:],
            mode='bilinear',
            align_corners=False,
        )
    return targets


def weighted_prior_bce_with_logits(logits, target, boundary_weight):
    channel_weights = logits.new_tensor([1.0, 1.0, boundary_weight]).view(1, 3, 1, 1)
    loss = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
    return (loss * channel_weights).mean()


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
            weights['boundary'],
        )
        prior_loss = prior_loss + weights['half'] * prior_loss_half
    if outputs.get('prior_logits_quarter') is not None and 'quarter' in targets:
        prior_loss_quarter = weighted_prior_bce_with_logits(
            outputs['prior_logits_quarter'],
            targets['quarter'],
            weights['boundary'],
        )
        prior_loss = prior_loss + weights['quarter'] * prior_loss_quarter

    return {
        'prior_loss': prior_loss,
        'prior_loss_half': prior_loss_half,
        'prior_loss_quarter': prior_loss_quarter,
    }



def evaluate_fusion_epoch(fusionmodel, config, use_seg_loss=False, segmodel=None):
    _, val_loader = get_validation_fusion_loader(config)
    if val_loader is None:
        return None

    criteria_fusion = Fusionloss()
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
    aux_weights = get_aux_seg_weights(config)
    prior_weights = get_prior_distill_weights(config)

    was_training = fusionmodel.training
    fusionmodel.eval()
    metric_sums = {
        'fusion_loss': 0.0,
        'loss_in': 0.0,
        'loss_grad': 0.0,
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
                with_aux=use_aux_seg or use_prior,
            )
            logits = outputs['main']
            aux_half = outputs.get('aux_half')
            aux_quarter = outputs.get('aux_quarter')
            fusion_loss, loss_in, loss_grad = criteria_fusion(
                image_vis_ycrcb, image_ir, label, logits, 0
            )
            total_loss = fusion_loss
            seg_loss_value = 0.0
            seg_loss_main = 0.0
            seg_loss_half = 0.0
            seg_loss_quarter = 0.0
            prior_loss_value = 0.0
            prior_loss_half = 0.0
            prior_loss_quarter = 0.0

            if use_seg_loss:
                main_rgb = build_rgb_from_y(logits, image_vis_ycrcb)
                seg_loss_main = compute_seg_loss(segmodel, main_rgb, lb, criteria_p, criteria_16)
                seg_loss = aux_weights['main'] * seg_loss_main
                if use_aux_seg and aux_half is not None:
                    aux_half_rgb = build_rgb_from_y(aux_half, image_vis_ycrcb, target_size=logits.shape[2:])
                    seg_loss_half = compute_seg_loss(segmodel, aux_half_rgb, lb, criteria_p, criteria_16)
                    seg_loss = seg_loss + aux_weights['half'] * seg_loss_half
                if use_aux_seg and aux_quarter is not None:
                    aux_quarter_rgb = build_rgb_from_y(aux_quarter, image_vis_ycrcb, target_size=logits.shape[2:])
                    seg_loss_quarter = compute_seg_loss(segmodel, aux_quarter_rgb, lb, criteria_p, criteria_16)
                    seg_loss = seg_loss + aux_weights['quarter'] * seg_loss_quarter
                seg_loss_value = seg_loss.item()
                cur_seg_loss_weight = prior_weights['seg_weak_weight'] if use_prior else seg_loss_weight
                total_loss = fusion_loss + cur_seg_loss_weight * seg_loss

                if use_prior:
                    prior_targets = make_prior_distill_targets(segmodel, image_vis_ycrcb, outputs, config)
                    prior_metrics = compute_prior_distill_loss(outputs, prior_targets, config)
                    prior_loss = prior_metrics['prior_loss']
                    prior_loss_half = prior_metrics['prior_loss_half']
                    prior_loss_quarter = prior_metrics['prior_loss_quarter']
                    prior_loss_value = prior_loss.item()
                    total_loss = total_loss + prior_weights['weight'] * prior_loss

            metric_sums['fusion_loss'] += fusion_loss.item()
            metric_sums['loss_in'] += loss_in.item()
            metric_sums['loss_grad'] += loss_grad.item()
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

    return summarize_mean(metric_sums, num_batches)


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


def train_seg(i=0, logger=None):

    load_path = './model/model_final.pth'         
    modelpth = './model'                                 
    Method = 'Fusion'
    modelpth = os.path.join(modelpth, Method)
    os.makedirs(modelpth, mode=0o777, exist_ok=True)

    n_classes = 9                    
    n_img_per_gpu = seg_batch_size   

    n_workers = 4                   
    cropsize = [640, 480]            

    ds = CityScapes('./MSRS/', cropsize=cropsize, mode='train',
                    Method=Method) 
    dl = DataLoader(
        ds,
        batch_size=n_img_per_gpu,
        shuffle=False,
        num_workers=seg_num_workers,
        pin_memory=True,
        drop_last=True,
    )

    ignore_idx = 255
    net = BiSeNet(n_classes=n_classes)  

    if i > 0:                            
        net.load_state_dict(torch.load(load_path, map_location='cuda:4'))

    net.cuda()
    net.train()   

    print('Load Pre-trained Segmentation Model:{}!'.format(load_path)) 
    score_thres = 0.7
    n_min = n_img_per_gpu * cropsize[0] * cropsize[1] // 16

    criteria_p = OhemCELoss(
        thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)
    criteria_16 = OhemCELoss(
        thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)

    momentum = 0.9
    weight_decay = 5e-4
    lr_start = 1e-2
    max_iter = 80000
    power = 0.9
    warmup_steps = 1000
    warmup_start_lr = 1e-5
    it_start = i*20000
    iter_nums = 20000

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

    msg_iter = 200
    loss_avg = []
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
            loss_avg = sum(loss_avg) / len(loss_avg) 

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
                it=it_start+it + 1, max_it=max_iter, lr=lr, loss=loss_avg, time=t_intv, eta=eta, date=date
            )
            logger.info(msg)
            loss_avg = []
            st = ed

    save_pth = osp.join(modelpth, 'model_final.pth')
    net.cpu()
    state = net.module.state_dict() if hasattr(net, 'module') else net.state_dict()

    torch.save(state, save_pth)
    logger.info(
        'Segmentation Model Training done~, The Model is saved to: {}'.format(
            save_pth)
    )
    logger.info('\n')

    save_pth_bak = osp.join(modelpth, f'model_final_bak_{i}.pth')
    torch.save(state, save_pth_bak)
    logger.info(
        'Segmentation Model Training done~, The Model is saved to: {}'.format(
            save_pth_bak)
    )
    logger.info('\n')


def train_fusion(num=0, logger=None):

    lr_start = 0.001
    modelpth = './model' 
    Method = 'Fusion'
    modelpth = os.path.join(modelpth, Method)

    fusionmodel = FusionNet()
    fusionmodel.cuda()
    fusionmodel.train()
    optimizer = torch.optim.Adam(fusionmodel.parameters(), lr=lr_start)

    if num > 2:
        n_classes = 9
        segmodel = BiSeNet(n_classes=n_classes)
        save_pth = osp.join(modelpth, 'model_final.pth')
        if logger == None:
            logger = logging.getLogger()
            setup_logger(modelpth)
        segmodel.load_state_dict(torch.load(save_pth,  map_location='cuda:4'))
        segmodel.cuda()
        segmodel.eval()
        for p in segmodel.parameters():
            p.requires_grad = False
        print('Load Segmentation Model {} Sucessfully'.format(save_pth))

    if num > 2:
        train_dataset = Fusion_dataset('train')

        print("the training dataset is length:{}".format(train_dataset.length))
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=fuse_batch_size,
            shuffle=True,
            num_workers=fuse_num_workers,
            pin_memory=True,
            drop_last=True,
        )
        train_loader.n_iter = len(train_loader)
    else:
        train_dataset = Fusion_dataset('val','./new_infrared/MSRS/','./new_visible/MSRS/')

        print("the training dataset is length:{}".format(train_dataset.length))
        train_loader = DataLoader(
            dataset=train_dataset,
            batch_size=fuse_batch_size,
            shuffle=True,
            num_workers=fuse_num_workers,
            pin_memory=True,
            drop_last=True,
        )
        train_loader.n_iter = len(train_loader)
    
    if num > 2:
        score_thres = 0.7
        ignore_idx = 255
        n_min = 8 * 640 * 480 // 8
        criteria_p = OhemCELoss(
            thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)
        criteria_16 = OhemCELoss(
            thresh=score_thres, n_min=n_min, ignore_lb=ignore_idx)

    epoch = 10
    st = glob_st = time.time()
    logger.info('Training Fusion Model start')

    if num > 2:
        criteria_fusion = Fusionloss()
        for epo in range(0, epoch):
            lr_start = 0.001
            lr_decay = 0.75
            lr_this_epo = lr_start * lr_decay ** (epo - 1)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_this_epo
            for it, (image_vis, image_ir, label, name) in enumerate(train_loader):
                fusionmodel.train()
                image_vis = Variable(image_vis).cuda()
                image_vis_ycrcb = RGB2YCrCb(image_vis)
                image_ir = Variable(image_ir).cuda()
                label = Variable(label).cuda()
                logits = fusionmodel(image_vis_ycrcb, image_ir)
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
                lb = torch.squeeze(label, 1)
                optimizer.zero_grad()

                if num > 2:
                    out, mid = segmodel(fusion_image)
                    lossp = criteria_p(out, lb)
                    loss2 = criteria_16(mid, lb)
                    seg_loss = lossp + 0.1 * loss2

                loss_fusion, loss_in, loss_grad = criteria_fusion(
                    image_vis_ycrcb, image_ir, label, logits, num
                )
                if num > 2:
                    loss_total = loss_fusion + (num) * seg_loss
                else:
                    loss_total = loss_fusion

                loss_total.backward()
                optimizer.step()

                ed = time.time()
                t_intv, glob_t_intv = ed - st, ed - glob_st
                now_it = train_loader.n_iter * epo + it + 1
                eta = int((train_loader.n_iter * epoch - now_it)
                        * (glob_t_intv / (now_it)))
                eta = str(datetime.timedelta(seconds=eta))
                date = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())
                if now_it % 100 == 0:
                    if num > 2:
                        loss_seg = seg_loss.item()
                    else:
                        loss_seg = 0
                    msg = ', '.join(
                        [
                            'step: {it}/{max_it}',
                            'loss_total: {loss_total:.4f}',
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
                        loss_in=loss_in.item(),
                        loss_grad=loss_grad.item(),
                        loss_seg=loss_seg,
                        time=t_intv,
                        eta=eta,
                        date=date,
                    )
                    logger.info(msg)
                    st = ed
    
    else:
        criteria_fusion = NewFusionloss()
        for epo in range(0, epoch):
            lr_start = 0.001
            lr_decay = 0.75
            lr_this_epo = lr_start * lr_decay ** (epo - 1)
            for param_group in optimizer.param_groups:
                param_group['lr'] = lr_this_epo
            for it, (image_vis, image_ir,  name) in enumerate(train_loader):
                fusionmodel.train()
                image_vis = Variable(image_vis).cuda()
                image_vis_ycrcb = RGB2YCrCb(image_vis)
                image_ir = Variable(image_ir).cuda()
                logits = fusionmodel(image_vis_ycrcb, image_ir)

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
                label = "default"
                loss_fusion, loss_in, loss_grad = criteria_fusion(
                    image_vis_ycrcb, image_ir, label, logits, num
                )

                if num > 2:
                    loss_total = loss_fusion 
                else:
                    loss_total = loss_fusion

                loss_total.backward()
                optimizer.step()

                ed = time.time()
                t_intv, glob_t_intv = ed - st, ed - glob_st
                now_it = train_loader.n_iter * epo + it + 1
                eta = int((train_loader.n_iter * epoch - now_it)
                        * (glob_t_intv / (now_it)))
                eta = str(datetime.timedelta(seconds=eta))
                date = time.strftime("%Y-%m-%d %H:%M:%S", time.localtime())

                if now_it % 100 == 0:
                    if num > 2:
                        loss_seg = seg_loss.item()
                    else:
                        loss_seg = 0
                    msg = ', '.join(
                        [
                            'step: {it}/{max_it}',
                            'loss_total: {loss_total:.4f}',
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
                        loss_in=loss_in.item(),
                        loss_grad=loss_grad.item(),
                        loss_seg=loss_seg,
                        time=t_intv,
                        eta=eta,
                        date=date,
                    )
                    logger.info(msg)
                    st = ed
    
    fusion_model_file = os.path.join(modelpth, 'fusion_model.pth')
    torch.save(fusionmodel.state_dict(), fusion_model_file)            
    logger.info("Fusion Model Save to: {}".format(fusion_model_file))
    logger.info('\n')

    fusion_model_bak_pth = os.path.join(modelpth, f'fusion_model_bak_{i}.pth')
    torch.save(fusionmodel.state_dict(), fusion_model_bak_pth)            
    logger.info("Fusion Model Save to: {}".format(fusion_model_bak_pth))
    logger.info('\n')

def run_fusion(type='train'):

    fusion_model_path = './model/Fusion/fusion_model.pth'      
    fused_dir = os.path.join('./MSRS/Fusion', type, 'MSRS')   
    os.makedirs(fused_dir, mode=0o777, exist_ok=True)
    fusionmodel = FusionNet()
    fusionmodel.eval()                                        
    fusionmodel.cuda()
    fusionmodel.load_state_dict(torch.load(fusion_model_path, map_location='cuda:4')) 
    print('done!')

    test_dataset = Fusion_dataset(type)
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=test_batch_size,
        shuffle=False,
        num_workers=test_num_workers,
        pin_memory=True,
        drop_last=False,
    )
    test_loader.n_iter = len(test_loader)               
    with torch.no_grad():
        for it, (images_vis, images_ir, labels, name) in enumerate(test_loader):
            images_vis = Variable(images_vis)
            images_ir = Variable(images_ir)
            labels = Variable(labels)
            if args.gpu >= 0:
                images_vis = images_vis.cuda(args.gpu)
                images_ir = images_ir.cuda(args.gpu)
                labels = labels.cuda(args.gpu)
            images_vis_ycrcb = RGB2YCrCb(images_vis)
            logits = fusionmodel(images_vis_ycrcb, images_ir)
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
                print('Fusion {0} Sucessfully!'.format(save_path))

if __name__ == "__main__":

    parser = argparse.ArgumentParser(description='Train with pytorch')
    parser.add_argument('--model_name', '-M', type=str, default='Fusion')
    parser.add_argument('--batch_size', '-B', type=int,
                        default=fuse_batch_size)
    parser.add_argument('--gpu', '-G', type=int, default=0)
    parser.add_argument('--num_workers', '-j', type=int, default=4)
    args = parser.parse_args()

    logpath = './logs'
    logger = logging.getLogger()
    setup_logger(logpath)

    start_total = time.time()

    for i in range(4):

        fuse_start = time.time()
        train_fusion(i, logger)
        print("|{0} Train Fusion Model Sucessfully".format(i + 1))
        fuse_end = time.time()
        fuse_time = time.strftime(
            "%H:%M:%S", time.gmtime(fuse_end - fuse_start))
        print("|{0} Train Fusion Model Time: {1} s".format(i + 1, fuse_time))
        logger.info(f'训练模型时间：{fuse_time}\n\n')

        fusion_start = time.time()
        run_fusion('train')
        print("|{0} Fusion Image Sucessfully".format(i + 1))
        fusion_end = time.time()
        fusion_time = time.strftime(
            "%H:%M:%S", time.gmtime(fusion_end - fusion_start))
        print("|{0} Fusion Image Time: {1} s".format(i + 1, fusion_time))
        logger.info(f'融合图像时间：{fusion_time}\n\n')


        if i == 2:
            seg_start = time.time()
            train_seg(i, logger)
            print("|{0} Train Segmentation Model Sucessfully".format(i + 1))
            seg_end = time.time()
            seg_time = time.strftime("%H:%M:%S", time.gmtime(seg_end - seg_start))
            print("|{0} Train Segmentation Model Time: {1} s".format(i + 1, seg_time))
            logger.info(f'训练分割模型时间：{seg_time}\n\n')

    end_total = time.time()
    total_time = time.strftime(
        "%H:%M:%S", time.gmtime(end_total - start_total))
    print("Total Time: {0} s".format(total_time))
    logger.info(f'总时间：{total_time}\n\n')

    print("training Done!")