#!/usr/bin/python
# -*- encoding: utf-8 -*-
import argparse
import copy
import logging
import time

import train as base_train
from modelNet.new_fusenet_lite import FusionNetLite
from utils.logger import setup_logger


def build_fusion_model_from_config(config):
    reliability_cfg = base_train.get_cfg(config, 'model.reliability', {})
    mutual_enabled = bool(base_train.get_cfg(config, 'training.fusion.mutual_distill.enabled', False))
    return FusionNetLite(
        use_reliability=bool(reliability_cfg.get('enabled', False)),
        reliability_kernel=int(reliability_cfg.get('local_kernel', 31)),
        lambda_rel=float(reliability_cfg.get('lambda_rel', 0.5)),
        reliability_gate_mode=str(reliability_cfg.get('gate_mode', 'conservative')).lower(),
        reliability_use_dark_score=bool(reliability_cfg.get('use_dark_score', True)),
        reliability_use_visible_reliability=bool(reliability_cfg.get('use_visible_reliability', True)),
        reliability_use_infrared_saliency=bool(reliability_cfg.get('use_infrared_saliency', True)),
        reliability_semantic_bias=float(reliability_cfg.get('semantic_bias', 0.3)),
        reliability_boundary_bias=float(reliability_cfg.get('boundary_bias', 0.5)),
        reliability_min_modality_weight=float(reliability_cfg.get('min_modality_weight', 0.1)),
        reliability_lum_mu=float(reliability_cfg.get('lum_mu', 0.5)),
        reliability_lum_sigma=float(reliability_cfg.get('lum_sigma', 0.25)),
        reliability_lum_min_rel=float(reliability_cfg.get('lum_min_rel', 0.15)),
        use_mutual_distill=mutual_enabled,
    )


base_train.FusionNet = FusionNetLite
base_train.build_fusion_model_from_config = build_fusion_model_from_config

LITE_DEFAULT_CONFIG = copy.deepcopy(base_train.DEFAULT_CONFIG)
LITE_DEFAULT_CONFIG['model']['method'] = 'FusionLite'
LITE_DEFAULT_CONFIG['model']['fusion_stage1_file'] = 'fusion_lite_model_1.pth'
LITE_DEFAULT_CONFIG['model']['fusion_stage2_file'] = 'fusion_lite_model_2.pth'
LITE_DEFAULT_CONFIG['training']['fusion']['aux_seg']['enabled'] = True
LITE_DEFAULT_CONFIG['training']['fusion']['prior_distill']['enabled'] = True
LITE_DEFAULT_CONFIG['training']['fusion']['prior_distill']['source'] = 'teacher'
LITE_DEFAULT_CONFIG['training']['fusion']['prior_distill']['teacher_input'] = 'main'

def load_lite_config(config_path):
    cfg = copy.deepcopy(LITE_DEFAULT_CONFIG)
    if config_path:
        config_path = base_train.resolve_path(config_path)
        with open(config_path, 'r') as fr:
            user_cfg = base_train.yaml.safe_load(fr) or {}
        base_train.deep_update(cfg, user_cfg)
    return cfg


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train FusionLite with pytorch')
    parser.add_argument('--config', '-C', type=str, default='configs/fusion_lite_msrs.yaml')
    parser.add_argument('--model_name', '-M', type=str, default=None)
    parser.add_argument('--batch_size', '-B', type=int, default=None)
    parser.add_argument('--gpu', '-G', type=int, default=None)
    parser.add_argument('--num_workers', '-j', type=int, default=None)
    parser.add_argument('--stage1_only', action='store_true', help='Run only stage1 fusion training and stage1 fusion export')
    parser.add_argument('--stage2_only', action='store_true', help='Skip stage1/seg training and run only stage2')
    args = parser.parse_args()

    config = load_lite_config(args.config)
    config = base_train.apply_cli_overrides(config, args)
    base_train.setup_runtime(config)

    logpath = base_train.cfg_path(config, 'logging.log_dir', 'logs')
    logger = logging.getLogger()
    setup_logger(logpath)

    start_total = time.time()
    fusion_output_split = base_train.get_cfg(config, 'workflow.fusion_output_split', 'train')
    need_seg_teacher = base_train.requires_segmentation_teacher_for_fusion(config, use_seg_loss=True)
    train_seg_teacher = base_train.should_train_segmentation_model_for_fusion(config, use_seg_loss=True)

    if not args.stage2_only:
        i = 0
        fuse_start = time.time()
        # 先训练融合模型
        base_train.train_fusion(i, logger, config, use_seg_loss=False, load_fusion_model=False)
        print("|{0} Train FusionLite Model Sucessfully".format(i + 1))
        fuse_end = time.time()
        fuse_time = time.strftime("%H:%M:%S", time.gmtime(fuse_end - fuse_start))
        logger.info('FusionLite 第一阶段训练时间：{}\n\n'.format(fuse_time))
        # 生成融合图像 
        # 生成训练文件夹里的融合图像
        fusion_start = time.time()
        base_train.run_fusion(fusion_output_split, config, stage=1)
        print("|{0} FusionLite Image Sucessfully".format(i + 1))
        fusion_end = time.time()
        fusion_time = time.strftime("%H:%M:%S", time.gmtime(fusion_end - fusion_start))
        logger.info('FusionLite 第一阶段生成融合图像时间：{}\n\n'.format(fusion_time))

        # 生成分割文件夹里的融合图像
        if base_train.get_cfg(config, 'validation.segmentation.enabled', True):
            seg_val_split = base_train.get_cfg(config, 'validation.segmentation.mode', 'val')
            if seg_val_split != fusion_output_split:
                seg_val_start = time.time()
                base_train.run_fusion(seg_val_split, config, stage=1)
                print("|{0} FusionLite Val Image Sucessfully".format(i + 1))
                seg_val_end = time.time()
                seg_val_time = time.strftime("%H:%M:%S", time.gmtime(seg_val_end - seg_val_start))
                logger.info('FusionLite 第一阶段生成分割验证融合图像时间：{}\n\n'.format(seg_val_time))
        if train_seg_teacher:
            seg_start = time.time()
            base_train.train_seg(i, logger, config)
            print("|{0} Train Segmentation Model Sucessfully".format(i + 1))
            seg_end = time.time()
            seg_time = time.strftime("%H:%M:%S", time.gmtime(seg_end - seg_start))
            logger.info('FusionLite 训练分割模型时间：{}\n\n'.format(seg_time))
        elif need_seg_teacher:
            logger.info('FusionLite 使用已有分割权重作为任务分支初始化，跳过分割教师训练。\n\n')
        else:
            logger.info('FusionLite 主版本使用 GT 三图监督 prior 分支，跳过分割教师训练。\n\n')

        if args.stage1_only:
            end_total = time.time()
            total_time = time.strftime("%H:%M:%S", time.gmtime(end_total - start_total))
            print("Total Time: {0} s".format(total_time))
            logger.info('FusionLite 总时间：{}\n\n'.format(total_time))
            print("training Done!")
            raise SystemExit(0)
    else:
        stage1_path = base_train.get_fusion_model_path(config, 1)
        if not base_train.osp.isfile(stage1_path):
            raise FileNotFoundError('Stage1 fusion checkpoint not found: {}'.format(stage1_path))
        if need_seg_teacher:
            seg_path = base_train.resolve_fusion_segmentation_model_path(config)
            if not base_train.osp.isfile(seg_path):
                raise FileNotFoundError('Segmentation checkpoint not found: {}'.format(seg_path))
        logger.info('FusionLite 跳过第一阶段与分割训练，直接进入第二阶段。\n')
        
    # 训练分割模型
    i = 1
    fuse_start = time.time()
    base_train.train_fusion(i, logger, config, use_seg_loss=True, load_fusion_model=True)
    print("|{0} Train FusionLite Model Sucessfully".format(i + 1))
    fuse_end = time.time()
    fuse_time = time.strftime("%H:%M:%S", time.gmtime(fuse_end - fuse_start))
    logger.info('FusionLite 第二阶段训练时间：{}\n\n'.format(fuse_time))

    end_total = time.time()
    total_time = time.strftime("%H:%M:%S", time.gmtime(end_total - start_total))
    print("Total Time: {0} s".format(total_time))
    logger.info('FusionLite 总时间：{}\n\n'.format(total_time))
    print("training Done!")
