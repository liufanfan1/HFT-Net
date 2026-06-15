#!/usr/bin/python
# -*- encoding: utf-8 -*-
import argparse

import test as base_test
from modelNet.new_fusenet_lite import FusionNetLite


base_test.FusionNet = FusionNetLite
LITE_TEST_DEFAULT_CONFIG = base_test.copy.deepcopy(base_test.DEFAULT_TEST_CONFIG)
LITE_TEST_DEFAULT_CONFIG['model']['method'] = 'FusionLitePrior'
LITE_TEST_DEFAULT_CONFIG['model']['fusion_model_file'] = 'fusion_lite_model_2.pth'


def build_fusion_model_from_config(config):
    reliability_cfg = base_test.get_cfg(config, 'model.reliability', {})
    mutual_enabled = bool(base_test.get_cfg(config, 'training.fusion.mutual_distill.enabled', False))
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


base_test.build_fusion_model_from_config = build_fusion_model_from_config


def load_lite_test_config(config_path):
    cfg = base_test.copy.deepcopy(LITE_TEST_DEFAULT_CONFIG)
    if config_path:
        config_path = base_test.resolve_path(config_path)
        with open(config_path, 'r') as fr:
            user_cfg = base_test.yaml.safe_load(fr) or {}
        base_test.deep_update(cfg, user_cfg)
    return cfg


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Run FusionLite with pytorch')
    parser.add_argument('--config', '-C', type=str, default='configs/fusion_lite_msrs.yaml')
    parser.add_argument('--model_name', '-M', type=str, default=None)
    parser.add_argument('--batch_size', '-B', type=int, default=None)
    parser.add_argument('--gpu', '-G', type=int, default=None)
    parser.add_argument('--num_workers', '-j', type=int, default=None)
    parser.add_argument('--split', type=str, choices=['train', 'val', 'test'], default=None)
    parser.add_argument('--fusion_model_path', '-F', type=str, default=None)
    parser.add_argument('--ir_dir', type=str, default=None)
    parser.add_argument('--vi_dir', type=str, default=None)
    parser.add_argument('--label_dir', type=str, default=None)
    parser.add_argument('--fused_dir', type=str, default=None)
    parser.add_argument('--metrics_csv', type=str, default=None)
    parser.add_argument('--compute_metrics', dest='compute_metrics', action='store_true')
    parser.add_argument('--no_metrics', dest='compute_metrics', action='store_false')
    parser.set_defaults(compute_metrics=None)
    args = parser.parse_args()

    config = load_lite_test_config(args.config)
    config = base_test.apply_cli_overrides(config, args)
    base_test.setup_runtime(config)
    print(
        '| testing {} on GPU #{} with pytorch'.format(
            base_test.get_cfg(config, 'model.method', 'FusionLite'),
            base_test.get_cfg(config, 'cuda.gpu', 0),
        )
    )
    base_test.main(config)
