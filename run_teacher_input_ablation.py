#!/usr/bin/python
# -*- coding: utf-8 -*-
import argparse
import copy
import subprocess
import sys
from pathlib import Path

import yaml


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_BASE_CONFIG = 'configs/fusion_lite_teacher_prior_msrs.yaml'
DEFAULT_OUTPUT_DIR = 'configs/generated_teacher_input_ablation'

EXPERIMENTS = {
    'main': {
        'method': 'FusionLiteTeacherMain',
        'teacher_input': 'main',
        'seg_train_image_root': None,
        'seg_val_image_root': None,
        'description': 'teacher sees fused main output; teacher is trained on stage1 fused images',
    },
    'aux_half': {
        'method': 'FusionLiteTeacherAuxHalf',
        'teacher_input': 'aux_half',
        'seg_train_image_root': None,
        'seg_val_image_root': None,
        'description': 'teacher sees half-resolution auxiliary fused output',
    },
    'aux_quarter': {
        'method': 'FusionLiteTeacherAuxQuarter',
        'teacher_input': 'aux_quarter',
        'seg_train_image_root': None,
        'seg_val_image_root': None,
        'description': 'teacher sees quarter-resolution auxiliary fused output',
    },
    'ir': {
        'method': 'FusionLiteTeacherIR',
        'teacher_input': 'ir',
        'seg_train_image_root': 'dataSet/MSRS/train/ir',
        'seg_val_image_root': 'dataSet/MSRS/val/ir',
        'description': 'teacher sees IR; teacher is also trained and validated on IR',
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run teacher_input ablation experiments sequentially.'
    )
    parser.add_argument(
        '--base-config',
        default=DEFAULT_BASE_CONFIG,
        help='Teacher-prior base yaml used to generate ablation configs.',
    )
    parser.add_argument(
        '--config-dir',
        default=DEFAULT_OUTPUT_DIR,
        help='Directory where generated ablation configs are written.',
    )
    parser.add_argument(
        '--only',
        nargs='+',
        choices=list(EXPERIMENTS.keys()),
        default=list(EXPERIMENTS.keys()),
        help='Only run selected teacher inputs. Default: main aux_half aux_quarter ir.',
    )
    parser.add_argument('--gpu', '-G', type=int, default=None, help='GPU id passed to train/test scripts.')
    parser.add_argument('--train-only', action='store_true', help='Train only, skip testing.')
    parser.add_argument('--test-only', action='store_true', help='Test only, skip training.')
    parser.add_argument('--dry-run', action='store_true', help='Generate configs and print commands without running.')
    parser.add_argument(
        '--python',
        default=sys.executable,
        help='Python executable used to launch train_lite.py and test_lite.py.',
    )
    return parser.parse_args()


def load_yaml(path):
    with open(path, 'r') as fr:
        return yaml.safe_load(fr) or {}


def ensure_nested(config, *keys):
    cur = config
    for key in keys:
        cur = cur.setdefault(key, {})
    return cur


def build_config(base_config, exp):
    cfg = copy.deepcopy(base_config)
    method = exp['method']

    model_cfg = ensure_nested(cfg, 'model')
    model_cfg['method'] = method
    model_cfg['fusion_model_file'] = 'fusion_lite_model_2.pth'

    prior_cfg = ensure_nested(cfg, 'training', 'fusion', 'prior_distill')
    prior_cfg['enabled'] = True
    prior_cfg['source'] = 'teacher'
    prior_cfg['teacher_input'] = exp['teacher_input']

    data_seg_cfg = ensure_nested(cfg, 'data', 'segmentation')
    data_seg_cfg['image_root'] = exp['seg_train_image_root']
    data_seg_cfg.setdefault('label_root', 'dataSet/MSRS/train/Segmentation_labels')

    val_seg_cfg = ensure_nested(cfg, 'validation', 'segmentation')
    val_seg_cfg['enabled'] = True
    val_seg_cfg['image_root'] = exp['seg_val_image_root']
    val_seg_cfg.setdefault('label_root', 'dataSet/MSRS/val/Segmentation_labels')

    testing_cfg = ensure_nested(cfg, 'testing')
    testing_cfg['fused_dir'] = 'Fusion_results/{}/images'.format(method)
    testing_cfg['metrics_csv'] = 'Fusion_results/{}/metrics.csv'.format(method)

    test_seg_cfg = ensure_nested(testing_cfg, 'segmentation')
    test_seg_cfg['pred_dir'] = 'Segmentation_results/{}/val'.format(method)

    return cfg


def write_config(config, config_dir, exp_name):
    config_dir.mkdir(parents=True, exist_ok=True)
    config_path = config_dir / 'fusion_lite_teacher_{}_msrs.yaml'.format(exp_name)
    with open(config_path, 'w') as fw:
        yaml.safe_dump(config, fw, sort_keys=False, allow_unicode=True)
    return config_path


def build_train_cmd(python_exec, config_path, gpu=None):
    cmd = [python_exec, 'train_lite.py', '--config', str(config_path)]
    if gpu is not None:
        cmd.extend(['--gpu', str(gpu)])
    return cmd


def build_test_cmd(python_exec, config_path, gpu=None):
    cmd = [python_exec, 'test_lite.py', '--config', str(config_path)]
    if gpu is not None:
        cmd.extend(['--gpu', str(gpu)])
    return cmd


def run_cmd(cmd, dry_run=False):
    print('\n>>> {}'.format(' '.join(cmd)), flush=True)
    if not dry_run:
        subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def main():
    args = parse_args()
    if args.train_only and args.test_only:
        raise SystemExit('--train-only and --test-only cannot be used together.')

    base_config_path = PROJECT_ROOT / args.base_config
    base_config = load_yaml(base_config_path)
    config_dir = PROJECT_ROOT / args.config_dir

    for exp_name in args.only:
        exp = EXPERIMENTS[exp_name]
        config = build_config(base_config, exp)
        config_path = write_config(config, config_dir, exp_name)

        print('\n' + '=' * 80)
        print('[teacher_input={}] {}'.format(exp['teacher_input'], exp['description']))
        print('method: {}'.format(exp['method']))
        print('config: {}'.format(config_path.relative_to(PROJECT_ROOT)))
        print('=' * 80, flush=True)

        if not args.test_only:
            run_cmd(build_train_cmd(args.python, config_path, gpu=args.gpu), dry_run=args.dry_run)
        if not args.train_only:
            run_cmd(build_test_cmd(args.python, config_path, gpu=args.gpu), dry_run=args.dry_run)

    print('\nTeacher input ablation finished.', flush=True)


if __name__ == '__main__':
    main()
