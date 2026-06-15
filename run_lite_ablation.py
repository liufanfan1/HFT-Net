#!/usr/bin/python
# -*- coding: utf-8 -*-
import argparse
import subprocess
import sys
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent

EXPERIMENTS = {
    'abl_baseline': {
        'config': 'configs/fusion_lite_ablation_baseline_msrs.yaml',
        'train_extra_args': [],
        'description': 'Ablation baseline: teacher-prior Lite without reliability modulation',
    },
    'abl_rvi_only': {
        'config': 'configs/fusion_lite_ablation_rvi_only_msrs.yaml',
        'train_extra_args': [],
        'description': 'Ablation: + visible reliability only',
    },
    'abl_sir_only': {
        'config': 'configs/fusion_lite_ablation_sir_only_msrs.yaml',
        'train_extra_args': [],
        'description': 'Ablation: + infrared saliency only',
    },
    'abl_rvi_sir': {
        'config': 'configs/fusion_lite_ablation_rvi_sir_msrs.yaml',
        'train_extra_args': [],
        'description': 'Ablation: + visible reliability and infrared saliency',
    },
    'abl_rvi_sir_adaptive': {
        'config': 'configs/fusion_lite_ablation_rvi_sir_adaptive_msrs.yaml',
        'train_extra_args': [],
        'description': 'Ablation: + reliability modulation and adaptive loss',
    },
    'abl_rvi_sir_full': {
        'config': 'configs/fusion_lite_ablation_rvi_sir_full_msrs.yaml',
        'train_extra_args': [],
        'description': 'Ablation: + reliability modulation, adaptive loss, and dark contrast loss',
    },
    'baseline_stage1': {
        'config': 'configs/fusion_lite_baseline_msrs.yaml',
        'train_extra_args': ['--stage1_only'],
        'description': 'Legacy stage1-only baseline',
    },
    'gt_prior': {
        'config': 'configs/fusion_lite_gt_prior_msrs.yaml',
        'train_extra_args': [],
        'description': 'Legacy comparison: FusionLite + GT prior',
    },
    'teacher_prior': {
        'config': 'configs/fusion_lite_teacher_prior_msrs.yaml',
        'train_extra_args': [],
        'description': 'Legacy comparison: FusionLite + teacher prior',
    },
    'teacher_prior_mutual': {
        'config': 'configs/fusion_lite_teacher_prior_mutual_msrs.yaml',
        'train_extra_args': [],
        'description': 'Teacher-prior Lite with mutual semantic distillation',
    },
    'teacher_prior_mutual_reliability': {
        'config': 'configs/fusion_lite_teacher_prior_mutual_reliability_msrs.yaml',
        'train_extra_args': [],
        'description': 'Teacher-prior Lite with mutual distillation and local modality reliability competition',
    },
    'reliability_main': {
        'config': 'configs/fusion_lite_reliability_msrs.yaml',
        'train_extra_args': [],
        'description': 'Main reliability config',
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description='Run FusionLite ablation experiments sequentially: train then test.'
    )
    parser.add_argument(
        '--only',
        nargs='+',
        choices=list(EXPERIMENTS.keys()),
        default=[
            'abl_baseline',
            'abl_rvi_only',
            'abl_sir_only',
            'abl_rvi_sir',
            'abl_rvi_sir_adaptive',
            'abl_rvi_sir_full',
        ],
        help='Only run selected experiments. Default: run all in order.',
    )
    parser.add_argument('--gpu', '-G', type=int, default=None, help='GPU id passed to train/test scripts.')
    parser.add_argument(
        '--train-only',
        action='store_true',
        help='Only train selected experiments, skip testing.',
    )
    parser.add_argument(
        '--test-only',
        action='store_true',
        help='Only test selected experiments, skip training.',
    )
    parser.add_argument(
        '--python',
        default=sys.executable,
        help='Python executable used to launch train_lite.py and test_lite.py.',
    )
    return parser.parse_args()


def build_train_cmd(python_exec, config_path, gpu=None, extra_args=None):
    cmd = [python_exec, 'train_lite.py', '--config', config_path]
    if gpu is not None:
        cmd.extend(['--gpu', str(gpu)])
    if extra_args:
        cmd.extend(extra_args)
    return cmd


def build_test_cmd(python_exec, config_path, gpu=None):
    cmd = [python_exec, 'test_lite.py', '--config', config_path]
    if gpu is not None:
        cmd.extend(['--gpu', str(gpu)])
    return cmd


def run_cmd(cmd):
    print('\n>>> Running:', ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=str(PROJECT_ROOT), check=True)


def main():
    args = parse_args()
    if args.train_only and args.test_only:
        raise SystemExit('--train-only and --test-only cannot be used together.')

    for exp_name in args.only:
        exp = EXPERIMENTS[exp_name]
        config_path = exp['config']

        print('\n' + '=' * 80)
        print('[{}] {}'.format(exp_name, exp['description']))
        print('config: {}'.format(config_path))
        print('=' * 80, flush=True)

        if not args.test_only:
            train_cmd = build_train_cmd(
                args.python,
                config_path,
                gpu=args.gpu,
                extra_args=exp.get('train_extra_args', []),
            )
            run_cmd(train_cmd)

        if not args.train_only:
            test_cmd = build_test_cmd(args.python, config_path, gpu=args.gpu)
            run_cmd(test_cmd)

    print('\nAll requested experiments finished.', flush=True)


if __name__ == '__main__':
    main()
