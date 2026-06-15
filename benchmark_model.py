#!/usr/bin/env python3
# -*- coding: utf-8 -*-
import argparse
import time

import torch

from modelNet.model_TII import BiSeNet
from modelNet.new_fusenet import FusionNet
from modelNet.new_fusenet_lite import FusionNetLite

try:
    from thop import profile as thop_profile
except ImportError:
    thop_profile = None


def parse_args():
    parser = argparse.ArgumentParser(description='Benchmark model Params/FLOPs/FPS/latency/memory')
    parser.add_argument('--model', choices=['fusion', 'fusion_lite', 'seg'], default='fusion')
    parser.add_argument('--weights', type=str, default=None, help='Optional checkpoint path')
    parser.add_argument('--gpu', type=int, default=0, help='GPU id, set to -1 for CPU')
    parser.add_argument('--height', type=int, default=480)
    parser.add_argument('--width', type=int, default=640)
    parser.add_argument('--batch_size', type=int, default=1)
    parser.add_argument('--warmup', type=int, default=20)
    parser.add_argument('--iters', type=int, default=100)
    parser.add_argument('--n_classes', type=int, default=9)
    parser.add_argument('--resnet18_path', type=str, default='resnet18-5c106cde.pth')
    parser.add_argument('--use_reliability', action='store_true')
    parser.add_argument('--reliability_kernel', type=int, default=31)
    parser.add_argument('--lambda_rel', type=float, default=0.5)
    parser.add_argument('--gate_mode', type=str, default='conservative')
    parser.add_argument('--disable_visible_reliability', action='store_true')
    parser.add_argument('--disable_infrared_saliency', action='store_true')
    parser.add_argument('--reliability_semantic_bias', type=float, default=0.3)
    parser.add_argument('--reliability_boundary_bias', type=float, default=0.5)
    parser.add_argument('--reliability_min_modality_weight', type=float, default=0.1)
    parser.add_argument(
        '--train_mode',
        action='store_true',
        help='Use model.train() for forward benchmark; default is eval()',
    )
    return parser.parse_args()


def build_model(args, device):
    if args.model == 'fusion':
        model = FusionNet()
    elif args.model == 'fusion_lite':
        model = FusionNetLite(
            use_reliability=args.use_reliability,
            reliability_kernel=args.reliability_kernel,
            lambda_rel=args.lambda_rel,
            reliability_gate_mode=args.gate_mode,
            reliability_use_visible_reliability=not args.disable_visible_reliability,
            reliability_use_infrared_saliency=not args.disable_infrared_saliency,
            reliability_semantic_bias=args.reliability_semantic_bias,
            reliability_boundary_bias=args.reliability_boundary_bias,
            reliability_min_modality_weight=args.reliability_min_modality_weight,
        )
    else:
        model = BiSeNet(n_classes=args.n_classes, resnet18_path=args.resnet18_path)

    if args.weights:
        state = torch.load(args.weights, map_location=device)
        model.load_state_dict(state)

    model.to(device)
    if args.train_mode:
        model.train()
    else:
        model.eval()
    return model


def make_inputs(args, device):
    if args.model in ['fusion', 'fusion_lite']:
        vi = torch.randn(args.batch_size, 3, args.height, args.width, device=device)
        ir = torch.randn(args.batch_size, 1, args.height, args.width, device=device)
        return (vi, ir)

    x = torch.randn(args.batch_size, 3, args.height, args.width, device=device)
    return (x,)


def count_params(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def count_flops(model, inputs):
    if thop_profile is None:
        return None

    training_state = model.training
    model.eval()
    with torch.no_grad():
        flops, params = thop_profile(model, inputs=inputs, verbose=False)
    model.train(training_state)
    return flops, params


def run_forward(model, inputs):
    out = model(*inputs)
    if isinstance(out, (list, tuple)):
        return out[0]
    return out


def benchmark(model, inputs, warmup, iters, device):
    use_cuda_timer = device.type == 'cuda'

    if device.type == 'cuda':
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    with torch.no_grad():
        for _ in range(warmup):
            _ = run_forward(model, inputs)

        if use_cuda_timer:
            torch.cuda.synchronize(device)
            start_event = torch.cuda.Event(enable_timing=True)
            end_event = torch.cuda.Event(enable_timing=True)
            start_event.record()
            for _ in range(iters):
                _ = run_forward(model, inputs)
            end_event.record()
            torch.cuda.synchronize(device)
            total_ms = start_event.elapsed_time(end_event)
        else:
            start_time = time.perf_counter()
            for _ in range(iters):
                _ = run_forward(model, inputs)
            total_ms = (time.perf_counter() - start_time) * 1000.0

    avg_ms = total_ms / iters
    fps = 1000.0 / avg_ms * inputs[0].shape[0]
    peak_mem_mb = 0.0
    if device.type == 'cuda':
        peak_mem_mb = torch.cuda.max_memory_allocated(device) / (1024 ** 2)
    return avg_ms, fps, peak_mem_mb


def pretty_count(num):
    if num >= 1e9:
        return '{:.3f} B'.format(num / 1e9)
    if num >= 1e6:
        return '{:.3f} M'.format(num / 1e6)
    if num >= 1e3:
        return '{:.3f} K'.format(num / 1e3)
    return str(num)


def pretty_flops(num):
    if num >= 1e12:
        return '{:.3f} TFLOPs'.format(num / 1e12)
    if num >= 1e9:
        return '{:.3f} GFLOPs'.format(num / 1e9)
    if num >= 1e6:
        return '{:.3f} MFLOPs'.format(num / 1e6)
    return '{:.3f} FLOPs'.format(num)


def main():
    args = parse_args()
    if args.gpu >= 0 and torch.cuda.is_available():
        device = torch.device('cuda:{}'.format(args.gpu))
    else:
        device = torch.device('cpu')

    model = build_model(args, device)
    inputs = make_inputs(args, device)

    total_params, trainable_params = count_params(model)
    flops_result = count_flops(model, inputs)
    avg_ms, fps, peak_mem_mb = benchmark(
        model=model,
        inputs=inputs,
        warmup=args.warmup,
        iters=args.iters,
        device=device,
    )

    print('Model:', args.model)
    print('Device:', device)
    print('Input shape:', [tuple(x.shape) for x in inputs])
    print('Mode:', 'train' if args.train_mode else 'eval')
    print('Total params:', pretty_count(total_params), '({})'.format(total_params))
    print('Trainable params:', pretty_count(trainable_params), '({})'.format(trainable_params))

    if flops_result is None:
        print('FLOPs: thop is not installed, please run `pip install thop` first.')
    else:
        flops, thop_params = flops_result
        print('FLOPs:', pretty_flops(flops), '({})'.format(int(flops)))
        print('THOP params:', pretty_count(thop_params), '({})'.format(int(thop_params)))

    print('Average latency: {:.3f} ms/image'.format(avg_ms / args.batch_size))
    print('Throughput: {:.3f} FPS'.format(fps))
    if device.type == 'cuda':
        print('Peak memory: {:.3f} MB'.format(peak_mem_mb))
    else:
        print('Peak memory: CUDA only')


if __name__ == '__main__':
    main()
