# coding:utf-8
import os
import os.path as osp
import argparse
import copy
import csv
import sys
import time
import warnings
import numpy as np
import yaml

os.environ.setdefault('CUDA_VISIBLE_DEVICES', '0')
warnings.filterwarnings('ignore')
import torch
import torch.nn.functional as F
from torch.autograd import Variable
from torch.utils.data import DataLoader
from data.TaskFusion_dataset import Fusion_dataset
from modelNet.new_fusenet import FusionNet
from tqdm import tqdm
from PIL import Image

PROJECT_ROOT = os.path.dirname(os.path.abspath(__file__))
METRIC_ROOT = os.path.join(PROJECT_ROOT, 'IVIF_ZOO', 'Metric')
if METRIC_ROOT not in sys.path:
    sys.path.insert(0, METRIC_ROOT)

from Metric_torch import (  # noqa: E402
    EN_function,
    SD_function,
    SF_function,
    AG_function,
    MI_function,
    SCD_function,
    VIF_function,
    Qabf_function,
    SSIM_function,
)

METRIC_NAMES = ['EN', 'SD', 'SF', 'AG', 'MI', 'SCD', 'VIF', 'Qabf', 'SSIM']

DEFAULT_TEST_CONFIG = {
    'seed': 3407,
    'cuda': {
        'visible_devices': '0',
        'gpu': 0,
        'map_location': 'cuda:0',
    },
    'model': {
        'method': 'Fusion',
        'output_dir': 'model',
        'fusion_model_file': 'fusion_model_2.pth',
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
            'val': {
                'vi_dir': 'dataSet/MSRS/val/vi',
                'ir_dir': 'dataSet/MSRS/val/ir',
                'label_dir': 'dataSet/MSRS/val/Segmentation_labels',
            },
            'test': {
                'vi_dir': 'dataSet/MSRS/test/vi',
                'ir_dir': 'dataSet/MSRS/test/ir',
                'label_dir': None,
            },
        },
    },
    'testing': {
        'split': 'val',
        'batch_size': 1,
        'num_workers': 8,
        'compute_metrics': True,
        'fusion_model_path': None,
        'fused_dir': 'Fusion_results/images',
        'metrics_csv': 'Fusion_results/metrics.csv',
    },
}


def deep_update(base, overrides):
    for key, value in overrides.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_update(base[key], value)
        else:
            base[key] = value
    return base


def get_cfg(config, path, default=None):
    cur = config
    for key in path.split('.'):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def resolve_path(path):
    if path is None or osp.isabs(str(path)):
        return path
    return osp.join(PROJECT_ROOT, str(path))


def cfg_path(config, path, default=None):
    return resolve_path(get_cfg(config, path, default))


def load_config(config_path):
    cfg = copy.deepcopy(DEFAULT_TEST_CONFIG)
    if config_path:
        config_path = resolve_path(config_path)
        with open(config_path, 'r') as fr:
            user_cfg = yaml.safe_load(fr) or {}
        deep_update(cfg, user_cfg)
    return cfg


def apply_cli_overrides(config, args):
    if args.model_name:
        config['model']['method'] = args.model_name
    if args.batch_size is not None:
        config['testing']['batch_size'] = args.batch_size
    if args.num_workers is not None:
        config['testing']['num_workers'] = args.num_workers
    if args.gpu is not None:
        config['cuda']['gpu'] = args.gpu
        config['cuda']['map_location'] = 'cuda:{}'.format(args.gpu)
    if args.split is not None:
        config['testing']['split'] = args.split
    if args.fusion_model_path is not None:
        config['testing']['fusion_model_path'] = args.fusion_model_path
    if args.fused_dir is not None:
        config['testing']['fused_dir'] = args.fused_dir
    if args.metrics_csv is not None:
        config['testing']['metrics_csv'] = args.metrics_csv
    if args.compute_metrics is not None:
        config['testing']['compute_metrics'] = args.compute_metrics

    split = get_cfg(config, 'testing.split', 'val')
    split_cfg = config.setdefault('data', {}).setdefault('fusion', {}).setdefault(split, {})
    if args.vi_dir is not None:
        split_cfg['vi_dir'] = args.vi_dir
    if args.ir_dir is not None:
        split_cfg['ir_dir'] = args.ir_dir
    if args.label_dir is not None:
        split_cfg['label_dir'] = args.label_dir
    return config


def setup_runtime(config):
    os.environ['CUDA_VISIBLE_DEVICES'] = str(get_cfg(config, 'cuda.visible_devices', '0'))
    torch.manual_seed(int(get_cfg(config, 'seed', 3407)))


def get_model_dir(config):
    return osp.join(
        cfg_path(config, 'model.output_dir', 'model'),
        get_cfg(config, 'model.method', 'Fusion'),
    )


def resolve_fusion_model_path(config):
    explicit_path = cfg_path(config, 'testing.fusion_model_path')
    if explicit_path:
        return explicit_path

    model_dir = get_model_dir(config)
    return osp.join(model_dir, get_cfg(config, 'model.fusion_model_file', 'fusion_model_2.pth'))


def tensor_to_float(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().item()
    return float(value)


def evaluation_one(ir_name, vi_name, f_name, device):
    f_img = Image.open(f_name).convert('L') # 以灰度图读取图像
    ir_img = Image.open(ir_name).convert('L')
    vi_img = Image.open(vi_name).convert('L')

    f_img_np = np.array(f_img)
    ir_img_np = np.array(ir_img)
    vi_img_np = np.array(vi_img)
    if not (f_img_np.shape == ir_img_np.shape == vi_img_np.shape):
        raise ValueError(
            'Metric inputs must have the same size: ir={}, vi={}, fused={}'.format(
                ir_img_np.shape, vi_img_np.shape, f_img_np.shape
            )
        )

    f_img_tensor = torch.tensor(f_img_np).float().to(device)
    ir_img_tensor = torch.tensor(ir_img_np).float().to(device)
    vi_img_tensor = torch.tensor(vi_img_np).float().to(device)

    f_img_int = f_img_np.astype(np.int32)
    ir_img_int = ir_img_np.astype(np.int32)
    vi_img_int = vi_img_np.astype(np.int32)

    f_img_double = f_img_np.astype(np.float32)
    ir_img_double = ir_img_np.astype(np.float32)
    vi_img_double = vi_img_np.astype(np.float32)

    return {
        'EN': tensor_to_float(EN_function(f_img_tensor)),
        'SD': tensor_to_float(SD_function(f_img_tensor)),
        'SF': tensor_to_float(SF_function(f_img_tensor)),
        'AG': tensor_to_float(AG_function(f_img_tensor)),
        'MI': tensor_to_float(MI_function(ir_img_int, vi_img_int, f_img_int, gray_level=256)),
        'SCD': tensor_to_float(SCD_function(ir_img_tensor, vi_img_tensor, f_img_tensor)),
        'VIF': tensor_to_float(VIF_function(ir_img_tensor, vi_img_tensor, f_img_tensor)),
        'Qabf': tensor_to_float(Qabf_function(ir_img_double, vi_img_double, f_img_double)),
        'SSIM': tensor_to_float(SSIM_function(ir_img_double, vi_img_double, f_img_double)),
    }


def save_metrics_csv(metric_rows, csv_path):
    os.makedirs(os.path.dirname(csv_path) or '.', exist_ok=True)
    with open(csv_path, 'w', newline='') as fw:
        writer = csv.writer(fw)
        writer.writerow(['name'] + METRIC_NAMES)
        for row in metric_rows:
            writer.writerow([row['name']] + [row[metric] for metric in METRIC_NAMES])

        if metric_rows:
            mean_row = [
                float(np.mean([row[metric] for row in metric_rows]))
                for metric in METRIC_NAMES
            ]
            writer.writerow(['mean'] + mean_row)


def print_metric_summary(metric_rows):
    if not metric_rows:
        print('No metric results were computed.')
        return

    print('\nMetric mean results:')
    for metric in METRIC_NAMES:
        value = float(np.mean([row[metric] for row in metric_rows]))
        print('{}: {:.6f}'.format(metric, value))


def get_main_fusion_output(outputs):
    if isinstance(outputs, dict):
        return outputs['main']
    return outputs


def build_fusion_model_from_config(config):
    return FusionNet()


def main(config):
    fusion_model_path = resolve_fusion_model_path(config)
    split = get_cfg(config, 'testing.split', 'val')
    split_cfg = get_cfg(config, 'data.fusion.{}'.format(split), {})
    fused_dir = cfg_path(config, 'testing.fused_dir', 'Fusion_results/images')
    metrics_csv = cfg_path(config, 'testing.metrics_csv', 'Fusion_results/metrics.csv')
    compute_metrics = bool(get_cfg(config, 'testing.compute_metrics', True))
    batch_size = int(get_cfg(config, 'testing.batch_size', 1))
    num_workers = int(get_cfg(config, 'testing.num_workers', 8))
    os.makedirs(fused_dir, mode=0o777, exist_ok=True)
    metrics_gray_dir = os.path.join(fused_dir, 'metrics_gray')
    if compute_metrics:
        os.makedirs(metrics_gray_dir, mode=0o777, exist_ok=True)

    device = torch.device(
        'cuda:{}'.format(get_cfg(config, 'cuda.gpu', 0))
        if get_cfg(config, 'cuda.gpu', 0) >= 0 and torch.cuda.is_available()
        else 'cpu'
    )
    fusionmodel = build_fusion_model_from_config(config)
    fusionmodel.to(device)

    fusionmodel.load_state_dict(torch.load(fusion_model_path, map_location=device))
    fusionmodel.eval()
    print('fusionmodel load done!')
    ir_path = resolve_path(split_cfg.get('ir_dir'))
    vi_path = resolve_path(split_cfg.get('vi_dir'))
    label_path = resolve_path(split_cfg.get('label_dir'))
    test_dataset = Fusion_dataset(split, ir_path=ir_path, vi_path=vi_path, label_path=label_path)
    ir_path_by_name = dict(zip(test_dataset.filenames_ir, test_dataset.filepath_ir))
    vi_path_by_name = dict(zip(test_dataset.filenames_vis, test_dataset.filepath_vis))
    
    test_loader = DataLoader(
        dataset=test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
    )

    test_loader.n_iter = len(test_loader)
    metric_rows = []
    with torch.no_grad():
        eval_bar = tqdm(test_loader, desc='Fusing', unit='batch')
        for it, batch in enumerate(eval_bar):
            if len(batch) == 4:
                images_vis, images_ir, _, name = batch
            else:
                images_vis, images_ir, name = batch

            images_vis = Variable(images_vis)
            images_ir = Variable(images_ir)

            image_shape = images_vis.shape
            image_h = image_shape[2]
            image_w = image_shape[3]
            pad_h = (16 - image_h % 16) % 16
            pad_w = (16 - image_w % 16) % 16
            images_vis = F.pad(images_vis, (0, pad_w, 0, pad_h), mode='reflect')
            images_ir = F.pad(images_ir, (0, pad_w, 0, pad_h), mode='reflect')

            images_vis = images_vis.to(device)
            images_ir = images_ir.to(device)
            images_vis_ycrcb = RGB2YCrCb(images_vis)
            logits = fusionmodel(images_vis_ycrcb, images_ir)
            logits = get_main_fusion_output(logits)
            fusion_gray = torch.clamp(logits[:, :, 0:image_h, 0:image_w], 0.0, 1.0)
            fusion_ycrcb = torch.cat(
                (logits, images_vis_ycrcb[:, 1:2, :, :], images_vis_ycrcb[:, 2:, :, :]),
                dim=1,
            )
            fusion_image = YCrCb2RGB(fusion_ycrcb)
            
            ones = torch.ones_like(fusion_image)
            zeros = torch.zeros_like(fusion_image)
            fusion_image = torch.where(fusion_image > ones, ones, fusion_image)
            fusion_image = torch.where(fusion_image < zeros, zeros, fusion_image)
            fusion_image = fusion_image[:, :, 0:image_h, 0:image_w]

            fused_image = fusion_image.cpu().numpy()
            fused_image = fused_image.transpose((0, 2, 3, 1))
            fused_image = np.uint8(np.clip(fused_image, 0.0, 1.0) * 255.0)
            fused_gray = fusion_gray.cpu().numpy()[:, 0, :, :]
            fused_gray = np.uint8(np.clip(fused_gray, 0.0, 1.0) * 255.0)
            
            for k in range(len(name)):
                image = fused_image[k, :, :, :]
                image = Image.fromarray(image)
                save_path = os.path.join(fused_dir, name[k])
                image.save(save_path)
                eval_bar.set_postfix_str(name[k])

                if compute_metrics:
                    ir_name = ir_path_by_name.get(name[k])
                    vi_name = vi_path_by_name.get(name[k])
                    if ir_name is None or vi_name is None:
                        source_index = it * batch_size + k
                        ir_name = test_dataset.filepath_ir[source_index]
                        vi_name = test_dataset.filepath_vis[source_index]

                    metric_gray_path = os.path.join(metrics_gray_dir, name[k])
                    metric_gray_parent = os.path.dirname(metric_gray_path)
                    if metric_gray_parent:
                        os.makedirs(metric_gray_parent, exist_ok=True)
                    Image.fromarray(fused_gray[k], mode='L').save(metric_gray_path)

                    metrics = evaluation_one(ir_name, vi_name, metric_gray_path, device)
                    metrics['name'] = name[k]
                    metric_rows.append(metrics)

    if compute_metrics:
        save_metrics_csv(metric_rows, metrics_csv)
        print_metric_summary(metric_rows)
        print('Metric CSV saved to: {}'.format(metrics_csv))


def YCrCb2RGB(input_im):

    im_flat = input_im.transpose(1, 3).transpose(1, 2).reshape(-1, 3)
    device = input_im.device

    mat = torch.tensor(
        [[1.0, 1.0, 1.0], [1.403, -0.714, 0.0], [0.0, -0.344, 1.773]]
    ).to(device)
    bias = torch.tensor([0.0 / 255, -0.5, -0.5]).to(device)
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

def RGB2YCrCb(input_im):
    
    im_flat = input_im.transpose(1, 3).transpose(1, 2).reshape(-1, 3)  
    device = input_im.device
    R = im_flat[:, 0]
    G = im_flat[:, 1]
    B = im_flat[:, 2]
    Y = 0.299 * R + 0.587 * G + 0.114 * B
    Cr = (R - Y) * 0.713 + 0.5
    Cb = (B - Y) * 0.564 + 0.5
    Y = torch.unsqueeze(Y, 1)
    Cr = torch.unsqueeze(Cr, 1)
    Cb = torch.unsqueeze(Cb, 1)
    temp = torch.cat((Y, Cr, Cb), dim=1).to(device)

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
if __name__ == '__main__':

    parser = argparse.ArgumentParser(description='Run Fusion with pytorch')
    parser.add_argument('--config', '-C', type=str, default='configs/fusion_msrs.yaml')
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

    config = load_config(args.config)
    config = apply_cli_overrides(config, args)
    setup_runtime(config)
    print(
        '| testing {} on GPU #{} with pytorch'.format(
            get_cfg(config, 'model.method', 'Fusion'),
            get_cfg(config, 'cuda.gpu', 0),
        )
    )

    start_time = time.time()
    main(config)
    end_time = time.time()
    print('Fusion time: %f' % (end_time - start_time))


#  不计算指标：python test.py --config configs/fusion_msrs.yaml --gpu 0 --no_metrics
