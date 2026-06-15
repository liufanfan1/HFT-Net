#!/usr/bin/python
# -*- encoding: utf-8 -*-
import argparse
import os
import os.path as osp

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader
from tqdm import tqdm

import train as base_train
from data.cityscapes import CityScapes, collect_image_paths
from modelNet.model_TII import BiSeNet
from utils.loss import OhemCELoss


def apply_cli_overrides(config, args):
    if args.model_name:
        config['model']['method'] = args.model_name
    if args.gpu is not None:
        config['cuda']['gpu'] = args.gpu
        config['cuda']['map_location'] = 'cuda:{}'.format(args.gpu)
    if args.batch_size is not None:
        config.setdefault('validation', {}).setdefault('segmentation', {})['batch_size'] = args.batch_size
    if args.num_workers is not None:
        config.setdefault('validation', {}).setdefault('segmentation', {})['num_workers'] = args.num_workers
    if args.split is not None:
        config.setdefault('validation', {}).setdefault('segmentation', {})['mode'] = args.split
    seg_test_cfg = config.setdefault('testing', {}).setdefault('segmentation', {})
    if args.save_pred is not None:
        seg_test_cfg['save_pred'] = args.save_pred
    if args.pred_dir is not None:
        seg_test_cfg['pred_dir'] = args.pred_dir
    if args.save_gray is not None:
        seg_test_cfg['save_gray'] = args.save_gray
    if args.save_color is not None:
        seg_test_cfg['save_color'] = args.save_color
    if args.save_overlay is not None:
        seg_test_cfg['save_overlay'] = args.save_overlay
    if args.overlay_alpha is not None:
        seg_test_cfg['overlay_alpha'] = args.overlay_alpha
    return config


def resolve_seg_model_path(config, args):
    if args.segmentation_model_path is not None:
        return base_train.resolve_path(args.segmentation_model_path)

    model_dir = base_train.get_model_dir(config)
    filename = base_train.get_cfg(config, 'model.segmentation_model_file', 'segmentation_model_final.pth')
    ckpt_path = osp.join(model_dir, filename)
    if args.use_last:
        ckpt_path = base_train.get_last_checkpoint_path(ckpt_path)
    return ckpt_path


def get_eval_paths(config, split, image_root=None, label_root=None):
    if image_root is None:
        image_root = base_train.cfg_path(config, 'validation.segmentation.image_root')
        if image_root is None:
            image_root = base_train.get_fused_split_dir(config, split)
    else:
        image_root = base_train.resolve_path(image_root)

    if label_root is None:
        label_root = base_train.cfg_path(config, 'validation.segmentation.label_root')
        if label_root is None:
            label_root = base_train.resolve_path(base_train.get_cfg(config, 'data.fusion.{}.label_dir'.format(split)))
    else:
        label_root = base_train.resolve_path(label_root)

    return image_root, label_root


class SegImageDataset(torch.utils.data.Dataset):
    def __init__(self, image_root):
        super(SegImageDataset, self).__init__()
        self.imnames, self.imgs = collect_image_paths(image_root, 'Segmentation image')
        self.len = len(self.imnames)

    def __getitem__(self, idx):
        fn = self.imnames[idx]
        img = Image.open(self.imgs[fn]).convert('RGB')
        img_np = np.array(img, dtype=np.float32) / 255.0
        img_tensor = torch.from_numpy(img_np.transpose(2, 0, 1))
        return img_tensor, fn

    def __len__(self):
        return self.len


def build_seg_loader(config, split, image_root=None, label_root=None):
    image_root, label_root = get_eval_paths(config, split, image_root=image_root, label_root=label_root)
    has_labels = label_root is not None and osp.isdir(label_root)
    if has_labels:
        dataset_mode = 'val' if split == 'train' else split
        dataset = CityScapes(
            './MSRS/',
            cropsize=base_train.get_cfg(config, 'training.segmentation.cropsize', [640, 480]),
            mode=dataset_mode,
            Method=base_train.get_cfg(config, 'model.method', 'Fusion'),
            image_root=image_root,
            label_root=label_root,
        )
    else:
        dataset = SegImageDataset(image_root)
    loader = DataLoader(
        dataset,
        batch_size=int(base_train.get_cfg(config, 'validation.segmentation.batch_size', 1)),
        shuffle=False,
        num_workers=int(base_train.get_cfg(config, 'validation.segmentation.num_workers', base_train.seg_num_workers)),
        pin_memory=True,
        drop_last=False,
    )
    return dataset, loader, image_root, label_root, has_labels


def get_palette():
    return np.array(
        [
            [0, 0, 0],
            [64, 0, 128],
            [64, 64, 0],
            [0, 128, 192],
            [0, 0, 192],
            [128, 128, 0],
            [64, 64, 128],
            [192, 128, 128],
            [192, 64, 0],
        ],
        dtype=np.uint8,
    )


def colorize_prediction(pred, palette):
    pred = pred.astype(np.int64)
    color = np.zeros((pred.shape[0], pred.shape[1], 3), dtype=np.uint8)
    valid = (pred >= 0) & (pred < len(palette))
    color[valid] = palette[pred[valid]]
    return color


def tensor_image_to_uint8(image_tensor):
    image_np = image_tensor.detach().cpu().numpy().transpose(1, 2, 0)
    return np.uint8(np.clip(image_np, 0.0, 1.0) * 255.0)


def get_prediction_save_cfg(config, split):
    pred_dir = base_train.cfg_path(config, 'testing.segmentation.pred_dir')
    if pred_dir is None:
        pred_dir = osp.join(
            base_train.PROJECT_ROOT,
            'Segmentation_results',
            base_train.get_cfg(config, 'model.method', 'Fusion'),
            split,
        )
    return {
        'save_pred': bool(base_train.get_cfg(config, 'testing.segmentation.save_pred', False)),
        'pred_dir': pred_dir,
        'save_gray': bool(base_train.get_cfg(config, 'testing.segmentation.save_gray', True)),
        'save_color': bool(base_train.get_cfg(config, 'testing.segmentation.save_color', True)),
        'save_overlay': bool(base_train.get_cfg(config, 'testing.segmentation.save_overlay', False)),
        'overlay_alpha': float(base_train.get_cfg(config, 'testing.segmentation.overlay_alpha', 0.45)),
    }


def save_seg_predictions(preds, images, names, save_cfg, palette):
    if not save_cfg['save_pred']:
        return

    pred_dir = save_cfg['pred_dir']
    gray_dir = osp.join(pred_dir, 'gray')
    color_dir = osp.join(pred_dir, 'color')
    overlay_dir = osp.join(pred_dir, 'overlay')
    if save_cfg['save_gray']:
        os.makedirs(gray_dir, exist_ok=True)
    if save_cfg['save_color']:
        os.makedirs(color_dir, exist_ok=True)
    if save_cfg['save_overlay']:
        os.makedirs(overlay_dir, exist_ok=True)

    alpha = max(0.0, min(1.0, save_cfg['overlay_alpha']))
    preds = preds.detach().cpu().numpy().astype(np.uint8)
    for idx, name in enumerate(names):
        stem = osp.splitext(osp.basename(str(name)))[0]
        pred = preds[idx]
        if save_cfg['save_gray']:
            Image.fromarray(pred, mode='L').save(osp.join(gray_dir, stem + '.png'))
        color = colorize_prediction(pred, palette)
        if save_cfg['save_color']:
            Image.fromarray(color).save(osp.join(color_dir, stem + '.png'))
        if save_cfg['save_overlay']:
            image_np = tensor_image_to_uint8(images[idx])
            overlay = np.uint8((1.0 - alpha) * image_np + alpha * color)
            Image.fromarray(overlay).save(osp.join(overlay_dir, stem + '.png'))


def update_seg_metric_sums(metric_sums, out, mid, lb, criteria_p, criteria_16, confmat, n_classes, ignore_idx):
    if out.shape[2:] != lb.shape[-2:]:
        out = F.interpolate(out, size=lb.shape[-2:], mode='bilinear', align_corners=False)
    if mid.shape[2:] != lb.shape[-2:]:
        mid = F.interpolate(mid, size=lb.shape[-2:], mode='bilinear', align_corners=False)

    lossp = criteria_p(out, lb)
    loss2 = criteria_16(mid, lb)
    loss = lossp + 0.75 * loss2

    metric_sums['loss'] += loss.item()
    metric_sums['main_loss'] += lossp.item()
    metric_sums['aux_loss'] += loss2.item()
    base_train.update_confusion_matrix(confmat, out.cpu(), lb.cpu(), n_classes, ignore_idx)
    return out


def evaluate_seg(net, config, loader, has_labels, save_cfg=None):
    ignore_idx = int(base_train.get_cfg(config, 'training.segmentation.ignore_idx', 255))
    score_thres = float(base_train.get_cfg(config, 'training.segmentation.score_thres', 0.7))
    n_classes = int(base_train.get_cfg(config, 'model.n_classes', 9))
    batch_size = int(base_train.get_cfg(config, 'validation.segmentation.batch_size', 1))
    cropsize = base_train.get_cfg(config, 'training.segmentation.cropsize', [640, 480])
    n_min_divisor = int(base_train.get_cfg(config, 'training.segmentation.n_min_divisor', 16))
    n_min = batch_size * cropsize[0] * cropsize[1] // n_min_divisor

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
    palette = get_palette()

    with torch.no_grad():
        eval_bar = tqdm(loader, desc='Segmenting', unit='batch')
        for batch in eval_bar:
            if has_labels:
                im, lb, names = batch
            else:
                im, names = batch
                lb = None
            im = im.cuda()
            out, mid = net(im)

            if has_labels:
                lb = lb.cuda()
                lb = torch.squeeze(lb, 1)
                out = update_seg_metric_sums(
                    metric_sums,
                    out,
                    mid,
                    lb,
                    criteria_p,
                    criteria_16,
                    confmat,
                    n_classes,
                    ignore_idx,
                )
            preds = torch.argmax(out, dim=1)
            save_seg_predictions(preds, im, names, save_cfg or {}, palette)
            eval_bar.set_postfix_str(str(names[0]))
            num_batches += 1

    if was_training:
        net.train()

    metrics = base_train.summarize_mean(metric_sums, num_batches) if has_labels else {}
    if has_labels:
        metrics['miou'] = base_train.compute_mean_iou(confmat)
    return metrics


def main(config, args):
    seg_model_path = resolve_seg_model_path(config, args)
    if not osp.isfile(seg_model_path):
        raise FileNotFoundError('Segmentation checkpoint not found: {}'.format(seg_model_path))

    split = base_train.get_cfg(config, 'validation.segmentation.mode', 'val')
    save_cfg = get_prediction_save_cfg(config, split)
    _, loader, image_root, label_root, has_labels = build_seg_loader(
        config,
        split,
        image_root=args.image_root,
        label_root=args.label_root,
    )

    net = BiSeNet(
        n_classes=base_train.get_cfg(config, 'model.n_classes', 9),
        resnet18_path=base_train.cfg_path(config, 'model.resnet18_path'),
    ).cuda()
    net.load_state_dict(torch.load(seg_model_path, map_location=base_train.get_cfg(config, 'cuda.map_location', 'cuda:0')))

    metrics = evaluate_seg(net, config, loader, has_labels=has_labels, save_cfg=save_cfg)

    print('Segmentation model: {}'.format(seg_model_path))
    print('Evaluation split: {}'.format(split))
    print('Image root: {}'.format(image_root))
    print('Label root: {}'.format(label_root if has_labels else 'None'))
    if save_cfg['save_pred']:
        print('Prediction results saved to: {}'.format(save_cfg['pred_dir']))
    print('')
    if has_labels:
        print('Segmentation metrics:')
        print('loss: {:.6f}'.format(metrics['loss']))
        print('main_loss: {:.6f}'.format(metrics['main_loss']))
        print('aux_loss: {:.6f}'.format(metrics['aux_loss']))
        print('mIoU: {:.6f}'.format(metrics['miou']))
    else:
        print('No labels found. Metrics were skipped and only predictions were generated.')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate segmentation model with pytorch')
    parser.add_argument('--config', '-C', type=str, default='configs/segmentation_msrs.yaml')
    parser.add_argument('--model_name', '-M', type=str, default=None)
    parser.add_argument('--gpu', '-G', type=int, default=None)
    parser.add_argument('--batch_size', '-B', type=int, default=None)
    parser.add_argument('--num_workers', '-j', type=int, default=None)
    parser.add_argument('--split', type=str, choices=['train', 'val', 'test'], default=None)
    parser.add_argument('--segmentation_model_path', '-S', type=str, default=None)
    parser.add_argument('--image_root', type=str, default=None)
    parser.add_argument('--label_root', type=str, default=None)
    parser.add_argument('--use_last', action='store_true', help='Evaluate the *_last.pth checkpoint')
    parser.add_argument('--save_pred', dest='save_pred', action='store_true', help='Save segmentation predictions')
    parser.add_argument('--no_save_pred', dest='save_pred', action='store_false', help='Do not save segmentation predictions')
    parser.add_argument('--pred_dir', type=str, default=None, help='Directory for saved segmentation predictions')
    parser.add_argument('--save_gray', dest='save_gray', action='store_true', help='Save grayscale class-id masks')
    parser.add_argument('--no_save_gray', dest='save_gray', action='store_false', help='Do not save grayscale class-id masks')
    parser.add_argument('--save_color', dest='save_color', action='store_true', help='Save colorized segmentation masks')
    parser.add_argument('--no_save_color', dest='save_color', action='store_false', help='Do not save colorized segmentation masks')
    parser.add_argument('--save_overlay', dest='save_overlay', action='store_true', help='Save segmentation overlays')
    parser.add_argument('--no_save_overlay', dest='save_overlay', action='store_false', help='Do not save segmentation overlays')
    parser.add_argument('--overlay_alpha', type=float, default=None, help='Overlay color alpha in [0, 1]')
    parser.set_defaults(
        save_pred=None,
        save_gray=None,
        save_color=None,
        save_overlay=None,
    )
    args = parser.parse_args()

    config = base_train.load_config(args.config)
    config = apply_cli_overrides(config, args)
    base_train.setup_runtime(config)
    print(
        '| testing segmentation model for {} on GPU #{} with pytorch'.format(
            base_train.get_cfg(config, 'model.method', 'Fusion'),
            base_train.get_cfg(config, 'cuda.gpu', 0),
        )
    )
    main(config, args)
