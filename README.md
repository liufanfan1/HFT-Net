# Heterogeneous Modal Representation and Multi-Domain Interaction for Infrared-Visible Image Fusion

PyTorch implementation of **HFT-Net** for registered infrared and visible image pairs. HFT-Net combines a three-stage heterogeneous dual-branch encoder, stage-wise cross-modal interaction and selection, transformer-based fusion with frequency-domain processing, and global/local reconstruction.

## Repository layout

- `models/new_fusenetD_V4.py`: HFT-Net (`FusionNet`), retaining its original internal module name.
- `models/Encoder/`, `models/Decoder/`: encoder, interaction, transformer, and reconstruction modules.
- `data/`, `utils/`: paired-image loading, training losses, and fusion metrics.
- `train.py`, `test.py`: training and inference entry points.
- [Architecture](docs/new_fusenetD_V4_architecture.md): mapping of the main network stages.

## Environment

The reference environment uses Python 3.8, PyTorch 2.0.0, torchvision 0.15.1, and CUDA 11.7. Install the matching CUDA builds of PyTorch and torchvision for your machine, then run `python -m pip install -r requirements.txt`. Both entry points require a CUDA GPU. W&B is disabled unless `--wandb` is passed during training.

## Data and checkpoint

Prepare spatially registered IR and VIS images in separate directories. Each pair must share a filename stem (e.g., `ir/00001.png` and `vi/00001.png`); unmatched and duplicate stems are rejected. The released pipeline retains the original preprocessing, resizing both images to 128 × 128.

Datasets and checkpoints are not bundled. Pass a compatible checkpoint through `--model_path`; the example path below is a placeholder. Loading is strict: checkpoints for different decoder variants must be run with their corresponding code. The exact checkpoint behind the reported paper results has not been confirmed for this release candidate.

```text
datasets/MSRS/
  train/{ir,vi}/
  test/{ir,vi}/
```

## Inference and evaluation

```bash
python test.py \
  --model_path weights/hftnet.pth \
  --test_ir_path datasets/MSRS/test/ir \
  --test_vi_path datasets/MSRS/test/vi \
  --session_name msrs
```

The script writes RGB PNGs and `average_metrics.json` to `test_results/msrs/`. It retains the original HitFusion evaluator: **EN, SD, SF, MI, SCD, VIFF, Qabf, SSIM**. The inputs are the model's fused luminance, visible luminance, and grayscale IR, scaled by 255 before RGB reconstruction; metrics are not recalculated from the saved PNGs. This is not the IVIF_ZOO metric protocol.

## Training

```bash
python train.py \
  --train-ir datasets/MSRS/train/ir \
  --train-vi datasets/MSRS/train/vi
```

This entry point is based on the original `train_simple.py` workflow. `--epochs` and `--batch-size` override its defaults (70 and 10), and `--no-amp` selects full precision. Checkpoints are written to `model/<session>/`.

The release version registers decoder convolutions and the final batch normalization before the first forward pass so the optimizer and strict checkpoint loader can see them. This preserves the current forward topology, but can change training results relative to the historical code that created these parameters dynamically.

## Smoke test

```bash
python scripts/smoke_test.py
```

This CUDA check creates a synthetic IR/VIS pair and a randomly initialized checkpoint in a temporary directory, then checks that inference produces an RGB PNG and all eight finite metrics. It needs no downloaded data or weights and does not reproduce the paper's results.

See the [release checklist](docs/release_checklist.md) before publishing.
