"""用途：用合成图像和随机权重检查 CUDA 推理、RGB 输出和指标文件。
用法：在仓库根目录执行 python scripts/smoke_test.py
"""

import json
import math
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image
import torch


ROOT = Path(__file__).resolve().parents[1]
METRICS = {"EN", "SD", "SF", "MI", "SCD", "VIFF", "Qabf", "SSIM"}


def main():
    if not torch.cuda.is_available():
        raise SystemExit("A CUDA GPU is required for this smoke test.")

    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    with TemporaryDirectory(prefix="hftnet-smoke-") as directory:
        work = Path(directory)
        rng = np.random.default_rng(3407)
        for modality, shape in (("ir", (128, 128)), ("vi", (128, 128, 3))):
            (work / modality).mkdir()
            pixels = rng.integers(0, 256, size=shape, dtype=np.uint8)
            Image.fromarray(pixels).save(work / modality / "pair.png")

        # Run from the source root so the model imports do not rely on PYTHONPATH.
        weights = work / "smoke.pth"
        subprocess.run(
            [sys.executable, "-c",
             "import sys, torch; from models.new_fusenetD_V4 import FusionNet; "
             "torch.manual_seed(3407); torch.save(FusionNet().state_dict(), sys.argv[1])",
             str(weights)],
            cwd=ROOT, env=env, check=True,
        )
        subprocess.run(
            [sys.executable, str(ROOT / "test.py"), "--model_path", str(weights),
             "--test_ir_path", "ir", "--test_vi_path", "vi",
             "--num-workers", "0", "--session_name", "smoke"],
            cwd=work, env=env, check=True,
        )
        output = work / "test_results" / "smoke"
        with Image.open(output / "pair.png") as image:
            if image.mode != "RGB" or image.size != (128, 128):
                raise RuntimeError("Unexpected fusion image format or size.")
            image.load()
        report = json.loads((output / "average_metrics.json").read_text(encoding="utf-8"))
        scores = report["average_metrics"]
        if (report["total_images"] != 1 or set(scores) != METRICS
                or not all(math.isfinite(value) for value in scores.values())):
            raise RuntimeError("Unexpected fusion metric report.")
    print("HFT-Net smoke test passed.")


if __name__ == "__main__":
    main()
