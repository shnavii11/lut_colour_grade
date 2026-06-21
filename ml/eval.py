"""Quantitative evaluation on the FiveK validation split.

Reports ΔE CIEDE2000, PSNR, and SSIM — the three numbers we cite in the README
ablation table.

Usage:
    python -m ml.eval --config ml/configs/baseline.yaml --ckpt ml/checkpoints/last.ckpt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import yaml
from skimage.color import deltaE_ciede2000, rgb2lab
from skimage.metrics import peak_signal_noise_ratio, structural_similarity
from torch.utils.data import DataLoader

from ml.data.fivek import FiveKTriplet
from ml.lit_module import LitLutPredictor


def _to_uint8(t: torch.Tensor) -> np.ndarray:
    return (t.clamp(0, 1).cpu().numpy().transpose(0, 2, 3, 1) * 255).astype(np.uint8)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text())

    module = LitLutPredictor.load_from_checkpoint(args.ckpt, config=config, map_location=args.device)
    module.eval().to(args.device)

    d = config["data"]
    val_ds = FiveKTriplet(d["root"], split="val", crop_size=d["crop_size"],
                          train_fraction=d["train_fraction"], seed=d["seed"])
    loader = DataLoader(val_ds, batch_size=8, shuffle=False, num_workers=d["num_workers"])

    delta_es: list[float] = []
    psnrs: list[float] = []
    ssims: list[float] = []

    for batch in loader:
        source = batch["source"].to(args.device)
        reference = batch["reference"].to(args.device)
        target = batch["target"].to(args.device)

        graded, _ = module(source, reference)
        graded_np = _to_uint8(graded)
        target_np = _to_uint8(target)

        for g, t in zip(graded_np, target_np, strict=True):
            g_lab = rgb2lab(g)
            t_lab = rgb2lab(t)
            delta_es.append(float(deltaE_ciede2000(g_lab, t_lab).mean()))
            psnrs.append(float(peak_signal_noise_ratio(t, g, data_range=255)))
            ssims.append(float(structural_similarity(t, g, channel_axis=2, data_range=255)))

    print(f"samples       : {len(delta_es)}")
    print(f"ΔE CIEDE2000  : {np.mean(delta_es):.3f}  (target < 5)")
    print(f"PSNR (dB)     : {np.mean(psnrs):.3f}    (target > 25)")
    print(f"SSIM          : {np.mean(ssims):.4f}   (target > 0.9)")


if __name__ == "__main__":
    main()
