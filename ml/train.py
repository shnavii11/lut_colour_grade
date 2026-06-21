"""Train the reference-conditioned 3D-LUT predictor on FiveK.

Usage:
    python -m ml.train --config ml/configs/baseline.yaml

Tested on Colab T4 / Kaggle T4 / single A100. CPU training is technically
possible but slow enough to not be worth doing — borrow a GPU.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pytorch_lightning as pl
import torch
import yaml
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint

from ml.lit_module import LitLutPredictor, build_dataloaders


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--resume", type=str, default=None, help="path to .ckpt to resume from")
    return p.parse_args()


def pick_accelerator_precision(accel_cfg: str, precision_cfg) -> tuple[str, str | int]:
    """Resolve 'auto' to the best available device + a compatible precision."""
    if accel_cfg != "auto":
        return accel_cfg, precision_cfg if precision_cfg != "auto" else "32-true"

    if torch.cuda.is_available():
        accel = "gpu"
        precision: str | int = "16-mixed"
    elif torch.backends.mps.is_available():
        accel = "mps"
        precision = "32-true"  # MPS does not support 16-mixed in PL yet.
    else:
        accel = "cpu"
        precision = "32-true"

    if precision_cfg != "auto":
        precision = precision_cfg
    return accel, precision


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text())

    pl.seed_everything(config["data"].get("seed", 0), workers=True)

    train_loader, val_loader = build_dataloaders(config)
    module = LitLutPredictor(config)

    ckpt_dir = Path(config["trainer"]["default_root_dir"])
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = ModelCheckpoint(
        dirpath=ckpt_dir,
        filename="lut_predictor-{epoch:03d}-{val/loss:.4f}",
        monitor="val/loss",
        mode="min",
        save_top_k=3,
        save_last=True,
    )

    accel, precision = pick_accelerator_precision(
        config["trainer"].get("accelerator", "auto"),
        config["trainer"].get("precision", "auto"),
    )
    print(f"[train] accelerator={accel} precision={precision}")

    trainer = pl.Trainer(
        max_epochs=config["trainer"]["max_epochs"],
        accelerator=accel,
        precision=precision,
        log_every_n_steps=config["trainer"]["log_every_n_steps"],
        default_root_dir=str(ckpt_dir),
        callbacks=[checkpoint, LearningRateMonitor(logging_interval="epoch")],
    )
    trainer.fit(module, train_loader, val_loader, ckpt_path=args.resume)


if __name__ == "__main__":
    main()
