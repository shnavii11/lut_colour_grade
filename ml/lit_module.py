"""PyTorch Lightning module wrapping the LUT predictor + losses."""

from __future__ import annotations

import pytorch_lightning as pl
import torch
from torch.utils.data import DataLoader

from ml.data.fivek import FiveKTriplet
from ml.losses import GradeLoss
from ml.models.lut_predictor import LutPredictor


class LitLutPredictor(pl.LightningModule):
    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters({"config": config})
        self.config = config

        self.model = LutPredictor(**config["model"])
        self.criterion = GradeLoss(**config["loss"])

    def forward(self, source: torch.Tensor, reference: torch.Tensor):
        return self.model(source, reference)

    def _step(self, batch: dict, stage: str) -> torch.Tensor:
        source = batch["source"]
        reference = batch["reference"]
        target = batch["target"]

        graded, lut = self.model(source, reference)
        loss, parts = self.criterion(graded, target, lut)

        self.log(f"{stage}/loss", loss, prog_bar=True, on_step=stage == "train", on_epoch=True)
        for k, v in parts.items():
            self.log(f"{stage}/{k}", v, on_step=False, on_epoch=True)
        return loss

    def training_step(self, batch: dict, _idx: int) -> torch.Tensor:
        return self._step(batch, "train")

    def validation_step(self, batch: dict, _idx: int) -> torch.Tensor:
        return self._step(batch, "val")

    def configure_optimizers(self):
        return torch.optim.Adam(
            self.parameters(),
            lr=self.config["optim"]["lr"],
            weight_decay=self.config["optim"]["weight_decay"],
        )


def build_dataloaders(config: dict) -> tuple[DataLoader, DataLoader]:
    d = config["data"]
    train_ds = FiveKTriplet(d["root"], split="train", crop_size=d["crop_size"],
                            train_fraction=d["train_fraction"], seed=d["seed"])
    val_ds = FiveKTriplet(d["root"], split="val", crop_size=d["crop_size"],
                          train_fraction=d["train_fraction"], seed=d["seed"])
    common = {"batch_size": d["batch_size"], "num_workers": d["num_workers"], "pin_memory": True}
    return (
        DataLoader(train_ds, shuffle=True, drop_last=True, **common),
        DataLoader(val_ds, shuffle=False, **common),
    )
