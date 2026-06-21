"""Training losses.

L1 + VGG-perceptual on the graded image, plus a 3D total-variation smoothness
penalty on the predicted LUT volume (keeps the LUT from getting noisy as in
the Zeng paper).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import VGG16_Weights, vgg16


class VGGPerceptualLoss(nn.Module):
    """L1 between feature maps of VGG16 at relu2_2 / relu3_3 / relu4_3."""

    def __init__(self):
        super().__init__()
        vgg = vgg16(weights=VGG16_Weights.IMAGENET1K_V1).features
        slices: dict[str, int] = {"relu2_2": 9, "relu3_3": 16, "relu4_3": 23}

        modules = nn.ModuleDict()
        start = 0
        for name, end in slices.items():
            modules[name] = nn.Sequential(*[vgg[i] for i in range(start, end)])
            start = end
        self.slices = modules

        for p in self.parameters():
            p.requires_grad = False

        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1))

    def _normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = self._normalize(pred)
        target = self._normalize(target)
        loss = pred.new_zeros(())
        for slc in self.slices.values():
            pred = slc(pred)
            target = slc(target)
            loss = loss + F.l1_loss(pred, target)
        return loss


def lut_tv_loss(lut: torch.Tensor) -> torch.Tensor:
    """Total variation on a 3D LUT volume (N, 3, D, H, W) — penalises rough LUTs."""
    dz = lut[..., 1:, :, :] - lut[..., :-1, :, :]
    dy = lut[..., :, 1:, :] - lut[..., :, :-1, :]
    dx = lut[..., :, :, 1:] - lut[..., :, :, :-1]
    return (dx.pow(2).mean() + dy.pow(2).mean() + dz.pow(2).mean()) / 3.0


class GradeLoss(nn.Module):
    """Total training loss: ``L1 + λ_perc · perceptual + λ_tv · TV``."""

    def __init__(self, lambda_perc: float = 0.1, lambda_tv: float = 1e-4):
        super().__init__()
        self.lambda_perc = lambda_perc
        self.lambda_tv = lambda_tv
        self.perceptual = VGGPerceptualLoss()

    def forward(
        self,
        graded: torch.Tensor,
        target: torch.Tensor,
        lut: torch.Tensor,
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        l1 = F.l1_loss(graded, target)
        perc = self.perceptual(graded, target)
        tv = lut_tv_loss(lut)
        total = l1 + self.lambda_perc * perc + self.lambda_tv * tv
        return total, {"l1": l1.detach(), "perceptual": perc.detach(), "tv": tv.detach()}
