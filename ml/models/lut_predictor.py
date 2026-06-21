"""Reference-conditioned 3D LUT predictor.

Architecture (Zeng et al. 2020 + our reference branch):

    source ─→ ResNet-18 ─→ src_feat (512) ┐
                                          ├→ MLP → blending weights w ∈ ℝᴺ
    reference ─→ ResNet-18 ─→ ref_feat ───┘

    LUT_pred = Σᵢ wᵢ · basis_LUTᵢ                            (N learnable basis LUTs)
    graded   = trilinear-sample(LUT_pred, source_pixels)     (differentiable)

The basis LUTs are initialised to identity so that ``w = [1/N, …, 1/N]`` yields
the no-op grade — a numerically tame starting point for SGD.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .reference_encoder import ReferenceEncoder

LUT_SIZE = 33


def _identity_basis(num_basis: int, size: int) -> torch.Tensor:
    """Return an (N, 3, size, size, size) tensor where every basis LUT is identity.

    Layout matches what ``F.grid_sample`` expects: channel-first, then (D=B, H=G, W=R).
    """
    coords = torch.linspace(0.0, 1.0, size)
    bb, gg, rr = torch.meshgrid(coords, coords, coords, indexing="ij")
    identity = torch.stack([rr, gg, bb], dim=0)  # (3, size, size, size)
    return identity.unsqueeze(0).expand(num_basis, -1, -1, -1, -1).clone()


def apply_lut(lut: torch.Tensor, image: torch.Tensor) -> torch.Tensor:
    """Differentiable trilinear sample of a 3D LUT volume at every image pixel.

    Args:
        lut:   (N, 3, size, size, size). Volume axes are (D=B, H=G, W=R).
        image: (N, 3, H, W), values in [0, 1].

    Returns:
        (N, 3, H, W) — the graded image.
    """
    rgb = image.permute(0, 2, 3, 1)  # (N, H, W, 3)
    grid = (rgb * 2.0 - 1.0).unsqueeze(1)  # (N, 1, H, W, 3) — (x=R, y=G, z=B)
    graded = F.grid_sample(
        lut, grid, mode="bilinear", padding_mode="border", align_corners=True
    )
    return graded.squeeze(2)


class LutPredictor(nn.Module):
    """Reference-conditioned 3D LUT predictor."""

    def __init__(
        self,
        num_basis: int = 3,
        lut_size: int = LUT_SIZE,
        feature_dim: int = 512,
        shared_encoder: bool = True,
    ):
        super().__init__()
        self.num_basis = num_basis
        self.lut_size = lut_size

        self.encoder = ReferenceEncoder(feature_dim=feature_dim, shared=shared_encoder)
        self.weight_head = nn.Sequential(
            nn.Linear(feature_dim * 2, 256),
            nn.ReLU(inplace=True),
            nn.Linear(256, num_basis),
        )

        self.basis_luts = nn.Parameter(_identity_basis(num_basis, lut_size))

    def predict_lut(self, source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        feats = self.encoder(source, reference)         # (N, 2*feature_dim)
        weights = self.weight_head(feats)               # (N, num_basis)
        weights = weights.view(-1, self.num_basis, 1, 1, 1, 1)
        # Σᵢ wᵢ · basis_LUTᵢ, broadcasting weights over (channels, D, H, W).
        return (weights * self.basis_luts.unsqueeze(0)).sum(dim=1)

    def forward(self, source: torch.Tensor, reference: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        lut = self.predict_lut(source, reference)
        graded = apply_lut(lut, source)
        return graded, lut
