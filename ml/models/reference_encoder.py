"""Reference encoder — ResNet-18 backbone.

The encoder is shared between source and reference branches by default (this
matches Zeng et al. and keeps the parameter count small). Two separate copies
are also supported via ``shared=False`` for ablation.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision.models import ResNet18_Weights, resnet18


def _make_resnet18(feature_dim: int) -> nn.Module:
    backbone = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1)
    backbone.fc = nn.Linear(backbone.fc.in_features, feature_dim)
    return backbone


class ReferenceEncoder(nn.Module):
    """Maps a 3×H×W image to a fixed-length feature vector."""

    def __init__(self, feature_dim: int = 512, shared: bool = True):
        super().__init__()
        self.shared = shared
        self.source_branch = _make_resnet18(feature_dim)
        self.reference_branch = self.source_branch if shared else _make_resnet18(feature_dim)

    def encode_source(self, x: torch.Tensor) -> torch.Tensor:
        return self.source_branch(x)

    def encode_reference(self, x: torch.Tensor) -> torch.Tensor:
        return self.reference_branch(x)

    def forward(self, source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """Concatenated source+reference embedding."""
        return torch.cat([self.encode_source(source), self.encode_reference(reference)], dim=1)
