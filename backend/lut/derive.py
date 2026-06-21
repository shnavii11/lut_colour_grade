"""Derive a 3D LUT from a pixel-domain colour transform.

A LUT is just the transform sampled on a uniform RGB grid. We build the 33^3
identity grid, push it through the transform, and that's the LUT volume.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

LUT_SIZE = 33

PixelTransform = Callable[[np.ndarray], np.ndarray]
"""A function uint8 (N,3) RGB → uint8 (N,3) RGB."""


def identity_grid(size: int = LUT_SIZE) -> np.ndarray:
    """Return the size^3 x 3 identity LUT grid as uint8 RGB.

    Index order matches the Adobe Cube spec: R fastest, then G, then B.
    """
    coords = np.linspace(0, 255, size, dtype=np.float32)
    # meshgrid(B, G, R) with indexing="ij" so that flattening yields
    # B outermost, G middle, R innermost — i.e. R varies fastest, which is
    # exactly what the .cube spec wants.
    bb, gg, rr = np.meshgrid(coords, coords, coords, indexing="ij")
    grid = np.stack([rr, gg, bb], axis=-1).reshape(-1, 3)
    return np.round(grid).astype(np.uint8)


def derive_lut(transform: PixelTransform, size: int = LUT_SIZE) -> np.ndarray:
    """Apply ``transform`` to the identity grid; return a size^3 x 3 uint8 LUT."""
    grid = identity_grid(size)
    out = transform(grid)
    if out.shape != grid.shape:
        raise ValueError(f"Transform returned shape {out.shape}, expected {grid.shape}")
    return out.astype(np.uint8)
