"""Pack a flat 3D LUT into a 2D atlas the WebGL shader can sample.

Vertical layout per implementation1.md §4.2: width = ``size``, height = ``size**2``.
Each blue slice is a ``size x size`` (G rows × R cols) tile stacked top-to-bottom.

Atlas pixel ``(row, col) = (b*size + g, r)`` holds the LUT value at ``(r, g, b)``.
"""

from __future__ import annotations

import numpy as np


def lut_to_atlas(lut_rgb_uint8: np.ndarray, size: int) -> np.ndarray:
    """Pack a (size^3, 3) uint8 LUT into a (size^2, size, 3) uint8 atlas."""
    if lut_rgb_uint8.shape != (size**3, 3):
        raise ValueError(f"LUT shape {lut_rgb_uint8.shape}, expected ({size**3}, 3)")
    # The identity grid stores values with R varying fastest, then G, then B,
    # so reshape gives a volume indexed [B, G, R, channel].
    volume = lut_rgb_uint8.reshape(size, size, size, 3)
    # Stack B-slices vertically. Each slice is a (G rows × R cols) tile.
    return volume.reshape(size * size, size, 3)
