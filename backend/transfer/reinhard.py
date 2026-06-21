"""Reinhard et al. 2001 colour transfer in LAB space.

The classical baseline used in Phase 1a/b. Operates as a *function on pixels*,
which lets us reuse it to bake a 3D LUT (see `backend/lut/derive.py`): we feed
in a 33^3 identity grid and the same function produces the LUT volume.
"""

from __future__ import annotations

import cv2
import numpy as np

LabStats = tuple[np.ndarray, np.ndarray]  # (mean[3], std[3]) over a LAB image


def _lab_stats(image_lab: np.ndarray) -> LabStats:
    flat = image_lab.reshape(-1, 3).astype(np.float32)
    mean = flat.mean(axis=0)
    std = flat.std(axis=0)
    # Guard against degenerate channels (a flat image has std=0 and would NaN the divide).
    std = np.where(std < 1e-6, 1.0, std)
    return mean, std


def compute_reference_stats(reference_rgb: np.ndarray) -> LabStats:
    """Compute the LAB mean/std of a reference image. Cached and reused per request."""
    ref_lab = cv2.cvtColor(reference_rgb, cv2.COLOR_RGB2LAB)
    return _lab_stats(ref_lab)


def apply_reinhard(
    source_rgb: np.ndarray,
    ref_stats: LabStats,
    src_stats: LabStats | None = None,
) -> np.ndarray:
    """Apply Reinhard transfer to ``source_rgb`` using cached reference stats.

    Args:
        source_rgb: uint8 HxWx3 RGB image (or a flat Nx3 grid for LUT derivation).
        ref_stats: (mean, std) of the reference image in LAB.
        src_stats: optional cached (mean, std) of the source. When None they are
            computed from ``source_rgb`` — this is what you want for normal image
            grading. For LUT derivation, you must pass the stats of the *real*
            source image; the identity grid has the wrong statistics.

    Returns:
        uint8 array of the same shape as the input, RGB.
    """
    src_lab = cv2.cvtColor(source_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    if src_stats is None:
        src_mean, src_std = _lab_stats(src_lab.astype(np.uint8))
    else:
        src_mean, src_std = src_stats

    ref_mean, ref_std = ref_stats

    # (src - mean_src) * (std_ref / std_src) + mean_ref, per channel.
    scale = ref_std / src_std
    transferred = (src_lab - src_mean) * scale + ref_mean
    transferred = np.clip(transferred, 0.0, 255.0).astype(np.uint8)

    return cv2.cvtColor(transferred, cv2.COLOR_LAB2RGB)
