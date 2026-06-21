"""Reinhard transfer sanity tests."""

from __future__ import annotations

import numpy as np

from backend.transfer.reinhard import apply_reinhard, compute_reference_stats


def _solid(rgb: tuple[int, int, int], size: int = 64) -> np.ndarray:
    img = np.zeros((size, size, 3), dtype=np.uint8)
    img[..., 0] = rgb[0]
    img[..., 1] = rgb[1]
    img[..., 2] = rgb[2]
    return img


def test_reinhard_pushes_source_mean_toward_reference():
    # Cool/blue source vs warm/orange reference. After Reinhard, the source mean
    # should sit closer to the reference mean than the original source mean did.
    rng = np.random.default_rng(0)
    source = (rng.normal(loc=[80, 90, 180], scale=20, size=(128, 128, 3))
              .clip(0, 255).astype(np.uint8))
    reference = (rng.normal(loc=[200, 140, 80], scale=20, size=(128, 128, 3))
                 .clip(0, 255).astype(np.uint8))
    ref_stats = compute_reference_stats(reference)

    graded = apply_reinhard(source, ref_stats)
    src_mean = source.reshape(-1, 3).mean(0)
    ref_mean = reference.reshape(-1, 3).mean(0)
    graded_mean = graded.reshape(-1, 3).mean(0)

    src_distance = np.linalg.norm(src_mean - ref_mean)
    graded_distance = np.linalg.norm(graded_mean - ref_mean)
    assert graded_distance < src_distance * 0.5, (src_distance, graded_distance)


def test_reinhard_preserves_shape_and_dtype():
    source = _solid((128, 128, 128))
    reference = _solid((200, 50, 50))
    graded = apply_reinhard(source, compute_reference_stats(reference))
    assert graded.shape == source.shape
    assert graded.dtype == np.uint8
