"""Round-trip + structural tests for the LUT pipeline."""

from __future__ import annotations

import numpy as np

from backend.lut.atlas import lut_to_atlas
from backend.lut.cube_io import read_cube, write_cube
from backend.lut.derive import LUT_SIZE, derive_lut, identity_grid


def test_identity_grid_layout():
    grid = identity_grid(LUT_SIZE)
    assert grid.shape == (LUT_SIZE**3, 3)
    # First sample is (0, 0, 0); last is (255, 255, 255); R varies fastest.
    assert tuple(grid[0]) == (0, 0, 0)
    assert tuple(grid[-1]) == (255, 255, 255)
    # Two consecutive entries differ only in R.
    assert grid[1, 0] != grid[0, 0]
    assert grid[1, 1] == grid[0, 1]
    assert grid[1, 2] == grid[0, 2]


def test_identity_lut_roundtrip_through_cube_io():
    lut = derive_lut(lambda x: x, size=LUT_SIZE)  # identity transform
    text = write_cube(lut, size=LUT_SIZE, title="identity")
    parsed, size, title = read_cube(text)
    assert size == LUT_SIZE
    assert title == "identity"
    # The float roundtrip introduces 1/255 quantisation; verify within 1 step.
    diff = np.abs(parsed * 255.0 - lut.astype(np.float32))
    assert diff.max() < 1.5


def test_atlas_layout_matches_lut_value():
    lut = derive_lut(lambda x: x, size=LUT_SIZE)
    atlas = lut_to_atlas(lut, size=LUT_SIZE)
    assert atlas.shape == (LUT_SIZE * LUT_SIZE, LUT_SIZE, 3)

    # Pick a random (r, g, b) and verify atlas[b*S + g, r] == LUT(r, g, b).
    rng = np.random.default_rng(0)
    for _ in range(20):
        r, g, b = (int(rng.integers(0, LUT_SIZE)) for _ in range(3))
        expected = lut[b * LUT_SIZE * LUT_SIZE + g * LUT_SIZE + r]
        assert np.array_equal(atlas[b * LUT_SIZE + g, r], expected)
