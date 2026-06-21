"""End-to-end smoke tests for the FastAPI endpoints."""

from __future__ import annotations

import base64
import io

import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from backend.lut.cube_io import read_cube
from backend.lut.derive import LUT_SIZE
from backend.main import app


def _png_bytes(rgb_mean: tuple[int, int, int], seed: int) -> bytes:
    rng = np.random.default_rng(seed)
    arr = (rng.normal(loc=rgb_mean, scale=20, size=(96, 96, 3))
           .clip(0, 255).astype(np.uint8))
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def test_healthz():
    with TestClient(app) as client:
        r = client.get("/healthz")
    assert r.status_code == 200
    assert r.json()["status"] == "ok"


def test_grade_classical_returns_preview_and_atlas():
    source = _png_bytes((80, 90, 180), seed=0)
    reference = _png_bytes((200, 140, 80), seed=1)

    with TestClient(app) as client:
        r = client.post(
            "/grade/classical",
            files={"source": ("s.png", source, "image/png"),
                   "reference": ("r.png", reference, "image/png")},
            data={"title": "smoke_test"},
        )
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["title"] == "smoke_test"
    assert body["lut_size"] == LUT_SIZE

    preview = Image.open(io.BytesIO(base64.b64decode(body["graded_png_b64"])))
    assert preview.size == (96, 96)

    atlas = Image.open(io.BytesIO(base64.b64decode(body["lut_atlas_png_b64"])))
    assert atlas.size == (LUT_SIZE, LUT_SIZE * LUT_SIZE)


def test_grade_classical_lut_returns_valid_cube():
    source = _png_bytes((80, 90, 180), seed=2)
    reference = _png_bytes((200, 140, 80), seed=3)

    with TestClient(app) as client:
        r = client.post(
            "/grade/classical-lut",
            files={"source": ("s.png", source, "image/png"),
                   "reference": ("r.png", reference, "image/png")},
            data={"title": "smoke_lut"},
        )
    assert r.status_code == 200, r.text
    assert r.headers["content-disposition"].endswith('smoke_lut.cube"')

    parsed, size, title = read_cube(r.text)
    assert size == LUT_SIZE
    assert title == "smoke_lut"
    assert parsed.shape == (LUT_SIZE**3, 3)
    assert parsed.min() >= 0.0 and parsed.max() <= 1.0
