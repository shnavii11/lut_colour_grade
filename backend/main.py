"""FastAPI entry point for lut_colour_grade.

Endpoints:
    POST /grade/classical      Reinhard graded preview + LUT atlas (JSON)
    POST /grade/classical-lut  Downloadable .cube file
    GET  /healthz              Liveness probe
"""

from __future__ import annotations

import base64
import io
import logging
from typing import Annotated

import cv2
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, Response
from PIL import Image

from backend.lut.atlas import lut_to_atlas
from backend.lut.cube_io import write_cube
from backend.lut.derive import LUT_SIZE, derive_lut
from backend.transfer.reinhard import apply_reinhard, compute_reference_stats

logger = logging.getLogger("lut_colour_grade")
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s — %(message)s")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB per image
MAX_PREVIEW_DIM = 1600  # downsize large uploads for snappier round-trips

app = FastAPI(
    title="lut_colour_grade",
    description="Reference-conditioned 3D LUT colour grading.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


# --- helpers ------------------------------------------------------------------


async def _read_image(upload: UploadFile, *, label: str) -> np.ndarray:
    """Decode an upload to a uint8 HxWx3 RGB array, with size limits."""
    data = await upload.read()
    if not data:
        raise HTTPException(400, f"{label} upload is empty")
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(413, f"{label} exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit")

    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception as exc:  # noqa: BLE001 — PIL raises a zoo of types
        raise HTTPException(400, f"{label}: could not decode image ({exc})") from exc

    img = img.convert("RGB")
    if max(img.size) > MAX_PREVIEW_DIM:
        img.thumbnail((MAX_PREVIEW_DIM, MAX_PREVIEW_DIM), Image.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def _encode_png_b64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG", optimize=False)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _slugify(name: str) -> str:
    safe = "".join(c if c.isalnum() or c in ("-", "_") else "_" for c in name.strip())
    return safe[:48] or "lut_colour_grade"


def _classical_lut(source_rgb: np.ndarray, reference_rgb: np.ndarray) -> np.ndarray:
    """Build a 33^3 LUT that bakes the Reinhard transfer from source→reference."""
    ref_stats = compute_reference_stats(reference_rgb)
    # We compute the stats from the *real* source image — the identity grid is
    # uniform and has the wrong statistics to drive the transform.
    src_lab_stats = compute_reference_stats(source_rgb)

    def transform(pixels: np.ndarray) -> np.ndarray:
        # apply_reinhard expects an HxWx3 image. Reshape Nx3 → 1xNx3 and back.
        as_image = pixels.reshape(1, -1, 3)
        graded = apply_reinhard(as_image, ref_stats, src_stats=src_lab_stats)
        return graded.reshape(-1, 3)

    return derive_lut(transform, size=LUT_SIZE)


def _apply_lut_to_image(lut_uint8: np.ndarray, image_rgb: np.ndarray, size: int) -> np.ndarray:
    """Apply a 33^3 LUT to an HxWx3 image with trilinear interpolation on CPU.

    We use this for the backend-rendered preview so the PNG the user sees is
    exactly the LUT applied to their source — not the raw Reinhard output.
    Using the LUT here also catches LUT-derivation bugs early: if it doesn't
    match, the WebGL preview will be off too.
    """
    h, w, _ = image_rgb.shape
    coords = image_rgb.astype(np.float32) / 255.0 * (size - 1)

    floor = np.floor(coords).astype(np.int32)
    ceil = np.clip(floor + 1, 0, size - 1)
    frac = coords - floor.astype(np.float32)

    volume = lut_uint8.reshape(size, size, size, 3).astype(np.float32)  # [B, G, R, c]

    r0, g0, b0 = floor[..., 0], floor[..., 1], floor[..., 2]
    r1, g1, b1 = ceil[..., 0], ceil[..., 1], ceil[..., 2]
    fr, fg, fb = frac[..., 0:1], frac[..., 1:2], frac[..., 2:3]

    c000 = volume[b0, g0, r0]
    c001 = volume[b0, g0, r1]
    c010 = volume[b0, g1, r0]
    c011 = volume[b0, g1, r1]
    c100 = volume[b1, g0, r0]
    c101 = volume[b1, g0, r1]
    c110 = volume[b1, g1, r0]
    c111 = volume[b1, g1, r1]

    c00 = c000 * (1 - fr) + c001 * fr
    c01 = c010 * (1 - fr) + c011 * fr
    c10 = c100 * (1 - fr) + c101 * fr
    c11 = c110 * (1 - fr) + c111 * fr

    c0 = c00 * (1 - fg) + c01 * fg
    c1 = c10 * (1 - fg) + c11 * fg

    out = c0 * (1 - fb) + c1 * fb
    return np.clip(out, 0, 255).astype(np.uint8).reshape(h, w, 3)


# --- routes -------------------------------------------------------------------


@app.get("/healthz")
def healthz() -> dict[str, str]:
    return {"status": "ok", "version": app.version}


@app.post("/grade/classical")
async def grade_classical(
    source: Annotated[UploadFile, File()],
    reference: Annotated[UploadFile, File()],
    title: Annotated[str, Form()] = "lut_colour_grade",
) -> JSONResponse:
    """Reinhard-grade ``source`` to match ``reference``; return preview + LUT atlas."""
    source_rgb = await _read_image(source, label="source")
    reference_rgb = await _read_image(reference, label="reference")

    lut = _classical_lut(source_rgb, reference_rgb)
    graded = _apply_lut_to_image(lut, source_rgb, size=LUT_SIZE)
    atlas = lut_to_atlas(lut, size=LUT_SIZE)

    logger.info(
        "classical grade: source=%sx%s reference=%sx%s",
        source_rgb.shape[1], source_rgb.shape[0],
        reference_rgb.shape[1], reference_rgb.shape[0],
    )

    return JSONResponse(
        {
            "title": _slugify(title),
            "lut_size": LUT_SIZE,
            "graded_png_b64": _encode_png_b64(graded),
            "lut_atlas_png_b64": _encode_png_b64(atlas),
            "source_size": [source_rgb.shape[1], source_rgb.shape[0]],
        }
    )


@app.post("/grade/classical-lut")
async def grade_classical_lut(
    source: Annotated[UploadFile, File()],
    reference: Annotated[UploadFile, File()],
    title: Annotated[str, Form()] = "lut_colour_grade",
) -> Response:
    """Return the Reinhard-derived 3D LUT as a downloadable ``.cube`` file."""
    source_rgb = await _read_image(source, label="source")
    reference_rgb = await _read_image(reference, label="reference")

    lut = _classical_lut(source_rgb, reference_rgb)
    cube_text = write_cube(lut, size=LUT_SIZE, title=_slugify(title))
    filename = f"{_slugify(title)}.cube"

    return Response(
        content=cube_text,
        media_type="text/plain",
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# Guard against unused-import linter on cv2 when running tests with mocked OpenCV.
_ = cv2
