"""Read and write Adobe Cube LUT v1.0 files.

Spec: https://wwwimages2.adobe.com/content/dam/acom/en/products/speedgrade/cc/pdfs/cube-lut-specification-1.0.pdf

We always emit 3D LUTs (LUT_3D_SIZE). The order on disk is R varying fastest,
then G, then B — same as the identity grid we build in ``derive.py``.
"""

from __future__ import annotations

from io import StringIO

import numpy as np


def write_cube(lut_rgb_uint8: np.ndarray, size: int, title: str) -> str:
    """Serialize a size^3 x 3 uint8 LUT to a ``.cube`` text payload."""
    if lut_rgb_uint8.shape != (size**3, 3):
        raise ValueError(f"LUT shape {lut_rgb_uint8.shape}, expected ({size**3}, 3)")

    safe_title = title.replace('"', "'")[:64] or "lut_colour_grade"
    floats = lut_rgb_uint8.astype(np.float32) / 255.0

    buf = StringIO()
    buf.write(f'TITLE "{safe_title}"\n')
    buf.write(f"LUT_3D_SIZE {size}\n")
    buf.write("DOMAIN_MIN 0.0 0.0 0.0\n")
    buf.write("DOMAIN_MAX 1.0 1.0 1.0\n")
    # 6 decimals is the convention used by DaVinci-exported LUTs.
    np.savetxt(buf, floats, fmt="%.6f")
    return buf.getvalue()


def read_cube(text: str) -> tuple[np.ndarray, int, str]:
    """Parse a ``.cube`` file. Returns (lut[N^3, 3] float32 in [0,1], size, title)."""
    title = "untitled"
    size: int | None = None
    samples: list[list[float]] = []

    for raw in text.splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        upper = line.upper()
        if upper.startswith("TITLE"):
            # TITLE "something"
            quoted = line.split('"')
            title = quoted[1] if len(quoted) >= 2 else line.split(maxsplit=1)[1]
        elif upper.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
        elif upper.startswith(("DOMAIN_MIN", "DOMAIN_MAX", "LUT_1D_SIZE", "LUT_3D_INPUT_RANGE")):
            continue
        else:
            parts = line.split()
            if len(parts) == 3:
                samples.append([float(x) for x in parts])

    if size is None:
        raise ValueError(".cube file is missing LUT_3D_SIZE")
    expected = size**3
    if len(samples) != expected:
        raise ValueError(f".cube file has {len(samples)} samples, expected {expected}")

    return np.asarray(samples, dtype=np.float32), size, title
