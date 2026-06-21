"""Export the trained predictor to ONNX for the FastAPI backend.

We export a thin wrapper that takes (source, reference) images and returns
the predicted 33³ LUT as a flat (33³, 3) tensor. The backend then feeds that
straight into the same ``write_cube`` + ``lut_to_atlas`` helpers used in
Phase 1b — no other code changes needed.

Usage:
    python -m ml.export_onnx --config ml/configs/baseline.yaml \
        --ckpt ml/checkpoints/last.ckpt \
        --out backend/weights/predictor.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
import yaml

from ml.lit_module import LitLutPredictor


class LutOnlyWrapper(nn.Module):
    """Exposes ``predict_lut`` and reshapes the volume into a flat (N, 33³, 3) tensor.

    Output ordering matches the identity grid in ``backend/lut/derive.py`` — R fastest,
    then G, then B — so the existing ``.cube`` writer works without modification.
    """

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, source: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        lut = self.model.predict_lut(source, reference)  # (N, 3, S, S, S) — (ch, B, G, R)
        n, c, sb, sg, sr = lut.shape
        # Move channels last, then flatten in (B, G, R) order — matches identity_grid().
        flat = lut.permute(0, 2, 3, 4, 1).reshape(n, sb * sg * sr, c)
        return flat.clamp(0.0, 1.0)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--config", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--out", type=str, required=True)
    p.add_argument("--input-size", type=int, default=256)
    p.add_argument("--opset", type=int, default=17)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    config = yaml.safe_load(Path(args.config).read_text())

    module = LitLutPredictor.load_from_checkpoint(args.ckpt, config=config, map_location="cpu").eval()
    wrapper = LutOnlyWrapper(module.model).eval()

    dummy_src = torch.zeros(1, 3, args.input_size, args.input_size)
    dummy_ref = torch.zeros(1, 3, args.input_size, args.input_size)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    torch.onnx.export(
        wrapper,
        (dummy_src, dummy_ref),
        str(out_path),
        opset_version=args.opset,
        input_names=["source", "reference"],
        output_names=["lut_flat"],
        dynamic_axes={
            "source":    {0: "batch", 2: "height", 3: "width"},
            "reference": {0: "batch", 2: "height", 3: "width"},
            "lut_flat":  {0: "batch"},
        },
    )
    print(f"Exported ONNX → {out_path}")


if __name__ == "__main__":
    main()
