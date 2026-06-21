# lut_colour_grade

> Drop a source image + a reference still → get back a **`.cube` LUT** you can drag straight into DaVinci Resolve, Premiere, Final Cut, Photoshop, OBS, or your camera firmware.

Industry-standard output. Open source. Runs in the browser.

This repo is structured so you can ship the **classical baseline** end-to-end on day one (Phase 1a/b — no ML needed), then upgrade the LUT-producing core to a **reference-conditioned neural model** without changing the UI or output format.

## Status

| Phase | What it produces | State |
|---|---|---|
| 1a — pipeline skeleton | Reinhard graded image, FastAPI + React | ✅ runnable locally |
| 1b — LUT export + WebGL preview | Downloadable `.cube` + in-browser live preview | ✅ runnable locally |
| 1c — neural LUT predictor | Reference-conditioned 3D-LUT model (ONNX) | 🧱 code scaffolded; needs FiveK + GPU to train |
| 2 — video pipeline | Per-shot LUTs, graded MP4 | ⏳ planned |
| 3 — spatially-varying LUTs | Region-aware grading | ⏳ planned |

See [`implementation1.md`](./implementation1.md) for the full plan and [`output.md`](./output.md) for the user-facing pitch.

## Quickstart

### Backend

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
uvicorn backend.main:app --reload --port 8000
```

### Frontend

```bash
cd frontend
npm install
npm run dev
```

Open <http://localhost:5173>, drop a source + reference image, see a graded preview, click **Download LUT**.

### What you get

- `POST /grade/classical` → graded PNG
- `POST /grade/classical-lut` → `.cube` file (industry-standard Adobe v1.0 format)
- `GET /healthz` → liveness probe

## Repo layout

```
backend/        FastAPI app — Reinhard transfer, LUT derivation, .cube writer
frontend/       Vite + React + TS + Tailwind — drop UI + WebGL live preview
ml/             Phase 1c — reference-conditioned 3D-LUT predictor (training scaffold)
examples/       Pre-baked sample reference-style .cube files
samples/        Tiny test images for the smoke test
tests/          Pytest suite for the backend
docs/           Architecture notes, model card
```

## Training the neural model (Phase 1c)

Once you have the FiveK dataset and a GPU:

```bash
pip install -e ".[ml]"
# Drop the unpacked FiveK dataset into ml/data/fivek_raw/
python -m ml.train --config ml/configs/baseline.yaml
python -m ml.eval  --ckpt ml/checkpoints/last.ckpt
python -m ml.export_onnx --ckpt ml/checkpoints/last.ckpt --out backend/weights/predictor.onnx
```

The backend will pick up `backend/weights/predictor.onnx` automatically and expose `POST /grade/neural`.

## License

MIT
