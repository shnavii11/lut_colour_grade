# lut_colour_grade — Implementation Plan

A reference-conditioned neural 3D LUT color grading system for images and video.
Industry-standard `.cube` output. Browser-based UI. Built to ship.

---

## 1. What this project is

`lut_colour_grade` is a creative ML + web-dev tool that lets a user upload a **source image** and a **reference image** (e.g. a film still), and produces:

1. An **industry-standard 3D LUT** (`.cube` file) that captures the reference's color grade.
2. A **real-time graded preview** of the source rendered in the browser via WebGL.
3. *(Phase 2)* The same applied to full videos, with one LUT per shot and smooth transitions across cuts.
4. *(Phase 3 / stretch)* **Spatially-varying LUTs** — different grades applied to skin / sky / foliage regions, which is what real colorists do with secondaries.

### Why this is non-generic

Almost every open-source ML color project outputs *pixels*. We output a `.cube` LUT, which means professional colorists can drop the file directly into DaVinci Resolve, Premiere, or Final Cut. That single design decision turns the project from "demo" into "tool people actually use" — and that's the GitHub-stars angle.

### Decisions already locked in

- **Input mode:** reference image only (clean colorist-tool framing — no text prompts, no sliders)
- **Architecture:** Python backend (FastAPI) + React/WebGL frontend
- **ML approach:** train a custom reference-conditioned 3D-LUT predictor in PyTorch, built on Zeng et al. 2020

---

## 2. The flagship technical idea

A **reference-conditioned neural 3D-LUT predictor**.

- **Input:** source image + reference image
- **Output:** a 33×33×33 RGB lookup table that, when applied to the source, makes it look like the reference's color grade

**Baseline architecture.** Zeng et al., *"Learning Image-adaptive 3D Lookup Tables for High Performance Photo Enhancement in Real-time"* (TPAMI 2020 / CVPR 2020). They learn `N` basis LUTs and a small CNN that predicts per-image blending weights.

**Our extension (the novel contribution).** Add a **reference encoder** (small ResNet-18 backbone) whose features condition the blending weights. Most 3D-LUT papers do auto-enhancement; reference conditioning is the open gap we are filling.

**Follow-up papers worth borrowing from later, not on day 1:**
- AdaInt (CVPR 2022) — adaptive LUT spacing
- SepLUT (ECCV 2022) — separable LUTs for efficiency

---

## 3. Tech stack

| Layer | Choice | Why |
|---|---|---|
| ML training | PyTorch + PyTorch Lightning | Standard; Zeng's reference repo is PyTorch |
| Dataset | MIT-Adobe FiveK (5000 photos × 5 expert retouches) | Multiple "styles" per image — perfect for reference-conditioned training |
| Inference | ONNX Runtime | Small model, CPU-fast, easy to deploy on free Hugging Face Spaces |
| Backend | FastAPI + Uvicorn | Async, minimal boilerplate |
| Frontend | Vite + React + TypeScript + Tailwind | Standard, fast HMR |
| Live preview | WebGL fragment shader, LUT-as-2D-atlas-texture | Industry-standard trick; GPU-fast; no backend roundtrip per pixel |
| Video (Phase 2) | PySceneDetect + FFmpeg | De-facto Python video tooling |
| Segmentation (Phase 3) | SegFormer-B0 (later SAM 2) | Skin / sky / foliage masks for spatially-varying LUTs |
| Deployment | Hugging Face Spaces (Docker template) | Free CPU tier; CPU inference is fast enough for this model size |

---

## 4. Phase 1 — Image color grading

**Target: 4–6 weeks of focused part-time work.**

The phase is split into three sub-stages: 1a proves the loop with no ML, 1b makes it a real shippable tool (still no ML), 1c brings in the neural network. The order is deliberate — at every stage you have a working tool.

### 4.1 Phase 1a — Pipeline skeleton (week 1)

**Goal.** End-to-end source-upload → reference-upload → graded output, using *classical* color transfer. This proves the full plumbing before any ML.

**Tasks**

1. **Project scaffolding**
   - `git init` in `~/Projects/lut_colour_grade/`
   - Python 3.11+ managed via `uv` (preferred) or `poetry`
   - Backend deps: `fastapi`, `uvicorn[standard]`, `python-multipart`, `pillow`, `numpy`, `opencv-python`
   - Frontend: `npm create vite@latest frontend -- --template react-ts`, add `tailwindcss`
   - Pre-commit: `ruff` + `mypy` (Python), `eslint` + `prettier` (TypeScript)

2. **Classical color transfer** — `backend/transfer/reinhard.py`
   - Reinhard et al. 2001 algorithm
   - Convert source and reference RGB → LAB (OpenCV)
   - Per channel: `(src − μ_src) * (σ_ref / σ_src) + μ_ref`
   - Convert LAB → RGB, clip to [0, 255]
   - ~30 lines total

3. **FastAPI endpoint** — `backend/main.py`
   - `POST /grade/classical` — multipart upload `source` + `reference`, returns graded PNG bytes
   - CORS open for `http://localhost:5173`

4. **Frontend skeleton** — `frontend/src/components/Workbench.tsx`
   - Two file-drop slots (source, reference)
   - On both present, POST to `/grade/classical`, render the result
   - Before/after split slider component (drag-to-reveal)

**Deliverable.** `uvicorn backend.main:app` + `npm run dev` → drop two images, see a graded output.

---

### 4.2 Phase 1b — LUT export + WebGL preview (week 1–2)

**Goal.** Produce a downloadable, industry-standard `.cube` LUT and apply it live in the browser via WebGL. **At the end of this stage you already have a shippable tool, with zero ML.**

**Tasks**

1. **LUT derivation** — `backend/lut/derive.py`
   - Build a uniform 33³ RGB grid (every `(r, g, b)` ∈ {0, 8, 16, …, 248})
   - Apply the Reinhard transform to the grid — that's the LUT
   - Write `.cube` per the Adobe Cube LUT v1.0 spec:
     ```
     TITLE "lut_colour_grade reinhard"
     LUT_3D_SIZE 33
     DOMAIN_MIN 0.0 0.0 0.0
     DOMAIN_MAX 1.0 1.0 1.0
     <33^3 lines of "r g b" floats in [0, 1]>
     ```

2. **WebGL fragment shader** — `frontend/src/shaders/lut.frag`
   - Layout the 33³ LUT as a 2D atlas: 33 tiles of 33×33 → a 33 × 1089 RGB texture
   - In-shader: use the source pixel's RGB as 3D lookup coordinates, perform trilinear interpolation across the atlas
   - Reference: NVIDIA GPU Gems chapter on color grading (standard, well-documented technique)

3. **Frontend wiring**
   - New endpoint `/grade/classical-lut` returns the `.cube` file as a download
   - UI exposes a "Download LUT" button + applies the same LUT live to the canvas via WebGL (no backend roundtrip required for the preview itself)

**Deliverable.** A working color-grading tool — *without any ML yet* — that produces a `.cube` file usable in DaVinci Resolve.

**Verification gate.** Open the downloaded `.cube` in DaVinci Resolve (free version), apply it to the source clip, confirm the look matches the browser preview within visible tolerance.

**This is the v0.1 shippable.** Deploy this to a Hugging Face Space, post to /r/cinematography and /r/Filmmakers, start collecting feedback. Do not wait for the ML before sharing.

---

### 4.3 Phase 1c — Neural LUT predictor (weeks 3–6)

**Goal.** Replace the classical Reinhard transform with a learned, reference-conditioned 3D-LUT predictor — higher quality, content-aware.

#### Model architecture

```
source image (3, 256, 256) ──→ ResNet-18 encoder ──→ source_feat (512)
reference image (3, 256, 256) ─→ ResNet-18 encoder ─→ ref_feat   (512)

[source_feat ⊕ ref_feat] (1024) ──→ MLP (1024 → 256 → N) ──→ blending weights w ∈ ℝᴺ

Learnable parameters: N basis LUTs, each shape (3, 33, 33, 33),  N ≈ 3

Predicted LUT = Σᵢ wᵢ · basis_LUTᵢ            (per-image weighted sum)

Apply LUT to source via differentiable trilinear interpolation → graded output
```

This is faithful to Zeng et al. (CVPR 2020), with the **reference-encoder branch as the novel contribution** — the part that makes the model reference-conditioned rather than auto-enhancement.

#### Dataset prep — `ml/data/fivek.py`

- Download MIT-Adobe FiveK (~50 GB of raw + retouched DNGs)
- 5000 photos × 5 expert retouches (A–E) used as "style exemplars"
- Each training sample is a triple:
  - **source** = raw photo
  - **reference** = expert-X retouch of a *different* photo (so the model learns to extract style, not just memorize this photo)
  - **target** = expert-X retouch of the *same* photo as source
- Augmentations: random 256×256 crop + horizontal flip. **No color jitter** — it would defeat the task.

#### Training — `ml/train.py`

- Loss = `L1(predicted, target)` + `0.1 · VGG16_perceptual(predicted, target)` + `1e-4 · TV_smoothness(LUT)`
- The TV smoothness regularizer keeps the LUT volume from being noisy (from Zeng paper)
- Optimizer: Adam, lr = 1e-4, batch = 16, ~50 epochs
- Framework: PyTorch Lightning for clean checkpointing + logging
- Compute: Colab Pro / Kaggle (T4 or A100). One full training run takes a few hours.

#### Evaluation — `ml/eval.py`

- Hold out 500 photos × 5 retouches as the test set
- Metrics:
  - **Mean ΔE CIEDE2000** between predicted-grade and ground-truth-graded images → target < 5 (perceptually close)
  - **PSNR** → target > 25
  - **SSIM** → target > 0.9
- Ablations to publish in the README:
  1. Reinhard baseline (Phase 1b)
  2. Zeng vanilla, no reference conditioning
  3. Ours (reference-conditioned)

#### Deploy — `ml/export_onnx.py`

- Export the trained model to ONNX, opset 17
- Backend swap: replace the Reinhard call in `/grade/classical` with an ONNX Runtime call in `backend/inference.py`. New endpoint: `/grade/neural`.
- The LUT-derivation and `.cube` writer code is **unchanged** — they sit downstream of whatever produces the LUT.

#### What you ship

Same UX as Phase 1b, but dramatically higher quality and content-aware. Same `.cube` export, still DaVinci-compatible. **This is the v0.2 shippable.**

---

## 5. Phase 2 — Video color grading

**Target: +3–4 weeks on top of Phase 1.**

**Goal:** apply the image-grading pipeline to full video. One LUT per shot, no flicker within shots, no color pops at cuts.

### 5.1 Tasks

1. **Video ingestion** — `backend/video/ingest.py`
   - FFmpeg unpacks the input video → frames in a per-job temp directory
   - Track FPS and duration
   - Preserve original audio track for re-mux at the end

2. **Shot detection** — `backend/video/shots.py`
   - PySceneDetect with `ContentDetector(threshold=27.0)` (sensible default for most footage)
   - Returns a list of `(start_frame, end_frame)` tuples

3. **Per-shot LUT prediction** — `backend/video/grade.py`
   - For each shot, sample 5 evenly-spaced frames
   - Run the neural LUT predictor on each (with the user's reference image)
   - **Average the predicted blending weights, not the LUT pixels** — this is much more stable numerically

4. **Temporal smoothing across cuts** — `backend/video/smooth.py`
   - For shot transitions (frames N−2 … N+2 around each cut), linearly interpolate the blending weights between shot[i] and shot[i+1]
   - This prevents jarring color pops on cuts

5. **Vectorized LUT application** — `backend/video/apply.py`
   - PyTorch trilinear-interp kernel on GPU (~1000 fps for 1080p on a consumer GPU; ~30–60 fps on CPU, still acceptable for short clips)
   - Write each graded frame as PNG, then FFmpeg mux back with the original audio

6. **Frontend video UX** — `frontend/src/components/VideoWorkbench.tsx`
   - Video upload + reference image upload
   - Progress: ingest → "N shots detected" → grade per shot → mux
   - Result player with:
     - Per-shot LUT inspector
     - "Re-grade this shot with a different reference" workflow
   - Download: graded MP4 + a zip of per-shot `.cube` LUTs

### 5.2 Deliverable

Drop in a video + a reference still, get back:
- A graded MP4
- A zip of one `.cube` LUT per detected shot, downloadable for direct use in DaVinci

### 5.3 Verification gate

Render a 30-second multi-cut sample. Visually inspect for:
1. **Flicker within shots** — should be none
2. **Color pops at cuts** — smoothing should eliminate them
3. **Overall look matches the reference** — the qualitative check

---

## 6. Phase 3 — Spatially-varying LUTs (flagship / stretch)

**Target: +4–6 weeks on top of Phase 2. Treat as v1.0.**

This is what makes the project genuinely research-level and the strongest GitHub-stars differentiator from any other open-source color tool.

### What it does

Instead of one LUT applied globally, predict a **separate LUT per semantic region** (skin, sky, foliage, neutrals), and blend at the boundaries with feathering. This is what real colorists do manually with "secondaries" — qualifiers that isolate a tonal region for independent grading.

### Approach

1. **Semantic segmentation**
   - Start with SegFormer-B0 (small, fast, ~10 MB)
   - Upgrade to SAM 2 if quality demands it
   - Classes to begin with: skin, sky, foliage, neutrals

2. **Model head extension**
   - Modify the predictor to output K LUTs instead of 1 (K = number of regions)
   - The reference encoder still produces one embedding; the K LUTs share encoder features

3. **Compositing**
   - Apply each LUT to the entire source image, then composite with the segmentation mask
   - Feather mask edges (Gaussian blur) to avoid hard boundary lines

4. **UI**
   - Region-aware LUT inspector — show the user which region got which grade
   - Optional: per-region reference uploads ("use this reference for skin tones only")

### Why this is worth doing

It elevates the project from "another LUT tool" to "a tool that emulates a colorist's workflow." That's the kind of thing that ends up in HN comments, technical blog posts, and conference talks.

---

## 7. Repo structure

```
~/Projects/lut_colour_grade/
├── README.md                  # The pitch + before/after GIFs (critical for stars)
├── implementation1.md         # This file
├── pyproject.toml             # Python deps (uv / poetry)
├── ml/
│   ├── models/                # 3D-LUT predictor, reference encoder
│   │   ├── lut_predictor.py
│   │   └── reference_encoder.py
│   ├── data/                  # FiveK loaders, augmentations
│   │   └── fivek.py
│   ├── losses.py              # L1 + perceptual + TV smoothness
│   ├── train.py
│   ├── eval.py                # ΔE / PSNR / SSIM metrics
│   └── export_onnx.py
├── backend/                   # FastAPI
│   ├── main.py                # endpoints
│   ├── transfer/
│   │   └── reinhard.py        # classical baseline (Phase 1a)
│   ├── lut/
│   │   ├── derive.py          # pixel-transform → 3D LUT
│   │   └── cube_io.py         # .cube read/write
│   ├── inference.py           # ONNX Runtime wrapper (Phase 1c)
│   └── video/                 # Phase 2
│       ├── ingest.py
│       ├── shots.py
│       ├── grade.py
│       ├── smooth.py
│       └── apply.py
├── frontend/                  # Vite + React + TypeScript
│   ├── src/
│   │   ├── components/
│   │   │   ├── Workbench.tsx          # Phase 1a/b/c
│   │   │   ├── VideoWorkbench.tsx     # Phase 2
│   │   │   ├── BeforeAfterSlider.tsx
│   │   │   └── LutInspector.tsx
│   │   └── shaders/
│   │       └── lut.frag       # WebGL 3D-LUT sampling
│   ├── package.json
│   └── vite.config.ts
├── notebooks/                 # EDA, training experiments, paper reproductions
├── examples/                  # Pre-trained reference-style LUTs (10+ downloadable .cube files)
└── docs/
    ├── architecture.md
    ├── model_card.md
    └── images/                # Architecture diagram, sample grades
```

---

## 8. Deployment & sharing strategy

### v0.1 (end of Phase 1b — week ~3)

- **Hugging Face Space** with a Docker template
- Free CPU tier is sufficient — Reinhard is trivial
- Public URL anyone with a browser can hit
- **Action:** post to /r/cinematography, /r/Filmmakers, Twitter, Hacker News (Show HN)

### v0.2 (end of Phase 1c — week ~9–12)

- Same Hugging Face Space, updated with the ONNX-exported neural model
- CPU inference for the Zeng-style model is ~1–2 s per image — acceptable for free deployment
- No need for paid GPU hosting to share
- **Action:** publish a blog post / dev.to article explaining the reference-conditioned LUT idea

### v0.3 (end of Phase 2 — week ~13–17)

- May need a paid Hugging Face Space tier or a small GPU VPS (Lambda Labs / Vast.ai) for reasonable video processing speed
- Alternatively: ship the video pipeline as a CLI for users who want to run locally on their own GPU
- **Action:** record a 30-second demo grading a real short clip, share widely

---

## 9. Realistic timeline

Single person, part-time (student schedule).

| Milestone | Weeks | What you ship |
|---|---|---|
| Phase 1a (skeleton) | 1–2 | Localhost demo |
| Phase 1b (LUT export + WebGL) | 1–2 | **v0.1 deployed to HF Space** — classical grader, real `.cube` output |
| Phase 1c (neural model) | 4–6 | **v0.2 deployed** — neural grader with quantitative metrics |
| Phase 2 (video) | 3–4 | **v0.3 deployed** — video grading with per-shot LUTs |
| Phase 3 (spatially-varying) | 4–6 | **v1.0** — region-aware grading, the flagship |
| **Total to v1.0** | **13–20 weeks (~4–5 months)** | |

**Where slip always happens** — budget for these:
- WebGL shader debugging (first-time trilinear interp can eat 3–5 days)
- FiveK dataset prep — 50 GB of DNGs, broken paths, ~1 week
- ML debugging ("why is loss NaN", "why are outputs gray") — 2–3 weeks, not 2 days
- README + demo polish (GIFs, demo video) — a real week, do not skip

---

## 10. What turns this into a GitHub-star project

1. **Industry-standard `.cube` output.** Colorists can use the result in DaVinci tomorrow.
2. **A killer README.** Before/after GIFs of cinematic looks + a 30-second demo video. Non-negotiable.
3. **Model card** with quantitative metrics (mean ΔE, PSNR, SSIM) and an ablation table.
4. **`examples/` folder** with 10+ pre-trained reference-style LUTs — visitors download something useful in 30 seconds without cloning.
5. **Hugging Face Space demo** so people try it without installing anything.
6. **A blog post / dev.to article** explaining the reference-conditioned neural LUT idea in plain language — this is what gets shared on Twitter / Hacker News and drives the first wave of stars.

---

## 11. First concrete actions

1. Verify Python 3.11+ and Node 20+ are installed.
2. Create the folder structure above; `git init`.
3. Write the README skeleton (pitch + roadmap, even before any code).
4. Implement Phase 1a: Reinhard transform + FastAPI `/grade/classical` endpoint + minimal React upload UI. End of week 1 should be a working localhost demo.
5. Move into Phase 1b. End of week 2–3 should be v0.1 deployed on Hugging Face.
6. **Share it.** Get user feedback before sinking weeks into the ML.
7. Then, and only then, start Phase 1c.

The order matters: ship the non-ML pipeline first so you always have a working tool, and the neural model becomes a quality upgrade rather than a blocking dependency.
