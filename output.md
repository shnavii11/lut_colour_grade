# What `lut_colour_grade` produces — the output, end-to-end

This document is for anyone who wants to understand **what the end goal looks like** before reading the implementation plan. It describes what the model literally outputs, what the user sees, how the output plugs into professional editors, how anyone can access it, and how this is different from closed AI subscription tools.

---

## 1. What the model literally outputs

**One tiny file: a `.cube` file.**

- Plain text, ~50 KB on disk
- Contains 35,937 numbers (33 × 33 × 33 RGB triples)
- This file *is* the color grade

Example of what the file looks like inside:

```
TITLE "lut_colour_grade — blade_runner_look"
LUT_3D_SIZE 33
DOMAIN_MIN 0.0 0.0 0.0
DOMAIN_MAX 1.0 1.0 1.0
0.012 0.018 0.024
0.043 0.052 0.061
0.084 0.093 0.105
...   (35,934 more lines)
```

How it works conceptually: when applied to any pixel, the editor looks up "input RGB" in this table and replaces it with the "output RGB" in the table. That single substitution is the entire grade.

### File-size facts (helpful scale to keep in mind)

| Thing | Size |
|---|---|
| Trained model on disk | ~5–10 MB |
| CPU inference per image | ~1–2 seconds |
| `.cube` file the user downloads | ~50 KB |

---

## 2. The user's journey, concretely

**Input 1 — Source image.** Their flat phone photo. Neutral, slightly dull.
**Input 2 — Reference image.** A still from *Blade Runner 2049* — teal shadows, orange skin, crushed blacks.

**What the model produces:**
1. The source photo regraded to look like the reference — teal shadows and orange skin tones now visible in the user's own photo.
2. A `.cube` file named after the look (e.g. `blade_runner_look.cube`), downloadable.

### The UI is small on purpose

```
┌─────────────────────────────────────────────────────┐
│  lut_colour_grade                            v0.1  │
├─────────────────────────────────────────────────────┤
│                                                     │
│    Source                       Reference          │
│  ┌────────────┐              ┌────────────┐        │
│  │ [drop img] │              │ [drop img] │        │
│  └────────────┘              └────────────┘        │
│                                                     │
│          ┌─────── Result ─────────┐                 │
│          │                        │                 │
│          │   [graded preview]     │ ◄ drag slider  │
│          │                        │                 │
│          └────────────────────────┘                 │
│                                                     │
│     [ Download LUT (.cube) ]   [ Save Image ]       │
└─────────────────────────────────────────────────────┘
```

**Two images in. One graded image + one `.cube` file out.** That's the entire product surface. No menus, no panels, no settings tabs. Color-grading tools usually feel intimidating; this one feels like a file converter.

---

## 3. How someone uses your `.cube` in DaVinci Resolve

This is the workflow that matters most — it's how the output reaches a professional editing project.

1. The user opens DaVinci Resolve (the free version is fine) and drags their footage onto the timeline.
2. They open your Hugging Face Space URL.
   - Drop a still from their footage as **Source**
   - Drop a movie still they love as **Reference**
3. Click **Download LUT**. A `.cube` file lands in their Downloads folder.
4. In DaVinci:
   - Switch to the **Color** page (bottom of the screen)
   - Right-click a node in the node graph → **LUT → Open LUT Folder**
   - Drop the `.cube` file into that folder
5. Right-click the node again → the LUT is now in the menu → click it to apply.

**Every frame of their timeline now has that grade.** They never installed your tool. They just used a URL and downloaded a 50 KB file.

### Other editors that eat the same `.cube`

You write the file once; every one of these tools accepts it natively:

- Premiere Pro (Lumetri Color → "Look")
- Final Cut Pro (Custom LUT effect)
- Photoshop (`Image → Adjustments → Color Lookup`)
- After Effects (Apply Color LUT effect)
- Affinity Photo
- OBS Studio (live stream LUT filter)
- CapCut (mobile + desktop)
- Some camera firmware (BMD, RED, Sony) — load custom LUTs directly on the camera

**The `.cube` format is a 20-year-old industry standard.** That's the whole reason it's the right output shape.

---

## 4. Accessibility — three layers, all free

The point is that **anyone** can use the output. There are three entry points:

1. **Hugging Face Space URL.** Anyone with a browser. No install, no signup, no credit card. This is what you ship in ~3 weeks at the end of Phase 1b.
2. **GitHub repo.** Anyone can clone, run locally, modify, retrain on their own data, deploy their own instance.
3. **CLI** *(later)*. Power users batch-grade 1000 photos with `pip install lut-colour-grade` + a script.

If someone has a slow connection or a privacy concern about uploading photos, option 2 lets them run the whole tool offline. If they just want a LUT in 30 seconds, option 1 works without any setup.

---

## 5. How this differs from closed AI / subscription editing tools

The category you're worried about — tools like Adobe's AI features, Runway, Topaz, Magnific, etc. — all share these traits. Here is the structural difference between *their* model and *yours*:

| The closed SaaS pattern | Your open pattern |
|---|---|
| $20–60/month subscription | Free, forever |
| Closed source | Open source — every line on GitHub |
| Runs on their cloud (your media uploaded to them) | Runs in your browser or on your machine |
| Output = pixels inside their app | Output = a `.cube` file usable in any editor |
| Stop paying → tool stops working | You own the LUTs forever, no lock-in |
| Trained on huge proprietary data | Trained on the public MIT-Adobe FiveK dataset |
| **Goal: become the editor** | **Goal: produce one artifact that improves every other editor** |

### The conceptual difference, said plainly

Those tools want to **replace** DaVinci. Your tool wants to **feed** DaVinci. That's why the LUT framing is the killer move — you are not competing with Premiere or Resolve, you are handing them a file they happily eat.

Same relationship as VSCO ↔ Lightroom: VSCO doesn't replace Lightroom. It gives Lightroom a preset.

---

## 6. What "model improvement" actually looks like across the phases

You will ship the tool twice, and the *output file format never changes*. What changes is the perceptual quality of the LUT inside the file.

| Version | What produces the LUT | What the `.cube` looks like in practice |
|---|---|---|
| v0.1 (Phase 1b) | Reinhard classical color transfer, no ML | "Okay" — matches average colors but loses shadow detail; skin tones sometimes turn yellow |
| v0.2 (Phase 1c) | Neural reference-conditioned LUT predictor | Content-aware — skin tones stay clean; highlights roll off cinematically; looks like a colorist made it |
| v0.3 (Phase 2) | Same model, applied per-shot to video, with temporal smoothing | One LUT per shot of a video, no flicker, no pops at cuts |
| v1.0 (Phase 3) | Spatially-varying LUTs from semantic segmentation | Skin and sky regraded independently — what real colorists do with secondaries |

The user experience stays the same: drop images in, get a `.cube` out. **What improves is the quality of the LUT, measured by ΔE / PSNR / SSIM in the model card.** That is what makes shipping early (v0.1 at week 3) safe — the UI and the output format don't change; only the LUT quality goes up.

---

## 7. The reusable product pattern — worth banking for future projects

The reason `.cube` output is the right choice is a generalizable pattern. **Bank this** — it applies to almost any creative or developer tool you'll build:

> **Produce a portable file (or API) that improves every existing professional tool, instead of trying to replace one.**

Open-source projects that became indispensable by following this pattern:

| Project | What it outputs | What it plugs into |
|---|---|---|
| Whisper / whisper.cpp | `.srt` subtitle files | Every video editor |
| Stable Diffusion (early) | PNG images | Every image tool |
| ffmpeg | Standard video files | Everything |
| rembg | PNG with alpha | Any compositor |
| **lut_colour_grade** | **`.cube` files** | **Every video / photo editor** |

Notice what they all share: they don't try to be the editor, they make a tiny artifact that every editor already speaks. The moment someone tries your Hugging Face Space and walks away with a usable LUT in 30 seconds, you've earned a star — even if they never run your code.

---

## 8. Summary in one sentence

`lut_colour_grade` takes a source image and a reference image, runs a small open-source neural model, and produces a 50 KB `.cube` file that any video or photo editor in the world can drop in to apply that exact color grade — no subscription, no cloud lock-in, no install.
