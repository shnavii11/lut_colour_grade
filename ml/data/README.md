# FiveK dataset setup

The Phase 1c training code expects this folder layout:

```
ml/data/fivek_raw/
├── input/        # 5000 input photos (jpg or png), e.g. a0001-jmac_DSC1459.jpg
├── expert_a/     # same 5000 filenames, retouched by expert A
├── expert_b/
├── expert_c/
├── expert_d/
└── expert_e/
```

## Source of the data

MIT-Adobe FiveK is at https://data.csail.mit.edu/graphics/fivek/. The full release
is ~50 GB of raw DNGs + Lightroom catalogs; you don't need the raws, only:

1. **The "input" photos** as 8-bit sRGB JPEGs. Convert from the DNGs in Lightroom
   or use the rendered JPEGs others have prepared.
2. **The five expert retouches (A–E)** as 8-bit sRGB JPEGs.

## Convenient mirrors

These third-party mirrors host the FiveK expert retouches already converted to
JPEG, which is exactly what we need:

- https://github.com/yuanming-hu/exposure (linked dataset)
- https://github.com/HuiZeng/Image-Adaptive-3DLUT (the Zeng paper repo — their `train_input` and `train_target` zips are essentially what we want)

If you use the Zeng repo's prepared data, the filename conventions match: drop
`train_input/*.jpg` into `input/` and `train_target/*.jpg` into one of the
expert folders. (The Zeng repo uses a single expert's retouches; for true
reference-conditioned training you want all five experts.)

## Sanity check

```bash
python -c "from ml.data.fivek import FiveKTriplet; ds = FiveKTriplet('ml/data/fivek_raw', 'train'); print(len(ds), ds[0]['source'].shape)"
```

You should see `~22500 torch.Size([3, 256, 256])` (5000 IDs × 5 experts × 0.9 train split).
