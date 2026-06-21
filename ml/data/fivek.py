"""MIT-Adobe FiveK dataset loader.

Expected on-disk layout (you create this yourself; see ``ml/data/README.md``):

    ml/data/fivek_raw/
    ├── input/        # 5000 input photos (jpg/png)
    ├── expert_a/     # 5000 retouches by expert A — same filenames as input/
    ├── expert_b/
    ├── expert_c/
    ├── expert_d/
    └── expert_e/

A training sample is the triple (source, reference, target):
    - source    = input/<id_i>.jpg               (the raw / under-graded photo)
    - reference = expert_K/<id_j>.jpg            (different image, same expert as target)
    - target    = expert_K/<id_i>.jpg            (same image as source, same expert as reference)

This forces the model to extract the *style* of expert K from the reference
image rather than memorising "image_j always looks like X".
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms as T

EXPERTS = ("expert_a", "expert_b", "expert_c", "expert_d", "expert_e")


def _list_ids(folder: Path) -> list[str]:
    return sorted(p.stem for p in folder.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})


class FiveKTriplet(Dataset):
    """Returns (source, reference, target) triplets sized 256×256 by default."""

    def __init__(
        self,
        root: str | Path,
        split: str = "train",
        crop_size: int = 256,
        experts: Sequence[str] = EXPERTS,
        train_fraction: float = 0.9,
        seed: int = 0,
    ):
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(
                f"FiveK data not found at {self.root}. See ml/data/README.md for setup."
            )
        self.experts = list(experts)

        input_dir = self.root / "input"
        ids = _list_ids(input_dir)
        if not ids:
            raise RuntimeError(f"No images found in {input_dir}")

        rng = random.Random(seed)
        rng.shuffle(ids)
        n_train = int(len(ids) * train_fraction)
        self.ids = ids[:n_train] if split == "train" else ids[n_train:]
        self.split = split
        self.crop_size = crop_size

        self.to_tensor = T.ToTensor()
        self.train_aug = T.Compose([
            T.RandomCrop(crop_size, pad_if_needed=True),
            T.RandomHorizontalFlip(),
        ])
        self.val_aug = T.CenterCrop(crop_size)

    def __len__(self) -> int:
        # Multiply so each epoch sees many (image, expert) combos.
        return len(self.ids) * len(self.experts)

    def _load(self, expert: str | None, stem: str) -> Image.Image:
        subdir = self.root / (expert if expert else "input")
        for ext in (".jpg", ".jpeg", ".png"):
            p = subdir / f"{stem}{ext}"
            if p.exists():
                return Image.open(p).convert("RGB")
        raise FileNotFoundError(f"{stem} missing under {subdir}")

    def _augment(self, *imgs: Image.Image) -> tuple[Image.Image, ...]:
        if self.split != "train":
            return tuple(self.val_aug(im) for im in imgs)
        # Same crop coords across all three so source/target stay aligned.
        i, j, h, w = T.RandomCrop.get_params(imgs[0], output_size=(self.crop_size, self.crop_size))
        cropped = [im.crop((j, i, j + w, i + h)) for im in imgs]
        if random.random() < 0.5:
            cropped = [im.transpose(Image.FLIP_LEFT_RIGHT) for im in cropped]
        return tuple(cropped)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        target_id = self.ids[idx % len(self.ids)]
        expert = self.experts[idx // len(self.ids) % len(self.experts)]

        # Reference: a DIFFERENT input id, same expert. Resample if we accidentally
        # picked the same id.
        ref_id = target_id
        while ref_id == target_id:
            ref_id = random.choice(self.ids)

        source = self._load(None, target_id)
        target = self._load(expert, target_id)
        reference = self._load(expert, ref_id)

        # Source and target share crop coords for pixel alignment; reference
        # is augmented independently because it's a different image anyway.
        source_c, target_c = self._augment(source, target)
        reference_c, = self._augment(reference)

        return {
            "source": self.to_tensor(source_c),
            "reference": self.to_tensor(reference_c),
            "target": self.to_tensor(target_c),
            "expert": expert,
            "id": target_id,
        }
