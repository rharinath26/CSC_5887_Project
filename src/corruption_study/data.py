"""Oxford-IIIT Pet preparation: center-crop, resize to 64x64 PNGs, splits and image loading.

Center-cropping to the short side before resizing keeps the aspect ratio of Pet's non-square photos
(the pilot's plain resize squashed them). Torch and torchvision are imported inside functions.
"""
from __future__ import annotations

import json
import random
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import torch

SPLITS = ("trainval", "test")


def load_pet(root: str | Path, image_size: int = 64) -> tuple[list[Path], list[Path]]:
    """Download Pet and write `root/images/{split}/{i:05d}.png`; existing files are not reprocessed."""
    from PIL import Image
    from torchvision.datasets import OxfordIIITPet

    root = Path(root)
    result = []
    for split in SPLITS:
        out = root / "images" / split
        out.mkdir(parents=True, exist_ok=True)
        dataset = OxfordIIITPet(root=str(root / "source"), split=split, download=True)
        for i in range(len(dataset)):
            path = out / f"{i:05d}.png"
            if path.exists():
                continue
            image = dataset[i][0].convert("RGB")
            w, h = image.size
            side = min(w, h)
            left, top = (w - side) // 2, (h - side) // 2
            image = image.crop((left, top, left + side, top + side))
            image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
            image.save(path)
        result.append(sorted(out.glob("*.png")))
    return result[0], result[1]


def write_splits(train_paths: Sequence[Path], test_paths: Sequence[Path], out_path: str | Path) -> None:
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({
        "preprocessing": "center-crop to short side, bicubic resize",
        "train_count": len(train_paths),
        "test_count": len(test_paths),
        "train": [p.name for p in train_paths],
        "test": [p.name for p in test_paths],
    }, indent=2))


def image_tensor(path: str | Path, image_size: int) -> "torch.Tensor":
    """CHW float tensor in [-1, 1]."""
    import numpy as np
    import torch
    from PIL import Image

    image = Image.open(path).convert("RGB")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
    array = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).mul(2).sub(1)


def save_tensor(x: "torch.Tensor", path: str | Path) -> None:
    """Write a CHW tensor in [-1, 1] as PNG; atomic so a crash never leaves a truncated file to resume over."""
    from PIL import Image

    path = Path(path)
    array = x.detach().clamp(-1, 1).add(1).mul(127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    tmp = path.with_name(path.name + ".tmp")
    Image.fromarray(array).save(tmp, format="PNG")
    tmp.replace(path)


def reconstruction_subset(test_paths: Sequence[Path], n: int, seed: int) -> list[Path]:
    """Uniform random `n` of `test_paths`, kept in dataset order; all of them if `n` covers the set.

    Pet's test list is ordered by breed, so a prefix is a handful of breeds. Seed it from the `data`
    stream so every condition reconstructs the same images.
    """
    if n >= len(test_paths):
        return list(test_paths)
    chosen = sorted(random.Random(seed).sample(range(len(test_paths)), n))
    return [test_paths[i] for i in chosen]


def half_split(paths: Sequence[Path], seed: int) -> tuple[list[Path], list[Path]]:
    """Two disjoint halves of `paths`, for the FID noise floor."""
    order = list(range(len(paths)))
    random.Random(seed).shuffle(order)
    cut = len(order) // 2
    return [paths[i] for i in order[:cut]], [paths[i] for i in order[cut:]]
