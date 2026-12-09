import math
import random
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch


def marked_count(n: int, fraction: float) -> int:
    # The tiny epsilon keeps floor(0.29 * 100) at 29 instead of 28
    return math.floor(fraction * n + 1e-9)


def load_pet(root: str | Path, image_size: int = 64) -> tuple[list[Path], list[Path]]:
    from PIL import Image
    from torchvision.datasets import OxfordIIITPet

    root = Path(root)
    paths = []
    for split in ("trainval", "test"):
        out = root / "images" / split
        out.mkdir(parents=True, exist_ok=True)
        dataset = OxfordIIITPet(root=str(root / "source"), split=split, download=True)
        for i in range(len(dataset)):
            path = out / f"{i:05d}.png"
            if path.exists():
                continue
            # Center-crop to a square, then resize
            image = dataset[i][0].convert("RGB")
            w, h = image.size
            side = min(w, h)
            left, top = (w - side) // 2, (h - side) // 2
            image = image.crop((left, top, left + side, top + side))
            image.resize((image_size, image_size), Image.Resampling.BICUBIC).save(path)
        paths.append(sorted(out.glob("*.png")))
    return paths[0], paths[1]


def image_tensor(path: str | Path, image_size: int) -> "torch.Tensor":
    import numpy as np
    import torch
    from PIL import Image

    image = Image.open(path).convert("RGB")
    if image.size != (image_size, image_size):
        image = image.resize((image_size, image_size), Image.Resampling.BICUBIC)
    array = np.array(image, dtype=np.float32) / 255.0
    return torch.from_numpy(array).permute(2, 0, 1).mul(2).sub(1)


def half_split(paths: list[Path], seed: int) -> tuple[list[Path], list[Path]]:
    order = list(range(len(paths)))
    random.Random(seed).shuffle(order)
    cut = len(order) // 2
    return [paths[i] for i in order[:cut]], [paths[i] for i in order[cut:]]


def reconstruction_subset(test_paths: list[Path], n: int, seed: int) -> list[Path]:
    if n >= len(test_paths):
        return list(test_paths)
    # Random subset in dataset order; the test list is sorted by breed, so a prefix would cover few breeds
    chosen = sorted(random.Random(seed).sample(range(len(test_paths)), n))
    return [test_paths[i] for i in chosen]


def marked_indices(n: int, fraction: float, seed: int) -> list[int]:
    # The first k entries of one shuffle, so the 20% set is a subset of the 40% set
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order[:marked_count(n, fraction)]


def apply_pixel_dropout(batch: "torch.Tensor", is_marked: "torch.Tensor", p: float, generator: "torch.Generator") -> "torch.Tensor":
    import torch

    b, _, h, w = batch.shape
    mask = torch.rand((b, 1, h, w), generator=generator) < p
    # Blank a fresh random fraction p of pixels to -1, only in marked images
    return batch.masked_fill(mask & is_marked.view(b, 1, 1, 1), -1.0)


def build_mixture(real_paths: list[Path], synthetic_paths: list[Path], fraction: float, mode: str, seed: int) -> list[Path]:
    n = len(real_paths)
    if mode == "replacement":
        # Swap the marked real images for synthetic ones, keeping N images
        k = marked_count(n, fraction)
        if len(synthetic_paths) < k:
            raise ValueError(f"need {k} synthetic images, got {len(synthetic_paths)}")
        replaced = set(marked_indices(n, fraction, seed))
        return [p for i, p in enumerate(real_paths) if i not in replaced] + list(synthetic_paths[:k])
    if mode == "accumulation":
        # Keep every real image and add synthetic ones until they make up `fraction` of the total
        if fraction >= 1:
            raise ValueError("accumulation is undefined at fraction >= 1")
        m = round(n * fraction / (1 - fraction))
        if len(synthetic_paths) < m:
            raise ValueError(f"need {m} synthetic images, got {len(synthetic_paths)}")
        return list(real_paths) + list(synthetic_paths[:m])
    raise ValueError(f"unknown mixture mode {mode!r}")
