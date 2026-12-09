"""Corruption primitives: nested marked sets, pixel dropout and real/synthetic mixtures.

Marked sets and mixtures are nested (the 20% set is a subset of the 40% set) so that a dose-response
curve varies dose only, not which images were chosen. Needs only stdlib + numpy at import; torch is
imported inside `apply_pixel_dropout`.
"""
from __future__ import annotations

import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

if TYPE_CHECKING:
    import torch

_EPS = 1e-9  # keeps floor(0.29 * 100) at 29 rather than 28.999999999999996 -> 28


def _count(n: int, fraction: float) -> int:
    return math.floor(fraction * n + _EPS)


def marked_indices(n: int, fraction: float, seed: int) -> list[int]:
    """First floor(fraction*n) entries of one seeded permutation, so sets nest across fractions."""
    order = list(range(n))
    random.Random(seed).shuffle(order)
    return order[:_count(n, fraction)]


def apply_pixel_dropout(
    batch: "torch.Tensor", is_marked: "torch.Tensor", p: float, generator: "torch.Generator"
) -> "torch.Tensor":
    """Blank a fresh random fraction `p` of pixels (all channels together) to -1 in marked images."""
    import torch

    b, _, h, w = batch.shape
    mask = torch.rand((b, 1, h, w), generator=generator, device=generator.device) < p
    marked = is_marked.to(device=batch.device, dtype=torch.bool).view(b, 1, 1, 1)
    return batch.masked_fill(mask.to(batch.device) & marked, -1.0)


def build_mixture(
    real_paths: Sequence[Path], synthetic_paths: Sequence[Path], fraction: float, mode: str, seed: int
) -> list[Path]:
    """Training list mixing real and synthetic images.

    "replacement" swaps floor(fraction*N) reals (chosen by the nested permutation) for synthetics,
    keeping the size at N. "accumulation" keeps all reals and appends round(N*f/(1-f)) synthetics.
    Synthetics are always taken from the front of `synthetic_paths`, which nests them too.
    """
    n = len(real_paths)
    if mode == "replacement":
        k = _count(n, fraction)
        if len(synthetic_paths) < k:
            raise ValueError(f"need {k} synthetic images for fraction {fraction}, got {len(synthetic_paths)}")
        replaced = set(marked_indices(n, fraction, seed))
        kept = [p for i, p in enumerate(real_paths) if i not in replaced]
        return kept + list(synthetic_paths[:k])
    if mode == "accumulation":
        if fraction >= 1:
            raise ValueError("accumulation is undefined at fraction >= 1")
        m = round(n * fraction / (1 - fraction))
        if len(synthetic_paths) < m:
            raise ValueError(f"need {m} synthetic images for fraction {fraction}, got {len(synthetic_paths)}")
        return list(real_paths) + list(synthetic_paths[:m])
    raise ValueError(f"unknown mixture mode {mode!r}")
