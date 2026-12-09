"""Distribution metrics (FID, KID, precision/recall) and paired reconstruction metrics (SSIM, LPIPS, CLIP).

FID/KID use clean-fid `mode='clean'`; reconstruction metrics read the PNGs written by `sample.reconstruct`
(8-bit quantized, unlike the pilot's SSIM/LPIPS which saw the float tensor). All heavy imports are lazy.
"""
from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Sequence

from .config import ExperimentConfig
from .data import half_split

if TYPE_CHECKING:
    import torch

_CHUNK = 1024


def _png_files(folder: str | Path) -> list[Path]:
    return sorted(Path(folder).glob("*.png"))


def compute_fid_kid(ref_dir: str | Path, gen_dir: str | Path, device: "str | torch.device") -> dict:
    import torch
    from cleanfid import fid

    options = dict(mode="clean", device=torch.device(device), num_workers=0)
    return {
        "fid": float(fid.compute_fid(str(ref_dir), str(gen_dir), **options)),
        "kid": float(fid.compute_kid(str(ref_dir), str(gen_dir), **options)),
    }


def _load_clip(device: "torch.device"):
    import open_clip

    clip, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
    return clip.eval(), preprocess


def _clip_features(paths: Sequence[Path], clip, preprocess, device: "torch.device", batch_size: int = 256):
    import torch
    import torch.nn.functional as F
    from PIL import Image

    out = []
    with torch.no_grad():
        for start in range(0, len(paths), batch_size):
            images = [preprocess(Image.open(p).convert("RGB")) for p in paths[start:start + batch_size]]
            out.append(F.normalize(clip.encode_image(torch.stack(images).to(device)).float(), dim=-1))
    return torch.cat(out)


def _knn_radii(features: "torch.Tensor", k: int) -> "torch.Tensor":
    """Distance to each point's k-th nearest neighbour; index 0 of the sorted row is the point itself."""
    import torch

    radii = []
    for chunk in features.split(_CHUNK):
        dist = torch.cdist(chunk, features, compute_mode="donot_use_mm_for_euclid_dist")
        radii.append(dist.topk(k + 1, largest=False).values[:, k])
    return torch.cat(radii)


def _inside_fraction(queries: "torch.Tensor", support: "torch.Tensor", radii: "torch.Tensor") -> float:
    """Fraction of `queries` inside at least one hypersphere (center `support[i]`, radius `radii[i]`)."""
    import torch

    hits = []
    for chunk in queries.split(_CHUNK):
        dist = torch.cdist(chunk, support, compute_mode="donot_use_mm_for_euclid_dist")
        hits.append((dist <= radii[None, :]).any(dim=1))
    return torch.cat(hits).float().mean().item()


def precision_recall(ref_dir: str | Path, gen_dir: str | Path, device: "str | torch.device", k: int = 3) -> dict:
    """Improved precision/recall (Kynkaanniemi et al. 2019), on CLIP ViT-B/32 rather than VGG features."""
    import torch

    device = torch.device(device)
    clip, preprocess = _load_clip(device)
    real = _clip_features(_png_files(ref_dir), clip, preprocess, device)
    fake = _clip_features(_png_files(gen_dir), clip, preprocess, device)
    result = {
        "precision": _inside_fraction(fake, real, _knn_radii(real, k)),
        "recall": _inside_fraction(real, fake, _knn_radii(fake, k)),
    }
    del clip
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def reconstruction_metrics(
    recon_dir: str | Path, original_paths: Sequence[Path], image_size: int, device: "str | torch.device"
) -> dict:
    """Mean SSIM, LPIPS (alex) and CLIP image cosine between `recon_dir/{i}.png` and `original_paths[i]`."""
    import lpips
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchmetrics.functional.image import structural_similarity_index_measure

    from .data import image_tensor

    device = torch.device(device)
    recon_files = _png_files(recon_dir)
    originals = list(original_paths[:len(recon_files)])
    perceptual = lpips.LPIPS(net="alex").to(device).eval()
    clip, preprocess = _load_clip(device)
    def embed(paths: Sequence[Path]) -> "torch.Tensor":
        images = [preprocess(Image.open(p).convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC))
                  for p in paths]
        return F.normalize(clip.encode_image(torch.stack(images).to(device)).float(), dim=-1)

    ssim_values, lpips_values, clip_values = [], [], []
    with torch.no_grad():
        for start in range(0, len(recon_files), 100):
            files, refs = recon_files[start:start + 100], originals[start:start + 100]
            x = torch.stack([image_tensor(p, image_size) for p in files]).to(device)
            y = torch.stack([image_tensor(p, image_size) for p in refs]).to(device)
            ssim_values += structural_similarity_index_measure(
                (x + 1) / 2, (y + 1) / 2, data_range=1.0, reduction="none").flatten().tolist()
            lpips_values += perceptual(x, y).flatten().tolist()
            clip_values += (embed(files) * embed(refs)).sum(dim=-1).tolist()
    del perceptual, clip
    if device.type == "cuda":
        torch.cuda.empty_cache()
    mean = lambda values: sum(values) / len(values)
    return {"ssim": mean(ssim_values), "lpips": mean(lpips_values),
            "clip_image_cosine": mean(clip_values), "reconstruction_samples": len(ssim_values)}


def fid_floor(cfg: ExperimentConfig, test_paths: Sequence[Path], work_dir: str | Path, device: "str | torch.device") -> dict:
    """FID/KID between two disjoint halves of the real test set: the best score any model could show.

    Halves are ~N/2 images, so the floor is biased upward relative to a full-size comparison.
    """
    work_dir = Path(work_dir)
    halves = half_split(test_paths, cfg.seed)
    dirs = []
    for name, half in zip(("half_a", "half_b"), halves):
        folder = work_dir / name
        if folder.exists():
            shutil.rmtree(folder)
        folder.mkdir(parents=True)
        for i, path in enumerate(half):
            shutil.copyfile(path, folder / f"{i:05d}.png")
        dirs.append(folder)
    scores = compute_fid_kid(dirs[0], dirs[1], device)
    return {"fid_floor": scores["fid"], "kid_floor": scores["kid"], "n_half_a": len(halves[0]), "n_half_b": len(halves[1])}
