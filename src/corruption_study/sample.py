"""Model loading, batched DDIM sampling and the noise-then-denoise reconstruction protocol.

Requires the openai/improved-diffusion clone on `sys.path` (imported lazily). Both routines resume
by skipping batches whose PNGs are all on disk; noise is seeded per batch so a resumed batch matches.
"""
from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING, Callable, Sequence

from .config import ExperimentConfig
from .data import image_tensor, save_tensor

if TYPE_CHECKING:
    import torch

MODEL_FLAGS = dict(image_size=64, num_channels=128, num_res_blocks=3,
                   learn_sigma=True, diffusion_steps=4000, noise_schedule="cosine")


def resolve_device(device: "str | torch.device | None" = None) -> "torch.device":
    import torch

    return torch.device(device) if device is not None else torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model(checkpoint: str | Path, device: "str | torch.device", timestep_respacing: str = ""):
    """Build the ImageNet-64 improved-diffusion UNet + diffusion and load a plain state dict."""
    import torch
    from improved_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults

    config = model_and_diffusion_defaults()
    config.update(**MODEL_FLAGS, timestep_respacing=timestep_respacing)
    model, diffusion = create_model_and_diffusion(**config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device), diffusion


def sample_unconditional(
    cfg: ExperimentConfig, model_path: str | Path, out_dir: str | Path, n: int, seed: int,
    progress: Callable[[int, int], None] | None = None, device: "str | torch.device | None" = None,
) -> Path:
    """DDIM-sample `n` images into `out_dir/{i:05d}.png`; batches already complete on disk are skipped."""
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    size = cfg.image_size
    batches = [(start, min(cfg.sampling_batch_size, n - start)) for start in range(0, n, cfg.sampling_batch_size)]

    def targets(start: int, count: int) -> list[Path]:
        return [out_dir / f"{i:05d}.png" for i in range(start, start + count)]

    if all(p.exists() for start, count in batches for p in targets(start, count)):
        return out_dir
    device = resolve_device(device)
    model, sampler = load_model(model_path, device, f"ddim{cfg.sampling_steps}")
    model.eval()
    with torch.no_grad():
        for b, (start, count) in enumerate(batches):
            paths = targets(start, count)
            if not all(p.exists() for p in paths):
                torch.manual_seed(seed + b)
                images = sampler.ddim_sample_loop(model, (count, 3, size, size), device=device, clip_denoised=True)
                for path, image in zip(paths, images):
                    save_tensor(image, path)
            if progress is not None:
                progress(start + count, n)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_dir


def reconstruct(
    cfg: ExperimentConfig, model_path: str | Path, test_paths: Sequence[Path], out_dir: str | Path,
    seed: int, device: "str | torch.device | None" = None,
) -> Path:
    """Noise test images to `reconstruction_noise_fraction` of the respaced schedule, then DDIM-denoise.

    Output `{i:05d}.png` is aligned with `test_paths[i]` and covers all of `test_paths`; pass the subset
    from `data.reconstruction_subset`, never the full list (that would reconstruct all 3,669 images).
    """
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(test_paths)
    step = cfg.sampling_batch_size
    device = resolve_device(device)
    model, sampler = load_model(model_path, device, f"ddim{cfg.sampling_steps}")
    model.eval()
    idx = min(sampler.num_timesteps - 1, max(1, round((sampler.num_timesteps - 1) * cfg.reconstruction_noise_fraction)))
    with torch.no_grad():
        for b, start in enumerate(range(0, n, step)):
            count = min(step, n - start)
            paths = [out_dir / f"{i:05d}.png" for i in range(start, start + count)]
            if all(p.exists() for p in paths):
                continue
            original = torch.stack([image_tensor(p, cfg.image_size) for p in test_paths[start:start + count]]).to(device)
            torch.manual_seed(seed + b)
            x = sampler.q_sample(original, torch.full((count,), idx, device=device, dtype=torch.long))
            for j in reversed(range(idx + 1)):
                t = torch.full((count,), j, device=device, dtype=torch.long)
                x = sampler.ddim_sample(model, x, t, clip_denoised=True)["sample"]
            for path, image in zip(paths, x):
                save_tensor(image, path)
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out_dir
