"""Fine-tune the pretrained ImageNet-64 diffusion model on a list of images, optionally with pixel dropout.

Fixes the pilot's training: shuffled epochs instead of one image drawn with replacement, AdamW with
warmup + cosine LR, gradient clipping, and EMA weights (what `model.pt` holds). Everything that
varies per step is re-derived from (stream seed, step), so resuming from `state.pt` is exact and
`state.pt` needs only plain tensors (it loads with weights_only=True).
"""
from __future__ import annotations

import csv
import json
import math
import random
from pathlib import Path
from typing import TYPE_CHECKING, AbstractSet, Callable, Sequence

from .config import ExperimentConfig, config_hash, rng_streams
from .corrupt import apply_pixel_dropout
from .data import image_tensor
from .sample import load_model, resolve_device

MAX_SKIPPED_FRACTION = 0.05

if TYPE_CHECKING:
    import torch


def learning_rate(cfg: ExperimentConfig, step: int) -> float:
    """Linear warmup over `warmup_steps`, then cosine decay to 0 ("constant" holds after warmup)."""
    if cfg.lr_schedule not in ("cosine", "constant"):
        raise ValueError(f"unknown lr_schedule {cfg.lr_schedule!r}")
    if step <= cfg.warmup_steps:
        return cfg.learning_rate * step / max(1, cfg.warmup_steps)
    if cfg.lr_schedule == "constant":
        return cfg.learning_rate
    progress = (step - cfg.warmup_steps) / max(1, cfg.train_steps - cfg.warmup_steps)
    return cfg.learning_rate * 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))


def ema_decay(cfg: ExperimentConfig, step: int) -> float:
    """Warmed-up EMA decay: 1 - 1/(step+1) until it reaches `cfg.ema_decay` (step 1000 for 0.999)."""
    return min(cfg.ema_decay, 1.0 - 1.0 / (step + 1))


def _epoch_batch(n: int, batch_size: int, data_seed: int, step: int) -> list[int]:
    """Indices for 1-based `step`: each epoch is a fresh permutation consumed in full batches (last partial dropped)."""
    per_epoch = n // batch_size
    epoch, slot = divmod(step - 1, per_epoch)
    order = list(range(n))
    random.Random(f"{data_seed}:{epoch}").shuffle(order)
    return order[slot * batch_size:(slot + 1) * batch_size]


def finetune(
    cfg: ExperimentConfig, run_name: str, base_checkpoint: str | Path, out_dir: str | Path,
    train_paths: Sequence[Path], dropout_indices: AbstractSet[int] = frozenset(),
    progress: Callable[[int, int], None] | None = None,
    *, synthetic_count: int = 0, device: "str | torch.device | None" = None,
) -> Path:
    """Fine-tune and return `out_dir/model.pt` (EMA weights).

    `dropout_indices` index into `train_paths`. `synthetic_count` only feeds the realized corrupted
    fraction in done.json, since this function cannot tell synthetic paths from real ones.
    `progress(step, total_steps)` is called at each log. `state.pt` is deleted once the run completes.
    Steps whose gradients are non-finite (the GradScaler skips them) are counted into done.json;
    more than `MAX_SKIPPED_FRACTION` of `train_steps` raises instead of returning a barely-trained model.
    """
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(train_paths)
    if n < cfg.batch_size:
        raise ValueError(f"{n} training images is fewer than batch_size {cfg.batch_size}")
    streams = rng_streams(cfg, run_name)
    digest = config_hash(cfg, run_name, stage="train")
    device = resolve_device(device)
    amp = cfg.use_fp16 and device.type == "cuda"

    images = torch.stack([image_tensor(p, cfg.image_size) for p in train_paths])
    marked = torch.zeros(n, dtype=torch.bool)
    for i in dropout_indices:
        marked[i] = True

    model, diffusion = load_model(base_checkpoint, device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}

    start = 0
    skipped = torch.zeros((), dtype=torch.long, device=device)
    state_path = out_dir / "state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config_hash"] == digest:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            ema = {k: v.to(device) for k, v in state["ema"].items()}
            start = state["step"]
            skipped += state.get("skipped", 0)

    log_path = out_dir / "loss.csv"
    retained = []
    if start and log_path.exists():
        with log_path.open(newline="") as old:
            retained = [row for row in csv.DictReader(old) if int(row["step"]) <= start]
    with log_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["step", "loss", "lr"])
        writer.writerows([[r["step"], r["loss"], r["lr"]] for r in retained])
        window, window_count = torch.zeros((), device=device), 0
        for step in range(start + 1, cfg.train_steps + 1):
            lr = learning_rate(cfg, step)
            for group in optimizer.param_groups:
                group["lr"] = lr
            ids = _epoch_batch(n, cfg.batch_size, streams["data"], step)
            batch = images[ids]
            torch.manual_seed(streams["train"] + step)
            if marked[ids].any():
                mask_gen = torch.Generator().manual_seed(streams["mask"] + step)
                batch = apply_pixel_dropout(batch, marked[ids], cfg.pixel_dropout, mask_gen)
            batch = batch.to(device)
            t = torch.randint(0, diffusion.num_timesteps, (len(batch),), device=device)
            with torch.autocast(device_type=device.type, enabled=amp):
                loss = diffusion.training_losses(model, batch, t)["loss"].mean()
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
            finite = torch.isfinite(grad_norm)
            skipped += (~finite).long()  # exactly the steps the scaler skips; no per-step sync
            if amp or finite.item():  # without a scaler nothing else stops a NaN step from poisoning the weights
                scaler.step(optimizer)
            scaler.update()
            if step == start + 1 and device.type == "cuda":
                print(f"[{run_name}] peak CUDA memory after step {step}: "
                      f"{torch.cuda.max_memory_allocated() / 2**30:.1f} GiB", flush=True)
            # Ramp the decay: a flat 0.999 from step 0 would leave the pretrained init dominating the saved weights.
            decay = ema_decay(cfg, step)
            with torch.no_grad():
                for k, v in model.state_dict().items():
                    if v.is_floating_point():
                        ema[k].mul_(decay).add_(v.detach(), alpha=1 - decay)
                    else:
                        ema[k].copy_(v)
            window += loss.detach().float()
            window_count += 1
            if step == 1 or step % cfg.log_every == 0 or step == cfg.train_steps:
                writer.writerow([step, (window / window_count).item(), lr])
                f.flush()
                if skipped.item() > MAX_SKIPPED_FRACTION * cfg.train_steps:
                    break
                window, window_count = torch.zeros((), device=device), 0
                if progress is not None:
                    progress(step, cfg.train_steps)
            if step % cfg.checkpoint_every == 0 and step < cfg.train_steps:
                tmp = state_path.with_suffix(".tmp")
                torch.save({"step": step, "config_hash": digest, "model": model.state_dict(),
                            "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                            "ema": ema, "skipped": int(skipped.item())}, tmp)
                tmp.replace(state_path)

    skipped_steps = int(skipped.item())
    if skipped_steps > MAX_SKIPPED_FRACTION * cfg.train_steps:
        state_path.unlink(missing_ok=True)  # its weights may already be poisoned; do not resume from it
        raise RuntimeError(
            f"[{run_name}] {skipped_steps} of {cfg.train_steps} steps had non-finite gradients and were "
            f"skipped (limit {MAX_SKIPPED_FRACTION:.0%}); the model is effectively untrained")
    model_path = out_dir / "model.pt"
    tmp_model = model_path.with_suffix(".tmp")
    torch.save({k: v.cpu() for k, v in ema.items()}, tmp_model)
    tmp_model.replace(model_path)
    realized = (len(dropout_indices) + synthetic_count) / n
    (out_dir / "done.json").write_text(json.dumps({
        "steps": cfg.train_steps,
        "examples": n,
        "epochs": cfg.train_steps * cfg.batch_size / n,
        "corrupted_fraction": realized,
        "skipped_steps": skipped_steps,
        "rng_streams": streams,
        "config_hash": digest,
    }, indent=2))
    state_path.unlink(missing_ok=True)
    del model, optimizer, ema
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return model_path
