import csv
import json
import math
import random
from pathlib import Path

from .config import ExperimentConfig, config_hash, rng_streams
from .data import apply_pixel_dropout, image_tensor

MODEL_FLAGS = dict(image_size=64, num_channels=128, num_res_blocks=3,
                   learn_sigma=True, diffusion_steps=4000, noise_schedule="cosine")
MAX_SKIPPED_FRACTION = 0.05


def load_model(checkpoint: str | Path, device: str, timestep_respacing: str = ""):
    import torch
    from improved_diffusion.script_util import create_model_and_diffusion, model_and_diffusion_defaults

    config = model_and_diffusion_defaults()
    config.update(**MODEL_FLAGS, timestep_respacing=timestep_respacing)
    model, diffusion = create_model_and_diffusion(**config)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
    return model.to(device), diffusion


def save_image(x, path: Path) -> None:
    from PIL import Image

    array = x.detach().clamp(-1, 1).add(1).mul(127.5).round().byte().permute(1, 2, 0).cpu().numpy()
    # Write to a temp file first so a crash never leaves a half-written PNG
    tmp = path.with_name(path.name + ".tmp")
    Image.fromarray(array).save(tmp, format="PNG")
    tmp.replace(path)


def finetune(
    cfg: ExperimentConfig, run_name: str, base_checkpoint: str | Path, out_dir: str | Path,
    train_paths: list[Path], dropout_indices: set[int], synthetic_count: int, device: str,
) -> Path:
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n = len(train_paths)
    if n < cfg.batch_size:
        raise ValueError(f"{n} training images is fewer than batch_size {cfg.batch_size}")
    streams = rng_streams(cfg)
    digest = config_hash(cfg, run_name)
    amp = cfg.use_fp16 and device == "cuda"

    # Load all training images and flag the ones that get pixel dropout
    images = torch.stack([image_tensor(p, cfg.image_size) for p in train_paths])
    marked = torch.zeros(n, dtype=torch.bool)
    for i in dropout_indices:
        marked[i] = True

    # Set up the model, optimizer and EMA copy of the weights
    model, diffusion = load_model(base_checkpoint, device)
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    ema = {k: v.detach().clone() for k, v in model.state_dict().items()}
    start = 0
    skipped = torch.zeros((), dtype=torch.long, device=device)

    # Resume from state.pt if it was saved under the same config
    state_path = out_dir / "state.pt"
    if state_path.exists():
        state = torch.load(state_path, map_location="cpu", weights_only=True)
        if state["config_hash"] == digest:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(state["optimizer"])
            scaler.load_state_dict(state["scaler"])
            ema = {k: v.to(device) for k, v in state["ema"].items()}
            start = state["step"]
            skipped += state["skipped"]

    # Keep the loss log up to the resume point
    log_path = out_dir / "loss.csv"
    log = []
    if start and log_path.exists():
        with log_path.open(newline="") as f:
            log = [row for row in csv.reader(f) if row[0] != "step" and int(row[0]) <= start]
    window_loss, window_count = torch.zeros((), device=device), 0

    for step in range(start + 1, cfg.train_steps + 1):
        # Linear warmup, then cosine decay
        lr = cfg.learning_rate
        if step <= cfg.warmup_steps:
            lr *= step / cfg.warmup_steps
        elif cfg.lr_schedule == "cosine":
            progress = (step - cfg.warmup_steps) / max(1, cfg.train_steps - cfg.warmup_steps)
            lr *= 0.5 * (1 + math.cos(math.pi * min(1.0, progress)))
        for group in optimizer.param_groups:
            group["lr"] = lr

        # Pick this step's batch from a fresh shuffle per epoch, so a resumed run sees the same batches
        epoch, slot = divmod(step - 1, n // cfg.batch_size)
        order = list(range(n))
        random.Random(f"{streams['data']}:{epoch}").shuffle(order)
        ids = order[slot * cfg.batch_size:(slot + 1) * cfg.batch_size]
        batch = images[ids]
        torch.manual_seed(streams["train"] + step)
        if marked[ids].any():
            mask_generator = torch.Generator().manual_seed(streams["mask"] + step)
            batch = apply_pixel_dropout(batch, marked[ids], cfg.pixel_dropout, mask_generator)
        batch = batch.to(device)

        # One optimizer step; a non-finite gradient counts as a skipped step
        t = torch.randint(0, diffusion.num_timesteps, (len(batch),), device=device)
        with torch.autocast(device_type=device, enabled=amp):
            loss = diffusion.training_losses(model, batch, t)["loss"].mean()
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        finite = torch.isfinite(grad_norm)
        skipped += (~finite).long()
        if amp or finite.item():
            scaler.step(optimizer)
        scaler.update()

        # Update the EMA weights, with a short warmup on the decay
        decay = min(cfg.ema_decay, 1.0 - 1.0 / (step + 1))
        with torch.no_grad():
            for k, v in model.state_dict().items():
                if v.is_floating_point():
                    ema[k].mul_(decay).add_(v.detach(), alpha=1 - decay)
                else:
                    ema[k].copy_(v)

        # Log the mean loss, and stop if too many steps were skipped
        window_loss += loss.detach().float()
        window_count += 1
        if step == 1 or step % cfg.log_every == 0 or step == cfg.train_steps:
            log.append([step, (window_loss / window_count).item(), lr])
            with log_path.open("w", newline="") as f:
                csv.writer(f).writerows([["step", "loss", "lr"]] + log)
            window_loss, window_count = torch.zeros((), device=device), 0
            print(f"[{run_name}] step {step}/{cfg.train_steps} loss {log[-1][1]:.4f}", flush=True)
            if skipped.item() > MAX_SKIPPED_FRACTION * cfg.train_steps:
                state_path.unlink(missing_ok=True)
                raise RuntimeError(
                    f"[{run_name}] {skipped.item()} of {cfg.train_steps} steps had non-finite gradients "
                    f"(limit {MAX_SKIPPED_FRACTION:.0%}); the model is effectively untrained")

        # Save a resume checkpoint, through a temp file so a crash cannot corrupt state.pt
        if step % cfg.checkpoint_every == 0 and step < cfg.train_steps:
            tmp = state_path.with_suffix(".tmp")
            torch.save({"step": step, "config_hash": digest, "model": model.state_dict(),
                        "optimizer": optimizer.state_dict(), "scaler": scaler.state_dict(),
                        "ema": ema, "skipped": int(skipped.item())}, tmp)
            tmp.replace(state_path)

    # Save the EMA weights, then done.json last so a finished run is recognisable
    model_path = out_dir / "model.pt"
    torch.save({k: v.cpu() for k, v in ema.items()}, model_path)
    (out_dir / "done.json").write_text(json.dumps({
        "steps": cfg.train_steps,
        "examples": n,
        "corrupted_fraction": (len(dropout_indices) + synthetic_count) / n,
        "skipped_steps": int(skipped.item()),
        "config_hash": digest,
    }, indent=2))
    state_path.unlink(missing_ok=True)
    return model_path


def sample_unconditional(cfg: ExperimentConfig, model_path: str | Path, out_dir: str | Path, n: int, seed: int, device: str) -> None:
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, sampler = load_model(model_path, device, f"ddim{cfg.sampling_steps}")
    model.eval()
    with torch.no_grad():
        for b, start in enumerate(range(0, n, cfg.sampling_batch_size)):
            count = min(cfg.sampling_batch_size, n - start)
            paths = [out_dir / f"{i:05d}.png" for i in range(start, start + count)]
            # Skip batches already on disk; the noise is seeded per batch so a resumed batch matches
            if all(p.exists() for p in paths):
                continue
            torch.manual_seed(seed + b)
            size = cfg.image_size
            images = sampler.ddim_sample_loop(model, (count, 3, size, size), device=device, clip_denoised=True)
            for path, image in zip(paths, images):
                save_image(image, path)
            print(f"sampled {start + count}/{n} into {out_dir.name}", flush=True)


def reconstruct(cfg: ExperimentConfig, model_path: str | Path, test_paths: list[Path], out_dir: str | Path, seed: int, device: str) -> None:
    import torch

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, sampler = load_model(model_path, device, f"ddim{cfg.sampling_steps}")
    model.eval()
    # Noise each image part of the way up the schedule, then denoise it back down
    top = min(sampler.num_timesteps - 1, max(1, round((sampler.num_timesteps - 1) * cfg.reconstruction_noise_fraction)))
    with torch.no_grad():
        for b, start in enumerate(range(0, len(test_paths), cfg.sampling_batch_size)):
            batch_paths = test_paths[start:start + cfg.sampling_batch_size]
            paths = [out_dir / f"{start + i:05d}.png" for i in range(len(batch_paths))]
            if all(p.exists() for p in paths):
                continue
            x = torch.stack([image_tensor(p, cfg.image_size) for p in batch_paths]).to(device)
            torch.manual_seed(seed + b)
            x = sampler.q_sample(x, torch.full((len(x),), top, device=device, dtype=torch.long))
            for j in reversed(range(top + 1)):
                t = torch.full((len(x),), j, device=device, dtype=torch.long)
                x = sampler.ddim_sample(model, x, t, clip_denoised=True)["sample"]
            for path, image in zip(paths, x):
                save_image(image, path)
