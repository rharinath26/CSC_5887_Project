"""Experiment configuration, cache-invalidation hashing and independent RNG streams.

Stdlib only. `config_hash` is what makes the runner's cache honest: a stage is reused only when
the hash stored beside it equals the hash of the current config.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass

_BASE = ("seed", "image_size")
# sampling_steps is in the training set because synthetic training data is sampled with it;
# sampling_batch_size is not (it only re-partitions the noise, so tuning it for OOM must not retrain).
_TRAIN = _BASE + (
    "train_steps", "batch_size", "learning_rate", "lr_schedule", "warmup_steps",
    "ema_decay", "grad_clip", "use_fp16", "pixel_dropout", "sampling_steps",
)
_SAMPLING = ("sampling_steps", "sampling_batch_size")
_STAGE_FIELDS: dict[str, tuple[str, ...]] = {
    "train": _TRAIN,
    "base_sample": _BASE + _SAMPLING + ("eval_samples",),
    "base_recon": _BASE + _SAMPLING + ("reconstruction_samples", "reconstruction_noise_fraction"),
    "sample": _TRAIN + _SAMPLING + ("eval_samples",),
    "recon": _TRAIN + _SAMPLING + ("reconstruction_samples", "reconstruction_noise_fraction"),
    "floor": _BASE,
    "all": _TRAIN + _SAMPLING + ("eval_samples", "reconstruction_samples", "reconstruction_noise_fraction"),
}


@dataclass
class ExperimentConfig:
    seed: int = 0
    image_size: int = 64
    train_steps: int = 8000
    batch_size: int = 32
    learning_rate: float = 1e-5
    lr_schedule: str = "cosine"
    warmup_steps: int = 400
    ema_decay: float = 0.999
    grad_clip: float = 1.0
    use_fp16: bool = True
    pixel_dropout: float = 0.1
    fractions: tuple[float, ...] = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0)
    eval_samples: int = 3669  # == len(Pet test); FID is least biased when both sets match in size
    reconstruction_samples: int = 500
    sampling_steps: int = 50
    sampling_batch_size: int = 250
    reconstruction_noise_fraction: float = 0.5
    log_every: int = 50
    checkpoint_every: int = 1000
    seeds: tuple[int, ...] = (0, 1, 2)


def config_hash(cfg: ExperimentConfig, run_name: str, stage: str = "all") -> str:
    """16-char sha256 over the config fields that affect `stage`'s output, plus `run_name`.

    `stage` narrows the field set so e.g. changing `eval_samples` does not retrain; the default
    "all" covers every output-affecting field. Fractions, seeds and logging cadence are excluded:
    the first two are encoded in the run itself, the last never changes results.
    """
    values = asdict(cfg)
    payload = {name: values[name] for name in _STAGE_FIELDS[stage]}
    payload["run_name"] = run_name
    blob = json.dumps(payload, sort_keys=True, default=list)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def rng_streams(cfg: ExperimentConfig, run_name: str | None = None) -> dict[str, int]:
    """Four independent seeds so changing e.g. the dropout mask never shifts the data order.

    Derived from `(cfg.seed, stream)` only: every condition at one seed shares its shuffle order,
    timesteps, training noise and sampling noise (common random numbers), so a gap between two
    conditions is the corruption and not run-to-run noise. `run_name` is accepted for call-site
    compatibility and deliberately ignored; cache identity (`config_hash`) is what stays per-run.
    """
    def derive(stream: str) -> int:
        digest = hashlib.sha256(f"{cfg.seed}|{stream}".encode()).hexdigest()
        return int(digest[:15], 16)

    return {name: derive(name) for name in ("data", "mask", "train", "sample")}
