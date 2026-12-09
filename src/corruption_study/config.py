import hashlib
import json
from dataclasses import asdict, dataclass


# eval_samples is the Pet test-set size, so FID compares two sets of equal size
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
    eval_samples: int = 3669
    reconstruction_samples: int = 500
    sampling_steps: int = 50
    sampling_batch_size: int = 250
    reconstruction_noise_fraction: float = 0.5
    log_every: int = 50
    checkpoint_every: int = 1000
    seeds: tuple[int, ...] = (0, 1, 2)


def config_hash(cfg: ExperimentConfig, run_name: str) -> str:
    # Any config change gives a new hash, so cached results are recomputed
    blob = json.dumps({**asdict(cfg), "run_name": run_name}, sort_keys=True)
    return hashlib.sha256(blob.encode()).hexdigest()[:16]


def rng_streams(cfg: ExperimentConfig, run_name: str | None = None) -> dict[str, int]:
    # Seeds depend on cfg.seed only (run_name is ignored on purpose) so every run at one seed sees the same noise
    names = ("data", "mask", "train", "sample")
    return {name: int(hashlib.sha256(f"{cfg.seed}|{name}".encode()).hexdigest()[:15], 16) for name in names}
