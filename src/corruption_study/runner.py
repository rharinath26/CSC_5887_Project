"""Run orchestration: specs for the three phases, per-stage hash-checked caching, summary and provenance.

A run is fine-tune -> sample -> reconstruct -> metrics. Each stage stores the `config_hash` it was
produced under beside its output and is reused only when that matches the current config; a
mismatch silently recomputes (the pilot skipped on filename alone and returned stale artifacts).
Code edits are not hashed, so recompute by hand after changing the pipeline itself.

`paths` is a mapping with keys "train" and "test" (lists of PNG paths) and "base_checkpoint".
"""
from __future__ import annotations

import csv
import hashlib
import json
import shutil
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

from .config import ExperimentConfig, config_hash, rng_streams
from .corrupt import build_mixture, marked_indices
from .data import reconstruction_subset

KINDS = ("clean", "dropout", "synthetic", "pretrained_reference", "replacement", "accumulation")
PHASE_B_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
PHASE_C_GENERATIONS = 3
REPLACEMENT_FRACTION = 1.0
ACCUMULATION_FRACTION = 0.5  # accumulation is undefined at 1.0


@dataclass(frozen=True)
class RunSpec:
    """One run. `source_model` is "base" or the run name whose samples form the synthetic data."""

    name: str
    kind: str
    fraction: float = 0.0
    generation: int = 0
    source_model: str = ""
    seed: int = 0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"unknown run kind {self.kind!r}")


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def _marker(folder: Path) -> Path:
    return folder.with_name(folder.name + ".done.json")


def _progress_marker(folder: Path) -> Path:
    return folder.with_name(folder.name + ".progress.json")


def _begin(folder: Path, digest: str) -> bool:
    """True if `folder` is complete under `digest`. Otherwise prepares it for (re)computation.

    Files left by an interrupted run of the same config are kept so sampling resumes; anything else
    is deleted, since a half-filled folder from another config would otherwise be skipped as done.
    """
    if folder.exists() and _read_json(_marker(folder)).get("config_hash") == digest:
        return True
    if folder.exists() and _read_json(_progress_marker(folder)).get("config_hash") != digest:
        shutil.rmtree(folder)
    _marker(folder).unlink(missing_ok=True)
    folder.mkdir(parents=True, exist_ok=True)
    _progress_marker(folder).write_text(json.dumps({"config_hash": digest}))
    return False


def _finish(folder: Path, digest: str) -> None:
    _marker(folder).write_text(json.dumps({"config_hash": digest}))
    _progress_marker(folder).unlink(missing_ok=True)


def _duration(seconds: float) -> str:
    minutes, secs = divmod(int(seconds), 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}"


def _progress(label: str) -> Callable[[int, int], None]:
    """Callback printing `label done/total` with elapsed time and an ETA from the rate since its first call."""
    started = time.time()
    first: list[tuple[int, float]] = []

    def report(done: int, total: int) -> None:
        now = time.time()
        if not first:
            first.append((done, now))
        base_done, base_time = first[0]
        eta = _duration((total - done) * (now - base_time) / (done - base_done)) if done > base_done else "?"
        print(f"[{label}] {done}/{total} elapsed {_duration(now - started)} eta {eta}", flush=True)

    return report


def _sample_cached(cfg: ExperimentConfig, model_path: Path, folder: Path, n: int, seed: int, digest: str, device: Any,
                   label: str = "sample") -> Path:
    from .sample import sample_unconditional

    if not _begin(folder, digest):
        sample_unconditional(cfg, model_path, folder, n, seed, progress=_progress(label), device=device)
        _finish(folder, digest)
    return folder


def _model_path(cfg: ExperimentConfig, out_root: Path, paths: Mapping[str, Any], source: str) -> Path:
    """The base checkpoint, or a source run's `model.pt` -- trusted only if its done.json carries the current train hash."""
    if source in ("", "base"):
        return Path(paths["base_checkpoint"])
    run_dir = out_root / "runs" / source
    done = _read_json(run_dir / "done.json")
    if done.get("config_hash") != config_hash(cfg, source, stage="train") or not (run_dir / "model.pt").exists():
        raise FileNotFoundError(f"source model {source!r} has no finished model.pt under the current config in {run_dir}; run it first")
    return run_dir / "model.pt"


def _pool_seed(cfg: ExperimentConfig, label: str) -> int:
    """Sampling seed of a synthetic pool: per label (runs sharing a pool share its noise), distinct from every run's own noise."""
    digest = hashlib.sha256(f"{rng_streams(cfg)['sample']}|pool|{label}".encode()).hexdigest()
    return int(digest[:15], 16)


def _pool_dir_digest(cfg: ExperimentConfig, source: str, label: str, n: int) -> str:
    stage = "base_sample" if source in ("", "base") else "sample"
    return config_hash(cfg, f"pool:{label}:{source or 'base'}:{n}", stage=stage)


def _synthetic_pool(
    cfg: ExperimentConfig, spec: RunSpec, paths: Mapping[str, Any], out_root: Path, device: Any
) -> tuple[list[Path], str]:
    """Synthetic images for a training mix, and the build_mixture mode.

    Accumulation concatenates every earlier generation's pool (already on disk, written when that
    generation ran) with this generation's, and returns the matching effective fraction.
    """
    n = len(paths["train"])
    source = spec.source_model or "base"
    if spec.kind == "synthetic":
        label, amount = f"synthetic_source/seed{spec.seed}", n
    elif spec.kind == "replacement":
        label, amount = f"recursive/replacement/gen{spec.generation}", int(spec.fraction * n + 1e-9)
    else:
        label, amount = f"recursive/accumulation/gen{spec.generation}", round(n * spec.fraction / (1 - spec.fraction))
    folder = out_root / "synthetic" / label
    digest = _pool_dir_digest(cfg, source, label, amount)
    _sample_cached(cfg, _model_path(cfg, out_root, paths, source), folder, amount, _pool_seed(cfg, label), digest, device,
                   f"pool {label}")
    pool = sorted(folder.glob("*.png"))
    if spec.kind == "accumulation":
        earlier = [sorted((out_root / "synthetic" / f"recursive/accumulation/gen{g}").glob("*.png"))
                   for g in range(1, spec.generation)]
        pool = [p for files in earlier for p in files] + pool
    return pool, "accumulation" if spec.kind == "accumulation" else "replacement"


def _train_stage(cfg: ExperimentConfig, spec: RunSpec, paths: Mapping[str, Any], out_root: Path, run_dir: Path, device: Any) -> Path:
    from .train import finetune

    train_paths = list(paths["train"])
    digest = config_hash(cfg, spec.name, stage="train")
    model_path = run_dir / "model.pt"
    if model_path.exists() and _read_json(run_dir / "done.json").get("config_hash") == digest:
        return model_path
    (run_dir / "done.json").unlink(missing_ok=True)
    model_path.unlink(missing_ok=True)  # never leave a stale model.pt for a source lookup to find
    data, dropout, synthetic_count = train_paths, frozenset(), 0
    if spec.kind == "dropout":
        dropout = frozenset(marked_indices(len(train_paths), spec.fraction, cfg.seed))
    elif spec.kind in ("synthetic", "replacement", "accumulation"):
        pool, mode = _synthetic_pool(cfg, spec, paths, out_root, device)
        fraction = spec.fraction
        if mode == "accumulation":
            fraction = len(pool) / (len(train_paths) + len(pool))
        data = build_mixture(train_paths, pool, fraction, mode, cfg.seed)
        real = set(train_paths)
        synthetic_count = sum(1 for p in data if p not in real)
    print(f"[{spec.name}] fine-tuning on {len(data)} images", flush=True)
    return finetune(cfg, spec.name, paths["base_checkpoint"], run_dir, data, dropout,
                    _progress(spec.name), synthetic_count=synthetic_count, device=device)


def run_once(cfg: ExperimentConfig, spec: RunSpec, paths: Mapping[str, Any], out_root: str | Path, device: Any) -> dict:
    """Execute (or reuse) every stage of one run and return its summary row."""
    from .evaluate import compute_fid_kid, precision_recall, reconstruction_metrics
    from .sample import reconstruct

    cfg = replace(cfg, seed=spec.seed)
    out_root = Path(out_root)
    run_dir = out_root / "runs" / spec.name
    run_dir.mkdir(parents=True, exist_ok=True)
    streams = rng_streams(cfg, spec.name)
    reference = spec.kind == "pretrained_reference"
    prefix = "base_" if reference else ""

    if reference:
        model_path, train_meta = Path(paths["base_checkpoint"]), {"steps": 0, "examples": 0, "corrupted_fraction": 0.0}
    else:
        model_path = _train_stage(cfg, spec, paths, out_root, run_dir, device)
        done = _read_json(run_dir / "done.json")
        train_meta = {k: done[k] for k in ("steps", "examples", "corrupted_fraction")}

    (run_dir / "spec.json").write_text(json.dumps(asdict(spec)))
    generated = _sample_cached(cfg, model_path, run_dir / "generated", cfg.eval_samples, streams["sample"],
                               config_hash(cfg, spec.name, stage=prefix + "sample"), device, f"{spec.name} sample")
    recon_paths = reconstruction_subset(paths["test"], cfg.reconstruction_samples, streams["data"])
    recon_dir = run_dir / "reconstructed"
    recon_digest = config_hash(cfg, spec.name, stage=prefix + "recon")
    if not _begin(recon_dir, recon_digest):
        reconstruct(cfg, model_path, recon_paths, recon_dir, streams["sample"], device=device)
        _finish(recon_dir, recon_digest)

    metrics_path = run_dir / "metrics.json"
    metrics_digest = config_hash(cfg, spec.name, stage="all")
    metrics = _read_json(metrics_path)
    if metrics.get("config_hash") != metrics_digest:
        ref_dir = _reference_dir(out_root, paths["test"])
        metrics = {
            **compute_fid_kid(ref_dir, generated, device),
            **precision_recall(ref_dir, generated, device),
            **reconstruction_metrics(recon_dir, recon_paths, cfg.image_size, device),
            "fid_samples": cfg.eval_samples,
            "config_hash": metrics_digest,
        }
        metrics_path.write_text(json.dumps(metrics, indent=2))
    return _summary_row(spec, train_meta, metrics)


def _summary_row(spec: RunSpec, train_meta: dict, metrics: dict) -> dict:
    return {"run": spec.name, "kind": spec.kind, "fraction": spec.fraction, "generation": spec.generation,
            "seed": spec.seed, "source_model": spec.source_model, **train_meta,
            **{k: v for k, v in metrics.items() if k != "config_hash"}}


def _reference_dir(out_root: Path, test_paths: Sequence[Path]) -> Path:
    """The full real test set as one flat folder (cleanfid wants a directory)."""
    folder = out_root / "ref_test"
    digest = hashlib.sha256("\n".join(map(str, test_paths)).encode()).hexdigest()[:16]
    if not _begin(folder, digest):
        for i, path in enumerate(test_paths):
            shutil.copyfile(path, folder / f"{i:05d}.png")
        _finish(folder, digest)
    return folder


def _dose_specs(cfg: ExperimentConfig, seed: int, fractions: Sequence[float]) -> list[RunSpec]:
    prefix = "" if seed == cfg.seed else f"s{seed}_"
    specs = [RunSpec(f"{prefix}clean", "clean", seed=seed)]
    for fraction in fractions:
        if fraction == 0:
            continue
        key = f"{round(fraction * 100):03d}"
        specs.append(RunSpec(f"{prefix}dropout_{key}", "dropout", fraction, seed=seed))
        specs.append(RunSpec(f"{prefix}synthetic_{key}", "synthetic", fraction, source_model="base", seed=seed))
    return specs


def build_phase_a(cfg: ExperimentConfig) -> list[RunSpec]:
    """Dose-response at `cfg.seed`; fraction 0 is one shared `clean` run for both kinds."""
    return [RunSpec("pretrained_reference", "pretrained_reference", seed=cfg.seed)] + _dose_specs(cfg, cfg.seed, cfg.fractions)


def build_phase_b(cfg: ExperimentConfig) -> list[RunSpec]:
    """Replicate seeds (every entry of `cfg.seeds` except `cfg.seed`) at a coarser fraction grid."""
    return [spec for seed in cfg.seeds if seed != cfg.seed for spec in _dose_specs(cfg, seed, PHASE_B_FRACTIONS)]


def build_phase_c(cfg: ExperimentConfig) -> list[RunSpec]:
    """Recursive training, replacement vs accumulation; generation 1 samples from the `clean` model."""
    specs = []
    for kind, fraction in (("replacement", REPLACEMENT_FRACTION), ("accumulation", ACCUMULATION_FRACTION)):
        for generation in range(1, PHASE_C_GENERATIONS + 1):
            source = "clean" if generation == 1 else f"{kind}_gen{generation - 1}"
            specs.append(RunSpec(f"{kind}_gen{generation}", kind, fraction, generation, source, cfg.seed))
    return specs


def collect_rows(cfg: ExperimentConfig, out_root: str | Path) -> list[dict]:
    """Summary rows of every finished run under `out_root/runs`, whichever phase wrote them.

    A run counts only if its metrics.json (and, for trained runs, done.json) carry the hash of the
    current `cfg`; runs without a spec.json (written by `run_once`) cannot be reconstructed and are skipped.
    """
    rows = []
    for run_dir in sorted((Path(out_root) / "runs").glob("*")):
        try:
            spec = RunSpec(**_read_json(run_dir / "spec.json"))
        except (TypeError, ValueError):
            continue
        run_cfg = replace(cfg, seed=spec.seed)
        metrics = _read_json(run_dir / "metrics.json")
        if metrics.get("config_hash") != config_hash(run_cfg, spec.name, stage="all"):
            continue
        if spec.kind == "pretrained_reference":
            train_meta = {"steps": 0, "examples": 0, "corrupted_fraction": 0.0}
        else:
            done = _read_json(run_dir / "done.json")
            if done.get("config_hash") != config_hash(run_cfg, spec.name, stage="train"):
                continue
            train_meta = {k: done[k] for k in ("steps", "examples", "corrupted_fraction")}
        rows.append(_summary_row(spec, train_meta, metrics))
    return rows


def write_summary(cfg: ExperimentConfig, out_root: str | Path, current: Sequence[dict] = ()) -> int:
    """Rewrite `summary.csv` as every valid finished run on disk united with `current` (which wins); returns the row count."""
    out_root = Path(out_root)
    merged = {row["run"]: row for row in collect_rows(cfg, out_root)}
    merged.update((row["run"], row) for row in current)
    rows = list(merged.values())
    fields: list[str] = []
    for row in rows:
        fields += [k for k in row if k not in fields]
    with (out_root / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def run_all(cfg: ExperimentConfig, specs: Sequence[RunSpec], paths: Mapping[str, Any], out_root: str | Path, device: Any) -> list[dict]:
    """Run `specs` in order, reusing every valid cached stage, and rewrite summary.csv after each run.

    summary.csv holds every finished run on disk (earlier phases included), not just `specs`.
    """
    from .evaluate import fid_floor

    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    floor_path = out_root / "fid_floor.json"
    floor_digest = config_hash(cfg, f"fid_floor:{len(paths['test'])}", stage="floor")
    if _read_json(floor_path).get("config_hash") != floor_digest:
        floor = fid_floor(cfg, paths["test"], out_root / "fid_floor_work", device)
        floor_path.write_text(json.dumps({**floor, "config_hash": floor_digest}, indent=2))
    rows: list[dict] = []
    for i, spec in enumerate(specs, 1):
        print(f"[{i}/{len(specs)}] {spec.name}", flush=True)
        rows.append(run_once(cfg, spec, paths, out_root, device))
        write_summary(cfg, out_root, rows)
    return rows


def write_provenance(out_root: str | Path, repo_revision: str, checkpoint_path: str | Path) -> dict:
    """Record upstream revision, checkpoint hash and a hash of this package's own source files."""
    try:
        import torch
        torch_version = torch.__version__
    except ImportError:
        torch_version = None

    package = Path(__file__).resolve().parent
    code = hashlib.sha256()
    for source in sorted(package.glob("*.py")):
        code.update(source.name.encode() + b"\0" + source.read_bytes() + b"\0")
    checkpoint = hashlib.sha256()
    with Path(checkpoint_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            checkpoint.update(chunk)
    provenance = {"upstream_revision": repo_revision, "checkpoint_sha256": checkpoint.hexdigest(),
                  "experiment_sha256": code.hexdigest(), "torch": torch_version}
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return provenance
