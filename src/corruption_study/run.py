import csv
import hashlib
import json
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from .config import ExperimentConfig, config_hash, rng_streams
from .data import build_mixture, half_split, image_tensor, marked_count, marked_indices, reconstruction_subset
from .model import finetune, reconstruct, sample_unconditional

PHASE_B_FRACTIONS = (0.0, 0.25, 0.5, 0.75, 1.0)
PHASE_C_GENERATIONS = 3


@dataclass(frozen=True)
class RunSpec:
    name: str
    kind: str
    fraction: float = 0.0
    generation: int = 0
    source_model: str = ""
    seed: int = 0


def read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return {}


def start_folder(folder: Path, digest: str) -> bool:
    # True if the folder was finished under this hash; otherwise clear it if it came from another config
    if (folder / "done.txt").exists() and (folder / "done.txt").read_text() == digest:
        return True
    if not (folder / "hash.txt").exists() or (folder / "hash.txt").read_text() != digest:
        shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "done.txt").unlink(missing_ok=True)
    (folder / "hash.txt").write_text(digest)
    return False


def copy_images(paths: list[Path], folder: Path, digest: str) -> None:
    # cleanfid wants a folder of images
    if not start_folder(folder, digest):
        for i, path in enumerate(paths):
            shutil.copyfile(path, folder / f"{i:05d}.png")
        (folder / "done.txt").write_text(digest)


def compute_fid_kid(ref_dir: str | Path, gen_dir: str | Path, device: str) -> dict:
    import torch
    from cleanfid import fid

    options = dict(mode="clean", device=torch.device(device), num_workers=0)
    return {"fid": float(fid.compute_fid(str(ref_dir), str(gen_dir), **options)),
            "kid": float(fid.compute_kid(str(ref_dir), str(gen_dir), **options))}


def reconstruction_metrics(recon_dir: str | Path, original_paths: list[Path], image_size: int, device: str) -> dict:
    import lpips
    import open_clip
    import torch
    import torch.nn.functional as F
    from PIL import Image
    from torchmetrics.functional.image import structural_similarity_index_measure

    files = sorted(Path(recon_dir).glob("*.png"))
    perceptual = lpips.LPIPS(net="alex").to(device).eval()
    clip, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai", device=device)
    clip.eval()

    def embed(paths: list[Path]):
        images = [preprocess(Image.open(p).convert("RGB").resize((image_size, image_size), Image.Resampling.BICUBIC))
                  for p in paths]
        return F.normalize(clip.encode_image(torch.stack(images).to(device)).float(), dim=-1)

    # Compare each reconstruction with its original in batches of 100
    ssim, lpips_scores, clip_cosine = [], [], []
    with torch.no_grad():
        for start in range(0, len(files), 100):
            recon, original = files[start:start + 100], original_paths[start:start + 100]
            x = torch.stack([image_tensor(p, image_size) for p in recon]).to(device)
            y = torch.stack([image_tensor(p, image_size) for p in original]).to(device)
            ssim += structural_similarity_index_measure(
                (x + 1) / 2, (y + 1) / 2, data_range=1.0, reduction="none").flatten().tolist()
            lpips_scores += perceptual(x, y).flatten().tolist()
            clip_cosine += (embed(recon) * embed(original)).sum(dim=-1).tolist()
    return {"ssim": sum(ssim) / len(ssim), "lpips": sum(lpips_scores) / len(lpips_scores),
            "clip_image_cosine": sum(clip_cosine) / len(clip_cosine), "reconstruction_samples": len(ssim)}


def fid_floor(cfg: ExperimentConfig, test_paths: list[Path], out_root: str | Path, device: str) -> dict:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    digest = config_hash(cfg, f"fid_floor:{len(test_paths)}")
    floor = read_json(out_root / "fid_floor.json")
    if floor.get("config_hash") != digest:
        # FID between two disjoint halves of the real test set is the best score any model could get
        half_a, half_b = half_split(test_paths, cfg.seed)
        work = out_root / "fid_floor_work"
        copy_images(half_a, work / "half_a", digest)
        copy_images(half_b, work / "half_b", digest)
        scores = compute_fid_kid(work / "half_a", work / "half_b", device)
        floor = {"fid_floor": scores["fid"], "kid_floor": scores["kid"], "config_hash": digest}
        (out_root / "fid_floor.json").write_text(json.dumps(floor, indent=2))
    return floor


def run_once(cfg: ExperimentConfig, spec: RunSpec, paths: dict, out_root: str | Path, device: str) -> dict:
    cfg = replace(cfg, seed=spec.seed)
    out_root = Path(out_root)
    run_dir = out_root / "runs" / spec.name
    run_dir.mkdir(parents=True, exist_ok=True)
    streams = rng_streams(cfg)
    digest = config_hash(cfg, spec.name)
    n = len(paths["train"])
    (run_dir / "spec.json").write_text(json.dumps(asdict(spec)))

    # The reference run is the pretrained model as it is; every other run is fine-tuned unless model.pt is current
    model_path = run_dir / "model.pt"
    if spec.kind == "pretrained_reference":
        model_path = Path(paths["base_checkpoint"])
        (run_dir / "done.json").write_text(json.dumps(
            {"steps": 0, "examples": 0, "corrupted_fraction": 0.0, "config_hash": digest}))
    elif not (model_path.exists() and read_json(run_dir / "done.json").get("config_hash") == digest):
        (run_dir / "done.json").unlink(missing_ok=True)
        model_path.unlink(missing_ok=True)
        train_paths, dropout, synthetic_count = paths["train"], set(), 0
        if spec.kind == "dropout":
            dropout = set(marked_indices(n, spec.fraction, cfg.seed))
        elif spec.kind in ("synthetic", "replacement", "accumulation"):
            # Sample the synthetic images from the base model, or from an earlier run's model
            if spec.kind == "synthetic":
                label, amount = f"synthetic_source/seed{spec.seed}", n
            elif spec.kind == "replacement":
                label, amount = f"recursive/replacement/gen{spec.generation}", marked_count(n, spec.fraction)
            else:
                label, amount = f"recursive/accumulation/gen{spec.generation}", round(n * spec.fraction / (1 - spec.fraction))
            source_path = Path(paths["base_checkpoint"])
            if spec.source_model != "base":
                source_dir = out_root / "runs" / spec.source_model
                if read_json(source_dir / "done.json").get("config_hash") != config_hash(cfg, spec.source_model) or not (source_dir / "model.pt").exists():
                    raise FileNotFoundError(f"source model {spec.source_model!r} is not finished under this config; run it first")
                source_path = source_dir / "model.pt"
            pool_dir = out_root / "synthetic" / label
            pool_digest = config_hash(cfg, f"pool:{label}:{spec.source_model}:{amount}")
            pool_seed = int(hashlib.sha256(f"{streams['sample']}|pool|{label}".encode()).hexdigest()[:15], 16)
            if not start_folder(pool_dir, pool_digest):
                sample_unconditional(cfg, source_path, pool_dir, amount, pool_seed, device)
                (pool_dir / "done.txt").write_text(pool_digest)

            # Build the training list; accumulation keeps the pools of every earlier generation too
            pool = sorted(pool_dir.glob("*.png"))
            mode, fraction = "replacement", spec.fraction
            if spec.kind == "accumulation":
                for g in range(spec.generation - 1, 0, -1):
                    pool = sorted((out_root / "synthetic" / f"recursive/accumulation/gen{g}").glob("*.png")) + pool
                mode, fraction = "accumulation", len(pool) / (n + len(pool))
            train_paths = build_mixture(paths["train"], pool, fraction, mode, cfg.seed)
            real = set(paths["train"])
            synthetic_count = sum(p not in real for p in train_paths)
        print(f"[{spec.name}] fine-tuning on {len(train_paths)} images", flush=True)
        finetune(cfg, spec.name, paths["base_checkpoint"], run_dir, train_paths, dropout, synthetic_count, device)

    # Sample images for FID/KID
    generated = run_dir / "generated"
    if not start_folder(generated, digest):
        sample_unconditional(cfg, model_path, generated, cfg.eval_samples, streams["sample"], device)
        (generated / "done.txt").write_text(digest)

    # Reconstruct a fixed subset of the test images
    recon_paths = reconstruction_subset(paths["test"], cfg.reconstruction_samples, streams["data"])
    recon_dir = run_dir / "reconstructed"
    if not start_folder(recon_dir, digest):
        reconstruct(cfg, model_path, recon_paths, recon_dir, streams["sample"], device)
        (recon_dir / "done.txt").write_text(digest)

    # Score the generated and reconstructed images
    if read_json(run_dir / "metrics.json").get("config_hash") != digest:
        ref_dir = out_root / "ref_test"
        copy_images(paths["test"], ref_dir, f"test:{len(paths['test'])}:{cfg.image_size}")
        metrics = {**compute_fid_kid(ref_dir, generated, device),
                   **reconstruction_metrics(recon_dir, recon_paths, cfg.image_size, device),
                   "fid_samples": cfg.eval_samples, "config_hash": digest}
        (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return summary_row(cfg, run_dir)


def summary_row(cfg: ExperimentConfig, run_dir: Path) -> dict | None:
    # One summary row from a run's files, or None if the run is unfinished or was made under another config
    spec = read_json(run_dir / "spec.json")
    if not spec:
        return None
    spec = RunSpec(**spec)
    digest = config_hash(replace(cfg, seed=spec.seed), spec.name)
    done, metrics = read_json(run_dir / "done.json"), read_json(run_dir / "metrics.json")
    if done.get("config_hash") != digest or metrics.get("config_hash") != digest:
        return None
    return {"run": spec.name, "kind": spec.kind, "fraction": spec.fraction, "generation": spec.generation,
            "seed": spec.seed, "source_model": spec.source_model, "steps": done["steps"],
            "examples": done["examples"], "corrupted_fraction": done["corrupted_fraction"],
            **{k: v for k, v in metrics.items() if k != "config_hash"}}


def write_summary(cfg: ExperimentConfig, out_root: str | Path) -> int:
    # Rebuild summary.csv from every finished run on disk, whichever phase wrote it
    rows = [summary_row(cfg, run_dir) for run_dir in sorted((Path(out_root) / "runs").glob("*"))]
    rows = [row for row in rows if row]
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (Path(out_root) / "summary.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    return len(rows)


def dose_specs(seed: int, fractions: tuple[float, ...], prefix: str) -> list[RunSpec]:
    specs = [RunSpec(f"{prefix}clean", "clean", seed=seed)]
    for fraction in fractions:
        if fraction > 0:
            key = f"{round(fraction * 100):03d}"
            specs.append(RunSpec(f"{prefix}dropout_{key}", "dropout", fraction, seed=seed))
            specs.append(RunSpec(f"{prefix}synthetic_{key}", "synthetic", fraction, source_model="base", seed=seed))
    return specs


def build_phase_a(cfg: ExperimentConfig) -> list[RunSpec]:
    # Dose-response at cfg.seed; the clean run is the 0% point of both kinds
    return [RunSpec("pretrained_reference", "pretrained_reference", seed=cfg.seed)] + dose_specs(cfg.seed, cfg.fractions, "")


def build_phase_b(cfg: ExperimentConfig) -> list[RunSpec]:
    # The other seeds on a coarser fraction grid, for error bars
    return [spec for seed in cfg.seeds if seed != cfg.seed for spec in dose_specs(seed, PHASE_B_FRACTIONS, f"s{seed}_")]


def build_phase_c(cfg: ExperimentConfig) -> list[RunSpec]:
    # Recursive training: each generation samples from the previous one, and generation 1 from the clean model
    specs = []
    for kind, fraction in (("replacement", 1.0), ("accumulation", 0.5)):
        for generation in range(1, PHASE_C_GENERATIONS + 1):
            source = "clean" if generation == 1 else f"{kind}_gen{generation - 1}"
            specs.append(RunSpec(f"{kind}_gen{generation}", kind, fraction, generation, source, cfg.seed))
    return specs


def run_all(cfg: ExperimentConfig, specs: list[RunSpec], paths: dict, out_root: str | Path, device: str) -> None:
    out_root = Path(out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "config.json").write_text(json.dumps(asdict(cfg), indent=2))
    fid_floor(cfg, paths["test"], out_root, device)
    for i, spec in enumerate(specs, 1):
        print(f"[{i}/{len(specs)}] {spec.name}", flush=True)
        run_once(cfg, spec, paths, out_root, device)
        write_summary(cfg, out_root)


def write_provenance(out_root: str | Path, repo_revision: str, checkpoint_path: str | Path) -> dict:
    import torch

    # Hash this package's own source files and the checkpoint
    code = hashlib.sha256()
    for source in sorted(Path(__file__).parent.glob("*.py")):
        code.update(source.name.encode() + b"\0" + source.read_bytes() + b"\0")
    checkpoint = hashlib.sha256()
    with Path(checkpoint_path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            checkpoint.update(chunk)
    provenance = {"upstream_revision": repo_revision, "checkpoint_sha256": checkpoint.hexdigest(),
                  "experiment_sha256": code.hexdigest(), "torch": torch.__version__}
    Path(out_root).mkdir(parents=True, exist_ok=True)
    (Path(out_root) / "provenance.json").write_text(json.dumps(provenance, indent=2))
    return provenance
