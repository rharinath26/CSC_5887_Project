"""Runner checks: phase specs and cache honesty. No torch, GPU or network: sampling, training and
metrics are monkeypatched with fakes that record their calls and write the files the runner expects."""
import csv
import json
from dataclasses import replace
from pathlib import Path

import pytest

from corruption_study import evaluate, runner, sample, train
from corruption_study.config import ExperimentConfig, config_hash
from corruption_study.runner import (
    RunSpec, build_phase_a, build_phase_b, build_phase_c, run_all, run_once,
)

# ---------------------------------------------------------------- phase specs


def names(specs):
    return [s.name for s in specs]


def test_phase_a_covers_every_fraction_for_both_corruptions():
    cfg = ExperimentConfig()
    specs = build_phase_a(cfg)
    nonzero = [f for f in cfg.fractions if f > 0]
    assert len(specs) == 1 + 1 + 2 * len(nonzero)
    assert len(set(names(specs))) == len(specs)
    assert specs[0].kind == "pretrained_reference"
    for kind in ("dropout", "synthetic"):
        assert sorted(s.fraction for s in specs if s.kind == kind) == sorted(nonzero)
    assert [s.kind for s in specs].count("clean") == 1  # fraction 0 is one shared run
    assert {s.seed for s in specs} == {cfg.seed}


def test_phase_a_names_encode_fraction_as_three_digit_percent():
    got = set(names(build_phase_a(ExperimentConfig())))
    assert {"clean", "dropout_010", "synthetic_100", "dropout_030"} <= got


def test_phase_a_synthetic_runs_sample_from_the_base_model():
    assert all(s.source_model == "base" for s in build_phase_a(ExperimentConfig()) if s.kind == "synthetic")


def test_phase_b_uses_only_replicate_seeds():
    cfg = ExperimentConfig()
    specs = build_phase_b(cfg)
    assert {s.seed for s in specs} == set(cfg.seeds) - {cfg.seed}
    assert cfg.seed not in {s.seed for s in specs}
    assert len(set(names(specs))) == len(specs)
    per_seed = 1 + 2 * (len(runner.PHASE_B_FRACTIONS) - 1)
    assert len(specs) == per_seed * (len(cfg.seeds) - 1)
    assert {s.fraction for s in specs} == set(runner.PHASE_B_FRACTIONS)


def test_phase_b_follows_cfg_seed_when_it_is_not_zero():
    cfg = ExperimentConfig(seed=1, seeds=(0, 1, 2))
    assert {s.seed for s in build_phase_b(cfg)} == {0, 2}
    assert {s.seed for s in build_phase_a(cfg)} == {1}


def test_phase_c_chains_each_generation_to_the_previous_one():
    cfg = ExperimentConfig()
    specs = build_phase_c(cfg)
    assert len(specs) == 2 * runner.PHASE_C_GENERATIONS
    assert len(set(names(specs))) == len(specs)
    for kind in ("replacement", "accumulation"):
        chain = [s for s in specs if s.kind == kind]
        assert [s.generation for s in chain] == list(range(1, runner.PHASE_C_GENERATIONS + 1))
        assert chain[0].source_model == "clean"
        for prev, cur in zip(chain, chain[1:]):
            assert cur.source_model == prev.name


def test_phase_c_sources_exist_when_run_in_phase_order():
    cfg = ExperimentConfig()
    available = {"clean"}  # produced by phase A
    for spec in build_phase_c(cfg):
        assert spec.source_model in available
        available.add(spec.name)


def test_run_names_are_unique_across_all_phases():
    cfg = ExperimentConfig()
    everything = names(build_phase_a(cfg)) + names(build_phase_b(cfg)) + names(build_phase_c(cfg))
    assert len(set(everything)) == len(everything)


def test_runspec_rejects_unknown_kind_and_carries_seed():
    with pytest.raises(ValueError):
        RunSpec("x", "bogus")
    assert RunSpec("x", "clean", seed=5).seed == 5

# ---------------------------------------------------------------- fakes


def png_names(folder, n):
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(n):
        (folder / f"{i:05d}.png").write_bytes(b"x")


class Calls:
    """Records stage invocations and writes the same files the real stages would."""

    def __init__(self):
        self.finetune, self.sample, self.recon, self.fid, self.pr, self.rec, self.floor = [], [], [], [], [], [], []
        self.recon_paths, self.sample_progress = [], []

    def install(self, monkeypatch):
        def fake_finetune(cfg, run_name, base, out_dir, data, dropout=frozenset(), progress=None, *,
                          synthetic_count=0, device=None):
            self.finetune.append({"name": run_name, "data": list(data), "dropout": set(dropout),
                                  "synthetic_count": synthetic_count, "progress": progress,
                                  "model_existed": (out_dir / "model.pt").exists()})
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "model.pt").write_bytes(b"w")
            (out_dir / "done.json").write_text(json.dumps({
                "steps": cfg.train_steps, "examples": len(data),
                "corrupted_fraction": (len(dropout) + synthetic_count) / len(data),
                "config_hash": config_hash(cfg, run_name, stage="train")}))
            return out_dir / "model.pt"

        def fake_sample(cfg, model_path, out_dir, n, seed, progress=None, device=None):
            self.sample.append((Path(out_dir), n))
            self.sample_progress.append(progress)
            png_names(Path(out_dir), n)
            return Path(out_dir)

        def fake_reconstruct(cfg, model_path, test_paths, out_dir, seed, device=None):
            self.recon.append(Path(out_dir))
            self.recon_paths.append(list(test_paths))
            png_names(Path(out_dir), len(test_paths))
            return Path(out_dir)

        def fake_fid_floor(cfg, test_paths, work_dir, device):
            self.floor.append(Path(work_dir))
            return {"fid_floor": 1.5, "kid_floor": 0.01, "n_half_a": 1, "n_half_b": 1}

        monkeypatch.setattr(train, "finetune", fake_finetune)
        monkeypatch.setattr(sample, "sample_unconditional", fake_sample)
        monkeypatch.setattr(sample, "reconstruct", fake_reconstruct)
        monkeypatch.setattr(evaluate, "fid_floor", fake_fid_floor)
        monkeypatch.setattr(evaluate, "compute_fid_kid", lambda *a, **k: (self.fid.append(1), {"fid": 10.0, "kid": 0.1})[1])
        monkeypatch.setattr(evaluate, "precision_recall", lambda *a, **k: (self.pr.append(1), {"precision": 0.5, "recall": 0.5})[1])
        monkeypatch.setattr(evaluate, "reconstruction_metrics", lambda *a, **k: (
            self.rec.append(1), {"ssim": 0.9, "lpips": 0.1, "clip_image_cosine": 0.8, "reconstruction_samples": 4})[1])


@pytest.fixture
def cfg():
    return ExperimentConfig(train_steps=10, batch_size=4, eval_samples=8, reconstruction_samples=4,
                            sampling_batch_size=4, checkpoint_every=5, log_every=5)


@pytest.fixture
def calls(monkeypatch):
    c = Calls()
    c.install(monkeypatch)
    return c


@pytest.fixture
def paths(tmp_path):
    """100 nonexistent train paths (the fakes never read them) and 6 real test files."""
    test_dir = tmp_path / "data" / "test"
    png_names(test_dir, 6)
    base = tmp_path / "base.pt"
    base.write_bytes(b"base")
    return {"train": [Path(f"train/{i:05d}.png") for i in range(100)],
            "test": sorted(test_dir.glob("*.png")), "base_checkpoint": base}

# ---------------------------------------------------------------- train-stage cache


def write_done(run_dir, digest):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "model.pt").write_bytes(b"old")
    (run_dir / "done.json").write_text(json.dumps({"config_hash": digest}))


def test_train_stage_skipped_when_done_hash_matches(cfg, paths, calls, tmp_path):
    spec, run_dir = RunSpec("clean", "clean"), tmp_path / "out" / "runs" / "clean"
    write_done(run_dir, config_hash(cfg, "clean", stage="train"))
    result = runner._train_stage(cfg, spec, paths, tmp_path / "out", run_dir, None)
    assert result == run_dir / "model.pt"
    assert calls.finetune == []


def test_train_stage_recomputed_not_raised_on_hash_mismatch(cfg, paths, calls, tmp_path):
    spec, run_dir = RunSpec("clean", "clean"), tmp_path / "out" / "runs" / "clean"
    write_done(run_dir, "0123456789abcdef")  # stored under some other config
    result = runner._train_stage(cfg, spec, paths, tmp_path / "out", run_dir, None)
    assert [c["name"] for c in calls.finetune] == ["clean"]
    assert result.read_bytes() == b"w"
    stored = json.loads((run_dir / "done.json").read_text())["config_hash"]
    assert stored == config_hash(cfg, "clean", stage="train")


def test_train_stage_recomputed_when_done_json_is_corrupt_or_model_missing(cfg, paths, calls, tmp_path):
    spec, run_dir = RunSpec("clean", "clean"), tmp_path / "out" / "runs" / "clean"
    run_dir.mkdir(parents=True)
    (run_dir / "model.pt").write_bytes(b"old")
    (run_dir / "done.json").write_text("{not json")
    runner._train_stage(cfg, spec, paths, tmp_path / "out", run_dir, None)
    assert len(calls.finetune) == 1
    (run_dir / "model.pt").unlink()
    (run_dir / "done.json").write_text(json.dumps({"config_hash": config_hash(cfg, "clean", stage="train")}))
    runner._train_stage(cfg, spec, paths, tmp_path / "out", run_dir, None)
    assert len(calls.finetune) == 2


def test_dropout_stage_marks_floor_fraction_of_train_images(cfg, paths, calls, tmp_path):
    spec = RunSpec("dropout_030", "dropout", 0.3)
    runner._train_stage(cfg, spec, paths, tmp_path, tmp_path / "runs" / spec.name, None)
    call = calls.finetune[0]
    assert len(call["dropout"]) == 30 and call["data"] == paths["train"]
    assert call["dropout"] < set(runner.marked_indices(100, 0.5, cfg.seed))  # nested with the 50% set


def test_synthetic_stage_replaces_floor_fraction_and_counts_synthetics(cfg, paths, calls, tmp_path):
    spec = RunSpec("synthetic_030", "synthetic", 0.3, source_model="base")
    runner._train_stage(cfg, spec, paths, tmp_path, tmp_path / "runs" / spec.name, None)
    call = calls.finetune[0]
    assert len(call["data"]) == 100 and call["synthetic_count"] == 30
    assert sum(1 for p in call["data"] if "synthetic" in p.parts) == 30
    assert call["dropout"] == set()


def test_accumulation_generations_grow_the_training_set(cfg, paths, calls, tmp_path):
    runs = tmp_path / "runs"
    gen1 = RunSpec("accumulation_gen1", "accumulation", 0.5, 1, "base")
    gen2 = RunSpec("accumulation_gen2", "accumulation", 0.5, 2, "accumulation_gen1")
    runner._train_stage(cfg, gen1, paths, tmp_path, runs / gen1.name, None)
    runner._train_stage(cfg, gen2, paths, tmp_path, runs / gen2.name, None)
    first, second = calls.finetune
    assert (len(first["data"]), first["synthetic_count"]) == (200, 100)
    assert (len(second["data"]), second["synthetic_count"]) == (300, 200)  # gen1 pool kept, gen2 pool added
    assert set(first["data"]) < set(second["data"])


def test_recursive_stage_requires_its_source_model(cfg, paths, calls, tmp_path):
    spec = RunSpec("replacement_gen1", "replacement", 1.0, 1, "clean")
    with pytest.raises(FileNotFoundError):
        runner._train_stage(cfg, spec, paths, tmp_path, tmp_path / "runs" / spec.name, None)

# ---------------------------------------------------------------- image-folder cache


def test_sample_folder_skipped_when_marker_hash_matches(cfg, calls, tmp_path):
    folder = tmp_path / "generated"
    png_names(folder, 8)
    runner._finish(folder, "abc")
    runner._sample_cached(cfg, tmp_path / "m.pt", folder, 8, 0, "abc", None)
    assert calls.sample == []


def test_sample_folder_recomputed_from_scratch_on_hash_mismatch(cfg, calls, tmp_path):
    folder = tmp_path / "generated"
    png_names(folder, 20)  # stale files from a larger old config
    runner._finish(folder, "old")
    runner._sample_cached(cfg, tmp_path / "m.pt", folder, 8, 0, "new", None)
    assert calls.sample == [(folder, 8)]
    assert len(list(folder.glob("*.png"))) == 8  # stale extras are deleted, not mixed in
    assert json.loads((tmp_path / "generated.done.json").read_text()) == {"config_hash": "new"}


def test_sample_folder_without_marker_is_not_trusted(cfg, calls, tmp_path):
    folder = tmp_path / "generated"
    png_names(folder, 8)  # full-looking folder, but nothing says which config made it
    runner._sample_cached(cfg, tmp_path / "m.pt", folder, 8, 0, "abc", None)
    assert len(calls.sample) == 1


def test_interrupted_sampling_of_same_config_keeps_partial_files(cfg, tmp_path):
    folder = tmp_path / "generated"
    assert runner._begin(folder, "abc") is False
    (folder / "00000.png").write_bytes(b"x")
    assert runner._begin(folder, "abc") is False  # no done marker yet, same digest -> resume
    assert (folder / "00000.png").exists()
    assert runner._begin(folder, "other") is False  # different config -> partial work is discarded
    assert not (folder / "00000.png").exists()

# ---------------------------------------------------------------- whole-run cache


def test_run_once_reference_second_call_does_no_work(cfg, paths, calls, tmp_path):
    spec = RunSpec("pretrained_reference", "pretrained_reference")
    first = run_once(cfg, spec, paths, tmp_path, None)
    snapshot = (len(calls.sample), len(calls.recon), len(calls.fid), len(calls.pr), len(calls.rec))
    assert snapshot == (1, 1, 1, 1, 1)
    second = run_once(cfg, spec, paths, tmp_path, None)
    assert (len(calls.sample), len(calls.recon), len(calls.fid), len(calls.pr), len(calls.rec)) == snapshot
    assert first == second
    assert first["fid"] == 10.0 and first["steps"] == 0 and "config_hash" not in first
    assert calls.finetune == []


def test_run_once_eval_samples_change_resamples_but_does_not_retrain(cfg, paths, calls, tmp_path):
    spec = RunSpec("clean", "clean")
    run_once(cfg, spec, paths, tmp_path, None)
    bigger = replace(cfg, eval_samples=12)
    row = run_once(bigger, spec, paths, tmp_path, None)
    assert len(calls.finetune) == 1
    assert [n for _, n in calls.sample] == [8, 12]
    assert len(calls.recon) == 1  # reconstruction does not depend on eval_samples
    assert len(calls.fid) == 2 and row["fid_samples"] == 12


def test_run_once_reconstruction_change_leaves_generated_images_alone(cfg, paths, calls, tmp_path):
    spec = RunSpec("clean", "clean")
    run_once(cfg, spec, paths, tmp_path, None)
    run_once(replace(cfg, reconstruction_samples=2), spec, paths, tmp_path, None)
    assert len(calls.finetune) == 1 and len(calls.sample) == 1
    assert len(calls.recon) == 2 and len(calls.rec) == 2


def test_run_once_train_steps_change_invalidates_every_stage(cfg, paths, calls, tmp_path):
    spec = RunSpec("clean", "clean")
    run_once(cfg, spec, paths, tmp_path, None)
    run_once(replace(cfg, train_steps=20), spec, paths, tmp_path, None)
    assert len(calls.finetune) == 2 and len(calls.sample) == 2 and len(calls.recon) == 2 and len(calls.fid) == 2


def test_run_once_uses_spec_seed_for_the_run(cfg, paths, calls, tmp_path):
    row = run_once(cfg, RunSpec("s1_clean", "clean", seed=1), paths, tmp_path, None)
    assert row["seed"] == 1
    done = json.loads((tmp_path / "runs" / "s1_clean" / "done.json").read_text())
    assert done["config_hash"] == config_hash(replace(cfg, seed=1), "s1_clean", stage="train")


def test_run_all_writes_summary_and_reuses_floor(cfg, paths, calls, tmp_path):
    specs = [RunSpec("pretrained_reference", "pretrained_reference"), RunSpec("clean", "clean")]
    rows = run_all(cfg, specs, paths, tmp_path, None)
    assert [r["run"] for r in rows] == ["pretrained_reference", "clean"]
    lines = (tmp_path / "summary.csv").read_text().splitlines()
    assert len(lines) == 3 and lines[0].startswith("run,kind,fraction")
    assert json.loads((tmp_path / "fid_floor.json").read_text())["fid_floor"] == 1.5
    run_all(cfg, specs, paths, tmp_path, None)
    assert len(calls.floor) == 1  # second session reuses the stored floor
    assert len(calls.finetune) == 1
    run_all(replace(cfg, seed=3), specs[:1], paths, tmp_path, None)
    assert len(calls.floor) == 2  # floor depends on seed (which half-split), so it is recomputed

# ---------------------------------------------------------------- stale source models


def test_stale_model_pt_is_deleted_before_retraining(cfg, paths, calls, tmp_path):
    spec, run_dir = RunSpec("clean", "clean"), tmp_path / "out" / "runs" / "clean"
    write_done(run_dir, "0123456789abcdef")
    runner._train_stage(cfg, spec, paths, tmp_path / "out", run_dir, None)
    assert calls.finetune[0]["model_existed"] is False


def test_source_model_is_resolved_by_done_hash_not_file_existence(cfg, paths, tmp_path):
    run_dir = tmp_path / "runs" / "clean"
    run_dir.mkdir(parents=True)
    (run_dir / "model.pt").write_bytes(b"half-written")
    with pytest.raises(FileNotFoundError):  # no done.json
        runner._model_path(cfg, tmp_path, paths, "clean")
    (run_dir / "done.json").write_text(json.dumps({"config_hash": "0123456789abcdef"}))
    with pytest.raises(FileNotFoundError):  # done.json from another config
        runner._model_path(cfg, tmp_path, paths, "clean")
    (run_dir / "done.json").write_text(json.dumps({"config_hash": config_hash(cfg, "clean", stage="train")}))
    assert runner._model_path(cfg, tmp_path, paths, "clean") == run_dir / "model.pt"
    assert runner._model_path(cfg, tmp_path, paths, "base") == paths["base_checkpoint"]


def test_recursive_stage_rejects_source_trained_under_another_config(cfg, paths, calls, tmp_path):
    runs = tmp_path / "runs"
    runner._train_stage(replace(cfg, train_steps=20), RunSpec("clean", "clean"), paths, tmp_path, runs / "clean", None)
    spec = RunSpec("replacement_gen1", "replacement", 1.0, 1, "clean")
    with pytest.raises(FileNotFoundError):
        runner._train_stage(cfg, spec, paths, tmp_path, runs / spec.name, None)

# ---------------------------------------------------------------- common random numbers, subset, progress


def test_pool_seeds_differ_per_label_and_from_run_noise(cfg):
    seeds = {runner._pool_seed(cfg, label) for label in ("synthetic_source/seed0", "recursive/replacement/gen1",
                                                         "recursive/accumulation/gen1")}
    assert len(seeds) == 3
    assert runner.rng_streams(cfg)["sample"] not in seeds
    assert runner._pool_seed(cfg, "a") == runner._pool_seed(cfg, "a")
    assert runner._pool_seed(cfg, "a") != runner._pool_seed(replace(cfg, seed=1), "a")


def test_every_condition_reconstructs_the_same_seeded_subset(cfg, paths, calls, tmp_path):
    run_once(cfg, RunSpec("clean", "clean"), paths, tmp_path, None)
    run_once(cfg, RunSpec("dropout_010", "dropout", 0.1), paths, tmp_path, None)
    first, second = calls.recon_paths
    assert first == second and len(first) == cfg.reconstruction_samples
    assert set(first) <= set(paths["test"])
    expected = runner.reconstruction_subset(paths["test"], cfg.reconstruction_samples, runner.rng_streams(cfg)["data"])
    assert first == expected
    run_once(replace(cfg, seed=1), RunSpec("s1_clean", "clean", seed=1), paths, tmp_path, None)
    assert calls.recon_paths[2] == runner.reconstruction_subset(
        paths["test"], cfg.reconstruction_samples, runner.rng_streams(replace(cfg, seed=1))["data"])


def test_progress_callbacks_reach_training_and_sampling(cfg, paths, calls, tmp_path):
    run_once(cfg, RunSpec("clean", "clean"), paths, tmp_path, None)
    assert callable(calls.finetune[0]["progress"])
    assert calls.sample_progress and all(callable(p) for p in calls.sample_progress)


def test_progress_prints_elapsed_and_eta(monkeypatch, capsys):
    clock = iter([100.0, 110.0, 130.0, 150.0])  # created, first call, second call, third call
    monkeypatch.setattr(runner.time, "time", lambda: next(clock))
    report = runner._progress("clean")
    report(10, 100)
    report(20, 100)
    report(30, 100)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "[clean] 10/100 elapsed 0:00:10 eta ?"
    assert lines[1] == "[clean] 20/100 elapsed 0:00:30 eta 0:02:40"  # 80 steps left at 2 s/step
    assert lines[2] == "[clean] 30/100 elapsed 0:00:50 eta 0:02:20"

# ---------------------------------------------------------------- summary across phases


def test_run_all_summary_accumulates_across_phases(cfg, paths, calls, tmp_path):
    phase_a = [RunSpec("pretrained_reference", "pretrained_reference"), RunSpec("clean", "clean")]
    phase_b = [RunSpec("s1_clean", "clean", seed=1), RunSpec("s1_dropout_050", "dropout", 0.5, seed=1)]
    run_all(cfg, phase_a, paths, tmp_path, None)
    rows = run_all(cfg, phase_b, paths, tmp_path, None)
    assert [r["run"] for r in rows] == ["s1_clean", "s1_dropout_050"]  # return value is still this call's rows
    summary = {r["run"]: r for r in csv.DictReader((tmp_path / "summary.csv").open())}
    assert set(summary) == {"pretrained_reference", "clean", "s1_clean", "s1_dropout_050"}
    assert summary["s1_dropout_050"]["seed"] == "1" and summary["clean"]["steps"] == str(cfg.train_steps)
    assert summary["pretrained_reference"]["steps"] == "0"


def test_summary_skips_runs_stored_under_a_stale_config(cfg, paths, calls, tmp_path):
    run_all(cfg, [RunSpec("pretrained_reference", "pretrained_reference"), RunSpec("clean", "clean")],
            paths, tmp_path, None)
    bigger = replace(cfg, train_steps=20)
    run_all(bigger, [RunSpec("dropout_010", "dropout", 0.1)], paths, tmp_path, None)
    summary = list(csv.DictReader((tmp_path / "summary.csv").open()))
    assert [r["run"] for r in summary] == ["dropout_010"]  # earlier runs hold hashes of the old config


def test_collect_rows_ignores_runs_without_a_spec_file(cfg, paths, calls, tmp_path):
    run_all(cfg, [RunSpec("clean", "clean")], paths, tmp_path, None)
    (tmp_path / "runs" / "clean" / "spec.json").unlink()
    (tmp_path / "runs" / "empty").mkdir()
    assert runner.collect_rows(cfg, tmp_path) == []
