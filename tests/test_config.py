"""Gate-1 checks for config.py: stage-scoped cache hashes and independent RNG streams."""
from dataclasses import replace

import pytest

from corruption_study.config import ExperimentConfig, config_hash, rng_streams


def test_train_steps_changes_train_hash():
    cfg = ExperimentConfig()
    assert config_hash(cfg, "r", "train") != config_hash(replace(cfg, train_steps=cfg.train_steps + 1), "r", "train")


def test_eval_samples_changes_all_but_not_train_hash():
    cfg = ExperimentConfig()
    other = replace(cfg, eval_samples=cfg.eval_samples + 1)
    assert config_hash(cfg, "r", "train") == config_hash(other, "r", "train")
    assert config_hash(cfg, "r", "all") != config_hash(other, "r", "all")


def test_default_stage_is_all():
    cfg = ExperimentConfig()
    assert config_hash(cfg, "r") == config_hash(cfg, "r", "all")


def test_run_name_changes_hash_in_every_stage():
    cfg = ExperimentConfig()
    for stage in ("train", "sample", "recon", "base_sample", "base_recon", "floor", "all"):
        assert config_hash(cfg, "a", stage) != config_hash(cfg, "b", stage)


def test_hash_is_deterministic_16_hex_chars():
    h = config_hash(ExperimentConfig(), "r")
    assert h == config_hash(ExperimentConfig(), "r")
    assert len(h) == 16 and int(h, 16) >= 0


def test_sampling_batch_size_does_not_retrain():
    cfg = ExperimentConfig()
    other = replace(cfg, sampling_batch_size=cfg.sampling_batch_size // 2)
    assert config_hash(cfg, "r", "train") == config_hash(other, "r", "train")


def test_sampling_steps_invalidates_train_because_synthetic_data_uses_it():
    cfg = ExperimentConfig()
    assert config_hash(cfg, "r", "train") != config_hash(replace(cfg, sampling_steps=100), "r", "train")


def test_reconstruction_fields_do_not_touch_train_or_sample():
    cfg = ExperimentConfig()
    other = replace(cfg, reconstruction_samples=7, reconstruction_noise_fraction=0.9)
    for stage in ("train", "sample", "base_sample"):
        assert config_hash(cfg, "r", stage) == config_hash(other, "r", stage)
    assert config_hash(cfg, "r", "recon") != config_hash(other, "r", "recon")


def test_fractions_seeds_and_logging_cadence_are_not_hashed():
    cfg = ExperimentConfig()
    other = replace(cfg, fractions=(0.0, 1.0), seeds=(9,), log_every=1, checkpoint_every=1)
    assert config_hash(cfg, "r", "all") == config_hash(other, "r", "all")


def test_seed_changes_every_stage_hash():
    cfg = ExperimentConfig()
    for stage in ("train", "sample", "recon", "base_sample", "base_recon", "floor", "all"):
        assert config_hash(cfg, "r", stage) != config_hash(replace(cfg, seed=1), "r", stage)


def test_unknown_stage_raises():
    with pytest.raises(KeyError):
        config_hash(ExperimentConfig(), "r", "nope")


def test_rng_streams_are_pairwise_distinct_and_deterministic():
    cfg = ExperimentConfig()
    streams = rng_streams(cfg, "clean")
    assert set(streams) == {"data", "mask", "train", "sample"}
    assert len(set(streams.values())) == 4
    assert streams == rng_streams(cfg, "clean")


def test_rng_streams_are_common_across_run_names_and_change_with_seed():
    cfg = ExperimentConfig()
    base = rng_streams(cfg, "clean")
    assert base == rng_streams(cfg, "dropout_010") == rng_streams(cfg, "synthetic_050") == rng_streams(cfg)
    by_seed = rng_streams(replace(cfg, seed=1), "clean")
    for name in base:
        assert base[name] != by_seed[name]


def test_rng_streams_fit_torch_manual_seed():
    # torch.manual_seed accepts up to 2**63-1; the runner adds a step counter on top.
    assert all(0 <= v < 2**62 for v in rng_streams(ExperimentConfig(), "clean").values())


def test_default_budget_halves_activation_memory_at_equal_images_seen():
    cfg = ExperimentConfig()
    assert (cfg.batch_size, cfg.train_steps, cfg.warmup_steps, cfg.checkpoint_every) == (32, 8000, 400, 1000)
    assert cfg.batch_size * cfg.train_steps == 256_000
