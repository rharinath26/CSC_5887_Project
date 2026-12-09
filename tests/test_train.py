"""train.py: EMA ramp, and (when torch is installed) the NaN-step guard on a toy model."""
import json

import pytest

from corruption_study import train
from corruption_study.config import ExperimentConfig


def test_ema_decay_ramps_then_is_capped_at_the_configured_value():
    cfg = ExperimentConfig(ema_decay=0.999)
    assert train.ema_decay(cfg, 1) == pytest.approx(0.5)
    assert train.ema_decay(cfg, 1000) == 0.999  # 1 - 1/1001 > 0.999, so the cap is already in force
    assert train.ema_decay(cfg, 999) == pytest.approx(1 - 1 / 1000)
    assert train.ema_decay(cfg, 4000) == 0.999


def test_ema_decay_is_nondecreasing():
    cfg = ExperimentConfig()
    values = [train.ema_decay(cfg, s) for s in range(1, 3000)]
    assert values == sorted(values)


@pytest.fixture
def toy(monkeypatch, tmp_path):
    """finetune over a one-parameter model whose loss is NaN on the 1-based calls in `nan_calls`."""
    torch = pytest.importorskip("torch")
    from PIL import Image

    class Diffusion:
        num_timesteps = 10

        def __init__(self):
            self.calls, self.nan_calls = 0, set()

        def training_losses(self, model, x, t):
            self.calls += 1
            loss = (model.w * x.flatten(1).mean(1)).pow(2)
            return {"loss": loss * float("nan") if self.calls in self.nan_calls else loss}

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.w = torch.nn.Parameter(torch.ones(()))

    diffusion = Diffusion()
    monkeypatch.setattr(train, "load_model", lambda checkpoint, device: (Model().to(device), diffusion))
    paths = []
    for i in range(8):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (8, 8), (i * 20, 10, 10)).save(path)
        paths.append(path)
    cfg = ExperimentConfig(image_size=8, train_steps=100, batch_size=4, warmup_steps=5, log_every=10,
                           checkpoint_every=50, use_fp16=False)
    return cfg, paths, diffusion, tmp_path / "run"


def test_finetune_records_skipped_steps_in_done_json(toy):
    cfg, paths, diffusion, out_dir = toy
    diffusion.nan_calls = {3, 50}  # 2% of steps, under the 5% limit
    model_path = train.finetune(cfg, "toy", "unused", out_dir, paths, device="cpu")
    done = json.loads((out_dir / "done.json").read_text())
    assert done["skipped_steps"] == 2 and model_path.exists()


def test_finetune_raises_and_writes_no_model_when_over_five_percent_skipped(toy):
    cfg, paths, diffusion, out_dir = toy
    diffusion.nan_calls = set(range(1, 101))
    with pytest.raises(RuntimeError, match="non-finite"):
        train.finetune(cfg, "toy", "unused", out_dir, paths, device="cpu")
    assert not (out_dir / "model.pt").exists() and not (out_dir / "done.json").exists()
    assert not (out_dir / "state.pt").exists()


def test_finetune_tolerates_exactly_five_percent(toy):
    cfg, paths, diffusion, out_dir = toy
    diffusion.nan_calls = {1, 20, 40, 60, 80}  # 5 of 100 == the limit, not over it
    train.finetune(cfg, "toy", "unused", out_dir, paths, device="cpu")
    assert json.loads((out_dir / "done.json").read_text())["skipped_steps"] == 5
