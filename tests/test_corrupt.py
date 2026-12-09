"""Gate-1 checks for corrupt.py: nesting, determinism, pixel dropout and real/synthetic mixtures."""
from pathlib import Path

import pytest

from corruption_study.corrupt import apply_pixel_dropout, build_mixture, marked_indices

TENTHS = [k / 10 for k in range(1, 11)]  # 0.1 ... 1.0, including the 0.30000000000000004 float trap


@pytest.mark.parametrize("n", [100, 1000, 3680])
def test_marked_indices_nest_strictly_and_have_floor_size(n):
    sets = [set(marked_indices(n, f, seed=7)) for f in TENTHS]
    for k, chosen in enumerate(sets, start=1):
        assert len(chosen) == k * n // 10  # floor(f*n) in exact integer arithmetic
    for smaller, larger in zip(sets, sets[1:]):
        assert smaller < larger  # strict subset


def test_marked_indices_size_survives_float_error():
    assert len(marked_indices(100, 0.29, seed=0)) == 29  # 0.29*100 == 28.999999999999996
    assert len(marked_indices(100, 0.0, seed=0)) == 0
    assert len(marked_indices(100, 1.0, seed=0)) == 100


def test_marked_indices_has_no_duplicates_and_stays_in_range():
    chosen = marked_indices(500, 0.7, seed=3)
    assert len(set(chosen)) == len(chosen)
    assert all(0 <= i < 500 for i in chosen)


def test_marked_indices_deterministic_per_seed_and_differs_across_seeds():
    assert marked_indices(1000, 0.4, seed=5) == marked_indices(1000, 0.4, seed=5)
    assert marked_indices(1000, 0.4, seed=5) != marked_indices(1000, 0.4, seed=6)
    assert set(marked_indices(1000, 0.4, seed=5)) != set(marked_indices(1000, 0.4, seed=6))


def reals(n=100):
    return [Path(f"real/{i:05d}.png") for i in range(n)]


def synthetics(n=300):
    return [Path(f"syn/{i:05d}.png") for i in range(n)]


def count_synthetic(paths):
    return sum(1 for p in paths if p.parts[0] == "syn")


def test_replacement_keeps_size_and_swaps_exactly_floor_fraction():
    mixed = build_mixture(reals(), synthetics(), 0.3, "replacement", seed=0)
    assert len(mixed) == 100
    assert count_synthetic(mixed) == 30
    assert len(set(mixed)) == 100


def test_replacement_at_full_fraction_is_all_synthetic():
    mixed = build_mixture(reals(), synthetics(), 1.0, "replacement", seed=0)
    assert len(mixed) == 100 and count_synthetic(mixed) == 100


def test_accumulation_appends_to_reals():
    mixed = build_mixture(reals(), synthetics(), 0.5, "accumulation", seed=0)
    assert len(mixed) == 200
    assert count_synthetic(mixed) == 100
    assert set(reals()) <= set(mixed)  # every real image is kept


def test_accumulation_at_full_fraction_raises():
    with pytest.raises(ValueError):
        build_mixture(reals(), synthetics(), 1.0, "accumulation", seed=0)


def test_mixture_errors_on_too_few_synthetics_and_unknown_mode():
    with pytest.raises(ValueError):
        build_mixture(reals(), synthetics(10), 0.5, "replacement", seed=0)
    with pytest.raises(ValueError):
        build_mixture(reals(), synthetics(10), 0.5, "accumulation", seed=0)
    with pytest.raises(ValueError):
        build_mixture(reals(), synthetics(), 0.5, "bogus", seed=0)


def test_replacement_mixtures_nest_across_fractions():
    previous = None
    for f in (0.1, 0.2, 0.3, 0.5, 0.8, 1.0):
        mixed = build_mixture(reals(), synthetics(), f, "replacement", seed=4)
        syn = {p for p in mixed if p.parts[0] == "syn"}
        replaced = set(reals()) - set(mixed)
        if previous is not None:
            assert previous[0] < syn  # synthetics nest (taken from the front of the pool)
            assert previous[1] < replaced  # the reals that were replaced nest too
        previous = (syn, replaced)


def test_accumulation_mixtures_nest_across_fractions():
    previous = None
    for f in (0.1, 0.25, 0.5, 0.75):
        mixed = build_mixture(reals(), synthetics(), f, "accumulation", seed=4)
        syn = {p for p in mixed if p.parts[0] == "syn"}
        if previous is not None:
            assert previous < syn
        previous = syn


# torch-dependent tests import it per-test so the torch-free tests above still run without it.

def dropout_batch(n=2000, size=64, p=0.1, seed=0):
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(seed)
    # Values in (-0.9, 1) so a -1.0 in the output can only have come from the mask.
    batch = torch.rand((n, 3, size, size), generator=g) * 1.9 - 0.9
    marked = torch.zeros(n, dtype=torch.bool)
    marked[::2] = True
    out = apply_pixel_dropout(batch, marked, p, torch.Generator().manual_seed(1))
    return batch, marked, out


def test_pixel_dropout_blanks_p_of_pixels_in_marked_images():
    p = 0.1
    batch, marked, out = dropout_batch(p=p)
    blanked = (out[marked] == -1.0).all(dim=1).float().mean(dim=(1, 2))  # per-image fraction
    assert abs(blanked.mean().item() - p) <= 0.01
    assert blanked.min().item() >= p - 0.03 and blanked.max().item() <= p + 0.03  # ~6 sigma per image


def test_pixel_dropout_leaves_unmarked_images_bit_identical():
    torch = pytest.importorskip("torch")
    batch, marked, out = dropout_batch()
    assert torch.equal(out[~marked], batch[~marked])


def test_pixel_dropout_touches_only_the_masked_pixels():
    torch = pytest.importorskip("torch")
    batch, marked, out = dropout_batch(n=200)
    changed = out != batch
    assert (out[changed] == -1.0).all()
    assert not changed[~marked].any()


def test_pixel_dropout_blanks_all_channels_together():
    torch = pytest.importorskip("torch")
    _, marked, out = dropout_batch(n=200)
    blank = out[marked] == -1.0
    assert blank.any()
    assert torch.equal(blank[:, 0], blank[:, 1]) and torch.equal(blank[:, 1], blank[:, 2])


def test_pixel_dropout_varies_by_generator_state_and_is_repeatable():
    torch = pytest.importorskip("torch")
    g = torch.Generator().manual_seed(0)
    batch = torch.zeros(8, 3, 16, 16)
    marked = torch.ones(8, dtype=torch.bool)
    a = apply_pixel_dropout(batch, marked, 0.3, torch.Generator().manual_seed(5))
    b = apply_pixel_dropout(batch, marked, 0.3, torch.Generator().manual_seed(5))
    c = apply_pixel_dropout(batch, marked, 0.3, torch.Generator().manual_seed(6))
    assert torch.equal(a, b)
    assert not torch.equal(a, c)
    # Each image draws its own mask rather than reusing one across the batch.
    assert not torch.equal(a[0], a[1])
