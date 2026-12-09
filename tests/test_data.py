"""data.reconstruction_subset: the seeded test-set sample that replaces the breed-ordered prefix."""
from pathlib import Path

from corruption_study.data import reconstruction_subset

# Pet's test list is ordered by breed (Abyssinian_*, Bengal_*, ...); 37 breeds, 3,669 images.
BREEDS = [f"Breed{b:02d}" for b in range(37)]
TEST = [Path(f"{breed}_{i}.jpg") for b, breed in enumerate(BREEDS) for i in range(99 + (b < 6))]


def breed(path):
    return path.stem.rsplit("_", 1)[0]


def test_subset_is_deterministic_and_seed_dependent():
    assert reconstruction_subset(TEST, 500, seed=7) == reconstruction_subset(TEST, 500, seed=7)
    assert reconstruction_subset(TEST, 500, seed=7) != reconstruction_subset(TEST, 500, seed=8)


def test_subset_has_requested_length_no_duplicates_and_dataset_order():
    subset = reconstruction_subset(TEST, 500, seed=7)
    assert len(subset) == 500 and len(set(subset)) == 500
    assert subset == sorted(subset, key=TEST.index)


def test_subset_spans_far_more_breeds_than_the_prefix():
    assert len({breed(p) for p in TEST[:500]}) <= 6
    assert len({breed(p) for p in reconstruction_subset(TEST, 500, seed=7)}) >= 35


def test_subset_returns_everything_when_n_covers_the_set():
    assert reconstruction_subset(TEST, len(TEST) + 10, seed=1) == TEST
