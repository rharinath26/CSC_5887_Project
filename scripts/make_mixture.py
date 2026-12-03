#!/usr/bin/env python3
"""Make a reproducible fixed-size replacement mixture from image path lists."""
import argparse
import csv
import random
from pathlib import Path


def read_paths(filename):
    lines = [line.strip() for line in Path(filename).read_text().splitlines() if line.strip()]
    paths = [str(Path(line).resolve()) for line in lines]
    if len(set(paths)) != len(paths):
        raise ValueError(f"Duplicate paths in {filename}")
    missing = [path for path in paths if not Path(path).is_file()]
    if missing:
        raise ValueError(f"Missing file: {missing[0]}")
    return paths


def make_mixture(real, corrupted, size, fraction, seed):
    if size <= 0 or not 0 <= fraction <= 1:
        raise ValueError("size must be positive and fraction must be between 0 and 1")
    if len(set(real)) != len(real) or len(set(corrupted)) != len(corrupted):
        raise ValueError("Each pool must contain unique paths")
    if set(real) & set(corrupted):
        raise ValueError("Real and corrupted pools overlap")
    # Round half up so that the rule is explicit and reproducible.
    corrupted_count = int(size * fraction + 0.5)
    real_count = size - corrupted_count
    if real_count > len(real) or corrupted_count > len(corrupted):
        raise ValueError("A pool is too small for the requested mixture")
    rng = random.Random(seed)
    rows = [(p, "real") for p in rng.sample(real, real_count)]
    rows += [(p, "corrupted") for p in rng.sample(corrupted, corrupted_count)]
    rng.shuffle(rows)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real", required=True)
    parser.add_argument("--corrupted", required=True)
    parser.add_argument("--size", type=int, required=True)
    parser.add_argument("--fraction", type=float, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    try:
        rows = make_mixture(read_paths(args.real), read_paths(args.corrupted),
                            args.size, args.fraction, args.seed)
        output = Path(args.output)
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("w", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["path", "source", "seed"])
            writer.writerows((path, source, args.seed) for path, source in rows)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    count = sum(source == "corrupted" for _, source in rows)
    print(f"Wrote {len(rows)} examples to {output}; corrupted: {count} ({count / len(rows):.1%})")


if __name__ == "__main__":
    main()
