import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from make_mixture import make_mixture


class MixtureTests(unittest.TestCase):
    def test_reproducible_and_fixed_size(self):
        real = [f"real-{i}" for i in range(10)]
        synthetic = [f"synthetic-{i}" for i in range(10)]
        result = make_mixture(real, synthetic, 10, 0.3, 42)
        self.assertEqual(result, make_mixture(real, synthetic, 10, 0.3, 42))
        self.assertEqual(len(result), 10)
        self.assertEqual(sum(source == "corrupted" for _, source in result), 3)

    def test_rejects_insufficient_or_overlapping_pools(self):
        with self.assertRaises(ValueError):
            make_mixture(["a"], ["b"], 10, 0.5, 1)
        with self.assertRaises(ValueError):
            make_mixture(["a"], ["a"], 1, 0, 1)


if __name__ == "__main__":
    unittest.main()
