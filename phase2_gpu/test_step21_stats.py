"""Offline tests of paired contrasts. No GPUs or training data required."""
import csv
import math
from pathlib import Path
from statistics import stdev
import tempfile
import unittest

from step21_stats import aggregate


def observations():
    # Use different effects under each budget and nuisance scales by seed.
    return [dict(track=track, seed=str(i + 1300), arm=arm,
                 relative_l2=str((i + 1) * (error if track == "steps" else 1)),
                 steps=3000, wall_s="120", relative_pde=.1, boundary_rms=.2,
                 high_mode_abs_error=.3, linf=.4)
            for i in range(6) for track in ("steps", "time")
            for arm, error in [("00", 8), ("10", 4), ("01", 2), ("11", .5)]]


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


class Effects(unittest.TestCase):
    def test_factorial_algebra(self):
        with tempfile.TemporaryDirectory() as root:
            out = Path(root)
            aggregate(observations()[::-1], out, eligible=False)
            effects = read(out / "effects.csv")
            summary = read(out / "summary.csv")
            arms = read(out / "arms.csv")
        self.assertEqual((len(effects), len(summary), len(arms)), (12, 16, 8))
        self.assertTrue(all(r["eligible"] == "0" for r in effects + summary + arms))
        expected = dict(hidden=math.sqrt(1/8), endpoints=math.sqrt(1/32), interaction=.5)
        expected.update({"10_vs_00": .5, "01_vs_00": .25, "11_vs_01": .25,
                         "11_vs_10": .125, "11_vs_00": .0625})
        for row in summary:
            ratio = expected[row["contrast"]] if row["track"] == "steps" else 1
            self.assertAlmostEqual(float(row["mean_log"]), math.log(ratio))
            self.assertAlmostEqual(float(row["geometric_ratio"]), ratio)
            self.assertAlmostEqual(float(row["percent_change"]), 100 * (ratio - 1))
            self.assertAlmostEqual(float(row["sd_log"]), 0)
            self.assertEqual(int(row["negative_count"]), 6 if ratio < 1 else 0)
        self.assertAlmostEqual(float(arms[0]["sd_relative_l2"]), stdev(range(8, 49, 8)))
        self.assertAlmostEqual(float(arms[0]["mean_relative_l2"]), 28.)
        self.assertAlmostEqual(float(effects[0]["interaction"]), math.log(.5))

    def test_incomplete_or_invalid(self):
        rows = observations()
        with tempfile.TemporaryDirectory() as root:
            for bad in [rows[:-1], rows[:-1] + rows[:1], rows[:-8],
                        *[rows[:-1] + [dict(rows[-1], **edit)] for edit in
                          (dict(seed=1399), dict(arm="20"), dict(relative_l2=0),
                           dict(relative_l2="nan"), dict(linf=float("inf")))]]:
                with self.assertRaises(ValueError):
                    aggregate(bad, Path(root), eligible=True)
            self.assertFalse(list(Path(root).iterdir()))


if __name__ == "__main__":
    unittest.main()
