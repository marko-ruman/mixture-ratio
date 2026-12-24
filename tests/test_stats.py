"""Unit tests for DM-HAC, block bootstrap, and Holm-Bonferroni statistics."""

from __future__ import annotations

import unittest

import numpy as np

from mr.stats import block_bootstrap_ci, diebold_mariano_test, holm_bonferroni


def _sim_ar1(n: int, phi: float, mu: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x = np.empty(n, dtype=np.float64)
    x[0] = mu + rng.standard_normal()
    sd = np.sqrt(1.0 - phi * phi)
    for t in range(1, n):
        x[t] = mu + phi * (x[t - 1] - mu) + sd * rng.standard_normal()
    return x


class TestTimeSeriesStats(unittest.TestCase):
    def test_dm_detects_shift_and_ignores_ar1_null(self) -> None:
        null_diff = _sim_ar1(1500, phi=0.7, mu=0.0, seed=42)
        res_null = diebold_mariano_test(null_diff, np.zeros_like(null_diff))
        self.assertGreater(res_null["p_value"], 0.05)

        shift_diff = _sim_ar1(1500, phi=0.7, mu=-0.35, seed=7)
        res_shift = diebold_mariano_test(shift_diff, np.zeros_like(shift_diff))
        self.assertLess(res_shift["dm_stat"], -3.5)
        self.assertLess(res_shift["p_value"], 1e-4)

        zeros = np.zeros(100, dtype=np.float64)
        res_zero = diebold_mariano_test(zeros, zeros)
        self.assertEqual(res_zero["p_value"], 1.0)

    def test_block_bootstrap_brackets_true_mean(self) -> None:
        x = _sim_ar1(1000, phi=0.6, mu=-0.2, seed=11)
        mean_v, lo, hi = block_bootstrap_ci(x, n_boot=1000, seed=0)
        self.assertLess(lo, mean_v)
        self.assertLess(mean_v, hi)
        self.assertLess(lo, -0.2)
        self.assertGreater(hi, -0.2)

    def test_holm_bonferroni_exact(self) -> None:
        # Sorted: [0.005 (idx 2), 0.02 (idx 0), 0.04 (idx 3), 0.50 (idx 1)]
        # Multipliers: [4, 3, 2, 1] -> [0.02, 0.06, 0.08, 0.50]
        raw = [0.02, 0.50, 0.005, 0.04]
        adj = holm_bonferroni(raw)
        np.testing.assert_allclose(adj, [0.06, 0.50, 0.02, 0.08], atol=1e-12)

        # Monotonicity clamp test
        raw2 = [0.01, 0.012, 0.013]
        # [0.01*3=0.03, 0.012*2=0.024 -> clamped 0.03, 0.013*1=0.013 -> clamped 0.03]
        adj2 = holm_bonferroni(raw2)
        np.testing.assert_allclose(adj2, [0.03, 0.03, 0.03], atol=1e-12)


if __name__ == "__main__":
    unittest.main()
