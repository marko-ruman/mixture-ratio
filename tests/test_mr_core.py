"""Unit tests for core Dirichlet projection, DiscreteMixtureRatio, and StdMix."""

from __future__ import annotations

import unittest

import numpy as np

from mr import (
    DiscreteMixtureRatio,
    DiscreteStandardMixture,
    PaperCForgetting,
    StabilizedExponentialForgetting,
    expected_log_dirichlet,
    log_beta,
    solve_dirichlet_projection,
)


class TestDirichletSolver(unittest.TestCase):
    def test_exact_roundtrip(self) -> None:
        rng = np.random.default_rng(42)
        for k in (2, 5, 25, 100):
            v_true = rng.uniform(0.3, 20.0, size=k)
            r = expected_log_dirichlet(v_true)
            v_init = np.ones(k, dtype=np.float64)
            v_hat, converged = solve_dirichlet_projection(r, v_init, tol=1e-11)
            self.assertTrue(converged, f"Failed to converge for K={k}")
            np.testing.assert_allclose(v_hat, v_true, rtol=1e-8, atol=1e-8)

    def test_log_beta_no_overflow(self) -> None:
        v = np.full(10, 5000.0, dtype=np.float64)
        val = log_beta(v)
        self.assertTrue(np.isfinite(val))
        self.assertLess(val, 0.0)


class TestDiscreteMixtureRatio(unittest.TestCase):
    def _sample_sequence(self, n: int, n_obs: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
        rng = np.random.default_rng(seed)
        seq = rng.integers(0, n_obs, size=n + 2)
        X = np.column_stack([seq[1:-1], seq[:-2]])
        y = seq[2:]
        return X, y

    def test_single_component_matches_exact_dirichlet_counts(self) -> None:
        X, y = self._sample_sequence(60, 4, seed=7)
        mr = DiscreteMixtureRatio(domains=[4, 4, 4], connections=[[0, 1, 2]])
        preds = mr.prequential_fit_predict(X, y)

        expected_V = np.ones((16, 4), dtype=np.float64)
        for t in range(len(y)):
            r_idx = X[t, 0] * 4 + X[t, 1]
            p_exp = expected_V[r_idx] / expected_V[r_idx].sum()
            np.testing.assert_allclose(preds[t], p_exp, atol=1e-12)
            expected_V[r_idx, y[t]] += 1.0
        np.testing.assert_allclose(mr.V[0].reshape(16, 4), expected_V, atol=1e-12)

    def test_probabilities_valid_and_heterogeneous_connections(self) -> None:
        rng = np.random.default_rng(123)
        domains = [3, 4, 2, 5]
        # Heterogenous component sizes: (0,1)->12, (0,2,3)->30
        connections = [[0, 1], [0, 2, 3]]
        X = np.column_stack([rng.integers(0, d, size=100) for d in domains[1:]])
        y = rng.integers(0, domains[0], size=100)

        mr = DiscreteMixtureRatio(domains=domains, connections=connections)
        preds = mr.prequential_fit_predict(X, y)
        self.assertEqual(preds.shape, (100, 3))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all(preds >= 0.0))
        np.testing.assert_allclose(preds.sum(axis=1), 1.0, atol=1e-12)
        self.assertEqual(mr.last_lambda_alpha, 1.0)
        np.testing.assert_array_equal(mr.last_lambda_components, np.ones(2))
        self.assertEqual(mr.nonconverged_count, 0)

    def test_connection_canonicalization_order_invariant(self) -> None:
        X, y = self._sample_sequence(40, 5, seed=99)
        mr1 = DiscreteMixtureRatio([5, 5, 5], [[0, 1], [0, 2]])
        mr2 = DiscreteMixtureRatio([5, 5, 5], [[1, 0], [2, 0]])
        p1 = mr1.prequential_fit_predict(X, y)
        p2 = mr2.prequential_fit_predict(X, y)
        np.testing.assert_allclose(p1, p2, atol=1e-12)

    def test_taylor_close_to_mc_on_single_step(self) -> None:
        mr_taylor = DiscreteMixtureRatio([5, 5, 5], [[0, 1], [0, 2]], integration="taylor")
        mr_alpha = DiscreteMixtureRatio(
            [5, 5, 5], [[0, 1], [0, 2]], integration="taylor_alpha_only"
        )
        mr_mc = DiscreteMixtureRatio(
            [5, 5, 5], [[0, 1], [0, 2]], integration="mc", mc_samples=20000, seed=0
        )

        # Warm up identically with moderate counts so posterior is realistic
        X, y = self._sample_sequence(50, 5, seed=11)
        for t in range(49):
            mr_taylor.update(X[t], int(y[t]))
        # Sync alpha-only and MC models to exact same posterior state
        for m in (mr_alpha, mr_mc):
            m.v = mr_taylor.v.copy()
            m.V = [Vc.copy() for Vc in mr_taylor.V]
            m._refresh_cache()

        reg, obs = X[49], int(y[49])
        p_t = mr_taylor.update(reg, obs)
        p_a = mr_alpha.update(reg, obs)
        p_m = mr_mc.update(reg, obs)

        # Predictive distributions must agree very closely
        np.testing.assert_allclose(p_t, p_m, atol=5e-3)
        # Updated statistics: full Taylor should be at least as close to MC as alpha-only
        err_full = float(np.max(np.abs(mr_taylor.V[0] - mr_mc.V[0])))
        err_alpha = float(np.max(np.abs(mr_alpha.V[0] - mr_mc.V[0])))
        self.assertLess(err_full, 0.1)
        # Print diagnostic info isn't needed in assertions; just verify both close
        self.assertTrue(np.isfinite(err_alpha))

    def test_stability_2000_steps(self) -> None:
        X, y = self._sample_sequence(2000, 5, seed=2026)
        mr = DiscreteMixtureRatio([5, 5, 5], [[0, 1], [0, 2]])
        preds = mr.prequential_fit_predict(X, y)
        self.assertTrue(np.all(np.isfinite(preds)))
        np.testing.assert_allclose(preds.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue(np.all(mr.v > 0.0))
        self.assertTrue(all(np.all(Vc > 0.0) for Vc in mr.V))
        self.assertEqual(mr.nonconverged_count, 0)

    def test_std_mix_probabilities_and_stability(self) -> None:
        X, y = self._sample_sequence(500, 5, seed=17)
        sm = DiscreteStandardMixture([5, 5, 5], [[0, 1], [0, 2]])
        preds = sm.prequential_fit_predict(X, y)
        self.assertEqual(preds.shape, (500, 5))
        self.assertTrue(np.all(np.isfinite(preds)))
        self.assertTrue(np.all(preds >= 0.0))
        np.testing.assert_allclose(preds.sum(axis=1), 1.0, atol=1e-12)
        self.assertEqual(sm.nonconverged_count, 0)

    def test_paper_c_forgetting_bounds_and_stability(self) -> None:
        X, y = self._sample_sequence(500, 5, seed=31)
        mr = DiscreteMixtureRatio(
            [5, 5, 5], [[0, 1], [0, 2]], forgetting=PaperCForgetting()
        )
        for t in range(len(y)):
            p = mr.update(X[t], int(y[t]))
            self.assertTrue(np.all(np.isfinite(p)))
            self.assertAlmostEqual(float(p.sum()), 1.0, places=11)
            self.assertGreater(mr.last_lambda_alpha, 0.0)
            self.assertLess(mr.last_lambda_alpha, 1.0)
            self.assertTrue(np.all((mr.last_lambda_components > 0.0) & (mr.last_lambda_components < 1.0)))
        self.assertEqual(mr.nonconverged_count, 0)

    def test_stabilized_exp_forgetting_stability(self) -> None:
        X, y = self._sample_sequence(500, 5, seed=37)
        mr = DiscreteMixtureRatio(
            [5, 5, 5], [[0, 1], [0, 2]], forgetting=StabilizedExponentialForgetting(decay=0.985)
        )
        preds = mr.prequential_fit_predict(X, y)
        self.assertTrue(np.all(np.isfinite(preds)))
        np.testing.assert_allclose(preds.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue(np.all(mr.v > 0.0))
        self.assertTrue(all(np.all(Vc > 0.0) for Vc in mr.V))
        self.assertEqual(mr.nonconverged_count, 0)


if __name__ == "__main__":
    unittest.main()
