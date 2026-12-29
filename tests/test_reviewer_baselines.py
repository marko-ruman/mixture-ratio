"""Unit tests for reviewer-requested baseline model families."""

from __future__ import annotations

import unittest

import numpy as np

from mr.reviewer_baselines import (
    BatchGenerativeMoE,
    ConditionalNormalizingFlow,
    OnlineGaussianPC,
    OnlineGenerativeMoE,
    WindowedGenerativeMoE,
)


def _make_switching_data(n: int = 300, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    X = rng.normal(0.0, 1.2, size=(n, 2))
    y = np.where(
        X[:, 0] > 0.0,
        2.0 + 1.1 * X[:, 0] - 0.5 * X[:, 1],
        -2.0 - 0.8 * X[:, 0] + 0.9 * X[:, 1],
    ) + 0.3 * rng.standard_normal(n)
    return X, y


class TestReviewerBaselines(unittest.TestCase):
    def test_online_generative_moe_normalization_and_stability(self) -> None:
        X, y = _make_switching_data(n=300, seed=1)
        m = OnlineGenerativeMoE(n_regressors=2, n_components=2, seed=0)
        nll, means = m.prequential_fit_predict(X, y)
        self.assertTrue(np.all(np.isfinite(nll)))
        self.assertTrue(np.all(np.isfinite(means)))

        # Numerical integral int p(y | x) dy ~= 1
        grid = np.linspace(-15.0, 15.0, 1200)
        x_probe = np.array([0.8, -0.4])
        dens = np.array([np.exp(m.predict_logpdf_and_mean(x_probe, float(yg))[0]) for yg in grid])
        integral = float(np.trapezoid(dens, grid) if hasattr(np, "trapezoid") else np.trapz(dens, grid))
        self.assertAlmostEqual(integral, 1.0, delta=1e-2)

    def test_batch_generative_moe_fits_switching_data(self) -> None:
        X, y = _make_switching_data(n=400, seed=2)
        m = BatchGenerativeMoE(n_regressors=2, n_components=2, n_init=4, max_iter=50, seed=0)
        m.fit(X[:250], y[:250])
        nll, means = m.eval_nll_and_means(X[250:], y[250:])
        self.assertTrue(np.all(np.isfinite(nll)))
        self.assertTrue(np.all(np.isfinite(means)))
        self.assertLess(float(np.mean(nll)), 1.5)

        grid = np.linspace(-15.0, 15.0, 1200)
        dens = np.array(
            [np.exp(-float(m.eval_nll_and_means(np.array([[-0.9, 0.3]]), np.array([yg]))[0][0])) for yg in grid]
        )
        integral = float(np.trapz(dens, grid))
        self.assertAlmostEqual(integral, 1.0, delta=1e-2)

    def test_online_gaussian_pc_normalization_and_stability(self) -> None:
        X, y = _make_switching_data(n=300, seed=3)
        m = OnlineGaussianPC(n_regressors=2, n_components=4, seed=0)
        nll, means = m.prequential_fit_predict(X, y)
        self.assertTrue(np.all(np.isfinite(nll)))
        self.assertTrue(np.all(np.isfinite(means)))

        grid = np.linspace(-15.0, 15.0, 1200)
        x_probe = np.array([0.5, 0.2])
        dens = np.array([np.exp(m.predict_logpdf_and_mean(x_probe, float(yg))[0]) for yg in grid])
        integral = float(np.trapz(dens, grid))
        self.assertAlmostEqual(integral, 1.0, delta=1e-2)

    def test_conditional_flow_normalization_and_modes(self) -> None:
        X, y = _make_switching_data(n=250, seed=4)
        # Strict 1-pass online
        flow_on = ConditionalNormalizingFlow(n_regressors=2, hidden=16, n_mix=6, seed=0)
        nll_on, mu_on = flow_on.prequential_fit_predict(X[:150], y[:150])
        self.assertTrue(np.all(np.isfinite(nll_on)))
        self.assertTrue(np.all(np.isfinite(mu_on)))

        # Offline multi-epoch
        flow_off = ConditionalNormalizingFlow(n_regressors=2, hidden=16, n_mix=6, seed=1)
        flow_off.fit_offline(X[:180], y[:180], epochs=20, batch_size=32, lr=0.02)
        nll_off, mu_off = flow_off.eval_nll_and_means(X[180:], y[180:])
        self.assertTrue(np.all(np.isfinite(nll_off)))
        self.assertTrue(np.all(np.isfinite(mu_off)))

        # Exact integral check int p(y | x) dy ~= 1 (Mixture-of-Logistics pushforward)
        grid = np.linspace(-40.0, 40.0, 4000)
        X_probe = np.broadcast_to(np.array([[0.7, -0.3]]), (len(grid), 2)).copy()
        nll_grid, _ = flow_off.eval_nll_and_means(X_probe, grid)
        integral = float(np.trapz(np.exp(-nll_grid), grid))
        self.assertAlmostEqual(integral, 1.0, delta=1e-2)

    def test_windowed_generative_moe_causal_and_normalized(self) -> None:
        X, y = _make_switching_data(n=300, seed=5)
        m = WindowedGenerativeMoE(
            n_regressors=2, n_components=2, window_size=120, refit_every=60, n_init=2, max_iter=30, seed=0
        )
        nll, means = m.prequential_fit_predict(X, y)
        self.assertTrue(np.all(np.isfinite(nll)))
        self.assertTrue(np.all(np.isfinite(means)))
        self.assertIsNotNone(m._batch)
        grid = np.linspace(-15.0, 15.0, 1200)
        X_probe = np.broadcast_to(np.array([[0.8, -0.4]]), (len(grid), 2)).copy()
        nll_grid, _ = m._batch.eval_nll_and_means(X_probe, grid)  # type: ignore[union-attr]
        integral = float(np.trapz(np.exp(-nll_grid), grid))
        self.assertAlmostEqual(integral, 1.0, delta=1e-2)


if __name__ == "__main__":
    unittest.main()
