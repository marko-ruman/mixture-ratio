"""Unit tests for continuous factorized Gaussian/NIG Mixture Ratio models."""

from __future__ import annotations

import unittest

import numpy as np
from scipy.special import digamma

from mr import (
    GaussianMixtureRatio,
    GaussianStandardMixture,
    NIGFactor,
    OnlineScalarMarginal,
)
from mr.nig import _gaussian_logpdf, solve_nu_from_log_gap


class TestNIGAndNuSolver(unittest.TestCase):
    def test_nu_solver_roundtrip(self) -> None:
        for nu_true in (2.5, 4.0, 10.0, 50.0, 500.0, 5000.0):
            x = 0.5 * nu_true
            gap = float(np.log(x) - digamma(x))
            nu_hat, ok = solve_nu_from_log_gap(gap)
            self.assertTrue(ok, f"Failed for nu={nu_true}")
            np.testing.assert_allclose(nu_hat, nu_true, rtol=1e-7, atol=1e-7)

    def test_conjugate_update_matches_batch_normal_equations(self) -> None:
        rng = np.random.default_rng(7)
        p = 3
        X = rng.normal(size=(40, p))
        X[:, 0] = 1.0
        y = X @ np.array([1.5, -0.8, 0.4]) + 0.5 * rng.normal(size=40)

        V0 = np.eye(p) * 2.0
        nu0, L0 = 6.0, 4.0
        f = NIGFactor(theta=np.zeros(p), V_psi=V0.copy(), nu=nu0, Lambda=L0)
        for i in range(len(y)):
            f = f.conjugate_update(float(y[i]), X[i])

        # Exact batch posterior
        V_batch = V0 + X.T @ X
        theta_batch = np.linalg.solve(V_batch, X.T @ y)
        nu_batch = nu0 + len(y)
        L_batch = L0 + float(np.sum(y * y) - np.dot(theta_batch, V_batch @ theta_batch))
        np.testing.assert_allclose(f.V_psi, V_batch, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(f.theta, theta_batch, rtol=1e-10, atol=1e-10)
        np.testing.assert_allclose(f.nu, nu_batch, rtol=1e-12)
        np.testing.assert_allclose(f.Lambda, L_batch, rtol=1e-10, atol=1e-10)

    def test_marginal_affine_equivariance(self) -> None:
        rng = np.random.default_rng(11)
        x = rng.normal(0.0, 1.0, size=60)
        a, b = 100.0, 500.0
        x_aff = a * x + b

        m1 = OnlineScalarMarginal(init_scale=1.0, anchor_on_first=True)
        m2 = OnlineScalarMarginal(init_scale=a, anchor_on_first=True)
        for t in range(len(x)):
            if t >= 10:
                lp1 = m1.log_pdf(float(x[t]), family="gaussian")
                lp2 = m2.log_pdf(float(x_aff[t]), family="gaussian")
                # p(ax + b) = p(x) / |a| => log p(ax + b) = log p(x) - log|a|
                np.testing.assert_allclose(lp2, lp1 - np.log(abs(a)), atol=1e-9)
            m1.update(float(x[t]))
            m2.update(float(x_aff[t]))


class TestGaussianMixtureRatio(unittest.TestCase):
    def test_single_component_matches_exact_nig(self) -> None:
        rng = np.random.default_rng(21)
        X = rng.normal(size=(50, 2))
        y = 0.7 * X[:, 0] - 0.3 * X[:, 1] + 0.4 + 0.3 * rng.normal(size=50)

        gmr = GaussianMixtureRatio(n_regressors=2, connections=[[0, 1, 2]])
        f_ref = NIGFactor(theta=np.zeros(3), V_psi=np.eye(3), nu=6.0, Lambda=4.0)
        for t in range(len(y)):
            psi = np.array([1.0, X[t, 0], X[t, 1]])
            lp_ref = f_ref.predictive_logpdf(float(y[t]), psi)
            lp_gmr = gmr.update(X[t], float(y[t]))
            np.testing.assert_allclose(lp_gmr, lp_ref, atol=1e-10)
            f_ref = f_ref.conjugate_update(float(y[t]), psi)
        np.testing.assert_allclose(gmr.factors[0][0].theta, f_ref.theta, atol=1e-10)
        np.testing.assert_allclose(gmr.factors[0][0].Lambda, f_ref.Lambda, atol=1e-10)

    def test_finite_difference_H_gradients(self) -> None:
        """Verify analytical H * dH/dtau and H * dH/dtheta match central finite differences."""
        rng = np.random.default_rng(33)
        gmr = GaussianMixtureRatio(
            n_regressors=2,
            connections=[[0, 1], [0, 1, 2]],
            complement_mode="empirical_marginal",
        )
        # Warm up a bit so parameters are non-trivial
        for _ in range(30):
            reg = rng.normal(size=2)
            obs = float(0.6 * reg[0] - 0.4 * reg[1] + 0.5 * rng.normal())
            gmr.update(reg, obs)

        reg = np.array([0.8, -1.1])
        obs = 0.25
        phis, psis = gmr._build_phi_psi(reg, obs=obs)
        log_G_rel = gmr._compute_log_G_rel(reg)
        alpha = gmr.v / np.sum(gmr.v)

        def eval_log_H(thetas: list[list[np.ndarray]], taus: list[list[float]]) -> float:
            ells = []
            for c in range(gmr.n_components):
                s = float(np.log(alpha[c]) + log_G_rel[c])
                for i in range(1, len(phis[c])):
                    s += _gaussian_logpdf(
                        float(phis[c][i]),
                        float(np.dot(thetas[c][i], psis[c][i])),
                        1.0 / taus[c][i],
                    )
                ells.append(s)
            m = max(ells)
            return -(m + float(np.log(np.sum(np.exp(np.array(ells) - m)))))

        thetas = [[f.theta.copy() for f in comp] for comp in gmr.factors]
        taus = [[f.expected_inv_r for f in comp] for comp in gmr.factors]

        ells = []
        for c in range(gmr.n_components):
            s = float(np.log(alpha[c]) + log_G_rel[c])
            for i in range(1, len(phis[c])):
                s += _gaussian_logpdf(
                    float(phis[c][i]),
                    float(np.dot(thetas[c][i], psis[c][i])),
                    1.0 / taus[c][i],
                )
            ells.append(s)
        ells_arr = np.array(ells)
        m = float(np.max(ells_arr))
        w_tilde = np.exp(ells_arr - (m + np.log(np.sum(np.exp(ells_arr - m)))))

        eps = 1e-6
        for c in range(gmr.n_components):
            for i in range(1, len(phis[c])):
                t0 = taus[c][i]
                err = float(phis[c][i]) - float(np.dot(thetas[c][i], psis[c][i]))
                # d(log H)/dtau = H^{-1} dH/dtau
                taus[c][i] = t0 + eps
                lp_p = eval_log_H(thetas, taus)
                taus[c][i] = t0 - eps
                lp_m = eval_log_H(thetas, taus)
                taus[c][i] = t0
                fd_tau = (lp_p - lp_m) / (2.0 * eps)
                ana_tau = -0.5 * w_tilde[c] * ((1.0 / t0) - err * err)
                np.testing.assert_allclose(ana_tau, fd_tau, rtol=1e-5, atol=1e-6)

                # d(log H)/dtheta = H^{-1} dH/dtheta
                for k in range(len(thetas[c][i])):
                    th0 = thetas[c][i][k]
                    thetas[c][i][k] = th0 + eps
                    lp_p = eval_log_H(thetas, taus)
                    thetas[c][i][k] = th0 - eps
                    lp_m = eval_log_H(thetas, taus)
                    thetas[c][i][k] = th0
                    fd_th = (lp_p - lp_m) / (2.0 * eps)
                    ana_th = -w_tilde[c] * t0 * err * psis[c][i][k]
                    np.testing.assert_allclose(ana_th, fd_th, rtol=1e-5, atol=1e-6)

    def test_no_variance_explosion_150_steps(self) -> None:
        """Precision-Taylor must keep regressor variance bounded on correlated AR(2) streams."""
        rng = np.random.default_rng(77)
        y_seq = np.zeros(160, dtype=np.float64)
        for t in range(2, 160):
            y_seq[t] = 0.85 * y_seq[t - 1] - 0.1 * y_seq[t - 2] + 0.35 * rng.standard_normal()
        y_seq = (y_seq - np.mean(y_seq)) / np.std(y_seq)

        gmr = GaussianMixtureRatio(
            2, [[0, 1], [0, 2]], complement_mode="empirical_marginal", integration="taylor"
        )
        for t in range(2, 152):
            reg = np.array([y_seq[t - 1], y_seq[t - 2]])
            lp = gmr.update(reg, float(y_seq[t]))
            self.assertTrue(np.isfinite(lp))
        for comp in gmr.factors:
            for f in comp[1:]:
                self.assertLess(f.expected_r, 10.0)
                self.assertGreater(f.nu, 5.0)

    def test_affine_invariance_heterogeneous_vs_flat_gaussian(self) -> None:
        """empirical_marginal preserves dynamic weights under affine rescaling; flat_gaussian collapses."""
        rng = np.random.default_rng(42)
        T = 80
        X = rng.normal(0.0, 1.0, size=(T, 2))
        y = 0.8 * X[:, 0] - 0.5 * X[:, 1] + 0.3 * rng.normal(size=T)

        # Affine transform: coordinate 1 scaled x100 shifted +500; coordinate 2 scaled x0.05 shifted -7
        scales = np.array([100.0, 0.05])
        shifts = np.array([500.0, -7.0])
        X_aff = X * scales + shifts

        # Build equivalent models with matched prior scales/offsets
        g_orig = GaussianMixtureRatio(2, [[0, 1], [0, 1, 2]], complement_mode="empirical_marginal", q_family="gaussian")
        g_aff = GaussianMixtureRatio(2, [[0, 1], [0, 1, 2]], complement_mode="empirical_marginal", q_family="gaussian")
        g_aff.marginals[0] = OnlineScalarMarginal(init_nu=4.0, init_n=1e-2, init_scale=float(scales[0]))
        g_aff.marginals[1] = OnlineScalarMarginal(init_nu=4.0, init_n=1e-2, init_scale=float(scales[1]))
        # Feed identical marginals up to affine transform
        for t in range(T):
            g_orig.marginals[0].update(float(X[t, 0]))
            g_orig.marginals[1].update(float(X[t, 1]))
            g_aff.marginals[0].update(float(X_aff[t, 0]))
            g_aff.marginals[1].update(float(X_aff[t, 1]))
        # Transform factor priors for regressor factors to represent the exact same joint density
        # phi_c[i] = a_y * x + b_y, psi_aff = A @ psi_orig =>
        #   theta_aff = a_y * A^{-T} @ theta + [b_y, 0, ...]^T
        #   Lambda_aff = a_y^2 * Lambda
        #   V_aff = A @ V_old @ A^T  (so psi_aff^T V_aff^{-1} psi_aff == psi_orig^T V_old^{-1} psi_orig)
        for c, regs in enumerate(g_orig.reg_vars):
            n_c = 1 + len(regs)
            for i in range(1, n_c):
                a_y = scales[regs[i - 1] - 1]
                b_y = shifts[regs[i - 1] - 1]
                p_i = n_c - i
                A = np.zeros((p_i, p_i), dtype=np.float64)
                A[0, 0] = 1.0
                for k in range(1, p_i):
                    var_k = regs[i + k - 1] - 1
                    A[k, 0] = shifts[var_k]
                    A[k, k] = scales[var_k]
                A_inv = np.linalg.inv(A)
                f_old = g_orig.factors[c][i]
                th_new = a_y * (A_inv.T @ f_old.theta)
                th_new[0] += b_y
                V_new = A @ f_old.V_psi @ A.T
                V_new = 0.5 * (V_new + V_new.T)
                g_aff.factors[c][i] = NIGFactor(
                    theta=th_new, V_psi=V_new, nu=f_old.nu, Lambda=f_old.Lambda * (a_y * a_y)
                )

        # Compare dynamic weights on fresh test points
        x_test = np.array([0.7, -0.4])
        w_orig, _, _, _ = g_orig.predict_distribution(x_test)
        w_aff, _, _, _ = g_aff.predict_distribution(x_test * scales + shifts)
        np.testing.assert_allclose(w_orig, w_aff, atol=1e-4)

        # Contrast: flat_gaussian collapses lower-dimensional component c=0 (d=1 < d=2)!
        g_flat = GaussianMixtureRatio(
            2, [[0, 1], [0, 1, 2]], complement_mode="flat_gaussian", flat_sigma=1000.0
        )
        w_flat, _, _, _ = g_flat.predict_distribution(x_test)
        self.assertLess(w_flat[0], 1e-2, f"Expected flat_gaussian collapse of c=0, got {w_flat}")

    def test_taylor_vs_mc_single_step(self) -> None:
        """Verify corrected Ch. 6 NIG Taylor projection matches high-sample MC."""
        rng = np.random.default_rng(101)
        g_t = GaussianMixtureRatio(
            2, [[0, 1], [0, 2]], complement_mode="empirical_marginal", integration="taylor"
        )
        g_mc = GaussianMixtureRatio(
            2, [[0, 1], [0, 2]], complement_mode="empirical_marginal", integration="mc", mc_samples=20000, seed=0
        )
        # Warm up identically with 40 steps so posterior is reasonably tight
        for _ in range(40):
            reg = rng.normal(size=2)
            obs = float(0.6 * reg[0] - 0.5 * reg[1] + 0.4 * rng.normal())
            g_t.update(reg, obs)
        # Clone exact posterior state into g_mc
        g_mc.v = g_t.v.copy()
        g_mc.factors = [
            [NIGFactor(f.theta.copy(), f.V_psi.copy(), f.nu, f.Lambda) for f in comp]
            for comp in g_t.factors
        ]
        for j in range(2):
            g_mc.marginals[j].nu = g_t.marginals[j].nu
            g_mc.marginals[j].n = g_t.marginals[j].n
            g_mc.marginals[j].mu = g_t.marginals[j].mu
            g_mc.marginals[j].Lambda = g_t.marginals[j].Lambda
            g_mc.marginals[j].obs_count = g_t.marginals[j].obs_count

        reg = np.array([0.9, -0.3])
        obs = 0.7
        lp_t = g_t.update(reg, obs)
        lp_m = g_mc.update(reg, obs)

        self.assertAlmostEqual(lp_t, lp_m, delta=0.05)
        np.testing.assert_allclose(g_t.v / g_t.v.sum(), g_mc.v / g_mc.v.sum(), atol=0.03)
        for c in range(2):
            for i in range(len(g_t.factors[c])):
                ft, fm = g_t.factors[c][i], g_mc.factors[c][i]
                np.testing.assert_allclose(ft.theta, fm.theta, atol=0.05)
                np.testing.assert_allclose(ft.expected_r, fm.expected_r, rtol=0.08, atol=0.02)

    def test_stability_1000_steps(self) -> None:
        rng = np.random.default_rng(2026)
        gmr = GaussianMixtureRatio(
            2, [[0, 1], [0, 2]], complement_mode="empirical_marginal", q_family="gaussian"
        )
        gsm = GaussianStandardMixture(2, [[0, 1], [0, 2]])
        y_prev1, y_prev2 = 0.0, 0.0
        for _ in range(1000):
            reg = np.array([y_prev1, y_prev2])
            y = 0.6 * y_prev1 - 0.3 * y_prev2 + 0.4 * rng.normal()
            lp_m = gmr.update(reg, float(y))
            lp_s = gsm.update(reg, float(y))
            self.assertTrue(np.isfinite(lp_m))
            self.assertTrue(np.isfinite(lp_s))
            y_prev2, y_prev1 = y_prev1, float(y)
        self.assertTrue(np.all(gmr.v > 0.0))
        self.assertEqual(gmr.nonconverged_count, 0)
        self.assertEqual(gsm.nonconverged_count, 0)
        for comp in gmr.factors:
            for f in comp:
                self.assertGreater(f.nu, 2.0)
                self.assertGreater(f.Lambda, 0.0)


if __name__ == "__main__":
    unittest.main()
