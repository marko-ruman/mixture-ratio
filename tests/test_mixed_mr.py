"""Unit tests for unified MixedMixtureRatio and MixtureRatio factory."""

from __future__ import annotations

import unittest

import numpy as np

from mr import (
    DiscreteMixtureRatio,
    GaussianMixtureRatio,
    MixedMixtureRatio,
    MixtureRatio,
)
from mr.nig import _gaussian_logpdf


class TestMixedMixtureRatio(unittest.TestCase):
    def test_factory_dispatch(self) -> None:
        m_d = MixtureRatio([5, 5, 5], [[0, 1], [0, 2]])
        m_c = MixtureRatio([None, None, None], [[0, 1], [0, 2]])
        m_m = MixtureRatio([3, 2, None], [[0, 1], [0, 2]])
        m_fm = MixtureRatio([5, 5, 5], [[0, 1], [0, 2]], force_mixed=True)
        self.assertIsInstance(m_d, DiscreteMixtureRatio)
        self.assertIsInstance(m_c, GaussianMixtureRatio)
        self.assertIsInstance(m_m, MixedMixtureRatio)
        self.assertIsInstance(m_fm, MixedMixtureRatio)

    def test_exact_reduction_to_discrete(self) -> None:
        rng = np.random.default_rng(12)
        seq = rng.integers(0, 5, size=52)
        X = np.column_stack([seq[1:-1], seq[:-2]])
        y = seq[2:]

        dmr = DiscreteMixtureRatio([5, 5, 5], [[0, 1], [0, 2]], predict_mode="bayesian")
        mmr = MixedMixtureRatio([5, 5, 5], [[0, 1], [0, 2]])
        for t in range(len(y)):
            p_d = dmr.update(X[t], int(y[t]))
            p_m = mmr.predict_proba(X[t])
            mmr.update(X[t], int(y[t]))
            np.testing.assert_allclose(p_m, p_d, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(mmr.v, dmr.v, rtol=1e-8, atol=1e-8)
        for c in range(2):
            assert mmr.V_disc[c] is not None
            np.testing.assert_allclose(mmr.V_disc[c], dmr.V[c], rtol=1e-8, atol=1e-8)

    def test_exact_reduction_to_gaussian(self) -> None:
        rng = np.random.default_rng(19)
        X = rng.normal(size=(50, 2))
        y = 0.7 * X[:, 0] - 0.4 * X[:, 1] + 0.3 * rng.normal(size=50)

        gmr = GaussianMixtureRatio(2, [[0, 1], [0, 2]], complement_mode="empirical_marginal", q_family="gaussian")
        mmr = MixedMixtureRatio([None, None, None], [[0, 1], [0, 2]], complement_mode="empirical_marginal", q_family="gaussian")
        for t in range(len(y)):
            lp_g = gmr.update(X[t], float(y[t]))
            lp_m = mmr.update(X[t], float(y[t]))
            np.testing.assert_allclose(lp_m, lp_g, rtol=1e-9, atol=1e-9)
        np.testing.assert_allclose(mmr.v, gmr.v, rtol=1e-8, atol=1e-8)
        for c in range(2):
            for i in range(len(gmr.factors[c])):
                fg, fm = gmr.factors[c][i], mmr.nig[c][0][i]
                np.testing.assert_allclose(fm.theta, fg.theta, rtol=1e-8, atol=1e-8)
                np.testing.assert_allclose(fm.nu, fg.nu, rtol=1e-8, atol=1e-8)
                np.testing.assert_allclose(fm.Lambda, fg.Lambda, rtol=1e-8, atol=1e-8)

    def test_finite_diff_mixed_continuous_target(self) -> None:
        """Check d(log H) w.r.t. Theta_D, tau, and theta on [None, 3, None, None]."""
        rng = np.random.default_rng(31)
        mmr = MixedMixtureRatio([None, 3, None, None], [[0, 1, 2], [0, 3]])
        for _ in range(30):
            reg = [int(rng.integers(0, 3)), float(rng.normal()), float(rng.normal())]
            obs = float(0.5 * reg[1] - 0.6 * reg[2] + 0.3 * rng.normal())
            mmr.update(reg, obs)

        reg = [1, 0.7, -0.9]
        obs = 0.2
        log_G = mmr._compute_log_G_rel(reg)
        alpha = mmr.v / np.sum(mmr.v)
        cells = [mmr._disc_reg_idx(c, reg) for c in range(2)]
        phis = [mmr._build_cont_phi_psi(c, reg, obs)[0] for c in range(2)]
        psis = [mmr._build_cont_phi_psi(c, reg, obs)[1] for c in range(2)]
        thetas_D = [None if mmr.V_disc[c] is None else mmr.V_disc[c] / np.sum(mmr.V_disc[c]) for c in range(2)]
        thetas_C = [[[f.theta.copy() for f in cell] for cell in comp] for comp in mmr.nig]
        taus_C = [[[f.expected_inv_r for f in cell] for cell in comp] for comp in mmr.nig]

        def eval_log_H() -> float:
            ells = []
            for c in range(2):
                s = float(np.log(alpha[c]) + log_G[c])
                if thetas_D[c] is not None:
                    s += float(np.log(thetas_D[c][cells[c]]))
                for i in range(1, len(phis[c])):
                    s += _gaussian_logpdf(
                        float(phis[c][i]),
                        float(np.dot(thetas_C[c][cells[c]][i], psis[c][i])),
                        1.0 / taus_C[c][cells[c]][i],
                    )
                ells.append(s)
            m = max(ells)
            return -(m + float(np.log(np.sum(np.exp(np.array(ells) - m)))))

        ells = []
        for c in range(2):
            s = float(np.log(alpha[c]) + log_G[c])
            if thetas_D[c] is not None:
                s += float(np.log(thetas_D[c][cells[c]]))
            for i in range(1, len(phis[c])):
                s += _gaussian_logpdf(
                    float(phis[c][i]),
                    float(np.dot(thetas_C[c][cells[c]][i], psis[c][i])),
                    1.0 / taus_C[c][cells[c]][i],
                )
            ells.append(s)
        e_arr = np.array(ells)
        w_t = np.exp(e_arr - (np.max(e_arr) + np.log(np.sum(np.exp(e_arr - np.max(e_arr))))))

        eps = 1e-6
        # Check discrete Theta_D gradient on component 0
        td0 = thetas_D[0]
        assert td0 is not None
        val0 = td0[cells[0]]
        td0[cells[0]] = val0 + eps
        lp_p = eval_log_H()
        td0[cells[0]] = val0 - eps
        lp_m = eval_log_H()
        td0[cells[0]] = val0
        np.testing.assert_allclose(-w_t[0] / val0, (lp_p - lp_m) / (2 * eps), rtol=1e-5, atol=1e-6)

        # Check tau and theta gradients for both components
        for c in range(2):
            cell = cells[c]
            for i in range(1, len(phis[c])):
                t0 = taus_C[c][cell][i]
                err = float(phis[c][i]) - float(np.dot(thetas_C[c][cell][i], psis[c][i]))
                taus_C[c][cell][i] = t0 + eps
                lp_p = eval_log_H()
                taus_C[c][cell][i] = t0 - eps
                lp_m = eval_log_H()
                taus_C[c][cell][i] = t0
                np.testing.assert_allclose(
                    -0.5 * w_t[c] * (1.0 / t0 - err * err),
                    (lp_p - lp_m) / (2 * eps),
                    rtol=1e-5,
                    atol=1e-6,
                )
                for k in range(len(thetas_C[c][cell][i])):
                    th0 = thetas_C[c][cell][i][k]
                    thetas_C[c][cell][i][k] = th0 + eps
                    lp_p = eval_log_H()
                    thetas_C[c][cell][i][k] = th0 - eps
                    lp_m = eval_log_H()
                    thetas_C[c][cell][i][k] = th0
                    np.testing.assert_allclose(
                        -w_t[c] * t0 * err * psis[c][i][k],
                        (lp_p - lp_m) / (2 * eps),
                        rtol=1e-5,
                        atol=1e-6,
                    )

    def test_finite_diff_mixed_discrete_target(self) -> None:
        """Check d(log H) w.r.t. Theta_D, tau, and theta on [3, 2, None, None]."""
        rng = np.random.default_rng(47)
        mmr = MixedMixtureRatio([3, 2, None, None], [[0, 1, 2], [0, 3]])
        for _ in range(30):
            reg = [int(rng.integers(0, 2)), float(rng.normal()), float(rng.normal())]
            obs = int(rng.integers(0, 3))
            mmr.update(reg, obs)

        reg = [1, 0.4, -0.8]
        log_G = mmr._compute_log_G_rel(reg)
        alpha = mmr.v / np.sum(mmr.v)
        r_ds = [mmr._disc_reg_idx(c, reg) for c in range(2)]
        phis = [mmr._build_cont_phi_psi(c, reg)[0] for c in range(2)]
        psis = [mmr._build_cont_phi_psi(c, reg)[1] for c in range(2)]
        thetas_D = [mmr.V_disc[c] / np.sum(mmr.V_disc[c]) for c in range(2)]  # type: ignore[operator]
        thetas_C = [[[f.theta.copy() for f in cell] for cell in comp] for comp in mmr.nig]
        taus_C = [[[f.expected_inv_r for f in cell] for cell in comp] for comp in mmr.nig]

        def eval_all() -> tuple[float, np.ndarray]:
            mat = np.empty((2, 3), dtype=np.float64)
            for c in range(2):
                for o in range(3):
                    cell = r_ds[c] * 3 + o
                    s = float(np.log(alpha[c]) + log_G[c] + np.log(thetas_D[c][cell]))
                    for i in range(len(phis[c])):
                        s += _gaussian_logpdf(
                            float(phis[c][i]),
                            float(np.dot(thetas_C[c][cell][i], psis[c][i])),
                            1.0 / taus_C[c][cell][i],
                        )
                    mat[c, o] = s
            flat = mat.reshape(-1)
            m = float(np.max(flat))
            lse = m + float(np.log(np.sum(np.exp(flat - m))))
            return -lse, np.exp(mat - lse)

        _, w_co = eval_all()
        eps = 1e-6
        for c in range(2):
            for o in range(3):
                cell = r_ds[c] * 3 + o
                # Theta_D
                v0 = thetas_D[c][cell]
                thetas_D[c][cell] = v0 + eps
                lp_p, _ = eval_all()
                thetas_D[c][cell] = v0 - eps
                lp_m, _ = eval_all()
                thetas_D[c][cell] = v0
                np.testing.assert_allclose(-w_co[c, o] / v0, (lp_p - lp_m) / (2 * eps), rtol=1e-5, atol=1e-6)
                # tau & theta
                for i in range(len(phis[c])):
                    t0 = taus_C[c][cell][i]
                    err = float(phis[c][i]) - float(np.dot(thetas_C[c][cell][i], psis[c][i]))
                    taus_C[c][cell][i] = t0 + eps
                    lp_p, _ = eval_all()
                    taus_C[c][cell][i] = t0 - eps
                    lp_m, _ = eval_all()
                    taus_C[c][cell][i] = t0
                    np.testing.assert_allclose(
                        -0.5 * w_co[c, o] * (1.0 / t0 - err * err),
                        (lp_p - lp_m) / (2 * eps),
                        rtol=1e-5,
                        atol=1e-6,
                    )
                    th0 = thetas_C[c][cell][i][0]
                    thetas_C[c][cell][i][0] = th0 + eps
                    lp_p, _ = eval_all()
                    thetas_C[c][cell][i][0] = th0 - eps
                    lp_m, _ = eval_all()
                    thetas_C[c][cell][i][0] = th0
                    np.testing.assert_allclose(
                        -w_co[c, o] * t0 * err,
                        (lp_p - lp_m) / (2 * eps),
                        rtol=1e-5,
                        atol=1e-6,
                    )

    def test_stability_mixed_both_targets(self) -> None:
        rng = np.random.default_rng(2027)
        # Continuous target
        m_c = MixedMixtureRatio([None, 3, None, None], [[0, 1, 2], [0, 3]])
        for _ in range(300):
            d = int(rng.integers(0, 3))
            x1, x2 = float(rng.normal()), float(rng.normal())
            y = float((1.2 * x1 if d == 0 else -0.8 * x2) + 0.3 * rng.normal())
            lp = m_c.update([d, x1, x2], y)
            self.assertTrue(np.isfinite(lp))
        self.assertEqual(m_c.nonconverged_count, 0)

        # Discrete target
        m_d = MixedMixtureRatio([2, 2, None, None], [[0, 1, 2], [0, 3]])
        for _ in range(300):
            d = int(rng.integers(0, 2))
            x1, x2 = float(rng.normal()), float(rng.normal())
            logit = 1.5 * x1 - 1.2 * x2 + (1.0 if d == 1 else -1.0)
            y = int(rng.random() < 1.0 / (1.0 + np.exp(-logit)))
            p = m_d.predict_proba([d, x1, x2])
            self.assertAlmostEqual(float(np.sum(p)), 1.0, places=10)
            lp = m_d.update([d, x1, x2], y)
            self.assertTrue(np.isfinite(lp))
        self.assertEqual(m_d.nonconverged_count, 0)


if __name__ == "__main__":
    unittest.main()
