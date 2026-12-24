"""Constant-weight Bayesian dynamic mixture of NIG linear regressions (continuous StdMix)."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import digamma

from .dirichlet import solve_dirichlet_projection
from .gaussian_mr import FloatArray, _logsumexp, _normalize_connections_cont, _softmax
from .nig import NIGFactor, _student_t_logpdf


class GaussianStandardMixture:
    """Constant-weight Bayesian mixture of conditional NIG linear-Gaussian experts.

    Models:
        S(O_t | rho_t, Theta_S) = sum_c alpha_c * N(O_t | theta_c^T psi_{t;c}, r_c)

    with exact closed-form mixture-of-NIGs Kerridge projection (no H denominator,
    no complement factor G_c).
    """

    def __init__(
        self,
        n_regressors: int,
        connections: Sequence[Sequence[int]] | None = None,
        *,
        init_nu: float = 6.0,
        init_scale: float = 1.0,
        init_v_scale: float = 1.0,
        init_jitter: float | None = None,
        v_init: FloatArray | None = None,
        min_nu: float = 2.05,
        proj_tol: float = 1e-10,
        proj_max_iter: int = 50,
    ) -> None:
        self.n_regressors: int = int(n_regressors)
        self.reg_vars: tuple[tuple[int, ...], ...] = _normalize_connections_cont(
            self.n_regressors, connections
        )
        self.n_components: int = len(self.reg_vars)
        self.min_nu: float = float(min_nu)
        self.proj_tol: float = float(proj_tol)
        self.proj_max_iter: int = int(proj_max_iter)

        has_dup = len(set(self.reg_vars)) < self.n_components
        jitter = (0.5 * init_scale if has_dup else 0.0) if init_jitter is None else float(init_jitter)

        if v_init is None:
            self.v: FloatArray = np.ones(self.n_components, dtype=np.float64)
        else:
            self.v = np.asarray(v_init, dtype=np.float64).copy()

        init_Lambda = float(max(init_nu - 2.0, 1.0) * (init_scale**2))
        self.factors: list[NIGFactor] = []
        for c, regs in enumerate(self.reg_vars):
            p = 1 + len(regs)
            theta0 = np.zeros(p, dtype=np.float64)
            if jitter > 0.0 and self.n_components > 1:
                theta0[0] = jitter * (2.0 * c / (self.n_components - 1) - 1.0)
            self.factors.append(
                NIGFactor(
                    theta=theta0,
                    V_psi=np.eye(p, dtype=np.float64) * float(init_v_scale),
                    nu=float(init_nu),
                    Lambda=init_Lambda,
                )
            )
        self.step_count: int = 0
        self.nonconverged_count: int = 0

    @property
    def n_parameters(self) -> int:
        total = self.n_components
        for f in self.factors:
            p = f.dim
            total += p + (p * (p + 1)) // 2 + 2
        return total

    def _build_psi(self, reg: FloatArray) -> list[FloatArray]:
        out: list[FloatArray] = []
        for regs in self.reg_vars:
            p = np.empty(1 + len(regs), dtype=np.float64)
            p[0] = 1.0
            for k, var_i in enumerate(regs):
                p[k + 1] = float(reg[var_i - 1])
            out.append(p)
        return out

    def predict_distribution(
        self, reg: Sequence[float] | FloatArray
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        reg_arr = np.asarray(reg, dtype=np.float64)
        psis = self._build_psi(reg_arr)
        weights = self.v / float(np.sum(self.v))
        means = np.empty(self.n_components, dtype=np.float64)
        scale_sqs = np.empty(self.n_components, dtype=np.float64)
        dofs = np.empty(self.n_components, dtype=np.float64)
        for c in range(self.n_components):
            loc, s2, df = self.factors[c].predictive_params(psis[c])
            means[c] = loc
            scale_sqs[c] = s2
            dofs[c] = df
        return weights, means, scale_sqs, dofs

    def log_pdf(self, reg: Sequence[float] | FloatArray, obs: float) -> float:
        weights, means, scale_sqs, dofs = self.predict_distribution(reg)
        log_parts = np.array(
            [
                np.log(max(float(weights[c]), 1e-300))
                + _student_t_logpdf(float(obs), float(means[c]), float(scale_sqs[c]), float(dofs[c]))
                for c in range(self.n_components)
            ],
            dtype=np.float64,
        )
        return _logsumexp(log_parts)

    def predict_mean(self, reg: Sequence[float] | FloatArray) -> float:
        weights, means, _, _ = self.predict_distribution(reg)
        return float(np.dot(weights, means))

    def update(self, reg: Sequence[float] | FloatArray, obs: float) -> float:
        reg_arr = np.asarray(reg, dtype=np.float64)
        o = float(obs)
        psis = self._build_psi(reg_arr)
        C = self.n_components
        alpha_bar = self.v / float(np.sum(self.v))
        log_gamma = np.array(
            [
                np.log(max(float(alpha_bar[c]), 1e-300))
                + self.factors[c].predictive_logpdf(o, psis[c])
                for c in range(C)
            ],
            dtype=np.float64,
        )
        pred_logpdf = _logsumexp(log_gamma)
        w = _softmax(log_gamma)

        if C == 1:
            self.factors[0] = self.factors[0].conjugate_update(o, psis[0])
            self.step_count += 1
            return pred_logpdf

        # Exact KL projection of Dirichlet weights
        v_sum = float(np.sum(self.v))
        r_alpha = digamma(self.v) - digamma(v_sum) + (w / self.v) - (1.0 / v_sum)
        v_new, ok_a = solve_dirichlet_projection(
            r_alpha, self.v + w, tol=self.proj_tol, max_iter=self.proj_max_iter
        )
        if not ok_a:
            self.nonconverged_count += 1
        self.v = v_new

        # Exact KL projection of each component NIG factor
        new_factors: list[NIGFactor] = []
        for c in range(C):
            f_old = self.factors[c]
            f_upd = f_old.conjugate_update(o, psis[c])
            wc = float(w[c])

            V_inv_old = f_old.V_inv()
            s1_old = f_old.expected_log_r
            s2_old = f_old.expected_inv_r
            m1_old = s2_old * f_old.theta
            M2_old = V_inv_old + s2_old * np.outer(f_old.theta, f_old.theta)

            V_inv_upd = f_upd.V_inv()
            s1_upd = f_upd.expected_log_r
            s2_upd = f_upd.expected_inv_r
            m1_upd = s2_upd * f_upd.theta
            M2_upd = V_inv_upd + s2_upd * np.outer(f_upd.theta, f_upd.theta)

            f_new, ok_f = NIGFactor.project_from_moments(
                (1.0 - wc) * s1_old + wc * s1_upd,
                (1.0 - wc) * s2_old + wc * s2_upd,
                (1.0 - wc) * m1_old + wc * m1_upd,
                (1.0 - wc) * M2_old + wc * M2_upd,
                min_nu=self.min_nu,
            )
            if f_new is None:
                f_new = f_old
                self.nonconverged_count += 1
            elif not ok_f:
                self.nonconverged_count += 1
            new_factors.append(f_new)

        self.factors = new_factors
        self.step_count += 1
        return pred_logpdf

    def prequential_fit_predict(
        self, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[FloatArray, FloatArray]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        T = len(y_arr)
        nll = np.empty(T, dtype=np.float64)
        means = np.empty(T, dtype=np.float64)
        for t in range(T):
            means[t] = self.predict_mean(X_arr[t])
            nll[t] = -self.update(X_arr[t], float(y_arr[t]))
        return nll, means
