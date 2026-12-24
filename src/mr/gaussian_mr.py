"""Continuous factorized Gaussian/NIG Bayesian Mixture Ratio model.

Models a continuous observation O_t in R conditioned on rho_t in R^d via a
ratio of finite mixtures of chain-rule factorized linear-Gaussian components:

    J(O_t, rho_t | Theta) = sum_c alpha_c * J_c(O_t, rho_{t;c} | Theta_c) * G_{t;c}(rho_{t;-c})
    J_c(phi_{t;c} | Theta_c) = prod_{i=1}^{n_c} N(phi_{ci} | theta_{ci}^T psi_{ci}, r_{ci})

with explicit intercept 1 in every psi_{ci} and conjugate Normal-Inverse-Gamma
(NIG) posteriors on (theta_{ci}, r_{ci}).

Complement handling (see docs/CONTINUOUS_MR_THEORY.md):
  - ``"empirical_marginal"`` (default): strictly causal shared 1D reference
    marginal q_{t-1}(x_j) updated via OnlineScalarMarginal. Gives a proper
    joint density and exact affine invariance across heterogeneous dimensions.
  - ``"flat_gaussian"``: legacy flat Gaussian baseline (retained for ablations).
  - ``"none"``: G_c == 1 (valid only when all components share the same full
    regressor subset).
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import digamma

from .dirichlet import solve_dirichlet_projection
from .nig import (
    MarginalFamily,
    NIGFactor,
    OnlineScalarMarginal,
    _gaussian_logpdf,
    _spd_inv,
    _student_t_logpdf,
)

FloatArray = NDArray[np.float64]
ComplementMode = Literal["empirical_marginal", "flat_gaussian", "none"]
IntegrationMode = Literal["taylor", "zeroth", "mc"]


def _logsumexp(arr: FloatArray) -> float:
    m = float(np.max(arr))
    return float(m + np.log(np.sum(np.exp(arr - m))))


def _softmax(log_w: FloatArray) -> FloatArray:
    shifted = log_w - float(np.max(log_w))
    ex = np.exp(np.clip(shifted, -500.0, 500.0))
    return ex / float(np.sum(ex))


def _normalize_connections_cont(
    n_regressors: int,
    connections: Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, ...], ...]:
    """Return canonical regressor-index tuples (1-based, excluding target 0)."""
    if connections is None:
        return tuple((i,) for i in range(1, n_regressors + 1))

    out: list[tuple[int, ...]] = []
    for conn in connections:
        seen = set(int(i) for i in conn)
        if 0 not in seen:
            raise ValueError(f"Each component connection must include target 0, got {conn}.")
        regs = tuple(sorted(i for i in seen if i != 0))
        if any(i < 1 or i > n_regressors for i in regs):
            raise ValueError(f"Regressor index out of range [1, {n_regressors}] in {conn}.")
        out.append(regs)
    if not out:
        raise ValueError("At least one component connection is required.")
    return tuple(out)


class GaussianMixtureRatio:
    """Factorized Gaussian/NIG Mixture Ratio with recursive Bayesian learning."""

    def __init__(
        self,
        n_regressors: int,
        connections: Sequence[Sequence[int]] | None = None,
        *,
        complement_mode: ComplementMode = "empirical_marginal",
        q_family: MarginalFamily = "gaussian",
        flat_sigma: float = 100.0,
        integration: IntegrationMode = "taylor",
        mc_samples: int = 2000,
        init_nu: float = 6.0,
        init_scale: float = 1.0,
        init_v_scale: float = 1.0,
        init_jitter: float | None = None,
        v_init: FloatArray | None = None,
        min_nu: float = 2.05,
        proj_tol: float = 1e-10,
        proj_max_iter: int = 50,
        seed: int | None = None,
    ) -> None:
        if n_regressors < 1:
            raise ValueError(f"n_regressors must be >= 1, got {n_regressors}.")
        self.n_regressors: int = int(n_regressors)
        self.reg_vars: tuple[tuple[int, ...], ...] = _normalize_connections_cont(
            self.n_regressors, connections
        )
        self.n_components: int = len(self.reg_vars)

        self.complement_mode: ComplementMode = complement_mode
        self.q_family: MarginalFamily = q_family
        self.flat_sigma: float = float(flat_sigma)
        self.integration: IntegrationMode = integration
        self.mc_samples: int = int(mc_samples)
        self.min_nu: float = float(min_nu)
        self.proj_tol: float = float(proj_tol)
        self.proj_max_iter: int = int(proj_max_iter)
        self._rng: np.random.Generator = np.random.default_rng(seed)

        # Break symmetry automatically when components share identical reg_vars
        has_dup = len(set(self.reg_vars)) < self.n_components
        jitter = (0.5 * init_scale if has_dup else 0.0) if init_jitter is None else float(init_jitter)

        # Initialize Dirichlet component weights
        if v_init is None:
            self.v: FloatArray = np.ones(self.n_components, dtype=np.float64)
        else:
            self.v = np.asarray(v_init, dtype=np.float64).copy()
            if self.v.shape != (self.n_components,) or np.any(self.v <= 0.0):
                raise ValueError(f"v_init must be positive with shape ({self.n_components},).")

        # Initialize chain-rule NIG factors for each component
        # factors[c][i] models phi_c[i] given psi_c[i] = [1, phi_c[i+1], ..., phi_c[n_c-1]]
        init_Lambda = float(max(init_nu - 2.0, 1.0) * (init_scale**2))
        self.factors: list[list[NIGFactor]] = []
        for c, regs in enumerate(self.reg_vars):
            n_c = 1 + len(regs)
            comp_factors: list[NIGFactor] = []
            offset = 0.0
            if jitter > 0.0 and self.n_components > 1:
                offset = jitter * (2.0 * c / (self.n_components - 1) - 1.0)
            for i in range(n_c):
                p_i = n_c - i
                theta0 = np.zeros(p_i, dtype=np.float64)
                if i == 0:
                    theta0[0] = offset
                elif has_dup:
                    theta0[0] = offset
                V0 = np.eye(p_i, dtype=np.float64) * float(init_v_scale)
                comp_factors.append(
                    NIGFactor(
                        theta=theta0,
                        V_psi=V0,
                        nu=float(init_nu),
                        Lambda=init_Lambda,
                    )
                )
            self.factors.append(comp_factors)

        # Strictly causal 1D reference marginals q_{t-1}(x_j) for complement G_{t;c}
        self.marginals: list[OnlineScalarMarginal] = [
            OnlineScalarMarginal(init_nu=4.0, init_n=1e-2, init_scale=init_scale)
            for _ in range(self.n_regressors)
        ]

        # Diagnostics
        self.step_count: int = 0
        self.nonconverged_count: int = 0
        self.taylor_damped_count: int = 0

    @property
    def n_parameters(self) -> int:
        total = self.n_components
        for comp in self.factors:
            for f in comp:
                p = f.dim
                total += p + (p * (p + 1)) // 2 + 2
        if self.complement_mode == "empirical_marginal":
            total += 4 * self.n_regressors
        return total

    def _build_phi_psi(self, reg: FloatArray, obs: float = 0.0) -> tuple[list[FloatArray], list[list[FloatArray]]]:
        """Build phi_c and factor regressors psi_{c,i} = [1, phi_c[i+1:]]."""
        phis: list[FloatArray] = []
        psis: list[list[FloatArray]] = []
        for regs in self.reg_vars:
            n_c = 1 + len(regs)
            phi = np.empty(n_c, dtype=np.float64)
            phi[0] = float(obs)
            for k, var_i in enumerate(regs):
                phi[k + 1] = float(reg[var_i - 1])
            phis.append(phi)
            comp_psi: list[FloatArray] = []
            for i in range(n_c):
                p = np.empty(n_c - i, dtype=np.float64)
                p[0] = 1.0
                if i + 1 < n_c:
                    p[1:] = phi[i + 1 :]
                comp_psi.append(p)
            psis.append(comp_psi)
        return phis, psis

    def _compute_log_G_rel(self, reg: FloatArray) -> FloatArray:
        """Compute relative log G_{t;c}(rho_{t;-c}) (up to shared additive constant)."""
        C = self.n_components
        if self.complement_mode == "none" or C == 1:
            return np.zeros(C, dtype=np.float64)

        if self.complement_mode == "empirical_marginal":
            log_q = np.array(
                [self.marginals[j].log_pdf(float(reg[j]), family=self.q_family) for j in range(self.n_regressors)],
                dtype=np.float64,
            )
            # Subtracting sum_{j in S_c} log q(x_j) equals adding sum_{j not in S_c} log q(x_j)
            # minus the shared constant sum_{all j} log q(x_j)
            out = np.zeros(C, dtype=np.float64)
            for c, regs in enumerate(self.reg_vars):
                for var_i in regs:
                    out[c] -= log_q[var_i - 1]
            return out

        if self.complement_mode == "flat_gaussian":
            var0 = self.flat_sigma**2
            log_g = np.array(
                [_gaussian_logpdf(float(reg[j]), 0.0, var0) for j in range(self.n_regressors)],
                dtype=np.float64,
            )
            out = np.zeros(C, dtype=np.float64)
            all_idx = set(range(1, self.n_regressors + 1))
            for c, regs in enumerate(self.reg_vars):
                for var_i in all_idx.difference(regs):
                    out[c] += log_g[var_i - 1]
            return out

        raise ValueError(f"Unknown complement_mode: {self.complement_mode}")

    def _eval_log_N_and_H(
        self,
        phis: list[FloatArray],
        psis: list[list[FloatArray]],
        log_G_rel: FloatArray,
        alpha_mat: FloatArray,
        tilde_factors: list[list[NIGFactor]],
    ) -> tuple[FloatArray, FloatArray]:
        """Compute log_H[d] and normalized weights w_tilde[d, c] = H_d * alpha_{d,c} * G_c * N_{d,c}."""
        C = self.n_components
        # Base log N_c at current posterior parameters (reused for d != c!)
        # Evaluated at natural precision expectation tau_bar = E[1/r] = nu / Lambda
        # (variance = 1 / tau_bar = Lambda / nu), eliminating 1/(nu - 2) singularities.
        base_log_N = np.zeros(C, dtype=np.float64)
        for c in range(C):
            phi_c = phis[c]
            psi_c = psis[c]
            s = 0.0
            for i in range(1, len(phi_c)):
                f = self.factors[c][i]
                s += _gaussian_logpdf(
                    float(phi_c[i]),
                    float(np.dot(f.theta, psi_c[i])),
                    1.0 / max(f.expected_inv_r, 1e-300),
                )
            base_log_N[c] = s

        log_H = np.empty(C, dtype=np.float64)
        w_tilde = np.empty((C, C), dtype=np.float64)
        for d in range(C):
            # Only component c == d differs from base_log_N!
            log_N_d = base_log_N.copy()
            phi_d = phis[d]
            psi_d = psis[d]
            s_d = 0.0
            for i in range(1, len(phi_d)):
                f = tilde_factors[d][i]
                s_d += _gaussian_logpdf(
                    float(phi_d[i]),
                    float(np.dot(f.theta, psi_d[i])),
                    1.0 / max(f.expected_inv_r, 1e-300),
                )
            log_N_d[d] = s_d

            ell = np.log(np.maximum(alpha_mat[d], 1e-300)) + log_G_rel + log_N_d
            lse = _logsumexp(ell)
            log_H[d] = -lse
            w_tilde[d] = np.exp(ell - lse)

        return log_H, w_tilde

    def _compute_aux_state(
        self,
        reg: FloatArray,
        phis: list[FloatArray],
        psis: list[list[FloatArray]],
        log_G_rel: FloatArray,
    ) -> tuple[FloatArray, list[list[NIGFactor]], FloatArray, FloatArray]:
        """Build auxiliary densities Q_tilde_{t;d} for regressor factors i >= 1."""
        C = self.n_components
        v_sum = float(np.sum(self.v))
        alpha_mat = np.empty((C, C), dtype=np.float64)
        tilde_factors: list[list[NIGFactor]] = []
        log_gamma_reg = np.empty(C, dtype=np.float64)
        log_alpha_bar = np.log(np.maximum(self.v / v_sum, 1e-300))

        for d in range(C):
            v_d = self.v.copy()
            v_d[d] += 1.0
            alpha_mat[d] = v_d / (v_sum + 1.0)

            phi_d = phis[d]
            psi_d = psis[d]
            comp_tilde: list[NIGFactor] = [self.factors[d][0]]
            lg = float(log_alpha_bar[d] + log_G_rel[d])
            for i in range(1, len(phi_d)):
                f = self.factors[d][i]
                lg += f.predictive_logpdf(float(phi_d[i]), psi_d[i])
                comp_tilde.append(f.conjugate_update(float(phi_d[i]), psi_d[i]))
            log_gamma_reg[d] = lg
            tilde_factors.append(comp_tilde)

        return alpha_mat, tilde_factors, log_gamma_reg, log_G_rel

    def predict_distribution(
        self,
        reg: Sequence[float] | FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """Return Student-t mixture predictive parameters: (weights, means, scale_sqs, dofs)."""
        reg_arr = np.asarray(reg, dtype=np.float64)
        phis, psis = self._build_phi_psi(reg_arr, obs=0.0)
        C = self.n_components

        means = np.empty(C, dtype=np.float64)
        scale_sqs = np.empty(C, dtype=np.float64)
        dofs = np.empty(C, dtype=np.float64)
        for c in range(C):
            loc, s2, df = self.factors[c][0].predictive_params(psis[c][0])
            means[c] = loc
            scale_sqs[c] = s2
            dofs[c] = df

        if C == 1:
            return np.array([1.0], dtype=np.float64), means, scale_sqs, dofs

        log_G_rel = self._compute_log_G_rel(reg_arr)
        alpha_mat, tilde_factors, log_gamma_reg, _ = self._compute_aux_state(
            reg_arr, phis, psis, log_G_rel
        )
        if self.integration == "mc":
            log_H = self._estimate_log_H_mc(phis, psis, log_G_rel, tilde_factors)
        else:
            log_H, _ = self._eval_log_N_and_H(phis, psis, log_G_rel, alpha_mat, tilde_factors)
        weights = _softmax(log_gamma_reg + log_H)
        return weights, means, scale_sqs, dofs

    def _estimate_log_H_mc(
        self,
        phis: list[FloatArray],
        psis: list[list[FloatArray]],
        log_G_rel: FloatArray,
        tilde_factors: list[list[NIGFactor]],
    ) -> FloatArray:
        """Monte Carlo estimate of ln E_{Q_tilde_{t;d}}[H(rho_t, Theta)]."""
        C = self.n_components
        S = self.mc_samples
        log_H = np.empty(C, dtype=np.float64)
        for d in range(C):
            v_d = self.v.copy()
            v_d[d] += 1.0
            alpha_draws = self._rng.dirichlet(v_d, size=S)  # (S, C)
            log_terms = np.log(np.maximum(alpha_draws, 1e-300)) + log_G_rel[np.newaxis, :]
            for c in range(C):
                phi_c = phis[c]
                psi_c = psis[c]
                for i in range(1, len(phi_c)):
                    f = tilde_factors[c][i] if c == d else self.factors[c][i]
                    r_draws = (0.5 * f.Lambda) / self._rng.gamma(0.5 * f.nu, 1.0, size=S)
                    V_inv = f.V_inv()
                    q = float(psi_c[i] @ V_inv @ psi_c[i])
                    mu_loc = float(np.dot(f.theta, psi_c[i]))
                    lin_draws = mu_loc + np.sqrt(np.maximum(r_draws * q, 0.0)) * self._rng.standard_normal(S)
                    err = float(phi_c[i]) - lin_draws
                    log_terms[:, c] += -0.5 * (
                        np.log(2.0 * np.pi) + np.log(np.maximum(r_draws, 1e-300)) + (err * err) / np.maximum(r_draws, 1e-300)
                    )
            m = np.max(log_terms, axis=1, keepdims=True)
            log_denom = m[:, 0] + np.log(np.sum(np.exp(log_terms - m), axis=1))
            # E[exp(-log_denom)] safely
            neg = -log_denom
            neg_max = float(np.max(neg))
            log_H[d] = neg_max + float(np.log(np.mean(np.exp(neg - neg_max))))
        return log_H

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

    def predict_mean_var(self, reg: Sequence[float] | FloatArray) -> tuple[float, float]:
        weights, means, scale_sqs, dofs = self.predict_distribution(reg)
        mean = float(np.dot(weights, means))
        # Mixture variance = sum w_c * (var_c + (mu_c - mean)^2)
        comp_vars = np.array(
            [scale_sqs[c] * dofs[c] / max(dofs[c] - 2.0, 1e-6) for c in range(self.n_components)],
            dtype=np.float64,
        )
        var = float(np.dot(weights, comp_vars + (means - mean) ** 2))
        return mean, var

    def update(self, reg: Sequence[float] | FloatArray, obs: float) -> float:
        """Perform one strictly causal online update with (rho_t, O_t).

        Returns the prequential predictive log-pdf ln P(O_t | rho_t, D^{t-1})
        evaluated strictly BEFORE updating model parameters or marginals.
        """
        reg_arr = np.asarray(reg, dtype=np.float64)
        o = float(obs)
        pred_logpdf = self.log_pdf(reg_arr, o)

        phis, psis = self._build_phi_psi(reg_arr, obs=o)
        C = self.n_components

        if C == 1:
            self.factors[0] = [
                self.factors[0][i].conjugate_update(float(phis[0][i]), psis[0][i])
                for i in range(len(phis[0]))
            ]
        else:
            log_G_rel = self._compute_log_G_rel(reg_arr)
            if self.integration == "mc":
                self._update_mc(phis, psis, log_G_rel)
            else:
                self._update_taylor(
                    phis, psis, log_G_rel, use_first_order=(self.integration == "taylor")
                )

        # Update causal 1D reference marginals strictly AFTER prediction & projection
        if self.complement_mode == "empirical_marginal":
            for j in range(self.n_regressors):
                self.marginals[j].update(float(reg_arr[j]))

        self.step_count += 1
        return pred_logpdf

    def _compute_taylor_targets(
        self,
        phis: list[FloatArray],
        psis: list[list[FloatArray]],
        log_G_rel: FloatArray,
        *,
        use_first_order: bool,
    ) -> tuple[
        FloatArray,
        FloatArray,
        list[list[tuple[float, float, FloatArray, FloatArray]]],
        list[list[tuple[float, float, FloatArray, FloatArray]]],
    ]:
        """Compute zeroth-order and first-order Taylor moment increments."""
        C = self.n_components
        v_sum = float(np.sum(self.v))
        v_sum_next = v_sum + 1.0
        alpha_bar = self.v / v_sum
        log_alpha_bar = np.log(np.maximum(alpha_bar, 1e-300))

        # Full auxiliary densities (include factor i = 0 since O_t is observed!)
        alpha_mat = np.empty((C, C), dtype=np.float64)
        tilde_factors: list[list[NIGFactor]] = []
        log_gamma = np.empty(C, dtype=np.float64)

        for d in range(C):
            v_d = self.v.copy()
            v_d[d] += 1.0
            alpha_mat[d] = v_d / v_sum_next
            phi_d = phis[d]
            psi_d = psis[d]
            lg = float(log_alpha_bar[d] + log_G_rel[d])
            comp_tilde: list[NIGFactor] = []
            for i in range(len(phi_d)):
                f = self.factors[d][i]
                lg += f.predictive_logpdf(float(phi_d[i]), psi_d[i])
                comp_tilde.append(f.conjugate_update(float(phi_d[i]), psi_d[i]))
            log_gamma[d] = lg
            tilde_factors.append(comp_tilde)

        log_H, w_tilde = self._eval_log_N_and_H(phis, psis, log_G_rel, alpha_mat, tilde_factors)
        w = _softmax(log_gamma + log_H)  # (C,), sums to 1

        # --- Alpha Dirichlet target ---
        r_alpha_0 = digamma(self.v) - digamma(v_sum) + (w / self.v) - (1.0 / v_sum)
        dr_alpha = np.zeros(C, dtype=np.float64)
        if use_first_order:
            # Sum_d (w_d / (v_sum + 1)) * (1 - w_tilde[d, c] / alpha_mat[d, c])
            ratio = w_tilde / np.maximum(alpha_mat, 1e-300)
            dr_alpha = np.sum(w[:, np.newaxis] * (1.0 - ratio), axis=0) / v_sum_next

        # --- Factor NIG targets (s1, s2, m1, M2) ---
        base_moments: list[list[tuple[float, float, FloatArray, FloatArray]]] = []
        delta_moments: list[list[tuple[float, float, FloatArray, FloatArray]]] = []

        for c in range(C):
            phi_c = phis[c]
            psi_c = psis[c]
            comp_base: list[tuple[float, float, FloatArray, FloatArray]] = []
            comp_delta: list[tuple[float, float, FloatArray, FloatArray]] = []
            for i in range(len(phi_c)):
                f_old = self.factors[c][i]
                f_upd = tilde_factors[c][i]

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

                wc = float(w[c])
                s1_0 = (1.0 - wc) * s1_old + wc * s1_upd
                s2_0 = (1.0 - wc) * s2_old + wc * s2_upd
                m1_0 = (1.0 - wc) * m1_old + wc * m1_upd
                M2_0 = (1.0 - wc) * M2_old + wc * M2_upd
                comp_base.append((s1_0, s2_0, m1_0, M2_0))

                ds1 = 0.0
                ds2 = 0.0
                dm1 = np.zeros_like(f_old.theta)
                dM2 = np.zeros_like(V_inv_old)

                if use_first_order and i >= 1:
                    for d in range(C):
                        if c == d:
                            f_d = f_upd
                            V_inv_d = V_inv_upd
                        else:
                            f_d = f_old
                            V_inv_d = V_inv_old

                        # First-order Taylor expansion in natural precision tau = 1/r
                        # and theta around (tau_bar = nu/Lambda, theta_hat).
                        # Exact Gamma/NIG covariances:
                        #   Cov(tau, ln r) = -2*tau_bar / nu
                        #   Var(tau)       =  2*tau_bar^2 / nu
                        #   H_d * dH/dtau  = -0.5 * wt * (1/tau_bar - err^2)
                        #   H_d * dH/dth   = -wt * tau_bar * err * psi
                        tau_bar = max(f_d.expected_inv_r, 1e-300)
                        err = float(phi_c[i]) - float(np.dot(f_d.theta, psi_c[i]))
                        wt = float(w[d] * w_tilde[d, c])

                        fac = wt * (1.0 - tau_bar * err * err) / max(f_d.nu, 1e-6)
                        ds1 += fac
                        dtau_term = -fac * tau_bar
                        ds2 += dtau_term

                        h_g_theta = -wt * tau_bar * err * psi_c[i]
                        vg = V_inv_d @ h_g_theta
                        dm1 += dtau_term * f_d.theta + vg
                        dM2 += (
                            dtau_term * np.outer(f_d.theta, f_d.theta)
                            + np.outer(vg, f_d.theta)
                            + np.outer(f_d.theta, vg)
                        )

                comp_delta.append((ds1, ds2, dm1, dM2))
            base_moments.append(comp_base)
            delta_moments.append(comp_delta)

        return r_alpha_0, dr_alpha, base_moments, delta_moments

    def _update_taylor(
        self,
        phis: list[FloatArray],
        psis: list[list[FloatArray]],
        log_G_rel: FloatArray,
        *,
        use_first_order: bool,
    ) -> None:
        r_alpha_0, dr_alpha, base_moments, delta_moments = self._compute_taylor_targets(
            phis, psis, log_G_rel, use_first_order=use_first_order
        )
        C = self.n_components
        damped_this_step = False

        # Project component weights alpha
        v_init = self.v + 1.0 / C
        v_new = v_init
        ok_a = False
        for eta in (1.0, 0.5, 0.25, 0.0) if use_first_order else (0.0,):
            r_try = r_alpha_0 + eta * dr_alpha
            if _logsumexp(r_try) >= -1e-12:
                continue
            cand, ok_cand = solve_dirichlet_projection(
                r_try, v_init, tol=self.proj_tol, max_iter=self.proj_max_iter
            )
            if ok_cand and np.all(np.isfinite(cand)) and np.all(cand > 0.0):
                v_new = cand
                ok_a = True
                if eta < 1.0 and use_first_order:
                    damped_this_step = True
                break
        if not ok_a:
            self.nonconverged_count += 1
            v_new = self.v + 1.0 / C
        self.v = v_new

        # Project each factor (c, i)
        new_factors: list[list[NIGFactor]] = []
        for c in range(C):
            comp_new: list[NIGFactor] = []
            for i in range(len(phis[c])):
                s1_0, s2_0, m1_0, M2_0 = base_moments[c][i]
                ds1, ds2, dm1, dM2 = delta_moments[c][i]
                etas = (1.0, 0.5, 0.25, 0.0) if (use_first_order and i >= 1) else (0.0,)
                f_new: NIGFactor | None = None
                ok_f = False
                for eta in etas:
                    cand, ok_cand = NIGFactor.project_from_moments(
                        s1_0 + eta * ds1,
                        s2_0 + eta * ds2,
                        m1_0 + eta * dm1,
                        M2_0 + eta * dM2,
                        min_nu=self.min_nu,
                    )
                    if cand is not None:
                        f_new = cand
                        ok_f = ok_cand
                        if eta < 1.0 and use_first_order and i >= 1:
                            damped_this_step = True
                        break
                if f_new is None:
                    f_new = self.factors[c][i]
                    self.nonconverged_count += 1
                elif not ok_f:
                    self.nonconverged_count += 1
                comp_new.append(f_new)
            new_factors.append(comp_new)

        self.factors = new_factors
        if damped_this_step:
            self.taylor_damped_count += 1

    def _update_mc(
        self,
        phis: list[FloatArray],
        psis: list[list[FloatArray]],
        log_G_rel: FloatArray,
    ) -> None:
        """High-sample Monte Carlo evaluation of exact Kerridge projection moments."""
        C = self.n_components
        S = self.mc_samples
        v_sum = float(np.sum(self.v))
        log_alpha_bar = np.log(np.maximum(self.v / v_sum, 1e-300))

        # Auxiliary posteriors and exact log_gamma
        tilde_factors: list[list[NIGFactor]] = []
        log_gamma = np.empty(C, dtype=np.float64)
        for d in range(C):
            phi_d = phis[d]
            psi_d = psis[d]
            lg = float(log_alpha_bar[d] + log_G_rel[d])
            comp_tilde: list[NIGFactor] = []
            for i in range(len(phi_d)):
                f = self.factors[d][i]
                lg += f.predictive_logpdf(float(phi_d[i]), psi_d[i])
                comp_tilde.append(f.conjugate_update(float(phi_d[i]), psi_d[i]))
            log_gamma[d] = lg
            tilde_factors.append(comp_tilde)

        # Draw from each Q_tilde_d and accumulate self-normalized importance weights
        all_log_w: list[FloatArray] = []
        all_alpha: list[FloatArray] = []
        all_r: list[list[list[FloatArray]]] = []
        all_theta: list[list[list[FloatArray]]] = []

        for d in range(C):
            v_d = self.v.copy()
            v_d[d] += 1.0
            alpha_draws = self._rng.dirichlet(v_d, size=S)  # (S, C)
            log_terms = np.log(np.maximum(alpha_draws, 1e-300)) + log_G_rel[np.newaxis, :]

            r_d: list[list[FloatArray]] = []
            th_d: list[list[FloatArray]] = []
            for c in range(C):
                phi_c = phis[c]
                psi_c = psis[c]
                r_c: list[FloatArray] = []
                th_c: list[FloatArray] = []
                for i in range(len(phi_c)):
                    f = tilde_factors[c][i] if c == d else self.factors[c][i]
                    r_draws = (0.5 * f.Lambda) / self._rng.gamma(0.5 * f.nu, 1.0, size=S)
                    L_inv = np.linalg.cholesky(_spd_inv(f.V_psi))
                    z = self._rng.standard_normal((S, f.dim))
                    th_draws = f.theta[np.newaxis, :] + np.sqrt(r_draws)[:, np.newaxis] * (z @ L_inv.T)
                    r_c.append(r_draws)
                    th_c.append(th_draws)
                    if i >= 1:
                        pred_mean = th_draws @ psi_c[i]
                        err = float(phi_c[i]) - pred_mean
                        log_terms[:, c] += -0.5 * (
                            np.log(2.0 * np.pi)
                            + np.log(np.maximum(r_draws, 1e-300))
                            + (err * err) / np.maximum(r_draws, 1e-300)
                        )
                r_d.append(r_c)
                th_d.append(th_c)

            m = np.max(log_terms, axis=1, keepdims=True)
            log_denom = m[:, 0] + np.log(np.sum(np.exp(log_terms - m), axis=1))
            all_log_w.append(log_gamma[d] - np.log(float(S)) - log_denom)
            all_alpha.append(alpha_draws)
            all_r.append(r_d)
            all_theta.append(th_d)

        flat_log_w = np.concatenate(all_log_w)
        flat_w = _softmax(flat_log_w)
        alpha_all = np.concatenate(all_alpha, axis=0)
        r_alpha = flat_w @ np.log(np.maximum(alpha_all, 1e-300))
        v_new, ok_a = solve_dirichlet_projection(
            r_alpha, self.v + 1.0 / C, tol=self.proj_tol, max_iter=self.proj_max_iter
        )
        if not ok_a:
            self.nonconverged_count += 1
        self.v = v_new

        new_factors: list[list[NIGFactor]] = []
        for c in range(C):
            comp_new: list[NIGFactor] = []
            for i in range(len(phis[c])):
                r_all = np.concatenate([all_r[d][c][i] for d in range(C)], axis=0)
                th_all = np.concatenate([all_theta[d][c][i] for d in range(C)], axis=0)
                inv_r = 1.0 / np.maximum(r_all, 1e-300)
                s1 = float(np.dot(flat_w, np.log(np.maximum(r_all, 1e-300))))
                s2 = float(np.dot(flat_w, inv_r))
                w_inv_r = flat_w * inv_r
                m1 = w_inv_r @ th_all
                M2 = (th_all * w_inv_r[:, np.newaxis]).T @ th_all
                f_new, ok_f = NIGFactor.project_from_moments(s1, s2, m1, M2, min_nu=self.min_nu)
                if f_new is None:
                    f_new = self.factors[c][i]
                    self.nonconverged_count += 1
                elif not ok_f:
                    self.nonconverged_count += 1
                comp_new.append(f_new)
            new_factors.append(comp_new)
        self.factors = new_factors

    def prequential_fit_predict(
        self,
        X: NDArray[np.float64],
        y: NDArray[np.float64],
    ) -> tuple[FloatArray, FloatArray]:
        """Run strict prequential pass returning (per_step_nll, pred_means)."""
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        T = len(y_arr)
        nll = np.empty(T, dtype=np.float64)
        means = np.empty(T, dtype=np.float64)
        for t in range(T):
            mean, _ = self.predict_mean_var(X_arr[t])
            means[t] = mean
            nll[t] = -self.update(X_arr[t], float(y_arr[t]))
        return nll, means
