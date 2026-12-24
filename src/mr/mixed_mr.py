"""Unified mixed discrete-continuous factorized Mixture Ratio model.

Implements Remark 11 of Ruman (2018) combined with Paper C (IJACSP 2021) §4,
causal shared 1D reference marginal complements G_{t;c}(rho_{t;-c}), and
natural-precision (tau = 1/r) first-order Taylor expansion.

Schema:
    var_domains = (d_0, d_1, ..., d_k)
where each entry is either:
  - an int >= 2 (discrete variable taking values in {0, ..., d_j - 1}), or
  - None (continuous variable taking values in R).

Exact reductions:
  - All ints  -> identical to DiscreteMixtureRatio.
  - All None  -> identical to GaussianMixtureRatio.
  - Mixed     -> discrete Dirichlet joint table per component, with an
                 independent chain-rule NIG regression over the component's
                 continuous variables inside each discrete cell.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import digamma

from .dirichlet import solve_dirichlet_projection
from .gaussian_mr import _logsumexp, _softmax
from .nig import (
    MarginalFamily,
    NIGFactor,
    OnlineScalarMarginal,
    _gaussian_logpdf,
    _student_t_logpdf,
)

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]
ComplementMode = Literal["empirical_marginal", "none"]


def _normalize_mixed_connections(
    n_vars: int,
    connections: Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, ...], ...]:
    if connections is None:
        return tuple((0, i) for i in range(1, n_vars))
    out: list[tuple[int, ...]] = []
    for conn in connections:
        seen = set(int(i) for i in conn)
        if 0 not in seen:
            raise ValueError(f"Each component connection must include target 0, got {conn}.")
        if any(i < 0 or i >= n_vars for i in seen):
            raise ValueError(f"Variable index out of range [0, {n_vars - 1}] in {conn}.")
        out.append(tuple(sorted(seen)))
    if not out:
        raise ValueError("At least one component connection is required.")
    return tuple(out)


class MixedMixtureRatio:
    """Mixed discrete-continuous Bayesian Mixture Ratio model."""

    def __init__(
        self,
        var_domains: Sequence[int | None],
        connections: Sequence[Sequence[int]] | None = None,
        *,
        complement_mode: ComplementMode = "empirical_marginal",
        q_family: MarginalFamily = "gaussian",
        disc_prior: float = 1.0,
        init_nu: float = 6.0,
        init_scale: float = 1.0,
        init_v_scale: float = 1.0,
        init_jitter: float | None = None,
        v_init: FloatArray | None = None,
        min_nu: float = 2.05,
        proj_tol: float = 1e-10,
        proj_max_iter: int = 50,
    ) -> None:
        if len(var_domains) < 2:
            raise ValueError("var_domains must have at least 2 entries (target + >=1 regressor).")
        parsed: list[int | None] = []
        for d in var_domains:
            if d is None:
                parsed.append(None)
            else:
                di = int(d)
                if di < 2:
                    raise ValueError(f"Discrete domain must be >= 2, got {d}.")
                parsed.append(di)

        self.var_domains: tuple[int | None, ...] = tuple(parsed)
        self.n_vars: int = len(self.var_domains)
        self.n_regressors: int = self.n_vars - 1
        self.target_is_discrete: bool = self.var_domains[0] is not None
        self.n_obs: int = int(self.var_domains[0]) if self.var_domains[0] is not None else 0

        self.connections: tuple[tuple[int, ...], ...] = _normalize_mixed_connections(
            self.n_vars, connections
        )
        self.n_components: int = len(self.connections)
        self.complement_mode: ComplementMode = complement_mode
        self.q_family: MarginalFamily = q_family
        self.disc_prior: float = float(disc_prior)
        self.min_nu: float = float(min_nu)
        self.proj_tol: float = float(proj_tol)
        self.proj_max_iter: int = int(proj_max_iter)

        # Per-component discrete & continuous index partitions
        self._disc_reg_vars: list[tuple[int, ...]] = []
        self._disc_has_target: list[bool] = []
        self._disc_strides: list[IntArray] = []
        self._disc_cards: list[int] = []  # total cells M_c (includes target if discrete)
        self._cont_vars: list[tuple[int, ...]] = []  # target 0 first if continuous

        for conn in self.connections:
            d_regs = tuple(i for i in conn if i != 0 and self.var_domains[i] is not None)
            c_regs = tuple(i for i in conn if i != 0 and self.var_domains[i] is None)
            self._disc_reg_vars.append(d_regs)
            self._disc_has_target.append(self.target_is_discrete)

            if d_regs:
                shapes = [int(self.var_domains[i]) for i in d_regs]  # type: ignore[arg-type]
                strides = np.ones(len(shapes), dtype=np.int64)
                for k in range(len(shapes) - 2, -1, -1):
                    strides[k] = strides[k + 1] * shapes[k + 1]
                r_card = int(np.prod(shapes))
            else:
                strides = np.empty(0, dtype=np.int64)
                r_card = 1
            self._disc_strides.append(strides)
            m_c = r_card * self.n_obs if self.target_is_discrete else r_card
            self._disc_cards.append(m_c)

            if not self.target_is_discrete:
                self._cont_vars.append((0,) + c_regs)
            else:
                self._cont_vars.append(c_regs)

        # Symmetry breaking when components share identical variable subsets
        has_dup = len(set(self.connections)) < self.n_components
        jitter = (
            (0.5 * init_scale if has_dup else 0.0)
            if init_jitter is None
            else float(init_jitter)
        )

        # Dirichlet weights alpha
        if v_init is None:
            self.v: FloatArray = np.ones(self.n_components, dtype=np.float64)
        else:
            self.v = np.asarray(v_init, dtype=np.float64).copy()
            if self.v.shape != (self.n_components,) or np.any(self.v <= 0.0):
                raise ValueError(f"v_init must be positive with shape ({self.n_components},).")

        # Discrete Dirichlet tables V_disc[c] (None if component has no discrete variables)
        self.V_disc: list[FloatArray | None] = []
        for c in range(self.n_components):
            has_any_disc = bool(self._disc_reg_vars[c]) or self._disc_has_target[c]
            if has_any_disc:
                self.V_disc.append(np.full(self._disc_cards[c], self.disc_prior, dtype=np.float64))
            else:
                self.V_disc.append(None)

        # Continuous NIG factor chains nig[c][cell][i] (empty list if no continuous vars)
        init_Lambda = float(max(init_nu - 2.0, 1.0) * (init_scale**2))
        self.nig: list[list[list[NIGFactor]]] = []
        for c in range(self.n_components):
            c_vars = self._cont_vars[c]
            n_c = len(c_vars)
            if n_c == 0:
                self.nig.append([])
                continue
            offset = 0.0
            if jitter > 0.0 and self.n_components > 1:
                offset = jitter * (2.0 * c / (self.n_components - 1) - 1.0)
            comp_cells: list[list[NIGFactor]] = []
            for _cell in range(self._disc_cards[c]):
                chain: list[NIGFactor] = []
                for i in range(n_c):
                    p_i = n_c - i
                    theta0 = np.zeros(p_i, dtype=np.float64)
                    if i == 0 or has_dup:
                        theta0[0] = offset
                    chain.append(
                        NIGFactor(
                            theta=theta0,
                            V_psi=np.eye(p_i, dtype=np.float64) * float(init_v_scale),
                            nu=float(init_nu),
                            Lambda=init_Lambda,
                        )
                    )
                comp_cells.append(chain)
            self.nig.append(comp_cells)

        # Strictly causal 1D NIG reference marginals for continuous regressors
        self.marginals: dict[int, OnlineScalarMarginal] = {
            j: OnlineScalarMarginal(init_nu=4.0, init_n=1e-2, init_scale=init_scale)
            for j in range(1, self.n_vars)
            if self.var_domains[j] is None
        }

        # Diagnostics
        self.step_count: int = 0
        self.nonconverged_count: int = 0
        self.taylor_damped_count: int = 0

    @property
    def n_parameters(self) -> int:
        total = self.n_components
        for c in range(self.n_components):
            if self.V_disc[c] is not None:
                total += int(self.V_disc[c].size)  # type: ignore[union-attr]
            c_vars = self._cont_vars[c]
            if c_vars:
                chain_p = sum(
                    (len(c_vars) - i) + ((len(c_vars) - i) * (len(c_vars) - i + 1)) // 2 + 2
                    for i in range(len(c_vars))
                )
                total += self._disc_cards[c] * chain_p
        if self.complement_mode == "empirical_marginal":
            total += 4 * len(self.marginals)
        return total

    def _disc_reg_idx(self, c: int, reg: Sequence[float | int]) -> int:
        d_regs = self._disc_reg_vars[c]
        if not d_regs:
            return 0
        strides = self._disc_strides[c]
        idx = 0
        for k, var_i in enumerate(d_regs):
            idx += int(reg[var_i - 1]) * int(strides[k])
        return idx

    def _build_cont_phi_psi(
        self, c: int, reg: Sequence[float | int], obs: float = 0.0
    ) -> tuple[FloatArray, list[FloatArray]]:
        c_vars = self._cont_vars[c]
        n_c = len(c_vars)
        if n_c == 0:
            return np.empty(0, dtype=np.float64), []
        phi = np.empty(n_c, dtype=np.float64)
        for k, var_i in enumerate(c_vars):
            phi[k] = float(obs) if var_i == 0 else float(reg[var_i - 1])
        psis: list[FloatArray] = []
        for i in range(n_c):
            p = np.empty(n_c - i, dtype=np.float64)
            p[0] = 1.0
            if i + 1 < n_c:
                p[1:] = phi[i + 1 :]
            psis.append(p)
        return phi, psis

    def _compute_log_G_rel(self, reg: Sequence[float | int]) -> FloatArray:
        C = self.n_components
        if self.complement_mode == "none" or C == 1:
            return np.zeros(C, dtype=np.float64)

        log_q_cont: dict[int, float] = {
            j: self.marginals[j].log_pdf(float(reg[j - 1]), family=self.q_family)
            for j in self.marginals
        }
        out = np.zeros(C, dtype=np.float64)
        for c in range(C):
            val = 0.0
            for var_i in self._disc_reg_vars[c]:
                val += float(np.log(int(self.var_domains[var_i])))  # type: ignore[arg-type]
            for var_i in self._cont_vars[c]:
                if var_i != 0:
                    val -= log_q_cont[var_i]
            out[c] = val
        return out

    # ------------------------------------------------------------------
    # Prediction API
    # ------------------------------------------------------------------

    def predict_distribution(
        self, reg: Sequence[float | int]
    ) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray]:
        """For continuous target: return Student-t mixture (weights, means, scale_sqs, dofs)."""
        if self.target_is_discrete:
            raise ValueError("predict_distribution is for continuous targets; use predict_proba.")
        C = self.n_components
        means = np.empty(C, dtype=np.float64)
        scale_sqs = np.empty(C, dtype=np.float64)
        dofs = np.empty(C, dtype=np.float64)
        phis: list[FloatArray] = []
        psis: list[list[FloatArray]] = []
        cells: list[int] = []

        for c in range(C):
            cell = self._disc_reg_idx(c, reg)
            cells.append(cell)
            phi_c, psi_c = self._build_cont_phi_psi(c, reg, obs=0.0)
            phis.append(phi_c)
            psis.append(psi_c)
            loc, s2, df = self.nig[c][cell][0].predictive_params(psi_c[0])
            means[c], scale_sqs[c], dofs[c] = loc, s2, df

        if C == 1:
            return np.array([1.0], dtype=np.float64), means, scale_sqs, dofs

        log_G_rel = self._compute_log_G_rel(reg)
        v_sum = float(np.sum(self.v))
        v_next = v_sum + 1.0
        log_alpha_bar = np.log(np.maximum(self.v / v_sum, 1e-300))

        # Auxiliary state for regressor factors (discrete + continuous i >= 1)
        alpha_mat = np.empty((C, C), dtype=np.float64)
        log_gamma_reg = np.empty(C, dtype=np.float64)
        base_log_N = np.zeros(C, dtype=np.float64)
        tilde_log_N_diag = np.zeros(C, dtype=np.float64)

        for c in range(C):
            v_c = self.v.copy()
            v_c[c] += 1.0
            alpha_mat[c] = v_c / v_next

            cell = cells[c]
            Vd = self.V_disc[c]
            lg = float(log_alpha_bar[c] + log_G_rel[c])
            bN = 0.0
            tN = 0.0
            if Vd is not None:
                Vs = float(np.sum(Vd))
                th_old = float(Vd[cell]) / Vs
                th_upd = (float(Vd[cell]) + 1.0) / (Vs + 1.0)
                lg += float(np.log(max(th_old, 1e-300)))
                bN += float(np.log(max(th_old, 1e-300)))
                tN += float(np.log(max(th_upd, 1e-300)))

            phi_c, psi_c = phis[c], psis[c]
            for i in range(1, len(phi_c)):
                f = self.nig[c][cell][i]
                lg += f.predictive_logpdf(float(phi_c[i]), psi_c[i])
                bN += _gaussian_logpdf(
                    float(phi_c[i]), float(np.dot(f.theta, psi_c[i])), 1.0 / max(f.expected_inv_r, 1e-300)
                )
                fu = f.conjugate_update(float(phi_c[i]), psi_c[i])
                tN += _gaussian_logpdf(
                    float(phi_c[i]), float(np.dot(fu.theta, psi_c[i])), 1.0 / max(fu.expected_inv_r, 1e-300)
                )
            log_gamma_reg[c] = lg
            base_log_N[c] = bN
            tilde_log_N_diag[c] = tN

        log_H = np.empty(C, dtype=np.float64)
        for d in range(C):
            log_N_d = base_log_N.copy()
            log_N_d[d] = tilde_log_N_diag[d]
            ell = np.log(np.maximum(alpha_mat[d], 1e-300)) + log_G_rel + log_N_d
            log_H[d] = -_logsumexp(ell)

        weights = _softmax(log_gamma_reg + log_H)
        return weights, means, scale_sqs, dofs

    def predict_mean_var(self, reg: Sequence[float | int]) -> tuple[float, float]:
        weights, means, scale_sqs, dofs = self.predict_distribution(reg)
        mean = float(np.dot(weights, means))
        comp_vars = np.array(
            [scale_sqs[c] * dofs[c] / max(dofs[c] - 2.0, 1e-6) for c in range(self.n_components)],
            dtype=np.float64,
        )
        var = float(np.dot(weights, comp_vars + (means - mean) ** 2))
        return mean, var

    def predict_proba(self, reg: Sequence[float | int]) -> FloatArray:
        """For discrete target: return Bayesian predictive P(O_t = o | rho_t, D^{t-1})."""
        if not self.target_is_discrete:
            raise ValueError("predict_proba is for discrete targets; use predict_distribution.")
        C = self.n_components
        K0 = self.n_obs
        log_G_rel = self._compute_log_G_rel(reg)
        v_sum = float(np.sum(self.v))
        v_next = v_sum + 1.0
        log_alpha_bar = np.log(np.maximum(self.v / v_sum, 1e-300))

        r_ds = [self._disc_reg_idx(c, reg) for c in range(C)]
        phis = []
        psis = []
        for c in range(C):
            phi_c, psi_c = self._build_cont_phi_psi(c, reg)
            phis.append(phi_c)
            psis.append(psi_c)

        # Pure discrete single-component special case
        if C == 1 and len(phis[0]) == 0:
            Vd = self.V_disc[0]
            assert Vd is not None
            start = r_ds[0] * K0
            row = Vd[start : start + K0]
            return row / float(np.sum(row))

        # Precompute base log-mass for every (c, o) pair
        base_log_co = np.empty((C, K0), dtype=np.float64)
        tilde_log_co = np.empty((C, K0), dtype=np.float64)
        log_gamma_co = np.empty((C, K0), dtype=np.float64)

        for c in range(C):
            Vd = self.V_disc[c]
            assert Vd is not None
            Vs = float(np.sum(Vd))
            start = r_ds[c] * K0
            phi_c, psi_c = phis[c], psis[c]
            for o in range(K0):
                cell = start + o
                th_old = float(Vd[cell]) / Vs
                # Under Q_{c, o}, V_disc[c][cell] += 1 and Vs += 1; other cells o' != o have Vs += 1
                b_co = float(np.log(max(th_old, 1e-300)))
                t_co = float(np.log(max((float(Vd[cell]) + 1.0) / (Vs + 1.0), 1e-300)))
                lg = float(log_alpha_bar[c] + log_G_rel[c] + np.log(max(th_old, 1e-300)))
                for i in range(len(phi_c)):
                    f = self.nig[c][cell][i]
                    lg += f.predictive_logpdf(float(phi_c[i]), psi_c[i])
                    b_co += _gaussian_logpdf(
                        float(phi_c[i]), float(np.dot(f.theta, psi_c[i])), 1.0 / max(f.expected_inv_r, 1e-300)
                    )
                    fu = f.conjugate_update(float(phi_c[i]), psi_c[i])
                    t_co += _gaussian_logpdf(
                        float(phi_c[i]), float(np.dot(fu.theta, psi_c[i])), 1.0 / max(fu.expected_inv_r, 1e-300)
                    )
                base_log_co[c, o] = b_co
                tilde_log_co[c, o] = t_co
                log_gamma_co[c, o] = lg

        # Compute log H for each auxiliary (d, o)
        # Note: for component d, other o' != o also shift by log(Vs / (Vs + 1))!
        log_Vs_shift = np.array(
            [np.log(float(np.sum(self.V_disc[c])) / (float(np.sum(self.V_disc[c])) + 1.0)) for c in range(C)],  # type: ignore[arg-type]
            dtype=np.float64,
        )
        log_o_parts = np.empty(K0, dtype=np.float64)
        for o in range(K0):
            parts = np.empty(C, dtype=np.float64)
            for d in range(C):
                v_d = self.v.copy()
                v_d[d] += 1.0
                log_alpha_d = np.log(np.maximum(v_d / v_next, 1e-300))
                mat = base_log_co.copy()
                mat[d, :] += log_Vs_shift[d]
                mat[d, o] = tilde_log_co[d, o]
                ell = (log_alpha_d + log_G_rel)[:, np.newaxis] + mat
                log_H_do = -_logsumexp(ell.reshape(-1))
                parts[d] = log_gamma_co[d, o] + log_H_do
            log_o_parts[o] = _logsumexp(parts)
        return _softmax(log_o_parts)

    def log_pdf(self, reg: Sequence[float | int], obs: float | int) -> float:
        if self.target_is_discrete:
            probs = self.predict_proba(reg)
            return float(np.log(max(float(probs[int(obs)]), 1e-300)))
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

    # ------------------------------------------------------------------
    # Update API
    # ------------------------------------------------------------------

    def update(self, reg: Sequence[float | int], obs: float | int) -> float:
        """Strictly causal online update. Returns prequential log_pdf before updating."""
        pred_lp = self.log_pdf(reg, obs)
        C = self.n_components

        if not self.target_is_discrete:
            if C == 1:
                cell = self._disc_reg_idx(0, reg)
                if self.V_disc[0] is not None:
                    self.V_disc[0][cell] += 1.0
                phi_0, psi_0 = self._build_cont_phi_psi(0, reg, float(obs))
                for i in range(len(phi_0)):
                    self.nig[0][cell][i] = self.nig[0][cell][i].conjugate_update(
                        float(phi_0[i]), psi_0[i]
                    )
            else:
                self._update_continuous_target(reg, float(obs))
        else:
            o = int(obs)
            if C == 1 and len(self._cont_vars[0]) == 0:
                Vd = self.V_disc[0]
                assert Vd is not None
                Vd[self._disc_reg_idx(0, reg) * self.n_obs + o] += 1.0
            else:
                self._update_discrete_target(reg, o)

        # Update causal 1D continuous marginals strictly AFTER prediction & projection
        if self.complement_mode == "empirical_marginal":
            for j, m in self.marginals.items():
                m.update(float(reg[j - 1]))

        self.step_count += 1
        return pred_lp

    def _project_dirichlet(
        self,
        r_0: FloatArray,
        dr: FloatArray,
        v_prev: FloatArray,
        v_init: FloatArray,
    ) -> tuple[FloatArray, bool, bool]:
        """Project Dirichlet stats with backtracking Taylor damping."""
        for eta in (1.0, 0.5, 0.25, 0.0):
            r_try = r_0 + eta * dr
            if _logsumexp(r_try) >= -1e-12:
                continue
            cand, ok = solve_dirichlet_projection(
                r_try, v_init, tol=self.proj_tol, max_iter=self.proj_max_iter
            )
            if ok and np.all(np.isfinite(cand)) and np.all(cand > 0.0):
                return cand, True, (eta < 1.0)
        return v_init.copy(), False, True

    def _update_continuous_target(self, reg: Sequence[float | int], obs: float) -> None:
        C = self.n_components
        log_G_rel = self._compute_log_G_rel(reg)
        v_sum = float(np.sum(self.v))
        v_next = v_sum + 1.0
        log_alpha_bar = np.log(np.maximum(self.v / v_sum, 1e-300))

        cells = [self._disc_reg_idx(c, reg) for c in range(C)]
        phis = []
        psis = []
        for c in range(C):
            pc, psc = self._build_cont_phi_psi(c, reg, obs)
            phis.append(pc)
            psis.append(psc)

        alpha_mat = np.empty((C, C), dtype=np.float64)
        tilde_nig: list[list[NIGFactor]] = []
        log_gamma = np.empty(C, dtype=np.float64)
        base_log_N = np.zeros(C, dtype=np.float64)
        tilde_log_N_diag = np.zeros(C, dtype=np.float64)

        for d in range(C):
            v_d = self.v.copy()
            v_d[d] += 1.0
            alpha_mat[d] = v_d / v_next

            cell = cells[d]
            lg = float(log_alpha_bar[d] + log_G_rel[d])
            bN = 0.0
            tN = 0.0
            Vd = self.V_disc[d]
            if Vd is not None:
                Vs = float(np.sum(Vd))
                th_old = float(Vd[cell]) / Vs
                th_upd = (float(Vd[cell]) + 1.0) / (Vs + 1.0)
                lg += float(np.log(max(th_old, 1e-300)))
                bN += float(np.log(max(th_old, 1e-300)))
                tN += float(np.log(max(th_upd, 1e-300)))

            phi_d, psi_d = phis[d], psis[d]
            comp_tilde: list[NIGFactor] = []
            for i in range(len(phi_d)):
                f = self.nig[d][cell][i]
                lg += f.predictive_logpdf(float(phi_d[i]), psi_d[i])
                fu = f.conjugate_update(float(phi_d[i]), psi_d[i])
                comp_tilde.append(fu)
                if i >= 1:
                    bN += _gaussian_logpdf(
                        float(phi_d[i]), float(np.dot(f.theta, psi_d[i])), 1.0 / max(f.expected_inv_r, 1e-300)
                    )
                    tN += _gaussian_logpdf(
                        float(phi_d[i]), float(np.dot(fu.theta, psi_d[i])), 1.0 / max(fu.expected_inv_r, 1e-300)
                    )
            log_gamma[d] = lg
            base_log_N[d] = bN
            tilde_log_N_diag[d] = tN
            tilde_nig.append(comp_tilde)

        log_H = np.empty(C, dtype=np.float64)
        w_tilde = np.empty((C, C), dtype=np.float64)
        for d in range(C):
            log_N_d = base_log_N.copy()
            log_N_d[d] = tilde_log_N_diag[d]
            ell = np.log(np.maximum(alpha_mat[d], 1e-300)) + log_G_rel + log_N_d
            lse = _logsumexp(ell)
            log_H[d] = -lse
            w_tilde[d] = np.exp(ell - lse)

        w = _softmax(log_gamma + log_H)
        damped = False

        # 1. Alpha Dirichlet projection
        r_a0 = digamma(self.v) - digamma(v_sum) + w / self.v - 1.0 / v_sum
        dr_a = np.sum(w[:, np.newaxis] * (1.0 - w_tilde / np.maximum(alpha_mat, 1e-300)), axis=0) / v_next
        v_new, ok_a, dmp_a = self._project_dirichlet(r_a0, dr_a, self.v, self.v + 1.0 / C)
        if not ok_a:
            self.nonconverged_count += 1
        damped = damped or dmp_a
        self.v = v_new

        # 2. Discrete table projections (when D_c non-empty)
        for c in range(C):
            Vd = self.V_disc[c]
            if Vd is None:
                continue
            cell = cells[c]
            Vs = float(np.sum(Vd))
            r_0 = digamma(Vd) - digamma(Vs)
            r_0 -= w[c] / Vs
            r_0[cell] += w[c] / float(Vd[cell])

            dr = np.zeros_like(Vd)
            for d in range(C):
                if c == d:
                    A_d = Vs + 1.0
                    th_d = (float(Vd[cell]) + 1.0) / A_d
                else:
                    A_d = Vs
                    th_d = float(Vd[cell]) / A_d
                scale = float(w[d] * w_tilde[d, c]) / A_d
                dr += scale
                dr[cell] -= scale / max(th_d, 1e-300)

            Vd_init = Vd.copy()
            Vd_init[cell] += 1.0 / C
            Vd_new, ok_d, dmp_d = self._project_dirichlet(r_0, dr, Vd, Vd_init)
            if not ok_d:
                self.nonconverged_count += 1
            damped = damped or dmp_d
            self.V_disc[c] = Vd_new

        # 3. Continuous NIG factor projections (only active cell changes!)
        for c in range(C):
            cell = cells[c]
            phi_c, psi_c = phis[c], psis[c]
            wc = float(w[c])
            for i in range(len(phi_c)):
                f_old = self.nig[c][cell][i]
                f_upd = tilde_nig[c][i]
                Vio, Viu = f_old.V_inv(), f_upd.V_inv()
                s1_0 = (1.0 - wc) * f_old.expected_log_r + wc * f_upd.expected_log_r
                s2_0 = (1.0 - wc) * f_old.expected_inv_r + wc * f_upd.expected_inv_r
                m1_0 = (1.0 - wc) * f_old.expected_inv_r * f_old.theta + wc * f_upd.expected_inv_r * f_upd.theta
                M2_0 = (1.0 - wc) * (Vio + f_old.expected_inv_r * np.outer(f_old.theta, f_old.theta)) + wc * (
                    Viu + f_upd.expected_inv_r * np.outer(f_upd.theta, f_upd.theta)
                )

                ds1, ds2 = 0.0, 0.0
                dm1 = np.zeros_like(f_old.theta)
                dM2 = np.zeros_like(Vio)
                if i >= 1:
                    for d in range(C):
                        f_d, Vid = (f_upd, Viu) if c == d else (f_old, Vio)
                        tau_bar = max(f_d.expected_inv_r, 1e-300)
                        err = float(phi_c[i]) - float(np.dot(f_d.theta, psi_c[i]))
                        wt = float(w[d] * w_tilde[d, c])
                        fac = wt * (1.0 - tau_bar * err * err) / max(f_d.nu, 1e-6)
                        ds1 += fac
                        dtau = -fac * tau_bar
                        ds2 += dtau
                        hg_th = -wt * tau_bar * err * psi_c[i]
                        vg = Vid @ hg_th
                        dm1 += dtau * f_d.theta + vg
                        dM2 += dtau * np.outer(f_d.theta, f_d.theta) + np.outer(vg, f_d.theta) + np.outer(f_d.theta, vg)

                etas = (1.0, 0.5, 0.25, 0.0) if i >= 1 else (0.0,)
                f_new = None
                ok_f = False
                for eta in etas:
                    cand, ok_cand = NIGFactor.project_from_moments(
                        s1_0 + eta * ds1, s2_0 + eta * ds2, m1_0 + eta * dm1, M2_0 + eta * dM2, min_nu=self.min_nu
                    )
                    if cand is not None:
                        f_new = cand
                        ok_f = ok_cand
                        if eta < 1.0 and i >= 1:
                            damped = True
                        break
                if f_new is None:
                    self.nonconverged_count += 1
                else:
                    if not ok_f:
                        self.nonconverged_count += 1
                    self.nig[c][cell][i] = f_new

        if damped:
            self.taylor_damped_count += 1

    def _update_discrete_target(self, reg: Sequence[float | int], obs: int) -> None:
        C = self.n_components
        K0 = self.n_obs
        log_G_rel = self._compute_log_G_rel(reg)
        v_sum = float(np.sum(self.v))
        v_next = v_sum + 1.0
        log_alpha_bar = np.log(np.maximum(self.v / v_sum, 1e-300))

        r_ds = [self._disc_reg_idx(c, reg) for c in range(C)]
        phis = []
        psis = []
        for c in range(C):
            pc, psc = self._build_cont_phi_psi(c, reg)
            phis.append(pc)
            psis.append(psc)

        alpha_mat = np.empty((C, C), dtype=np.float64)
        tilde_nig_obs: list[list[NIGFactor]] = []
        log_gamma = np.empty(C, dtype=np.float64)
        base_log_co = np.empty((C, K0), dtype=np.float64)
        tilde_log_obs = np.empty(C, dtype=np.float64)
        Vs_arr = np.empty(C, dtype=np.float64)

        for c in range(C):
            v_c = self.v.copy()
            v_c[c] += 1.0
            alpha_mat[c] = v_c / v_next

            Vd = self.V_disc[c]
            assert Vd is not None
            Vs = float(np.sum(Vd))
            Vs_arr[c] = Vs
            start = r_ds[c] * K0
            phi_c, psi_c = phis[c], psis[c]

            for o in range(K0):
                cell = start + o
                b_co = float(np.log(max(float(Vd[cell]) / Vs, 1e-300)))
                for i in range(len(phi_c)):
                    f = self.nig[c][cell][i]
                    b_co += _gaussian_logpdf(
                        float(phi_c[i]), float(np.dot(f.theta, psi_c[i])), 1.0 / max(f.expected_inv_r, 1e-300)
                    )
                base_log_co[c, o] = b_co

            # Observed cell (c, obs)
            obs_cell = start + obs
            lg = float(log_alpha_bar[c] + log_G_rel[c] + np.log(max(float(Vd[obs_cell]) / Vs, 1e-300)))
            t_co = float(np.log(max((float(Vd[obs_cell]) + 1.0) / (Vs + 1.0), 1e-300)))
            comp_tilde: list[NIGFactor] = []
            for i in range(len(phi_c)):
                f = self.nig[c][obs_cell][i]
                lg += f.predictive_logpdf(float(phi_c[i]), psi_c[i])
                fu = f.conjugate_update(float(phi_c[i]), psi_c[i])
                comp_tilde.append(fu)
                t_co += _gaussian_logpdf(
                    float(phi_c[i]), float(np.dot(fu.theta, psi_c[i])), 1.0 / max(fu.expected_inv_r, 1e-300)
                )
            log_gamma[c] = lg
            tilde_log_obs[c] = t_co
            tilde_nig_obs.append(comp_tilde)

        log_H = np.empty(C, dtype=np.float64)
        w_tilde_co = np.empty((C, C, K0), dtype=np.float64)
        for d in range(C):
            mat = base_log_co.copy()
            mat[d, :] += float(np.log(Vs_arr[d] / (Vs_arr[d] + 1.0)))
            mat[d, obs] = tilde_log_obs[d]
            ell = (np.log(np.maximum(alpha_mat[d], 1e-300)) + log_G_rel)[:, np.newaxis] + mat
            lse = _logsumexp(ell.reshape(-1))
            log_H[d] = -lse
            w_tilde_co[d] = np.exp(ell - lse)

        w_tilde_c = np.sum(w_tilde_co, axis=2)  # (C, C)
        w = _softmax(log_gamma + log_H)
        damped = False

        # 1. Alpha Dirichlet projection (only when C > 1)
        if C > 1:
            r_a0 = digamma(self.v) - digamma(v_sum) + w / self.v - 1.0 / v_sum
            dr_a = np.sum(w[:, np.newaxis] * (1.0 - w_tilde_c / np.maximum(alpha_mat, 1e-300)), axis=0) / v_next
            v_new, ok_a, dmp_a = self._project_dirichlet(r_a0, dr_a, self.v, self.v + 1.0 / C)
            if not ok_a:
                self.nonconverged_count += 1
            damped = damped or dmp_a
            self.v = v_new

        # 2. Discrete table projections
        for c in range(C):
            Vd = self.V_disc[c]
            assert Vd is not None
            Vs = Vs_arr[c]
            start = r_ds[c] * K0
            obs_cell = start + obs

            r_0 = digamma(Vd) - digamma(Vs)
            r_0 -= w[c] / Vs
            r_0[obs_cell] += w[c] / float(Vd[obs_cell])

            dr = np.zeros_like(Vd)
            for d in range(C):
                A_d = Vs + 1.0 if c == d else Vs
                wd = float(w[d])
                dr += (wd * float(w_tilde_c[d, c])) / A_d
                for o in range(K0):
                    cell = start + o
                    th_d = (float(Vd[cell]) + (1.0 if (c == d and o == obs) else 0.0)) / A_d
                    dr[cell] -= (wd * float(w_tilde_co[d, c, o])) / (A_d * max(th_d, 1e-300))

            Vd_init = Vd.copy()
            Vd_init[obs_cell] += 1.0 / C
            Vd_new, ok_d, dmp_d = self._project_dirichlet(r_0, dr, Vd, Vd_init)
            if not ok_d:
                self.nonconverged_count += 1
            damped = damped or dmp_d
            self.V_disc[c] = Vd_new

        # 3. Continuous NIG factor projections (ALL candidate o = 0..K0-1 enter H!)
        for c in range(C):
            phi_c, psi_c = phis[c], psis[c]
            if len(phi_c) == 0:
                continue
            start = r_ds[c] * K0
            wc = float(w[c])
            for o in range(K0):
                cell = start + o
                is_obs_o = o == obs
                for i in range(len(phi_c)):
                    f_old = self.nig[c][cell][i]
                    Vio = f_old.V_inv()
                    s1_old = f_old.expected_log_r
                    s2_old = f_old.expected_inv_r
                    m1_old = s2_old * f_old.theta
                    M2_old = Vio + s2_old * np.outer(f_old.theta, f_old.theta)

                    if is_obs_o:
                        f_upd = tilde_nig_obs[c][i]
                        Viu = f_upd.V_inv()
                        s1_0 = (1.0 - wc) * s1_old + wc * f_upd.expected_log_r
                        s2_0 = (1.0 - wc) * s2_old + wc * f_upd.expected_inv_r
                        m1_0 = (1.0 - wc) * m1_old + wc * f_upd.expected_inv_r * f_upd.theta
                        M2_0 = (1.0 - wc) * M2_old + wc * (Viu + f_upd.expected_inv_r * np.outer(f_upd.theta, f_upd.theta))
                    else:
                        f_upd = f_old
                        Viu = Vio
                        s1_0, s2_0, m1_0, M2_0 = s1_old, s2_old, m1_old, M2_old

                    ds1, ds2 = 0.0, 0.0
                    dm1 = np.zeros_like(f_old.theta)
                    dM2 = np.zeros_like(Vio)
                    for d in range(C):
                        f_d, Vid = (f_upd, Viu) if (c == d and is_obs_o) else (f_old, Vio)
                        tau_bar = max(f_d.expected_inv_r, 1e-300)
                        err = float(phi_c[i]) - float(np.dot(f_d.theta, psi_c[i]))
                        wt = float(w[d] * w_tilde_co[d, c, o])
                        fac = wt * (1.0 - tau_bar * err * err) / max(f_d.nu, 1e-6)
                        ds1 += fac
                        dtau = -fac * tau_bar
                        ds2 += dtau
                        hg_th = -wt * tau_bar * err * psi_c[i]
                        vg = Vid @ hg_th
                        dm1 += dtau * f_d.theta + vg
                        dM2 += dtau * np.outer(f_d.theta, f_d.theta) + np.outer(vg, f_d.theta) + np.outer(f_d.theta, vg)

                    f_new = None
                    ok_f = False
                    for eta in (1.0, 0.5, 0.25, 0.0):
                        cand, ok_cand = NIGFactor.project_from_moments(
                            s1_0 + eta * ds1, s2_0 + eta * ds2, m1_0 + eta * dm1, M2_0 + eta * dM2, min_nu=self.min_nu
                        )
                        if cand is not None:
                            f_new = cand
                            ok_f = ok_cand
                            if eta < 1.0:
                                damped = True
                            break
                    if f_new is None:
                        self.nonconverged_count += 1
                    else:
                        if not ok_f:
                            self.nonconverged_count += 1
                        self.nig[c][cell][i] = f_new

        if damped:
            self.taylor_damped_count += 1

    def prequential_fit_predict(
        self, X: Sequence[Sequence[float | int]] | NDArray, y: Sequence[float | int] | NDArray
    ) -> tuple[FloatArray, FloatArray]:
        """Strict single-pass prequential evaluation returning (nll, predictions).

        For discrete targets, ``predictions`` has shape ``(T, K_0)`` (probabilities).
        For continuous targets, ``predictions`` has shape ``(T,)`` (predictive means).
        """
        T = len(y)
        nll = np.empty(T, dtype=np.float64)
        if self.target_is_discrete:
            preds = np.empty((T, self.n_obs), dtype=np.float64)
            for t in range(T):
                preds[t] = self.predict_proba(X[t])
                nll[t] = -self.update(X[t], int(y[t]))
        else:
            preds = np.empty(T, dtype=np.float64)
            for t in range(T):
                mu, _ = self.predict_mean_var(X[t])
                preds[t] = mu
                nll[t] = -self.update(X[t], float(y[t]))
        return nll, preds
