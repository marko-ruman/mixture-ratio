"""Vectorized discrete Bayesian Mixture Ratio model (Kárný & Ruman, IJACSP 2021).

Models a discrete observation O_t in {0, ..., |O|-1} conditioned on a discrete
regression vector rho_t = (x_1, ..., x_d) via a ratio of finite mixtures of
joint categorical/Dirichlet components:

    J(O_t, rho_t | Theta) = sum_c alpha_c * J_c(O_t, rho_{t;c} | Theta_c) * G_c(rho_{t;-c})
    M(O_t | rho_t, Theta) = J(O_t, rho_t | Theta) / sum_o J(o, rho_t | Theta)

with uniform parameter-free complement factors G_c(rho_{t;-c}).

Note on Paper C Eq. (21):
    The published PDF prints `/ G_c(rho_{t;-c})` in beta_{t;c}, whereas Eq. (20)
    places G_c in the numerator. The numerator placement is the algebraically
    consistent one and is used here (so gamma_c is proportional to R_c).

Forgetting is intentionally disabled by default via NoForgetting (lambda = 1);
pass any ForgettingRule implementation to enable it later without modifying
the projection engine.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import digamma

from .dirichlet import solve_dirichlet_projection
from .forgetting import ForgettingContext, ForgettingRule, NoForgetting

FloatArray = NDArray[np.float64]
IntArray = NDArray[np.int64]

IntegrationMode = Literal["taylor", "taylor_alpha_only", "mc"]
PredictMode = Literal["bayesian", "plugin"]


def _normalize_connections(
    n_vars: int,
    connections: Sequence[Sequence[int]] | None,
) -> tuple[tuple[int, ...], ...]:
    """Return canonical regressor-index tuples (excluding target index 0)."""
    if connections is None:
        return tuple((i,) for i in range(1, n_vars))

    reg_tuples: list[tuple[int, ...]] = []
    for conn in connections:
        seen = set(int(i) for i in conn)
        if 0 not in seen:
            raise ValueError(f"Each component connection must include target 0, got {conn}.")
        regs = tuple(sorted(i for i in seen if i != 0))
        if any(i < 1 or i >= n_vars for i in regs):
            raise ValueError(f"Regressor index out of range [1, {n_vars - 1}] in {conn}.")
        reg_tuples.append(regs)

    if not reg_tuples:
        raise ValueError("At least one component connection is required.")
    return tuple(reg_tuples)


class DiscreteMixtureRatio:
    """Discrete Mixture Ratio with approximate recursive Bayesian learning.

    Parameters
    ----------
    domains : sequence of int
        Cardinalities ``(|O|, |X_1|, ..., |X_d|)`` where index 0 is the target.
    connections : sequence of sequence of int, optional
        Component variable subsets including 0 (e.g. ``[[0, 1], [0, 2]]``).
        Defaults to first-order pairs ``[[0, 1], ..., [0, d]]``.
    v_init : ndarray of shape (C,), optional
        Initial Dirichlet statistics for component weights alpha. Defaults to ones.
    V_init : sequence of ndarray, optional
        Initial Dirichlet statistics for each component's joint table
        (flattened length ``R_c * |O|`` or shape ``(R_c, |O|)``). Defaults to ones.
    integration : {"taylor", "taylor_alpha_only", "mc"}
        Method for approximating integrals I_{-1}, I_0, I_c (Paper C §4.2).
        - ``"taylor"``: exact first-order Taylor expansion of H w.r.t. both
          alpha and Theta_c (Eqs. 25-26).
        - ``"taylor_alpha_only"``: legacy approximation keeping only dH/dalpha.
        - ``"mc"``: Monte Carlo draws from auxiliary densities Q_tilde_{t;c}.
    mc_samples : int
        Number of draws per auxiliary component when ``integration="mc"``.
    predict_mode : {"bayesian", "plugin"}
        Default predictive distribution for ``predict_proba``.
    forgetting : ForgettingRule, optional
        Pluggable forgetting rule. Defaults to ``NoForgetting()`` (lambda = 1).
    proj_tol : float
        Gradient tolerance for the Dirichlet projection Newton solver.
    proj_max_iter : int
        Maximum Newton iterations per projection.
    seed : int, optional
        Random seed used only when ``integration="mc"``.
    """

    def __init__(
        self,
        domains: Sequence[int],
        connections: Sequence[Sequence[int]] | None = None,
        *,
        v_init: FloatArray | None = None,
        V_init: Sequence[FloatArray] | None = None,
        integration: IntegrationMode = "taylor",
        mc_samples: int = 2000,
        predict_mode: PredictMode = "bayesian",
        forgetting: ForgettingRule | None = None,
        proj_tol: float = 1e-10,
        proj_max_iter: int = 50,
        seed: int | None = None,
    ) -> None:
        self.domains: tuple[int, ...] = tuple(int(d) for d in domains)
        if len(self.domains) < 2 or any(d < 1 for d in self.domains):
            raise ValueError(f"domains must contain >= 2 positive ints, got {self.domains}.")

        self.n_obs: int = self.domains[0]
        self.reg_vars: tuple[tuple[int, ...], ...] = _normalize_connections(
            len(self.domains), connections
        )
        self.n_components: int = len(self.reg_vars)

        # Precompute C-order strides for fast regressor flat-index lookup
        self._reg_strides: list[IntArray] = []
        self._reg_cards: list[int] = []
        self._comp_sizes: list[int] = []
        for regs in self.reg_vars:
            if not regs:
                self._reg_strides.append(np.empty(0, dtype=np.int64))
                self._reg_cards.append(1)
                self._comp_sizes.append(self.n_obs)
            else:
                shapes = [self.domains[i] for i in regs]
                strides = np.ones(len(shapes), dtype=np.int64)
                for k in range(len(shapes) - 2, -1, -1):
                    strides[k] = strides[k + 1] * shapes[k + 1]
                r_card = int(np.prod(shapes))
                self._reg_strides.append(strides)
                self._reg_cards.append(r_card)
                self._comp_sizes.append(r_card * self.n_obs)

        # Relative uniform complement factor G_c(rho_{t;-c}) proportional to R_c
        # (common factor 1 / prod(domains[1:]) cancels in every ratio).
        max_r = float(max(self._reg_cards))
        self._g_scale: FloatArray = np.array(
            [float(r) / max_r for r in self._reg_cards], dtype=np.float64
        )

        # Initialize Dirichlet sufficient statistics
        if v_init is None:
            self.v: FloatArray = np.ones(self.n_components, dtype=np.float64)
        else:
            self.v = np.asarray(v_init, dtype=np.float64).copy()
            if self.v.shape != (self.n_components,) or np.any(self.v <= 0.0):
                raise ValueError(f"v_init must be positive with shape ({self.n_components},).")

        if V_init is None:
            self.V: list[FloatArray] = [
                np.ones(sz, dtype=np.float64) for sz in self._comp_sizes
            ]
        else:
            if len(V_init) != self.n_components:
                raise ValueError("V_init length must match number of components.")
            self.V = []
            for c, arr in enumerate(V_init):
                flat = np.asarray(arr, dtype=np.float64).reshape(-1).copy()
                if flat.size != self._comp_sizes[c] or np.any(flat <= 0.0):
                    raise ValueError(
                        f"Component {c} V_init must be positive with size {self._comp_sizes[c]}."
                    )
                self.V.append(flat)

        self.integration: IntegrationMode = integration
        self.mc_samples: int = int(mc_samples)
        self.predict_mode: PredictMode = predict_mode
        self.forgetting: ForgettingRule = forgetting if forgetting is not None else NoForgetting()
        self.proj_tol: float = proj_tol
        self.proj_max_iter: int = proj_max_iter
        self._rng: np.random.Generator = np.random.default_rng(seed)

        # Diagnostics
        self.step_count: int = 0
        self.nonconverged_count: int = 0
        self.last_lambda_alpha: float = 1.0
        self.last_lambda_components: FloatArray = np.ones(self.n_components, dtype=np.float64)

        # Cached moments of current posterior P_{t-1}
        self._v_sum: float = 0.0
        self._alpha_bar: FloatArray = np.empty(0, dtype=np.float64)
        self._V_sums: FloatArray = np.empty(0, dtype=np.float64)
        self._theta_bar: list[FloatArray] = []
        self._refresh_cache()

    @property
    def n_parameters(self) -> int:
        """Total number of scalar sufficient statistics maintained online."""
        return self.n_components + sum(self._comp_sizes)

    def _refresh_cache(self) -> None:
        self._v_sum = float(np.sum(self.v))
        self._alpha_bar = self.v / self._v_sum
        self._V_sums = np.array([float(np.sum(Vc)) for Vc in self.V], dtype=np.float64)
        self._theta_bar = [self.V[c] / self._V_sums[c] for c in range(self.n_components)]

    def _compute_reg_indices(self, reg: IntArray) -> tuple[int, ...]:
        """Map regressor vector (x_1, ..., x_d) to per-component flat regressor index."""
        out: list[int] = []
        for c, regs in enumerate(self.reg_vars):
            if not regs:
                out.append(0)
            else:
                strides = self._reg_strides[c]
                idx = 0
                for j, var_i in enumerate(regs):
                    idx += int(reg[var_i - 1]) * int(strides[j])
                out.append(idx)
        return tuple(out)

    def _reg_slices(self, reg_indices: tuple[int, ...]) -> tuple[slice, ...]:
        n_o = self.n_obs
        return tuple(slice(r * n_o, (r + 1) * n_o) for r in reg_indices)

    def _predict_plugin_single(self, reg_indices: tuple[int, ...]) -> FloatArray:
        n_o = self.n_obs
        probs = np.zeros(n_o, dtype=np.float64)
        for c in range(self.n_components):
            r = reg_indices[c]
            start = r * n_o
            probs += (self._alpha_bar[c] * self._g_scale[c]) * self._theta_bar[c][start : start + n_o]
        total = float(np.sum(probs))
        if total <= 0.0 or not np.isfinite(total):
            return np.full(n_o, 1.0 / n_o, dtype=np.float64)
        return probs / total

    def _predict_bayesian_single(self, reg_indices: tuple[int, ...]) -> FloatArray:
        """Compute Paper C Eq. (29) predictive pd over all o in {0, ..., |O|-1}."""
        n_o = self.n_obs
        C = self.n_components
        if C == 1:
            return self._predict_plugin_single(reg_indices)

        v = self.v
        v_sum = self._v_sum
        v_sum_next = v_sum + 1.0
        g_scale = self._g_scale

        # Per-component marginal S_bar[c] and N_bar[c]
        S_bar = np.empty(C, dtype=np.float64)
        theta_slices: list[FloatArray] = []
        for c in range(C):
            start = reg_indices[c] * n_o
            sl = self._theta_bar[c][start : start + n_o]
            theta_slices.append(sl)
            S_bar[c] = float(np.sum(sl))
        N_bar = g_scale * S_bar

        # Base denominator for each auxiliary density c if component c were unchanged
        # alpha_tilde[c] = (v + e_c) / (v_sum + 1)
        alpha_base = v / v_sum_next  # shape (C,)
        base_dot = float(np.dot(alpha_base, N_bar))  # sum_j alpha_base[j] * N_bar[j]
        # For auxiliary c, alpha_c increases by 1/v_sum_next, and N_c increases by delta_N[c]
        delta_N = g_scale * ((self._V_sums * S_bar + 1.0) / (self._V_sums + 1.0) - S_bar)
        alpha_tilde_diag = (v + 1.0) / v_sum_next

        # Denominator under Q_tilde_{t;c} does NOT depend on which outcome o is plugged in!
        denom = base_dot + N_bar / v_sum_next + alpha_tilde_diag * delta_N
        H = 1.0 / denom  # shape (C,)

        if self.integration == "mc":
            # Monte Carlo estimate of E_{Q_tilde_{t;c}}[H] for each c
            H_mc = np.empty(C, dtype=np.float64)
            S = self.mc_samples
            for c in range(C):
                alpha_draws = self._rng.dirichlet(v + np.eye(C)[c], size=S)  # (S, C)
                N_draws = np.empty((S, C), dtype=np.float64)
                for k in range(C):
                    V_k = self.V[k]
                    start = reg_indices[k] * n_o
                    s_reg = float(np.sum(V_k[start : start + n_o])) + (1.0 if k == c else 0.0)
                    s_rest = self._V_sums[k] - float(np.sum(V_k[start : start + n_o]))
                    N_draws[:, k] = g_scale[k] * self._rng.beta(s_reg, s_rest, size=S)
                denom_draws = np.sum(alpha_draws * N_draws, axis=1)
                H_mc[c] = float(np.mean(1.0 / denom_draws))
            H = H_mc

        # Weight each outcome o by sum_c gamma_c(o) * H[c]
        probs = np.zeros(n_o, dtype=np.float64)
        for c in range(C):
            probs += (self._alpha_bar[c] * g_scale[c] * H[c]) * theta_slices[c]

        total = float(np.sum(probs))
        if total <= 0.0 or not np.isfinite(total):
            return np.full(n_o, 1.0 / n_o, dtype=np.float64)
        return probs / total

    def predict_proba_single(
        self,
        reg: Sequence[int] | IntArray,
        *,
        mode: PredictMode | None = None,
    ) -> FloatArray:
        """Predict P(O_t = o | rho_t) for a single regression vector."""
        reg_arr = np.asarray(reg, dtype=np.int64)
        reg_indices = self._compute_reg_indices(reg_arr)
        use_mode = self.predict_mode if mode is None else mode
        if use_mode == "bayesian":
            return self._predict_bayesian_single(reg_indices)
        return self._predict_plugin_single(reg_indices)

    def predict_proba(
        self,
        X: NDArray[np.int_],
        *,
        mode: PredictMode | None = None,
    ) -> FloatArray:
        """Predict class probabilities for a batch of regression vectors X."""
        X_arr = np.asarray(X, dtype=np.int64)
        if X_arr.ndim == 1:
            X_arr = X_arr[np.newaxis, :]
        out = np.empty((X_arr.shape[0], self.n_obs), dtype=np.float64)
        use_mode = self.predict_mode if mode is None else mode
        for i in range(X_arr.shape[0]):
            out[i] = self.predict_proba_single(X_arr[i], mode=use_mode)
        return out

    def update(
        self,
        reg: Sequence[int] | IntArray,
        obs: int,
    ) -> FloatArray:
        """Perform one online Bayesian update with (rho_t, O_t).

        Returns the predictive distribution P(O_t | rho_t, D^{t-1}) computed
        strictly BEFORE updating the statistics (useful for prequential scoring).
        """
        reg_arr = np.asarray(reg, dtype=np.int64)
        o = int(obs)
        reg_indices = self._compute_reg_indices(reg_arr)
        pred = (
            self._predict_bayesian_single(reg_indices)
            if self.predict_mode == "bayesian"
            else self._predict_plugin_single(reg_indices)
        )

        self._update_from_indices(reg_indices, o)
        return pred

    def _update_from_indices(self, reg_indices: tuple[int, ...], o: int) -> None:
        C = self.n_components
        n_o = self.n_obs
        obs_indices = tuple(reg_indices[c] * n_o + o for c in range(C))
        reg_slices = self._reg_slices(reg_indices)

        # Single-component special case is exact conjugate Dirichlet!
        if C == 1:
            V_prev = (self.V[0].copy(),)
            v_prev = self.v.copy()
            V_proj_0 = self.V[0].copy()
            V_proj_0[obs_indices[0]] += 1.0
            self.step_count += 1
            ctx = ForgettingContext(
                v_prev=v_prev,
                v_proj=v_prev,
                V_prev=V_prev,
                V_proj=(V_proj_0,),
                obs_indices=obs_indices,
                reg_slices=reg_slices,
                I_minus1_prev=None,
                step=self.step_count,
            )
            lam_a, lam_c = self.forgetting.compute(ctx)
            self.last_lambda_alpha = float(lam_a)
            self.last_lambda_components = np.asarray(lam_c, dtype=np.float64)
            self.V[0] = lam_c[0] * V_proj_0 + (1.0 - lam_c[0]) * V_prev[0]
            self._refresh_cache()
            return

        if self.integration == "mc":
            r_alpha, r_comps, I_minus1 = self._compute_targets_mc(obs_indices, reg_slices)
        else:
            r_alpha, r_comps, I_minus1 = self._compute_targets_taylor(
                obs_indices,
                reg_slices,
                include_theta_grad=(self.integration == "taylor"),
            )

        # Solve (C + 1) independent Dirichlet projections (Paper C Eq. 24)
        v_prev = self.v.copy()
        v_init = v_prev + 1.0 / C
        v_proj, ok_a = solve_dirichlet_projection(
            r_alpha, v_init, tol=self.proj_tol, max_iter=self.proj_max_iter
        )
        if not ok_a:
            self.nonconverged_count += 1

        V_prev = tuple(Vc.copy() for Vc in self.V)
        V_proj_list: list[FloatArray] = []
        for c in range(C):
            Vc_init = V_prev[c].copy()
            Vc_init[obs_indices[c]] += 1.0 / C
            Vc_proj, ok_c = solve_dirichlet_projection(
                r_comps[c], Vc_init, tol=self.proj_tol, max_iter=self.proj_max_iter
            )
            if not ok_c:
                self.nonconverged_count += 1
            V_proj_list.append(Vc_proj)

        self.step_count += 1
        ctx = ForgettingContext(
            v_prev=v_prev,
            v_proj=v_proj,
            V_prev=V_prev,
            V_proj=tuple(V_proj_list),
            obs_indices=obs_indices,
            reg_slices=reg_slices,
            I_minus1_prev=I_minus1,
            step=self.step_count,
        )
        lam_a, lam_c = self.forgetting.compute(ctx)
        lam_a = float(lam_a)
        lam_c_arr = np.asarray(lam_c, dtype=np.float64)
        self.last_lambda_alpha = lam_a
        self.last_lambda_components = lam_c_arr

        self.v = lam_a * v_proj + (1.0 - lam_a) * v_prev
        for c in range(C):
            self.V[c] = lam_c_arr[c] * V_proj_list[c] + (1.0 - lam_c_arr[c]) * V_prev[c]
        self._refresh_cache()

    def _compute_targets_taylor(
        self,
        obs_indices: tuple[int, ...],
        reg_slices: tuple[slice, ...],
        *,
        include_theta_grad: bool,
    ) -> tuple[FloatArray, list[FloatArray], float]:
        """Exact first-order Taylor expansion of H around E_{Q_tilde_{t;c}}[Theta]."""
        C = self.n_components
        v = self.v
        v_sum = self._v_sum
        v_sum_next = v_sum + 1.0
        g_scale = self._g_scale

        # Current component marginals S_bar, N_bar, and auxiliary weights gamma
        S_bar = np.empty(C, dtype=np.float64)
        gamma = np.empty(C, dtype=np.float64)
        for c in range(C):
            sl = reg_slices[c]
            S_bar[c] = float(np.sum(self._theta_bar[c][sl]))
            gamma[c] = self._alpha_bar[c] * g_scale[c] * self._theta_bar[c][obs_indices[c]]

        gamma_sum = float(np.sum(gamma))
        if gamma_sum <= 0.0 or not np.isfinite(gamma_sum):
            gamma_norm = np.full(C, 1.0 / C, dtype=np.float64)
        else:
            gamma_norm = gamma / gamma_sum

        N_bar = g_scale * S_bar
        S_tilde_diag = (self._V_sums * S_bar + 1.0) / (self._V_sums + 1.0)
        N_tilde_diag = g_scale * S_tilde_diag

        # Build H_c = (sum_{c'} alpha_tilde[c, c'] * N_tilde[c, c'])^{-1}
        alpha_base = v / v_sum_next
        base_dot = float(np.dot(alpha_base, N_bar))
        delta_N = N_tilde_diag - N_bar
        alpha_tilde_diag = (v + 1.0) / v_sum_next
        denom = base_dot + N_bar / v_sum_next + alpha_tilde_diag * delta_N
        H = 1.0 / denom  # (C,)

        I_minus1 = float(np.dot(gamma_norm, H))
        w = (gamma_norm * H) / I_minus1  # sums to 1

        # --- Target for component weights alpha: r_alpha = I_0 / I_{-1} ---
        psi_v = digamma(v)
        r_alpha = psi_v - digamma(v_sum) + (w / v) - (1.0 / v_sum)

        # First-order dH/dalpha term:
        # For each auxiliary c and index d:
        #   Cov_{Q_c}(sum_{c'} g_{alpha, c'} alpha_{c'}, ln alpha_d)
        #   = (H_c / (v_sum + 1)) * (1 - H_c * N_tilde[c, d])
        # Summing over c weighted by gamma_norm[c] / I_{-1} = w[c] / H[c]:
        #   sum_c w[c] / (v_sum + 1) * (1 - H_c * N_tilde[c, d])
        #   = (1 / (v_sum + 1)) * (1 - sum_c w[c] * H_c * N_tilde[c, d])
        wH = w * H  # (C,)
        sum_wH_N = N_bar * float(np.sum(wH)) + wH * delta_N
        r_alpha += (1.0 - sum_wH_N) / v_sum_next

        # --- Targets for each component k: r_k = I_k / I_{-1} ---
        r_comps: list[FloatArray] = []
        for k in range(C):
            Vk = self.V[k]
            Ak = self._V_sums[k]
            obs_k = obs_indices[k]
            r_k = digamma(Vk) - digamma(Ak)
            r_k -= w[k] / Ak
            r_k[obs_k] += w[k] / Vk[obs_k]

            if include_theta_grad:
                # For auxiliary c and component k:
                #   Cov_{Q_c}(<g_{Theta, k}, Theta_k>, ln Theta_{k, j})
                #   = (-H_c^2 * alpha_tilde[c, k] / A_k^{(c)}) * (g_k * I[j in reg_k] - N_tilde[c, k])
                # Multiply by gamma_norm[c] / I_{-1} = w[c] / H[c]:
                #   coeff_c = -w[c] * H[c] * alpha_tilde[c, k] / A_k^{(c)}
                alpha_k_c = np.full(C, alpha_base[k], dtype=np.float64)
                alpha_k_c[k] = alpha_tilde_diag[k]
                A_k_c = np.full(C, Ak, dtype=np.float64)
                A_k_c[k] = Ak + 1.0
                N_k_c = np.full(C, N_bar[k], dtype=np.float64)
                N_k_c[k] = N_tilde_diag[k]

                coeff = -(wH * alpha_k_c) / A_k_c  # (C,)
                const_shift = -float(np.dot(coeff, N_k_c))
                slice_shift = float(np.sum(coeff)) * g_scale[k]

                r_k += const_shift
                r_k[reg_slices[k]] += slice_shift

            r_comps.append(r_k)

        return r_alpha, r_comps, I_minus1 * gamma_sum

    def _compute_targets_mc(
        self,
        obs_indices: tuple[int, ...],
        reg_slices: tuple[slice, ...],
    ) -> tuple[FloatArray, list[FloatArray], float]:
        """High-sample Monte Carlo evaluation of integrals I_{-1}, I_0, I_c."""
        C = self.n_components
        S = self.mc_samples
        v = self.v
        g_scale = self._g_scale

        gamma = np.empty(C, dtype=np.float64)
        for c in range(C):
            gamma[c] = self._alpha_bar[c] * g_scale[c] * self._theta_bar[c][obs_indices[c]]
        gamma_sum = float(np.sum(gamma))
        gamma_norm = np.full(C, 1.0 / C) if gamma_sum <= 0.0 else gamma / gamma_sum

        I_minus1_norm = 0.0
        I_0 = np.zeros(C, dtype=np.float64)
        I_comps = [np.zeros(self._comp_sizes[k], dtype=np.float64) for k in range(C)]

        for c in range(C):
            v_c = v.copy()
            v_c[c] += 1.0
            alpha_draws = self._rng.dirichlet(v_c, size=S)  # (S, C)

            # Draw full component parameters only for marginal N_k and E[H * ln Theta_k]
            N_draws = np.empty((S, C), dtype=np.float64)
            theta_draws_list: list[FloatArray] = []
            for k in range(C):
                V_kc = self.V[k].copy()
                if k == c:
                    V_kc[obs_indices[k]] += 1.0
                # Vectorized Dirichlet draw via Gamma normalization
                g_draws = self._rng.gamma(V_kc, 1.0, size=(S, V_kc.size))
                g_draws /= np.sum(g_draws, axis=1, keepdims=True)
                theta_draws_list.append(g_draws)
                N_draws[:, k] = g_scale[k] * np.sum(g_draws[:, reg_slices[k]], axis=1)

            H_draws = 1.0 / np.sum(alpha_draws * N_draws, axis=1)  # (S,)
            w_c = gamma_norm[c] / float(S)

            I_minus1_norm += w_c * float(np.sum(H_draws))
            I_0 += w_c * (H_draws @ np.log(np.maximum(alpha_draws, 1e-300)))
            for k in range(C):
                I_comps[k] += w_c * (H_draws @ np.log(np.maximum(theta_draws_list[k], 1e-300)))

        r_alpha = I_0 / I_minus1_norm
        r_comps = [Ic / I_minus1_norm for Ic in I_comps]
        return r_alpha, r_comps, I_minus1_norm * gamma_sum

    def fit(self, X: NDArray[np.int_], y: NDArray[np.int_]) -> DiscreteMixtureRatio:
        """Fit sequentially in a single pass on (X, y)."""
        return self.partial_fit(X, y)

    def partial_fit(self, X: NDArray[np.int_], y: NDArray[np.int_]) -> DiscreteMixtureRatio:
        """Incremental single-pass online fit on a batch of samples."""
        X_arr = np.asarray(X, dtype=np.int64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim == 1:
            X_arr = X_arr[np.newaxis, :]
        for i in range(X_arr.shape[0]):
            reg_indices = self._compute_reg_indices(X_arr[i])
            self._update_from_indices(reg_indices, int(y_arr[i]))
        return self

    def prequential_fit_predict(
        self,
        X: NDArray[np.int_],
        y: NDArray[np.int_],
    ) -> FloatArray:
        """Run strict prequential pass: predict P(y_t | X_t, D^{t-1}) then update."""
        X_arr = np.asarray(X, dtype=np.int64)
        y_arr = np.asarray(y, dtype=np.int64)
        T = X_arr.shape[0]
        preds = np.empty((T, self.n_obs), dtype=np.float64)
        for t in range(T):
            preds[t] = self.update(X_arr[t], int(y_arr[t]))
        return preds
