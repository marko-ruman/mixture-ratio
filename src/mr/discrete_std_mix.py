"""Constant-weight Bayesian dynamic mixture baseline (Kárný 2014; Paper C §5.3).

Models:
    S(O_t | rho_t, Theta_S) = sum_c alpha_c * S_c(O_t | rho_{t;c}, Theta_{S,c})

where each component c has independent Dirichlet-categorical rows for every
regressor configuration r in {0, ..., R_c - 1}.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import digamma

from .dirichlet import solve_dirichlet_projection
from .discrete_mr import FloatArray, IntArray, _normalize_connections
from .forgetting import ForgettingContext, ForgettingRule, NoForgetting


class DiscreteStandardMixture:
    """Standard constant-weight Bayesian dynamic mixture with Dirichlet rows."""

    def __init__(
        self,
        domains: Sequence[int],
        connections: Sequence[Sequence[int]] | None = None,
        *,
        v_init: FloatArray | None = None,
        V_init: Sequence[FloatArray] | None = None,
        forgetting: ForgettingRule | None = None,
        proj_tol: float = 1e-10,
        proj_max_iter: int = 50,
    ) -> None:
        self.domains: tuple[int, ...] = tuple(int(d) for d in domains)
        if len(self.domains) < 2 or any(d < 1 for d in self.domains):
            raise ValueError(f"domains must contain >= 2 positive ints, got {self.domains}.")

        self.n_obs: int = self.domains[0]
        self.reg_vars: tuple[tuple[int, ...], ...] = _normalize_connections(
            len(self.domains), connections
        )
        self.n_components: int = len(self.reg_vars)

        self._reg_strides: list[IntArray] = []
        self._reg_cards: list[int] = []
        for regs in self.reg_vars:
            if not regs:
                self._reg_strides.append(np.empty(0, dtype=np.int64))
                self._reg_cards.append(1)
            else:
                shapes = [self.domains[i] for i in regs]
                strides = np.ones(len(shapes), dtype=np.int64)
                for k in range(len(shapes) - 2, -1, -1):
                    strides[k] = strides[k + 1] * shapes[k + 1]
                self._reg_strides.append(strides)
                self._reg_cards.append(int(np.prod(shapes)))

        if v_init is None:
            self.v: FloatArray = np.ones(self.n_components, dtype=np.float64)
        else:
            self.v = np.asarray(v_init, dtype=np.float64).copy()

        if V_init is None:
            self.V: list[FloatArray] = [
                np.ones((r_card, self.n_obs), dtype=np.float64)
                for r_card in self._reg_cards
            ]
        else:
            self.V = [
                np.asarray(arr, dtype=np.float64).reshape(self._reg_cards[c], self.n_obs).copy()
                for c, arr in enumerate(V_init)
            ]

        self.forgetting: ForgettingRule = forgetting if forgetting is not None else NoForgetting()
        self.proj_tol: float = proj_tol
        self.proj_max_iter: int = proj_max_iter
        self.step_count: int = 0
        self.nonconverged_count: int = 0

    @property
    def n_parameters(self) -> int:
        return self.n_components + sum(r * self.n_obs for r in self._reg_cards)

    def _compute_reg_indices(self, reg: IntArray) -> tuple[int, ...]:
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

    def _predict_from_indices(self, reg_indices: tuple[int, ...]) -> tuple[FloatArray, FloatArray]:
        alpha_bar = self.v / float(np.sum(self.v))
        probs = np.zeros(self.n_obs, dtype=np.float64)
        comp_obs_probs = np.empty((self.n_components, self.n_obs), dtype=np.float64)
        for c in range(self.n_components):
            row = self.V[c][reg_indices[c]]
            p_c = row / float(np.sum(row))
            comp_obs_probs[c] = p_c
            probs += alpha_bar[c] * p_c
        return probs, comp_obs_probs

    def predict_proba_single(self, reg: Sequence[int] | IntArray) -> FloatArray:
        reg_indices = self._compute_reg_indices(np.asarray(reg, dtype=np.int64))
        probs, _ = self._predict_from_indices(reg_indices)
        return probs

    def predict_proba(self, X: NDArray[np.int_]) -> FloatArray:
        X_arr = np.asarray(X, dtype=np.int64)
        if X_arr.ndim == 1:
            X_arr = X_arr[np.newaxis, :]
        out = np.empty((X_arr.shape[0], self.n_obs), dtype=np.float64)
        for i in range(X_arr.shape[0]):
            out[i] = self.predict_proba_single(X_arr[i])
        return out

    def update(self, reg: Sequence[int] | IntArray, obs: int) -> FloatArray:
        """Predict P(O_t | rho_t, D^{t-1}) then update posterior statistics."""
        reg_arr = np.asarray(reg, dtype=np.int64)
        o = int(obs)
        reg_indices = self._compute_reg_indices(reg_arr)
        pred, comp_obs_probs = self._predict_from_indices(reg_indices)

        C = self.n_components
        if C == 1:
            self.V[0][reg_indices[0], o] += 1.0
            self.step_count += 1
            return pred

        alpha_bar = self.v / float(np.sum(self.v))
        gamma = alpha_bar * comp_obs_probs[:, o]
        gamma_sum = float(np.sum(gamma))
        w = np.full(C, 1.0 / C, dtype=np.float64) if gamma_sum <= 0.0 else gamma / gamma_sum

        # Exact KL projection of finite mixture of Dirichlets
        v_prev = self.v.copy()
        v_sum = float(np.sum(v_prev))
        r_alpha = digamma(v_prev) - digamma(v_sum) + (w / v_prev) - (1.0 / v_sum)
        v_proj, ok_a = solve_dirichlet_projection(
            r_alpha, v_prev + w, tol=self.proj_tol, max_iter=self.proj_max_iter
        )
        if not ok_a:
            self.nonconverged_count += 1

        V_prev_rows: list[FloatArray] = []
        V_proj_rows: list[FloatArray] = []
        for c in range(C):
            row_prev = self.V[c][reg_indices[c]].copy()
            row_sum = float(np.sum(row_prev))
            r_row = digamma(row_prev) - digamma(row_sum)
            r_row -= w[c] / row_sum
            r_row[o] += w[c] / row_prev[o]
            row_init = row_prev.copy()
            row_init[o] += w[c]
            row_proj, ok_c = solve_dirichlet_projection(
                r_row, row_init, tol=self.proj_tol, max_iter=self.proj_max_iter
            )
            if not ok_c:
                self.nonconverged_count += 1
            V_prev_rows.append(row_prev)
            V_proj_rows.append(row_proj)

        self.step_count += 1
        ctx = ForgettingContext(
            v_prev=v_prev,
            v_proj=v_proj,
            V_prev=tuple(V_prev_rows),
            V_proj=tuple(V_proj_rows),
            obs_indices=tuple(o for _ in range(C)),
            reg_slices=tuple(slice(0, self.n_obs) for _ in range(C)),
            I_minus1_prev=gamma_sum,
            step=self.step_count,
        )
        lam_a, lam_c = self.forgetting.compute(ctx)
        lam_a = float(lam_a)
        self.v = lam_a * v_proj + (1.0 - lam_a) * v_prev
        for c in range(C):
            self.V[c][reg_indices[c]] = (
                lam_c[c] * V_proj_rows[c] + (1.0 - lam_c[c]) * V_prev_rows[c]
            )
        return pred

    def fit(self, X: NDArray[np.int_], y: NDArray[np.int_]) -> DiscreteStandardMixture:
        return self.partial_fit(X, y)

    def partial_fit(self, X: NDArray[np.int_], y: NDArray[np.int_]) -> DiscreteStandardMixture:
        X_arr = np.asarray(X, dtype=np.int64)
        y_arr = np.asarray(y, dtype=np.int64)
        if X_arr.ndim == 1:
            X_arr = X_arr[np.newaxis, :]
        for i in range(X_arr.shape[0]):
            self.update(X_arr[i], int(y_arr[i]))
        return self

    def prequential_fit_predict(
        self,
        X: NDArray[np.int_],
        y: NDArray[np.int_],
    ) -> FloatArray:
        X_arr = np.asarray(X, dtype=np.int64)
        y_arr = np.asarray(y, dtype=np.int64)
        T = X_arr.shape[0]
        preds = np.empty((T, self.n_obs), dtype=np.float64)
        for t in range(T):
            preds[t] = self.update(X_arr[t], int(y_arr[t]))
        return preds
