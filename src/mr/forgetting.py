"""Pluggable forgetting rules for recursive Bayesian Mixture Ratio models.

Includes:
  - ``NoForgetting``: identity rule (lambda = 1, pure projected update).
  - ``PaperCForgetting``: exact Kárný & Ruman (IJACSP 2021) §4.3 component-wise
    data-dependent forgetting:
        lambda_t^{-1}   = 1 + F(v_{t-1}, V_{t-1}) / F(v_hat_t, V_hat_t)
        lambda_{t;c}^{-1} = 1 + M_c(O_t | rho_{t;c}, theta_bar_{t-1;c})
                                / M_c(O_t | rho_{t;c}, theta_hat_{t;c})
    Notice the Be(.) normalizing constants cancel analytically with I_{-1},
    eliminating gamma-function overflow for arbitrarily large t.
    Because it mixes v_hat and v_{t-1} without decaying v_{t-1} toward the
    prior, it acts as projection-error damping (Kulhavý 1990) rather than
    exponential forgetting of old data.
  - ``StabilizedExponentialForgetting``: true exponential forgetting (Peterka /
    Kulhavý) that shrinks prior statistics toward (v_0, V_0) by factor
    ``decay`` in (0, 1] before applying the projected update — enabling fast
    adaptation on non-stationary abrupt-switch streams.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from numpy.typing import NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class ForgettingContext:
    """Snapshot passed to a ForgettingRule after KL projection."""

    v_prev: FloatArray
    v_proj: FloatArray
    V_prev: tuple[FloatArray, ...]
    V_proj: tuple[FloatArray, ...]
    obs_indices: tuple[int, ...]
    reg_slices: tuple[slice, ...]
    g_scale: FloatArray | None = None
    I_minus1_prev: float | None = None
    step: int = 0


class ForgettingRule(Protocol):
    """Return (v_next, V_next, lambda_alpha, lambda_components)."""

    def apply(self, ctx: ForgettingContext) -> tuple[FloatArray, list[FloatArray], float, FloatArray]:
        ...


class NoForgetting:
    """Identity rule: lambda_t = 1, lambda_{t;c} = 1 (pure projected update)."""

    def apply(self, ctx: ForgettingContext) -> tuple[FloatArray, list[FloatArray], float, FloatArray]:
        C = len(ctx.V_prev)
        return (
            ctx.v_proj.copy(),
            [Vp.copy() for Vp in ctx.V_proj],
            1.0,
            np.ones(C, dtype=np.float64),
        )


def _mr_forecasting_density(
    v: FloatArray,
    V: tuple[FloatArray, ...],
    g_scale: FloatArray,
    obs_indices: tuple[int, ...],
    reg_slices: tuple[slice, ...],
) -> float:
    """Evaluate unnormalized MR predictive pd F(O_t | rho_t, v, V) via Taylor."""
    C = len(V)
    v_sum = float(np.sum(v))
    v_sum_next = v_sum + 1.0
    alpha_bar = v / v_sum

    V_sums = np.array([float(np.sum(Vc)) for Vc in V], dtype=np.float64)
    S_bar = np.empty(C, dtype=np.float64)
    gamma = np.empty(C, dtype=np.float64)
    for c in range(C):
        Vc = V[c]
        s_reg = float(np.sum(Vc[reg_slices[c]]))
        S_bar[c] = s_reg / V_sums[c]
        gamma[c] = alpha_bar[c] * g_scale[c] * (float(Vc[obs_indices[c]]) / V_sums[c])

    N_bar = g_scale * S_bar
    S_tilde_diag = (V_sums * S_bar + 1.0) / (V_sums + 1.0)
    N_tilde_diag = g_scale * S_tilde_diag

    alpha_base = v / v_sum_next
    base_dot = float(np.dot(alpha_base, N_bar))
    delta_N = N_tilde_diag - N_bar
    alpha_tilde_diag = (v + 1.0) / v_sum_next
    denom = base_dot + N_bar / v_sum_next + alpha_tilde_diag * delta_N
    H = 1.0 / np.maximum(denom, 1e-300)
    return float(np.dot(gamma, H))


class PaperCForgetting:
    """Exact component-wise data-dependent forgetting (Paper C, IJACSP 2021 §4.3)."""

    def __init__(self, *, eps: float = 1e-300) -> None:
        self.eps = float(eps)

    def apply(self, ctx: ForgettingContext) -> tuple[FloatArray, list[FloatArray], float, FloatArray]:
        C = len(ctx.V_prev)
        # Weight forgetting factor lambda_t
        if ctx.g_scale is not None and ctx.I_minus1_prev is not None:
            f_prev = float(ctx.I_minus1_prev)
            f_proj = _mr_forecasting_density(
                ctx.v_proj, ctx.V_proj, ctx.g_scale, ctx.obs_indices, ctx.reg_slices
            )
            if f_prev > 0.0 and f_proj > 0.0 and np.isfinite(f_prev) and np.isfinite(f_proj):
                lam_a = float(1.0 / (1.0 + f_prev / max(f_proj, self.eps)))
            else:
                lam_a = 0.5
        else:
            # StdMix or single-component fallback
            f_prev = float(ctx.I_minus1_prev) if ctx.I_minus1_prev is not None else 1.0
            alpha_proj = ctx.v_proj / float(np.sum(ctx.v_proj))
            f_proj = 0.0
            for c in range(C):
                Vp = ctx.V_proj[c]
                f_proj += float(alpha_proj[c]) * (float(Vp[ctx.obs_indices[c]]) / float(np.sum(Vp)))
            lam_a = float(1.0 / (1.0 + f_prev / max(f_proj, self.eps))) if f_proj > 0.0 else 0.5

        lam_a = float(np.clip(lam_a, 1e-6, 1.0 - 1e-6))

        # Component forgetting factors lambda_{t;c}
        lam_c = np.empty(C, dtype=np.float64)
        for c in range(C):
            V_old = ctx.V_prev[c]
            V_new = ctx.V_proj[c]
            obs_i = ctx.obs_indices[c]
            sl = ctx.reg_slices[c]

            s_old = float(np.sum(V_old[sl]))
            s_new = float(np.sum(V_new[sl]))
            p_old = float(V_old[obs_i]) / max(s_old, self.eps)
            p_new = float(V_new[obs_i]) / max(s_new, self.eps)

            if p_old > 0.0 and p_new > 0.0 and np.isfinite(p_old) and np.isfinite(p_new):
                lc = 1.0 / (1.0 + p_old / max(p_new, self.eps))
            else:
                lc = 0.5
            lam_c[c] = float(np.clip(lc, 1e-6, 1.0 - 1e-6))

        v_next = lam_a * ctx.v_proj + (1.0 - lam_a) * ctx.v_prev
        V_next = [lam_c[c] * ctx.V_proj[c] + (1.0 - lam_c[c]) * ctx.V_prev[c] for c in range(C)]
        return v_next, V_next, lam_a, lam_c


class StabilizedExponentialForgetting:
    """Stabilized Bayesian exponential forgetting toward uniform prior.

    Applies:
        v_next   = decay * v_proj + (1 - decay) * v_floor
        V_next_c = decay * V_proj_c + (1 - decay) * V_floor_c

    keeping effective memory horizon ~ 1 / (1 - decay) steps while preventing
    statistic collapse in unvisited states.
    """

    def __init__(self, decay: float = 0.99, *, prior_floor: float = 1.0) -> None:
        if not (0.0 < decay <= 1.0):
            raise ValueError(f"decay must be in (0, 1], got {decay}.")
        self.decay = float(decay)
        self.prior_floor = float(prior_floor)

    def apply(self, ctx: ForgettingContext) -> tuple[FloatArray, list[FloatArray], float, FloatArray]:
        d = self.decay
        f = self.prior_floor
        v_next = d * ctx.v_proj + (1.0 - d) * f
        V_next = [d * Vp + (1.0 - d) * f for Vp in ctx.V_proj]
        return v_next, V_next, d, np.full(len(ctx.V_prev), d, dtype=np.float64)
