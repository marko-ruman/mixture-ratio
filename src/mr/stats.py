"""Statistical helpers: NLL, bootstrap 95% CIs, paired Wilcoxon, DM-HAC, block bootstrap, Holm-Bonferroni."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import norm, wilcoxon

FloatArray = NDArray[np.float64]


def prequential_nll(preds: FloatArray, y: NDArray[np.int_], *, eps: float = 1e-12) -> FloatArray:
    """Return per-step negative log-likelihood -ln P(y_t | rho_t, D^{t-1})."""
    idx = np.arange(len(y))
    p_y = np.clip(preds[idx, np.asarray(y, dtype=np.int64)], eps, 1.0)
    return -np.log(p_y)


def bootstrap_ci(
    values: FloatArray,
    *,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Return (mean, ci_low, ci_high) via nonparametric bootstrap."""
    arr = np.asarray(values, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if arr.size < 2:
        return mean_val, mean_val, mean_val
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, arr.size, size=(n_boot, arr.size))
    boot_means = np.mean(arr[idx], axis=1)
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_val, lo, hi


def block_bootstrap_ci(
    values: FloatArray,
    *,
    block_len: int | None = None,
    n_boot: int = 2000,
    alpha: float = 0.05,
    seed: int = 0,
) -> tuple[float, float, float]:
    """Circular moving-block bootstrap CI for autocorrelated time-series loss diffs."""
    arr = np.asarray(values, dtype=np.float64)
    T = arr.size
    mean_val = float(np.mean(arr))
    if T < 4:
        return mean_val, mean_val, mean_val
    bl = max(5, int(round(T ** (1.0 / 3.0)))) if block_len is None else max(1, int(block_len))
    bl = min(bl, T)
    n_blocks = int(np.ceil(T / bl))
    rng = np.random.default_rng(seed)

    # Vectorized circular block indexing via double-tiled array
    tiled = np.concatenate([arr, arr[:bl]])
    offsets = np.arange(bl)[np.newaxis, :]
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        starts = rng.integers(0, T, size=n_blocks)[:, np.newaxis]
        sample = tiled[starts + offsets].reshape(-1)[:T]
        boot_means[b] = float(np.mean(sample))
    lo = float(np.quantile(boot_means, alpha / 2.0))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2.0))
    return mean_val, lo, hi


def diebold_mariano_test(
    loss_a: FloatArray,
    loss_b: FloatArray,
    *,
    max_lag: int | None = None,
) -> dict[str, float]:
    """Two-sided Diebold-Mariano test with Newey-West HAC (Bartlett) variance.

    Tests H0: E[loss_a - loss_b] = 0 on a single chronological stream where
    per-step loss differences d_t = loss_a[t] - loss_b[t] are autocorrelated.
    Negative ``mean_diff`` / ``dm_stat`` favors ``loss_a``.
    """
    d = np.asarray(loss_a, dtype=np.float64) - np.asarray(loss_b, dtype=np.float64)
    T = d.size
    mean_d = float(np.mean(d))
    if T < 4:
        return {"mean_diff": mean_d, "dm_stat": 0.0, "p_value": 1.0, "nw_lag": 0, "se_hac": 0.0}
    dc = d - mean_d
    gamma_0 = float(np.dot(dc, dc) / T)
    if gamma_0 <= 1e-18:
        return {"mean_diff": mean_d, "dm_stat": 0.0, "p_value": 1.0, "nw_lag": 0, "se_hac": 0.0}

    L = int(np.floor(T ** (1.0 / 3.0))) if max_lag is None else max(0, int(max_lag))
    L = min(L, T - 1)
    omega = gamma_0
    for k in range(1, L + 1):
        weight = 1.0 - k / float(L + 1)
        gamma_k = float(np.dot(dc[k:], dc[:-k]) / T)
        omega += 2.0 * weight * gamma_k

    omega = max(omega, gamma_0 * 1e-6, 1e-18)
    se_hac = float(np.sqrt(omega / T))
    dm_stat = mean_d / se_hac
    p_val = float(2.0 * norm.sf(abs(dm_stat)))
    return {
        "mean_diff": mean_d,
        "dm_stat": float(dm_stat),
        "p_value": p_val,
        "nw_lag": int(L),
        "se_hac": se_hac,
    }


def holm_bonferroni(p_values: Sequence[float]) -> list[float]:
    """Holm-Bonferroni step-down adjusted p-values in the original order."""
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(np.asarray(p_values, dtype=np.float64))
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for rank, idx in enumerate(order):
        val = float(p_values[int(idx)]) * float(m - rank)
        running_max = max(running_max, val)
        adj_sorted[rank] = min(1.0, running_max)
    adj = np.empty(m, dtype=np.float64)
    for rank, idx in enumerate(order):
        adj[int(idx)] = adj_sorted[rank]
    return [float(x) for x in adj]


def paired_test(a: FloatArray, b: FloatArray) -> dict[str, float]:
    """Compare delta = a - b (negative favors `a` for NLL/KL)."""
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    mean_d, lo, hi = bootstrap_ci(diff)
    median_d = float(np.median(diff))
    if np.allclose(diff, 0.0):
        pval = 1.0
    else:
        try:
            pval = float(wilcoxon(diff).pvalue)
        except ValueError:
            pval = 1.0
    return {
        "mean_diff": mean_d,
        "ci_low": lo,
        "ci_high": hi,
        "median_diff": median_d,
        "wilcoxon_p": pval,
        "win_rate_a": float(np.mean(diff < 0.0)),
    }
