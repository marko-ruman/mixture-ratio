"""Statistical helpers: NLL, bootstrap 95% CIs, paired Wilcoxon/sign tests."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.stats import wilcoxon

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
