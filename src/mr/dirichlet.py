"""Numerically stable Dirichlet utilities and O(K) Newton projection solver.

Implements the Kerridge inaccuracy minimization over a single Dirichlet factor
from Kárný & Ruman (IJACSP 2021), Eq. (24):

    v_hat = argmin_{v > 0} [ ln Be(v) - <v - 1, r> ]

whose first-order optimality condition is:

    psi(v_k) - psi(sum(v)) = r_k,  k = 1, ..., K.

The Hessian H(v) = diag(psi_1(v)) - psi_1(sum(v)) * 1 1^T is strictly positive
definite on R_{>0}^K for all K >= 2, allowing an exact O(K) Newton step via
Sherman-Morrison (Minka 2000) without forming any K x K matrix.
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.special import digamma, gammaln, polygamma

FloatArray = NDArray[np.float64]


def log_beta(v: FloatArray) -> float:
    """Compute ln Be(v) = sum(ln Gamma(v_k)) - ln Gamma(sum(v_k)) safely."""
    v = np.asarray(v, dtype=np.float64)
    return float(np.sum(gammaln(v)) - gammaln(np.sum(v)))


def expected_log_dirichlet(v: FloatArray) -> FloatArray:
    """Compute E[ln theta] = psi(v) - psi(sum(v)) for theta ~ Dir(v)."""
    v = np.asarray(v, dtype=np.float64)
    return np.asarray(digamma(v) - digamma(float(np.sum(v))), dtype=np.float64)


def dirichlet_objective(v: FloatArray, target_log_mean: FloatArray) -> float:
    """Evaluate Kerridge inaccuracy (up to constant): ln Be(v) - <v, r>."""
    return log_beta(v) - float(np.dot(v, target_log_mean))


def solve_dirichlet_projection(
    target_log_mean: FloatArray,
    v_init: FloatArray,
    *,
    tol: float = 1e-10,
    max_iter: int = 50,
    min_v: float = 1e-9,
    max_v: float = 1e9,
) -> tuple[FloatArray, bool]:
    """Solve psi(v_k) - psi(sum(v)) = target_log_mean_k via O(K) damped Newton.

    Parameters
    ----------
    target_log_mean : ndarray of shape (K,)
        Target vector r_k = E_{P_tilde}[ln theta_k].
    v_init : ndarray of shape (K,)
        Strictly positive starting point (typically prior statistic + delta).
    tol : float
        Infinity-norm tolerance on the gradient psi(v) - psi(sum(v)) - r.
    max_iter : int
        Maximum Newton iterations.
    min_v, max_v : float
        Positivity / overflow safety bounds.

    Returns
    -------
    v : ndarray of shape (K,)
        Projected Dirichlet concentration vector.
    converged : bool
        True if gradient infinity norm fell below ``tol``.
    """
    r = np.asarray(target_log_mean, dtype=np.float64)
    v = np.clip(np.asarray(v_init, dtype=np.float64), min_v, max_v).copy()
    if v.ndim != 1 or r.shape != v.shape:
        raise ValueError(f"Expected matching 1D arrays, got {v.shape} and {r.shape}.")
    if v.size == 1:
        return v, True

    f_curr = dirichlet_objective(v, r)
    armijo_c = 1e-4

    for _ in range(max_iter):
        v_sum = float(np.sum(v))
        grad = digamma(v) - digamma(v_sum) - r
        grad_norm = float(np.max(np.abs(grad)))
        if grad_norm < tol:
            return v, True

        # Exact Hessian H = diag(q) - z * 1 1^T with q_k = psi_1(v_k), z = psi_1(sum(v))
        q = np.asarray(polygamma(1, v), dtype=np.float64)
        z = float(polygamma(1, v_sum))
        inv_q = 1.0 / q
        denom = (1.0 / z) - float(np.sum(inv_q))

        if denom <= 1e-15 or not np.isfinite(denom):
            # Fallback to diagonal-only scaling if numerically degenerate
            step = grad * inv_q
        else:
            b = float(np.dot(grad, inv_q)) / denom
            step = (grad + b) * inv_q

        # Direction d = -step must be a descent direction
        directional = -float(np.dot(grad, step))
        if directional >= 0.0 or not np.isfinite(directional):
            # Safe steepest-descent fallback
            step = grad * inv_q
            directional = -float(np.dot(grad, step))
            if directional >= 0.0:
                return v, bool(grad_norm < tol * 100.0)

        # Ensure strict positivity before backtracking
        neg_mask = step > 0.0
        if np.any(neg_mask):
            max_alpha = 0.99 * float(np.min((v[neg_mask] - min_v) / step[neg_mask]))
            alpha = min(1.0, max(max_alpha, 0.0))
        else:
            alpha = 1.0

        if alpha <= 0.0:
            v = np.maximum(v, min_v)
            return v, False

        accepted = False
        f_tol = 1e-13 * (1.0 + abs(f_curr))
        for _ls in range(25):
            v_cand = np.clip(v - alpha * step, min_v, max_v)
            f_cand = dirichlet_objective(v_cand, r)
            if np.isfinite(f_cand) and f_cand <= f_curr + armijo_c * alpha * directional + f_tol:
                v = v_cand
                f_curr = f_cand
                accepted = True
                break
            g_cand_norm = float(np.max(np.abs(digamma(v_cand) - digamma(float(np.sum(v_cand))) - r)))
            if g_cand_norm < grad_norm:
                v = v_cand
                f_curr = f_cand
                accepted = True
                break
            alpha *= 0.5

        if not accepted:
            return v, bool(grad_norm < tol * 100.0)

        if float(np.max(np.abs(step) * alpha)) < tol * (1.0 + float(np.max(v))):
            v_sum = float(np.sum(v))
            grad = digamma(v) - digamma(v_sum) - r
            return v, bool(float(np.max(np.abs(grad))) < tol * 100.0)

    v_sum = float(np.sum(v))
    grad = digamma(v) - digamma(v_sum) - r
    return v, bool(float(np.max(np.abs(grad))) < tol * 100.0)
