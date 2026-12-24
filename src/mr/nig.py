"""Normal-Inverse-Gamma (NIG) conjugate factor and 1D online reference marginal.

Implements exact conjugate updates, predictive Student-t densities, natural-moment
Kerridge projections, and the 1D scalar marginal tracker q_{t-1}(x_j) used to form
parameter-free affine-invariant complement factors G_{t;c}(rho_{t;-c}).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np
from numpy.typing import NDArray
from scipy.special import digamma, gammaln, polygamma

FloatArray = NDArray[np.float64]
MarginalFamily = Literal["student_t", "gaussian"]

_LOG_2PI = float(np.log(2.0 * np.pi))


def _spd_inv(mat: FloatArray) -> FloatArray:
    """Invert a symmetric positive-definite matrix via Cholesky factorization."""
    sym = 0.5 * (mat + mat.T)
    L = np.linalg.cholesky(sym)
    inv_L = np.linalg.solve(L, np.eye(sym.shape[0], dtype=np.float64))
    out = inv_L.T @ inv_L
    return 0.5 * (out + out.T)


def _spd_solve(mat: FloatArray, rhs: FloatArray) -> FloatArray:
    """Solve mat @ x = rhs for SPD mat via Cholesky factorization."""
    sym = 0.5 * (mat + mat.T)
    L = np.linalg.cholesky(sym)
    y = np.linalg.solve(L, rhs)
    return np.linalg.solve(L.T, y)


def _student_t_logpdf(y: float, loc: float, scale_sq: float, df: float) -> float:
    """Log-pdf of Student-t(loc, scale_sq, df)."""
    s2 = max(float(scale_sq), 1e-300)
    nu = max(float(df), 1e-6)
    z2 = (float(y) - float(loc)) ** 2 / s2
    return float(
        gammaln(0.5 * (nu + 1.0))
        - gammaln(0.5 * nu)
        - 0.5 * (np.log(nu * np.pi) + np.log(s2))
        - 0.5 * (nu + 1.0) * np.log1p(z2 / nu)
    )


def _gaussian_logpdf(y: float, loc: float, var: float) -> float:
    """Log-pdf of N(loc, var)."""
    v = max(float(var), 1e-300)
    return float(-0.5 * (_LOG_2PI + np.log(v) + ((float(y) - float(loc)) ** 2) / v))


def solve_nu_from_log_gap(
    gap: float,
    *,
    min_nu: float = 2.05,
    max_nu: float = 1e6,
    tol: float = 1e-10,
    max_iter: int = 40,
) -> tuple[float, bool]:
    """Solve ln(x) - psi(x) = gap for x = nu / 2, returning nu = 2x.

    For x > 0, f(x) = ln(x) - psi(x) is strictly positive and strictly
    decreasing with f'(x) = 1/x - psi_1(x) < 0, so the root is unique.
    """
    g = float(gap)
    if not np.isfinite(g) or g <= 0.0:
        return max_nu, False

    x_min = 0.5 * min_nu
    x_max = 0.5 * max_nu

    # Check endpoints first
    f_min = float(np.log(x_min) - digamma(x_min) - g)
    if f_min <= 0.0:
        return min_nu, True
    f_max = float(np.log(x_max) - digamma(x_max) - g)
    if f_max >= 0.0:
        return max_nu, True

    # Good asymptotic initial guess: ln(x) - psi(x) ~ 1 / (2x) for large x
    x = float(np.clip(0.5 / g, x_min, x_max))
    # Maintain strict bracket [lo, hi] where f(lo) > 0 > f(hi)
    lo, hi = x_min, x_max

    for _ in range(max_iter):
        fx = float(np.log(x) - digamma(x) - g)
        if abs(fx) < tol:
            return float(2.0 * x), True
        if fx > 0.0:
            lo = x
        else:
            hi = x

        dfx = float(1.0 / x - polygamma(1, x))
        if dfx < -1e-18 and np.isfinite(dfx):
            x_new = x - fx / dfx
            if lo < x_new < hi:
                x = x_new
            else:
                x = 0.5 * (lo + hi)
        else:
            x = 0.5 * (lo + hi)

        if (hi - lo) < tol * (1.0 + x):
            return float(2.0 * x), True

    return float(2.0 * x), abs(float(np.log(x) - digamma(x) - g)) < tol * 100.0


@dataclass(frozen=True)
class NIGFactor:
    """Normal-Inverse-Gamma posterior for y | psi ~ N(theta^T psi, r).

    Density:
        P(theta, r) propto r^{-(nu + p + 2)/2} exp(-((theta - theta_hat)^T V_psi (theta - theta_hat) + Lambda) / (2r))

    with E[r] = Lambda / (nu - 2) for nu > 2, E[1/r] = nu / Lambda.
    """

    theta: FloatArray  # shape (p,)
    V_psi: FloatArray  # shape (p, p), SPD
    nu: float
    Lambda: float

    @property
    def dim(self) -> int:
        return int(self.theta.size)

    @property
    def expected_r(self) -> float:
        return float(self.Lambda / max(self.nu - 2.0, 1e-6))

    @property
    def expected_inv_r(self) -> float:
        return float(self.nu / max(self.Lambda, 1e-300))

    @property
    def expected_log_r(self) -> float:
        return float(np.log(0.5 * max(self.Lambda, 1e-300)) - digamma(0.5 * self.nu))

    def V_inv(self) -> FloatArray:
        return _spd_inv(self.V_psi)

    def predictive_params(self, psi: FloatArray) -> tuple[float, float, float]:
        """Return (loc, scale_sq, df) for exact Student-t predictive p(y | psi, D)."""
        loc = float(np.dot(self.theta, psi))
        k = _spd_solve(self.V_psi, psi)
        q = max(float(np.dot(psi, k)), 0.0)
        scale_sq = (self.Lambda / max(self.nu, 1e-6)) * (1.0 + q)
        return loc, float(scale_sq), float(self.nu)

    def predictive_logpdf(self, y: float, psi: FloatArray) -> float:
        loc, scale_sq, df = self.predictive_params(psi)
        return _student_t_logpdf(y, loc, scale_sq, df)

    def plugin_gaussian_logpdf(self, y: float, psi: FloatArray) -> float:
        loc = float(np.dot(self.theta, psi))
        return _gaussian_logpdf(y, loc, self.expected_r)

    def conjugate_update(self, y: float, psi: FloatArray) -> NIGFactor:
        """Exact rank-1 conjugate NIG update given (y, psi)."""
        psi_arr = np.asarray(psi, dtype=np.float64)
        k = _spd_solve(self.V_psi, psi_arr)
        q = max(float(np.dot(psi_arr, k)), 0.0)
        denom = 1.0 + q
        err = float(y) - float(np.dot(self.theta, psi_arr))

        V_new = self.V_psi + np.outer(psi_arr, psi_arr)
        V_new = 0.5 * (V_new + V_new.T)
        theta_new = self.theta + (err / denom) * k
        Lambda_new = max(self.Lambda + (err * err) / denom, 1e-12)
        nu_new = self.nu + 1.0
        return NIGFactor(theta=theta_new, V_psi=V_new, nu=nu_new, Lambda=Lambda_new)

    @staticmethod
    def project_from_moments(
        s1: float,
        s2: float,
        m1: FloatArray,
        M2: FloatArray,
        *,
        min_nu: float = 2.05,
        max_nu: float = 1e6,
        min_eig: float = 1e-10,
    ) -> tuple[NIGFactor | None, bool]:
        """Project natural moments (s1=E[ln r], s2=E[1/r], m1=E[theta/r], M2=E[theta theta^T/r]).

        Returns ``(None, False)`` if moments violate positivity or SPD constraints
        (signaling the caller to damp the Taylor gradient terms).
        """
        if not (np.isfinite(s1) and np.isfinite(s2) and s2 > 1e-12):
            return None, False
        if not (np.all(np.isfinite(m1)) and np.all(np.isfinite(M2))):
            return None, False

        gap = float(s1 + np.log(s2))
        if not np.isfinite(gap) or gap <= 1e-12:
            return None, False

        theta_new = m1 / s2
        V_inv_new = M2 - s2 * np.outer(theta_new, theta_new)
        V_inv_new = 0.5 * (V_inv_new + V_inv_new.T)

        try:
            eigvals = np.linalg.eigvalsh(V_inv_new)
        except np.linalg.LinAlgError:
            return None, False
        if float(eigvals[0]) <= min_eig:
            return None, False

        try:
            V_new = _spd_inv(V_inv_new)
        except np.linalg.LinAlgError:
            return None, False

        nu_new, ok = solve_nu_from_log_gap(gap, min_nu=min_nu, max_nu=max_nu)
        Lambda_new = max(float(nu_new / s2), 1e-12)
        if not (np.isfinite(nu_new) and np.isfinite(Lambda_new)):
            return None, False

        return NIGFactor(theta=theta_new, V_psi=V_new, nu=nu_new, Lambda=Lambda_new), ok


class OnlineScalarMarginal:
    """Strictly causal 1D NIG marginal tracker q_{t-1}(x) for complement factors.

    Maintains 4 sufficient statistics (n, nu, mu, Lambda). On the very first
    observation (when ``anchor_on_first=True`` and ``n_obs == 0``), it anchors
    ``mu`` to the first seen value to prevent huge z-scores on shifted scales.
    """

    def __init__(
        self,
        *,
        init_nu: float = 4.0,
        init_n: float = 1e-2,
        init_scale: float = 1.0,
        init_mu: float = 0.0,
        anchor_on_first: bool = True,
    ) -> None:
        self.nu: float = float(init_nu)
        self.n: float = float(init_n)
        self.mu: float = float(init_mu)
        self.Lambda: float = float(max(init_nu - 2.0, 1.0) * (init_scale**2))
        self.anchor_on_first: bool = bool(anchor_on_first)
        self.obs_count: int = 0

    def log_pdf(self, x: float, *, family: MarginalFamily = "gaussian") -> float:
        """Evaluate predictive log q_{t-1}(x) strictly before updating with x."""
        if family == "student_t":
            scale_sq = (self.Lambda / max(self.nu, 1e-6)) * (1.0 + 1.0 / max(self.n, 1e-12))
            return _student_t_logpdf(x, self.mu, scale_sq, self.nu)
        # Variance-matched predictive Gaussian (uses finite E[r] * (1 + 1/n))
        var_pred = (self.Lambda / max(self.nu - 2.0, 1e-6)) * (1.0 + 1.0 / max(self.n, 1e-12))
        return _gaussian_logpdf(x, self.mu, var_pred)

    def update(self, x: float) -> None:
        """Exact conjugate 1D NIG update."""
        xv = float(x)
        if self.obs_count == 0 and self.anchor_on_first:
            self.mu = xv
            self.n = 1.0
            self.nu = max(self.nu, 4.0)
            self.obs_count = 1
            return

        diff = xv - self.mu
        n_new = self.n + 1.0
        mu_new = self.mu + diff / n_new
        Lambda_new = max(self.Lambda + (self.n / n_new) * (diff * diff), 1e-12)
        nu_new = self.nu + 1.0

        self.n = n_new
        self.mu = mu_new
        self.Lambda = Lambda_new
        self.nu = nu_new
        self.obs_count += 1
