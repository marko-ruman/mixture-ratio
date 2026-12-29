"""Reviewer-requested continuous baseline model families.

Implements the exact baseline classes cited in the PhD opponent reviews:
  - ``OnlineGenerativeMoE``: Generative Mixture of Experts (Xu, Jordan & Hinton 1994),
    Cluster-Weighted Model (Gershenfeld et al. 1999), and GMAR (Kalliovirta et al. 2015)
    trained in strict single-pass online mode via Online EM (Cappé & Moulines 2009).
  - ``BatchGenerativeMoE``: Same joint model trained offline via multi-restart Batch EM.
  - ``OnlineGaussianPC``: 2-layer Continuous Probabilistic Circuit / Gaussian SPN
    (Choi et al. 2020) with exact tractable marginalization and Online EM updates.
  - ``ConditionalNormalizingFlow``: Conditional Mixture-of-Logistics pushforward flow
    (Papamakarios et al. 2021 / Uria et al. 2016) with exact analytic log-Jacobian,
    supporting both strict single-pass online and offline multi-epoch Adam training.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.special import logsumexp

from .gaussian_mr import FloatArray, _logsumexp, _normalize_connections_cont, _softmax

_LOG_2PI = float(np.log(2.0 * np.pi))


def _mvn_logpdf_chol(x: FloatArray, mean: FloatArray, cov: FloatArray) -> float:
    """Evaluate log N(x | mean, cov) via Cholesky factorization."""
    d = x.size
    sym = 0.5 * (cov + cov.T)
    L = np.linalg.cholesky(sym)
    diff = x - mean
    z = np.linalg.solve(L, diff)
    log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
    return float(-0.5 * (d * _LOG_2PI + log_det + float(np.dot(z, z))))


def _normal_logpdf(y: float, mean: float, var: float) -> float:
    v = max(float(var), 1e-12)
    return float(-0.5 * (_LOG_2PI + math.log(v) + ((float(y) - float(mean)) ** 2) / v))


def _softmax_1d(vals: FloatArray) -> FloatArray:
    m = float(np.max(vals))
    e = np.exp(vals - m)
    return e / max(float(np.sum(e)), 1e-300)


# ---------------------------------------------------------------------------
# 1. Generative MoE / CWM / GMAR (Online EM)
# ---------------------------------------------------------------------------


class OnlineGenerativeMoE:
    """Generative Mixture of Experts / CWM / GMAR via strictly causal Online EM.

    Joint density:
        p(y, x) = sum_{c=1}^C alpha_c * N(x | mu_c, Sigma_c) * N(y | beta_c^T [1, x], sigma_c^2)
    Conditioning on x produces exact generative gating:
        w_c(x) propto alpha_c * N(x | mu_c, Sigma_c),
        p(y | x) = sum_{c=1}^C w_c(x) * N(y | beta_c^T [1, x], sigma_c^2).

    Note: ``connections`` is accepted for API symmetry with MR/MoE; each expert
    can optionally restrict its regressor subset (default: full regressor vector).
    """

    def __init__(
        self,
        n_regressors: int,
        n_components: int = 2,
        *,
        t0: float = 20.0,
        gamma: float = 0.65,
        ridge: float = 1e-3,
        min_var: float = 1e-4,
        prior_weight: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.n_regressors = int(n_regressors)
        self.n_components = int(n_components)
        self.t0 = float(t0)
        self.gamma = float(gamma)
        self.ridge = float(ridge)
        self.min_var = float(min_var)
        self.prior_weight = float(prior_weight)
        self.seed = int(seed)

        d = self.n_regressors
        p = 1 + d
        C = self.n_components
        rng = np.random.default_rng(seed)

        # Current M-step parameters
        self.alpha = np.full(C, 1.0 / C, dtype=np.float64)
        self.mu = rng.normal(0.0, 0.5, size=(C, d))
        self.cov = np.array([np.eye(d, dtype=np.float64) for _ in range(C)], dtype=np.float64)
        self.beta = rng.normal(0.0, 0.05, size=(C, p))
        self.sigma2 = np.ones(C, dtype=np.float64)

        # Running Online-EM sufficient statistics initialized to weak priors
        w0 = self.prior_weight
        self.s0 = np.full(C, w0, dtype=np.float64)
        self.sx = w0 * self.mu.copy()
        self.sxx = np.array([w0 * (np.eye(d) + np.outer(self.mu[c], self.mu[c])) for c in range(C)])
        # Augmented regressor phi = [1, x] stats for linear expert y | phi
        self.s_pp = np.array([w0 * np.eye(p, dtype=np.float64) for _ in range(C)])
        self.s_py = np.zeros((C, p), dtype=np.float64)
        self.s_yy = np.full(C, w0, dtype=np.float64)
        self.step_count = 0

    @property
    def n_parameters(self) -> int:
        d = self.n_regressors
        C = self.n_components
        # alpha (C-1) + per component: mu (d) + sym cov (d(d+1)/2) + beta (d+1) + sigma2 (1)
        return (C - 1) + C * (d + (d * (d + 1)) // 2 + (d + 1) + 1)

    def _m_step(self) -> None:
        d = self.n_regressors
        p = 1 + d
        C = self.n_components
        eye_d = self.ridge * np.eye(d, dtype=np.float64)
        eye_p = self.ridge * np.eye(p, dtype=np.float64)

        s0_safe = np.maximum(self.s0, 1e-8)
        self.alpha = s0_safe / float(np.sum(s0_safe))
        for c in range(C):
            inv_s0 = 1.0 / s0_safe[c]
            mu_c = self.sx[c] * inv_s0
            cov_c = self.sxx[c] * inv_s0 - np.outer(mu_c, mu_c)
            cov_c = 0.5 * (cov_c + cov_c.T) + eye_d
            # Ensure strict SPD
            eigvals = np.linalg.eigvalsh(cov_c)
            if float(eigvals[0]) < self.min_var:
                cov_c += (self.min_var - float(eigvals[0]) + self.ridge) * np.eye(d)
            self.mu[c] = mu_c
            self.cov[c] = cov_c

            # Ridge linear regression for expert y | [1, x]
            A = 0.5 * (self.s_pp[c] + self.s_pp[c].T) * inv_s0 + eye_p
            b = self.s_py[c] * inv_s0
            beta_c = np.linalg.solve(A, b)
            self.beta[c] = beta_c

            # Residual variance from sufficient statistics
            var_c = (
                self.s_yy[c] * inv_s0
                - 2.0 * float(np.dot(beta_c, b))
                + float(beta_c @ (self.s_pp[c] * inv_s0) @ beta_c)
            )
            self.sigma2[c] = max(float(var_c), self.min_var)

    def _component_terms(self, x: FloatArray, y: float | None = None) -> tuple[FloatArray, FloatArray, FloatArray]:
        C = self.n_components
        phi = np.empty(1 + self.n_regressors, dtype=np.float64)
        phi[0] = 1.0
        phi[1:] = x
        log_wx = np.empty(C, dtype=np.float64)
        means = np.empty(C, dtype=np.float64)
        log_py = np.zeros(C, dtype=np.float64)
        for c in range(C):
            log_wx[c] = math.log(max(float(self.alpha[c]), 1e-300)) + _mvn_logpdf_chol(
                x, self.mu[c], self.cov[c]
            )
            m_c = float(np.dot(self.beta[c], phi))
            means[c] = m_c
            if y is not None:
                log_py[c] = _normal_logpdf(y, m_c, float(self.sigma2[c]))
        return log_wx, means, log_py

    def predict_logpdf_and_mean(self, reg: Sequence[float] | FloatArray, obs: float) -> tuple[float, float]:
        x = np.asarray(reg, dtype=np.float64)
        log_wx, means, log_py = self._component_terms(x, float(obs))
        w = _softmax_1d(log_wx)
        pred_mean = float(np.dot(w, means))
        log_w = log_wx - _logsumexp(log_wx)
        lp = _logsumexp(log_w + log_py)
        return float(lp), pred_mean

    def update(self, reg: Sequence[float] | FloatArray, obs: float) -> tuple[float, float]:
        x = np.asarray(reg, dtype=np.float64)
        y = float(obs)
        log_wx, means, log_py = self._component_terms(x, y)
        w = _softmax_1d(log_wx)
        pred_mean = float(np.dot(w, means))
        log_w = log_wx - _logsumexp(log_wx)
        log_joint = log_w + log_py
        lp = _logsumexp(log_joint)
        resp = _softmax_1d(log_joint)

        self.step_count += 1
        eta = (self.step_count + self.t0) ** (-self.gamma)
        one_m = 1.0 - eta

        phi = np.empty(1 + self.n_regressors, dtype=np.float64)
        phi[0] = 1.0
        phi[1:] = x
        xx = np.outer(x, x)
        pp = np.outer(phi, phi)

        # Sufficient-statistic stochastic approximation (scales smoothly like N_eff ~ 1/eta)
        # Keep effective sample size scale consistent across s0, sx, sxx, s_pp, s_py, s_yy
        for c in range(self.n_components):
            r_c = float(resp[c])
            self.s0[c] = one_m * self.s0[c] + eta * r_c
            self.sx[c] = one_m * self.sx[c] + eta * r_c * x
            self.sxx[c] = one_m * self.sxx[c] + eta * r_c * xx
            self.s_pp[c] = one_m * self.s_pp[c] + eta * r_c * pp
            self.s_py[c] = one_m * self.s_py[c] + eta * r_c * y * phi
            self.s_yy[c] = one_m * self.s_yy[c] + eta * r_c * (y * y)

        self._m_step()
        return float(lp), pred_mean

    def prequential_fit_predict(
        self, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[FloatArray, FloatArray]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        T = len(y_arr)
        nll = np.empty(T, dtype=np.float64)
        means = np.empty(T, dtype=np.float64)
        for t in range(T):
            lp, mu = self.update(X_arr[t], float(y_arr[t]))
            nll[t] = -lp
            means[t] = mu
        return nll, means


# ---------------------------------------------------------------------------
# 2. Generative MoE / CWM / GMAR (Offline Batch EM)
# ---------------------------------------------------------------------------


class BatchGenerativeMoE:
    """Offline multi-restart Batch EM for Generative MoE / CWM / GMAR."""

    def __init__(
        self,
        n_regressors: int,
        n_components: int = 2,
        *,
        n_init: int = 5,
        max_iter: int = 60,
        tol: float = 1e-5,
        ridge: float = 1e-3,
        min_var: float = 1e-4,
        seed: int = 0,
    ) -> None:
        self.n_regressors = int(n_regressors)
        self.n_components = int(n_components)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.tol = float(tol)
        self.ridge = float(ridge)
        self.min_var = float(min_var)
        self.seed = int(seed)

        self.alpha: FloatArray = np.full(self.n_components, 1.0 / self.n_components)
        self.mu: FloatArray = np.zeros((self.n_components, self.n_regressors))
        self.cov: FloatArray = np.array([np.eye(self.n_regressors) for _ in range(self.n_components)])
        self.beta: FloatArray = np.zeros((self.n_components, 1 + self.n_regressors))
        self.sigma2: FloatArray = np.ones(self.n_components)

    @property
    def n_parameters(self) -> int:
        d = self.n_regressors
        C = self.n_components
        return (C - 1) + C * (d + (d * (d + 1)) // 2 + (d + 1) + 1)

    def _log_comp_mats(
        self,
        X: FloatArray,
        y: FloatArray,
        alpha: FloatArray,
        mu: FloatArray,
        cov: FloatArray,
        beta: FloatArray,
        sigma2: FloatArray,
    ) -> tuple[FloatArray, FloatArray, FloatArray]:
        N, d = X.shape
        C = self.n_components
        Phi = np.hstack([np.ones((N, 1), dtype=np.float64), X])
        log_wx = np.empty((N, C), dtype=np.float64)
        log_py = np.empty((N, C), dtype=np.float64)
        means = np.empty((N, C), dtype=np.float64)
        for c in range(C):
            sym = 0.5 * (cov[c] + cov[c].T)
            L = np.linalg.cholesky(sym)
            diff = (X - mu[c]).T  # (d, N)
            z = np.linalg.solve(L, diff)
            log_det = 2.0 * float(np.sum(np.log(np.diag(L))))
            log_px_c = -0.5 * (d * _LOG_2PI + log_det + np.sum(z * z, axis=0))
            log_wx[:, c] = math.log(max(float(alpha[c]), 1e-300)) + log_px_c

            m_c = Phi @ beta[c]
            means[:, c] = m_c
            v_c = max(float(sigma2[c]), self.min_var)
            log_py[:, c] = -0.5 * (_LOG_2PI + math.log(v_c) + ((y - m_c) ** 2) / v_c)
        return log_wx, log_py, means

    def fit(self, X: NDArray[np.float64], y: NDArray[np.float64]) -> BatchGenerativeMoE:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        N, d = X_arr.shape
        p = 1 + d
        C = self.n_components
        Phi = np.hstack([np.ones((N, 1), dtype=np.float64), X_arr])
        eye_d = self.ridge * np.eye(d, dtype=np.float64)
        eye_p = self.ridge * np.eye(p, dtype=np.float64)
        rng = np.random.default_rng(self.seed)

        best_ll = -np.inf
        best_params = None

        for _init in range(self.n_init):
            idx = rng.choice(N, size=min(C, N), replace=N < C)
            alpha = np.full(C, 1.0 / C, dtype=np.float64)
            mu = X_arr[idx].copy() + rng.normal(0.0, 0.05, size=(C, d))
            base_cov = np.cov(X_arr, rowvar=False) if d > 1 else np.array([[float(np.var(X_arr))]])
            base_cov = np.atleast_2d(base_cov) + eye_d
            cov = np.array([base_cov.copy() for _ in range(C)], dtype=np.float64)
            beta = rng.normal(0.0, 0.05, size=(C, p))
            sigma2 = np.full(C, max(float(np.var(y_arr)), self.min_var), dtype=np.float64)

            prev_ll = -np.inf
            for _it in range(self.max_iter):
                log_wx, log_py, _ = self._log_comp_mats(X_arr, y_arr, alpha, mu, cov, beta, sigma2)
                log_joint = log_wx + log_py
                lse = logsumexp(log_joint, axis=1)
                ll = float(np.mean(lse))
                resp = np.exp(log_joint - lse[:, None])

                # M-step
                nk = np.maximum(np.sum(resp, axis=0), 1e-6)
                alpha = nk / float(np.sum(nk))
                for c in range(C):
                    r_c = resp[:, c]
                    inv_n = 1.0 / nk[c]
                    mu_c = (r_c @ X_arr) * inv_n
                    dx = X_arr - mu_c
                    cov_c = ((dx * r_c[:, None]).T @ dx) * inv_n + eye_d
                    cov_c = 0.5 * (cov_c + cov_c.T)
                    eigvals = np.linalg.eigvalsh(cov_c)
                    if float(eigvals[0]) < self.min_var:
                        cov_c += (self.min_var - float(eigvals[0]) + self.ridge) * np.eye(d)
                    mu[c] = mu_c
                    cov[c] = cov_c

                    w_Phi = Phi * r_c[:, None]
                    A = (w_Phi.T @ Phi) * inv_n + eye_p
                    b = (w_Phi.T @ y_arr) * inv_n
                    beta_c = np.linalg.solve(A, b)
                    beta[c] = beta_c
                    res = y_arr - Phi @ beta_c
                    sigma2[c] = max(float(np.dot(r_c, res * res) * inv_n), self.min_var)

                if abs(ll - prev_ll) < self.tol:
                    break
                prev_ll = ll

            if prev_ll > best_ll:
                best_ll = prev_ll
                best_params = (alpha, mu, cov, beta, sigma2)

        assert best_params is not None
        self.alpha, self.mu, self.cov, self.beta, self.sigma2 = best_params
        return self

    def eval_nll_and_means(
        self, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[FloatArray, FloatArray]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        log_wx, log_py, means = self._log_comp_mats(
            X_arr, y_arr, self.alpha, self.mu, self.cov, self.beta, self.sigma2
        )
        lse_x = logsumexp(log_wx, axis=1, keepdims=True)
        log_w = log_wx - lse_x
        w = np.exp(log_w)
        pred_means = np.sum(w * means, axis=1)
        nll = -logsumexp(log_w + log_py, axis=1)
        return nll, pred_means


class WindowedGenerativeMoE:
    """Strictly causal rolling-window multi-pass EM for Generative MoE / CWM / GMAR.

    Maintains a FIFO buffer of the last ``window_size`` observations (O(W) memory)
    and refits ``BatchGenerativeMoE`` every ``refit_every`` steps (strictly before
    predicting subsequent observations). Before ``warmup_min`` samples arrive,
    delegates causally to an internal ``OnlineGenerativeMoE``.
    """

    def __init__(
        self,
        n_regressors: int,
        n_components: int = 2,
        *,
        window_size: int = 500,
        refit_every: int = 500,
        n_init: int = 3,
        max_iter: int = 40,
        ridge: float = 1e-3,
        min_var: float = 1e-4,
        seed: int = 0,
    ) -> None:
        self.n_regressors = int(n_regressors)
        self.n_components = int(n_components)
        self.window_size = int(window_size)
        self.refit_every = int(refit_every)
        self.n_init = int(n_init)
        self.max_iter = int(max_iter)
        self.ridge = float(ridge)
        self.min_var = float(min_var)
        self.seed = int(seed)
        self.warmup_min = max(40, 10 * self.n_components)

        self._fallback = OnlineGenerativeMoE(
            n_regressors=self.n_regressors,
            n_components=self.n_components,
            ridge=self.ridge,
            min_var=self.min_var,
            seed=self.seed,
        )
        self._batch: BatchGenerativeMoE | None = None
        self._refit_count = 0

    @property
    def n_parameters(self) -> int:
        return self._fallback.n_parameters

    def prequential_fit_predict(
        self, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[FloatArray, FloatArray]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        T = len(y_arr)
        nll = np.empty(T, dtype=np.float64)
        means = np.empty(T, dtype=np.float64)

        for t in range(T):
            # Predict strictly causally using model fit only on observations < t
            if self._batch is None:
                lp, mu = self._fallback.update(X_arr[t], float(y_arr[t]))
                nll[t] = -lp
                means[t] = mu
            else:
                nll_t, mu_t = self._batch.eval_nll_and_means(X_arr[t : t + 1], y_arr[t : t + 1])
                nll[t] = float(nll_t[0])
                means[t] = float(mu_t[0])

            seen = t + 1
            if seen == self.warmup_min or (seen > self.warmup_min and seen % self.refit_every == 0):
                lo = max(0, seen - self.window_size)
                bm = BatchGenerativeMoE(
                    n_regressors=self.n_regressors,
                    n_components=self.n_components,
                    n_init=self.n_init,
                    max_iter=self.max_iter,
                    ridge=self.ridge,
                    min_var=self.min_var,
                    seed=self.seed + self._refit_count,
                )
                bm.fit(X_arr[lo:seen], y_arr[lo:seen])
                self._batch = bm
                self._refit_count += 1
        return nll, means


# ---------------------------------------------------------------------------
# 3. Continuous Probabilistic Circuit / Gaussian SPN (Choi et al. 2020)
# ---------------------------------------------------------------------------


class OnlineGaussianPC:
    """2-layer Gaussian Sum-Product Network (Probabilistic Circuit) via Online EM.

    Joint density over (y, x_1, ..., x_d):
        p(y, x) = sum_{k=1}^K pi_k * N(y | mu_{k,y}, var_{k,y}) * prod_{j=1}^d N(x_j | mu_{k,j}, var_{k,j}).
    Exact marginalization over y yields:
        p(y | x) = sum_{k=1}^K w_k(x) * N(y | mu_{k,y}, var_{k,y}),
        w_k(x) propto pi_k * prod_{j=1}^d N(x_j | mu_{k,j}, var_{k,j}).
    """

    def __init__(
        self,
        n_regressors: int,
        n_components: int = 4,
        *,
        t0: float = 20.0,
        gamma: float = 0.65,
        min_var: float = 1e-3,
        prior_weight: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.n_regressors = int(n_regressors)
        self.n_components = int(n_components)
        self.t0 = float(t0)
        self.gamma = float(gamma)
        self.min_var = float(min_var)
        self.prior_weight = float(prior_weight)

        n_vars = 1 + self.n_regressors  # index 0 is y, 1..d are x
        K = self.n_components
        rng = np.random.default_rng(seed)
        self.pi = np.full(K, 1.0 / K, dtype=np.float64)
        self.mu = rng.normal(0.0, 0.5, size=(K, n_vars))
        self.var = np.ones((K, n_vars), dtype=np.float64)

        w0 = self.prior_weight
        self.s0 = np.full(K, w0, dtype=np.float64)
        self.s1 = w0 * self.mu.copy()
        self.s2 = w0 * (1.0 + self.mu * self.mu)
        self.step_count = 0

    @property
    def n_parameters(self) -> int:
        # (K - 1) sum weights + K * (1 + d) * 2 (1D Gaussian mean & var)
        return (self.n_components - 1) + 2 * self.n_components * (1 + self.n_regressors)

    def _m_step(self) -> None:
        s0_safe = np.maximum(self.s0, 1e-8)
        self.pi = s0_safe / float(np.sum(s0_safe))
        self.mu = self.s1 / s0_safe[:, None]
        raw_var = self.s2 / s0_safe[:, None] - self.mu * self.mu
        self.var = np.maximum(raw_var, self.min_var)

    def _eval_terms(self, x: FloatArray, y: float) -> tuple[FloatArray, FloatArray]:
        # log_wx[k] = log pi_k + sum_j log N(x_j | mu_{k,j+1}, var_{k,j+1})
        var_x = self.var[:, 1:]
        mu_x = self.mu[:, 1:]
        log_px = -0.5 * np.sum(
            _LOG_2PI + np.log(var_x) + ((x[None, :] - mu_x) ** 2) / var_x,
            axis=1,
        )
        log_wx = np.log(np.maximum(self.pi, 1e-300)) + log_px
        var_y = self.var[:, 0]
        mu_y = self.mu[:, 0]
        log_py = -0.5 * (_LOG_2PI + np.log(var_y) + ((y - mu_y) ** 2) / var_y)
        return log_wx, log_py

    def predict_logpdf_and_mean(self, reg: Sequence[float] | FloatArray, obs: float) -> tuple[float, float]:
        x = np.asarray(reg, dtype=np.float64)
        log_wx, log_py = self._eval_terms(x, float(obs))
        w = _softmax_1d(log_wx)
        pred_mean = float(np.dot(w, self.mu[:, 0]))
        log_w = log_wx - _logsumexp(log_wx)
        return float(_logsumexp(log_w + log_py)), pred_mean

    def update(self, reg: Sequence[float] | FloatArray, obs: float) -> tuple[float, float]:
        x = np.asarray(reg, dtype=np.float64)
        y = float(obs)
        log_wx, log_py = self._eval_terms(x, y)
        w = _softmax_1d(log_wx)
        pred_mean = float(np.dot(w, self.mu[:, 0]))
        log_w = log_wx - _logsumexp(log_wx)
        log_joint = log_w + log_py
        lp = _logsumexp(log_joint)
        resp = _softmax_1d(log_joint)

        self.step_count += 1
        eta = (self.step_count + self.t0) ** (-self.gamma)
        one_m = 1.0 - eta

        z = np.empty(1 + self.n_regressors, dtype=np.float64)
        z[0] = y
        z[1:] = x
        self.s0 = one_m * self.s0 + eta * resp
        self.s1 = one_m * self.s1 + eta * (resp[:, None] * z[None, :])
        self.s2 = one_m * self.s2 + eta * (resp[:, None] * (z * z)[None, :])
        self._m_step()
        return float(lp), pred_mean

    def prequential_fit_predict(
        self, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[FloatArray, FloatArray]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        T = len(y_arr)
        nll = np.empty(T, dtype=np.float64)
        means = np.empty(T, dtype=np.float64)
        for t in range(T):
            lp, mu = self.update(X_arr[t], float(y_arr[t]))
            nll[t] = -lp
            means[t] = mu
        return nll, means


# ---------------------------------------------------------------------------
# 4. Conditional Normalizing Flow (Mixture-of-Logistics Pushforward, PyTorch)
# ---------------------------------------------------------------------------


class ConditionalNormalizingFlow:
    """Conditional Mixture-of-Logistics Flow (Papamakarios et al. 2021 / Uria et al. 2016).

    Conditioner MLP maps x -> base affine (a(x), log s(x)) and M monotone logistic
    components (w_m(x), alpha_m(x) > 0, beta_m(x)), defining the smooth strictly
    increasing CDF map:
        u = (y - a(x)) / s(x),    F(y | x) = sum_m w_m(x) * sigmoid(alpha_m(x) * u + beta_m(x))
    with exact analytic conditional log-density (log-Jacobian):
        log p(y | x) = logsumexp_m(log w_m + log alpha_m + log sigmoid(eta_m) + log(1 - sigmoid(eta_m)))
                       - log s(x),    eta_m = alpha_m * u + beta_m.

    Supports both strict single-pass online Adam and offline multi-epoch Adam on CPU.
    """

    def __init__(
        self,
        n_regressors: int,
        *,
        hidden: int = 32,
        n_mix: int = 8,
        lr: float = 0.01,
        weight_decay: float = 1e-4,
        grad_clip: float = 5.0,
        seed: int = 0,
    ) -> None:
        import torch
        import torch.nn as nn

        torch.set_num_threads(1)
        torch.manual_seed(int(seed))

        self._torch = torch
        self.n_regressors = int(n_regressors)
        self.hidden = int(hidden)
        self.n_mix = int(n_mix)
        self.lr = float(lr)
        self.weight_decay = float(weight_decay)
        self.grad_clip = float(grad_clip)
        self.seed = int(seed)

        out_dim = 2 + 3 * self.n_mix  # [a, log_s, w_logits(M), alpha_raw(M), beta(M)]
        net = nn.Sequential(
            nn.Linear(self.n_regressors, self.hidden),
            nn.Tanh(),
            nn.Linear(self.hidden, self.hidden),
            nn.Tanh(),
            nn.Linear(self.hidden, out_dim),
        )
        # Initialize output layer gently so initial density is broad & smooth
        with torch.no_grad():
            net[-1].weight.mul_(0.1)
            net[-1].bias.zero_()
            # Spread initial shifts beta_m across [-2, 2]
            net[-1].bias[2 + 2 * self.n_mix :] = torch.linspace(-2.0, 2.0, self.n_mix)
        self._net = net
        self._opt = torch.optim.Adam(self._net.parameters(), lr=self.lr, weight_decay=self.weight_decay)

    @property
    def n_parameters(self) -> int:
        return sum(int(p.numel()) for p in self._net.parameters())

    def _log_prob_tensor(self, X_t, y_t):
        torch = self._torch
        F = torch.nn.functional
        M = self.n_mix
        out = self._net(X_t)  # (B, 2 + 3M)
        a = out[:, 0]
        log_s = torch.clamp(out[:, 1], -4.0, 4.0)
        s = torch.exp(log_s)

        w_logits = out[:, 2 : 2 + M]
        alpha_raw = out[:, 2 + M : 2 + 2 * M]
        beta = out[:, 2 + 2 * M :]

        log_w = F.log_softmax(w_logits, dim=-1)
        alpha = torch.clamp(F.softplus(alpha_raw) + 0.1, min=0.1, max=20.0)
        u = (y_t - a) / s  # (B,)
        eta = alpha * u[:, None] + beta  # (B, M)
        # Numerically exact log(sigmoid(eta) * (1 - sigmoid(eta))) = -softplus(eta) - softplus(-eta)
        log_dsigma = -F.softplus(eta) - F.softplus(-eta)
        log_terms = log_w + torch.log(alpha) + log_dsigma
        return torch.logsumexp(log_terms, dim=-1) - log_s

    def _mean_tensor(self, X_t):
        """Exact conditional mean E[y | x] = a(x) + s(x) * sum_m w_m * (-beta_m / alpha_m)."""
        torch = self._torch
        F = torch.nn.functional
        M = self.n_mix
        out = self._net(X_t)
        a = out[:, 0]
        s = torch.exp(torch.clamp(out[:, 1], -4.0, 4.0))
        w = F.softmax(out[:, 2 : 2 + M], dim=-1)
        alpha = torch.clamp(F.softplus(out[:, 2 + M : 2 + 2 * M]) + 0.1, min=0.1, max=20.0)
        beta = out[:, 2 + 2 * M :]
        return a + s * torch.sum(w * (-beta / alpha), dim=-1)

    def eval_nll_and_means(
        self, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[FloatArray, FloatArray]:
        torch = self._torch
        X_t = torch.tensor(np.asarray(X, dtype=np.float32))
        y_t = torch.tensor(np.asarray(y, dtype=np.float32))
        with torch.no_grad():
            lp = self._log_prob_tensor(X_t, y_t).numpy().astype(np.float64)
            mu = self._mean_tensor(X_t).numpy().astype(np.float64)
        return -lp, mu

    def prequential_fit_predict(
        self, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[FloatArray, FloatArray]:
        torch = self._torch
        X_arr = np.asarray(X, dtype=np.float32)
        y_arr = np.asarray(y, dtype=np.float32)
        T = len(y_arr)
        nll = np.empty(T, dtype=np.float64)
        means = np.empty(T, dtype=np.float64)
        for t in range(T):
            X_t = torch.from_numpy(X_arr[t : t + 1])
            y_t = torch.from_numpy(y_arr[t : t + 1])
            self._opt.zero_grad(set_to_none=True)
            lp = self._log_prob_tensor(X_t, y_t)
            loss = -lp.mean()
            with torch.no_grad():
                nll[t] = float(loss.item())
                means[t] = float(self._mean_tensor(X_t).item())
            if torch.isfinite(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self._net.parameters(), self.grad_clip)
                self._opt.step()
        return nll, means

    def fit_offline(
        self,
        X_train: NDArray[np.float64],
        y_train: NDArray[np.float64],
        *,
        epochs: int = 40,
        batch_size: int = 64,
        lr: float | None = None,
    ) -> ConditionalNormalizingFlow:
        torch = self._torch
        if lr is not None:
            self._opt = torch.optim.Adam(self._net.parameters(), lr=float(lr), weight_decay=self.weight_decay)
        X_arr = np.asarray(X_train, dtype=np.float32)
        y_arr = np.asarray(y_train, dtype=np.float32)
        N = len(y_arr)
        rng = np.random.default_rng(self.seed)
        for _ep in range(int(epochs)):
            perm = rng.permutation(N)
            for start in range(0, N, int(batch_size)):
                idx = perm[start : start + int(batch_size)]
                X_t = torch.from_numpy(X_arr[idx])
                y_t = torch.from_numpy(y_arr[idx])
                self._opt.zero_grad(set_to_none=True)
                loss = -self._log_prob_tensor(X_t, y_t).mean()
                if torch.isfinite(loss):
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self._net.parameters(), self.grad_clip)
                    self._opt.step()
        return self
