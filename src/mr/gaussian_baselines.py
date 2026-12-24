"""Continuous online baselines: Bayesian Linear AR and Online Gaussian MoE."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .baselines import _Adam
from .gaussian_mr import FloatArray, _logsumexp, _normalize_connections_cont, _softmax
from .nig import NIGFactor, _gaussian_logpdf


class ContinuousBayesianLinearAR:
    """Exact conjugate Bayesian linear AR model with intercept (single NIG factor)."""

    def __init__(
        self,
        n_regressors: int,
        *,
        init_nu: float = 6.0,
        init_scale: float = 1.0,
        init_v_scale: float = 1.0,
    ) -> None:
        self.n_regressors = int(n_regressors)
        p = 1 + self.n_regressors
        init_Lambda = float(max(init_nu - 2.0, 1.0) * (init_scale**2))
        self.factor = NIGFactor(
            theta=np.zeros(p, dtype=np.float64),
            V_psi=np.eye(p, dtype=np.float64) * float(init_v_scale),
            nu=float(init_nu),
            Lambda=init_Lambda,
        )

    @property
    def n_parameters(self) -> int:
        p = self.factor.dim
        return p + (p * (p + 1)) // 2 + 2

    def _psi(self, reg: FloatArray) -> FloatArray:
        out = np.empty(1 + self.n_regressors, dtype=np.float64)
        out[0] = 1.0
        out[1:] = reg
        return out

    def update(self, reg: Sequence[float] | FloatArray, obs: float) -> float:
        psi = self._psi(np.asarray(reg, dtype=np.float64))
        lp = self.factor.predictive_logpdf(float(obs), psi)
        self.factor = self.factor.conjugate_update(float(obs), psi)
        return lp

    def prequential_fit_predict(
        self, X: NDArray[np.float64], y: NDArray[np.float64]
    ) -> tuple[FloatArray, FloatArray]:
        X_arr = np.asarray(X, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        T = len(y_arr)
        nll = np.empty(T, dtype=np.float64)
        means = np.empty(T, dtype=np.float64)
        for t in range(T):
            psi = self._psi(X_arr[t])
            means[t] = float(np.dot(self.factor.theta, psi))
            nll[t] = -self.update(X_arr[t], float(y_arr[t]))
        return nll, means


class ContinuousOnlineMoE:
    """Strict single-pass softmax-gated Gaussian linear Mixture of Experts."""

    def __init__(
        self,
        n_regressors: int,
        connections: Sequence[Sequence[int]] | None = None,
        *,
        lr: float = 0.02,
        weight_decay: float = 1e-4,
        init_scale: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.n_regressors = int(n_regressors)
        self.reg_vars = _normalize_connections_cont(self.n_regressors, connections)
        self.n_components = len(self.reg_vars)
        self.weight_decay = float(weight_decay)

        rng = np.random.default_rng(seed)
        g_dim = 1 + self.n_regressors
        self.W_g = rng.normal(0.0, 0.05, size=(self.n_components, g_dim))
        self.W_e = [
            rng.normal(0.0, 0.05, size=(1 + len(regs),)) for regs in self.reg_vars
        ]
        # Log-std parameters for heteroscedastic Gaussian experts
        self.log_s = np.full(self.n_components, np.log(max(init_scale, 1e-3)), dtype=np.float64)

        params = [self.W_g, self.log_s] + self.W_e
        self._opt = _Adam(params, lr=lr)

    @property
    def n_parameters(self) -> int:
        return self.W_g.size + self.log_s.size + sum(w.size for w in self.W_e)

    def _features(self, reg: FloatArray) -> tuple[FloatArray, list[FloatArray]]:
        xg = np.empty(1 + self.n_regressors, dtype=np.float64)
        xg[0] = 1.0
        xg[1:] = reg
        # Mild clipping on gating input prevents exploding exp() on unscaled data
        xes: list[FloatArray] = []
        for regs in self.reg_vars:
            xe = np.empty(1 + len(regs), dtype=np.float64)
            xe[0] = 1.0
            for k, var_i in enumerate(regs):
                xe[k + 1] = float(reg[var_i - 1])
            xes.append(xe)
        return xg, xes

    def _forward(self, reg: FloatArray) -> tuple[FloatArray, FloatArray, FloatArray, FloatArray, list[FloatArray]]:
        xg, xes = self._features(reg)
        g_logits = self.W_g @ xg
        w = _softmax(np.clip(g_logits, -30.0, 30.0))
        means = np.array([float(np.dot(self.W_e[c], xes[c])) for c in range(self.n_components)], dtype=np.float64)
        log_s_clamped = np.clip(self.log_s, -4.0, 5.0)
        vars_ = np.exp(2.0 * log_s_clamped)
        return w, means, vars_, xg, xes

    def update(self, reg: Sequence[float] | FloatArray, obs: float) -> tuple[float, float]:
        reg_arr = np.asarray(reg, dtype=np.float64)
        o = float(obs)
        w, means, vars_, xg, xes = self._forward(reg_arr)
        log_parts = np.array(
            [
                np.log(max(float(w[c]), 1e-300)) + _gaussian_logpdf(o, float(means[c]), float(vars_[c]))
                for c in range(self.n_components)
            ],
            dtype=np.float64,
        )
        lp = _logsumexp(log_parts)
        pred_mean = float(np.dot(w, means))
        resp = _softmax(log_parts)

        # Gradients of -log p(o | reg)
        dg = w - resp  # (C,)
        gW_g = np.clip(np.outer(dg, xg), -10.0, 10.0)
        gW_e = []
        glog_s = np.zeros_like(self.log_s)
        for c in range(self.n_components):
            err = o - float(means[c])
            v = max(float(vars_[c]), 1e-6)
            d_mean = -resp[c] * (err / v)
            gW_e.append(np.clip(d_mean * xes[c], -10.0, 10.0))
            glog_s[c] = float(np.clip(resp[c] * (1.0 - (err * err) / v), -10.0, 10.0))

        self._opt.step([gW_g, glog_s] + gW_e, weight_decay=self.weight_decay)
        return lp, pred_mean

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
