"""Fair single-pass online baselines for mixed discrete-continuous tasks."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .baselines import _Adam, _softmax
from .gaussian_baselines import ContinuousBayesianLinearAR, ContinuousOnlineMoE
from .gaussian_std_mix import GaussianStandardMixture
from .nig import OnlineScalarMarginal

FloatArray = NDArray[np.float64]


def _encode_mixed_features(reg: Sequence[float | int], var_domains: Sequence[int | None]) -> FloatArray:
    """One-hot encode discrete regressors and append continuous regressors."""
    parts: list[float] = []
    for j in range(1, len(var_domains)):
        d = var_domains[j]
        val = reg[j - 1]
        if d is None:
            parts.append(float(val))
        else:
            vi = int(val)
            for k in range(int(d) - 1):  # drop last level to avoid collinearity with intercept
                parts.append(1.0 if k == vi else 0.0)
    return np.array(parts, dtype=np.float64)


class MixedOnlineNaiveBayes:
    """Online conjugate generative classifier (Dirichlet discrete + NIG continuous)."""

    def __init__(self, var_domains: Sequence[int | None], *, disc_prior: float = 1.0, init_scale: float = 1.0) -> None:
        assert var_domains[0] is not None
        self.var_domains = tuple(var_domains)
        self.n_obs = int(var_domains[0])
        self.disc_prior = float(disc_prior)
        self.class_counts = np.full(self.n_obs, self.disc_prior, dtype=np.float64)
        self.disc_tables: dict[int, FloatArray] = {}
        self.cont_marginals: dict[int, list[OnlineScalarMarginal]] = {}
        for j in range(1, len(self.var_domains)):
            d = self.var_domains[j]
            if d is None:
                self.cont_marginals[j] = [
                    OnlineScalarMarginal(init_nu=4.0, init_n=1e-2, init_scale=init_scale)
                    for _ in range(self.n_obs)
                ]
            else:
                self.disc_tables[j] = np.full((self.n_obs, int(d)), self.disc_prior, dtype=np.float64)

    @property
    def n_parameters(self) -> int:
        tot = self.n_obs
        for tbl in self.disc_tables.values():
            tot += tbl.size
        tot += len(self.cont_marginals) * self.n_obs * 4
        return tot

    def predict_proba(self, reg: Sequence[float | int]) -> FloatArray:
        log_p = np.log(self.class_counts / float(np.sum(self.class_counts)))
        for j, tbl in self.disc_tables.items():
            xj = int(reg[j - 1])
            probs_j = tbl[:, xj] / np.sum(tbl, axis=1)
            log_p += np.log(np.maximum(probs_j, 1e-300))
        for j, mlist in self.cont_marginals.items():
            xj = float(reg[j - 1])
            for c in range(self.n_obs):
                log_p[c] += mlist[c].log_pdf(xj, family="student_t")
        return _softmax(log_p)

    def update(self, reg: Sequence[float | int], obs: int) -> FloatArray:
        pred = self.predict_proba(reg)
        o = int(obs)
        self.class_counts[o] += 1.0
        for j, tbl in self.disc_tables.items():
            tbl[o, int(reg[j - 1])] += 1.0
        for j, mlist in self.cont_marginals.items():
            mlist[o].update(float(reg[j - 1]))
        return pred


class MixedOnlineLogistic:
    """Strict single-pass Adam softmax/logistic regression on mixed features."""

    def __init__(
        self,
        var_domains: Sequence[int | None],
        *,
        lr: float = 0.03,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> None:
        assert var_domains[0] is not None
        self.var_domains = tuple(var_domains)
        self.n_obs = int(var_domains[0])
        self.in_dim = sum((1 if d is None else int(d) - 1) for d in var_domains[1:])
        self.weight_decay = float(weight_decay)
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 0.05, size=(self.n_obs, self.in_dim))
        self.b = np.zeros(self.n_obs, dtype=np.float64)
        self._opt = _Adam([self.W, self.b], lr=lr)

    @property
    def n_parameters(self) -> int:
        return self.W.size + self.b.size

    def predict_proba(self, reg: Sequence[float | int]) -> FloatArray:
        x = _encode_mixed_features(reg, self.var_domains)
        return _softmax(np.clip(self.W @ x + self.b, -30.0, 30.0))

    def update(self, reg: Sequence[float | int], obs: int) -> FloatArray:
        x = _encode_mixed_features(reg, self.var_domains)
        pred = _softmax(np.clip(self.W @ x + self.b, -30.0, 30.0))
        dlogits = pred.copy()
        dlogits[int(obs)] -= 1.0
        gW = np.clip(np.outer(dlogits, x), -10.0, 10.0)
        gb = np.clip(dlogits, -10.0, 10.0)
        self._opt.step([gW, gb], weight_decay=self.weight_decay)
        return pred


class MixedOnlineMLPClassifier:
    """Strict single-pass Adam 1-hidden-layer MLP classifier on mixed features."""

    def __init__(
        self,
        var_domains: Sequence[int | None],
        *,
        hidden_dim: int = 24,
        lr: float = 0.02,
        weight_decay: float = 1e-4,
        seed: int = 0,
    ) -> None:
        assert var_domains[0] is not None
        self.var_domains = tuple(var_domains)
        self.n_obs = int(var_domains[0])
        self.in_dim = sum((1 if d is None else int(d) - 1) for d in var_domains[1:])
        self.weight_decay = float(weight_decay)
        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / max(1, self.in_dim)), size=(hidden_dim, self.in_dim))
        self.b1 = np.zeros(hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / max(1, hidden_dim)), size=(self.n_obs, hidden_dim))
        self.b2 = np.zeros(self.n_obs, dtype=np.float64)
        self._opt = _Adam([self.W1, self.b1, self.W2, self.b2], lr=lr)

    @property
    def n_parameters(self) -> int:
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def predict_proba(self, reg: Sequence[float | int]) -> FloatArray:
        x = _encode_mixed_features(reg, self.var_domains)
        h = np.tanh(self.W1 @ x + self.b1)
        return _softmax(np.clip(self.W2 @ h + self.b2, -30.0, 30.0))

    def update(self, reg: Sequence[float | int], obs: int) -> FloatArray:
        x = _encode_mixed_features(reg, self.var_domains)
        h = np.tanh(self.W1 @ x + self.b1)
        pred = _softmax(np.clip(self.W2 @ h + self.b2, -30.0, 30.0))
        dlogits = pred.copy()
        dlogits[int(obs)] -= 1.0
        gW2 = np.clip(np.outer(dlogits, h), -10.0, 10.0)
        gb2 = np.clip(dlogits, -10.0, 10.0)
        dh = (self.W2.T @ dlogits) * (1.0 - h * h)
        gW1 = np.clip(np.outer(dh, x), -10.0, 10.0)
        gb1 = np.clip(dh, -10.0, 10.0)
        self._opt.step([gW1, gb1, gW2, gb2], weight_decay=self.weight_decay)
        return pred


class MixedContinuousAdapter:
    """Wrap continuous regressors (LinearAR, GStdMix, OnlineMoE) on one-hot mixed inputs."""

    def __init__(self, var_domains: Sequence[int | None], kind: str, **kwargs) -> None:
        assert var_domains[0] is None
        self.var_domains = tuple(var_domains)
        enc_dim = sum((1 if d is None else int(d) - 1) for d in var_domains[1:])
        self.kind = kind
        if kind == "linear":
            self.model = ContinuousBayesianLinearAR(enc_dim, **kwargs)
        elif kind == "stdmix":
            conns = [[0, j + 1] for j in range(enc_dim)]
            self.model = GaussianStandardMixture(enc_dim, conns, **kwargs)
        elif kind == "moe":
            conns = [[0, j + 1] for j in range(enc_dim)]
            self.model = ContinuousOnlineMoE(enc_dim, conns, **kwargs)
        else:
            raise ValueError(kind)

    @property
    def n_parameters(self) -> int:
        return int(self.model.n_parameters)

    def predict_and_update(self, reg: Sequence[float | int], obs: float) -> tuple[float, float]:
        x = _encode_mixed_features(reg, self.var_domains)
        if self.kind == "linear":
            psi = self.model._psi(x)  # type: ignore[union-attr]
            mu = float(np.dot(self.model.factor.theta, psi))  # type: ignore[union-attr]
            lp = self.model.update(x, float(obs))  # type: ignore[union-attr]
            return lp, mu
        if self.kind == "stdmix":
            mu = self.model.predict_mean(x)  # type: ignore[union-attr]
            lp = self.model.update(x, float(obs))  # type: ignore[union-attr]
            return lp, mu
        lp, mu = self.model.update(x, float(obs))  # type: ignore[union-attr]
        return lp, mu
