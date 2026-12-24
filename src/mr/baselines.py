"""Fair CPU-fast discrete baselines for Mixture Ratio defense experiments.

All online baselines implement the same strict prequential interface:
    probs = model.update(reg, obs)
returning P(O_t | rho_t, D^{t-1}) BEFORE updating parameters with (rho_t, obs).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence

import numpy as np
from numpy.typing import NDArray

from .discrete_mr import FloatArray, IntArray, _normalize_connections

EPS = 1e-12


def _softmax(logits: FloatArray) -> FloatArray:
    shifted = logits - np.max(logits)
    ex = np.exp(np.clip(shifted, -500.0, 500.0))
    return ex / float(np.sum(ex))


def _softmax_rows(logits: FloatArray) -> FloatArray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    ex = np.exp(np.clip(shifted, -500.0, 500.0))
    return ex / np.sum(ex, axis=1, keepdims=True)


class _Adam:
    """Minimal NumPy Adam optimizer for a dict/list of parameter arrays."""

    def __init__(
        self,
        params: list[FloatArray],
        lr: float = 0.02,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        self.params = params
        self.lr = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps = eps
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[FloatArray], weight_decay: float = 0.0) -> None:
        self.t += 1
        bc1 = 1.0 - self.beta1**self.t
        bc2 = 1.0 - self.beta2**self.t
        for i, (p, g) in enumerate(zip(self.params, grads)):
            if weight_decay > 0.0:
                g = g + weight_decay * p
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[i] / bc1
            v_hat = self.v[i] / bc2
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


class EmpiricalMarkov:
    """Exact order-n Dirichlet-smoothed Markov transition table (sanity baseline)."""

    def __init__(self, domains: Sequence[int], *, prior: float = 1.0) -> None:
        self.domains = tuple(int(d) for d in domains)
        self.n_obs = self.domains[0]
        self.reg_dims = self.domains[1:]
        strides = np.ones(len(self.reg_dims), dtype=np.int64)
        for k in range(len(self.reg_dims) - 2, -1, -1):
            strides[k] = strides[k + 1] * self.reg_dims[k + 1]
        self._strides = strides
        self.n_states = int(np.prod(self.reg_dims))
        self.prior = float(prior)
        self.counts = np.full((self.n_states, self.n_obs), self.prior, dtype=np.float64)

    @property
    def n_parameters(self) -> int:
        return self.n_states * self.n_obs

    def _state_idx(self, reg: Sequence[int] | IntArray) -> int:
        idx = 0
        for j, s in enumerate(self._strides):
            idx += int(reg[j]) * int(s)
        return idx

    def predict_proba_single(self, reg: Sequence[int] | IntArray) -> FloatArray:
        row = self.counts[self._state_idx(reg)]
        return row / float(np.sum(row))

    def update(self, reg: Sequence[int] | IntArray, obs: int) -> FloatArray:
        idx = self._state_idx(reg)
        row = self.counts[idx]
        pred = row / float(np.sum(row))
        row[int(obs)] += 1.0
        return pred

    def prequential_fit_predict(self, X: NDArray[np.int_], y: NDArray[np.int_]) -> FloatArray:
        preds = np.empty((len(y), self.n_obs), dtype=np.float64)
        for t in range(len(y)):
            preds[t] = self.update(X[t], int(y[t]))
        return preds


class OnlineMoE:
    """Input-gated Mixture of Experts over categorical experts (Xu, Jordan & Hinton 1994).

    Uses the exact same component variable subsets ``connections`` as MR, with:
      - Softmax gating network: w(rho_t) = softmax(W_g @ phi(rho_t) + b_g)
      - Categorical experts:    p_c(o | rho_{t;c}) = softmax(W_c @ phi_c(rho_{t;c}) + b_c)

    Set ``window_size=1`` for strict single-pass online SGD/Adam, or e.g.
    ``window_size=32`` for windowed online replay (still strictly causal).
    """

    def __init__(
        self,
        domains: Sequence[int],
        connections: Sequence[Sequence[int]] | None = None,
        *,
        lr: float = 0.03,
        weight_decay: float = 1e-4,
        window_size: int = 1,
        steps_per_update: int = 1,
        seed: int = 0,
    ) -> None:
        self.domains = tuple(int(d) for d in domains)
        self.n_obs = self.domains[0]
        self.reg_vars = _normalize_connections(len(self.domains), connections)
        self.n_components = len(self.reg_vars)
        self.window_size = int(window_size)
        self.steps_per_update = int(steps_per_update)
        self.weight_decay = float(weight_decay)

        rng = np.random.default_rng(seed)

        # Full regressor one-hot offsets for gating network
        self._gate_offsets: list[int] = []
        off = 0
        for d in self.domains[1:]:
            self._gate_offsets.append(off)
            off += d
        self._gate_dim = off

        # Per-expert one-hot offsets (uses sub-vector rho_{t;c})
        self._exp_offsets: list[list[int]] = []
        self._exp_dims: list[int] = []
        for regs in self.reg_vars:
            eo: list[int] = []
            eo_off = 0
            for var_i in regs:
                eo.append(eo_off)
                eo_off += self.domains[var_i]
            self._exp_offsets.append(eo)
            self._exp_dims.append(eo_off)

        # Parameters: gating + experts
        self.W_g = rng.normal(0.0, 0.05, size=(self.n_components, self._gate_dim))
        self.b_g = np.zeros(self.n_components, dtype=np.float64)
        self.W_e = [
            rng.normal(0.0, 0.05, size=(self.n_obs, d)) for d in self._exp_dims
        ]
        self.b_e = [np.zeros(self.n_obs, dtype=np.float64) for _ in range(self.n_components)]

        params = [self.W_g, self.b_g]
        for c in range(self.n_components):
            params.append(self.W_e[c])
            params.append(self.b_e[c])
        self._opt = _Adam(params, lr=lr)
        self._buffer: deque[tuple[IntArray, int]] = deque(maxlen=max(1, self.window_size))

    @property
    def n_parameters(self) -> int:
        total = self.W_g.size + self.b_g.size
        for c in range(self.n_components):
            total += self.W_e[c].size + self.b_e[c].size
        return total

    def _active_gate_idx(self, reg: IntArray) -> list[int]:
        return [self._gate_offsets[j] + int(reg[j]) for j in range(len(self._gate_offsets))]

    def _active_exp_idx(self, c: int, reg: IntArray) -> list[int]:
        regs = self.reg_vars[c]
        eo = self._exp_offsets[c]
        return [eo[j] + int(reg[var_i - 1]) for j, var_i in enumerate(regs)]

    def _forward_single(self, reg: IntArray) -> tuple[FloatArray, FloatArray, FloatArray]:
        g_idx = self._active_gate_idx(reg)
        g_logits = self.b_g + np.sum(self.W_g[:, g_idx], axis=1)
        w = _softmax(g_logits)  # (C,)
        p_exp = np.empty((self.n_components, self.n_obs), dtype=np.float64)
        for c in range(self.n_components):
            e_idx = self._active_exp_idx(c, reg)
            e_logits = self.b_e[c] + np.sum(self.W_e[c][:, e_idx], axis=1)
            p_exp[c] = _softmax(e_logits)
        probs = w @ p_exp
        return probs, w, p_exp

    def predict_proba_single(self, reg: Sequence[int] | IntArray) -> FloatArray:
        probs, _, _ = self._forward_single(np.asarray(reg, dtype=np.int64))
        return probs

    def _grad_step_batch(self, batch: list[tuple[IntArray, int]]) -> None:
        B = len(batch)
        regs = np.stack([b[0] for b in batch], axis=0)  # (B, d)
        obs = np.array([b[1] for b in batch], dtype=np.int64)  # (B,)
        rows = np.arange(B)
        inv_n = 1.0 / float(B)

        # Vectorized gating forward: (B, C)
        g_logits = np.broadcast_to(self.b_g, (B, self.n_components)).copy()
        for j, off in enumerate(self._gate_offsets):
            g_logits += self.W_g[:, off + regs[:, j]].T
        w = _softmax_rows(g_logits)  # (B, C)

        # Vectorized expert forwards: list of (B, O)
        p_exps: list[FloatArray] = []
        p_obs_c = np.empty((B, self.n_components), dtype=np.float64)
        for c, regs_c in enumerate(self.reg_vars):
            e_logits = np.broadcast_to(self.b_e[c], (B, self.n_obs)).copy()
            eo = self._exp_offsets[c]
            for j, var_i in enumerate(regs_c):
                e_logits += self.W_e[c][:, eo[j] + regs[:, var_i - 1]].T
            p_c = _softmax_rows(e_logits)
            p_exps.append(p_c)
            p_obs_c[:, c] = p_c[rows, obs]

        # Responsibility r_c = P(c | rho, o): (B, C)
        num = w * p_obs_c
        denom = np.maximum(np.sum(num, axis=1, keepdims=True), EPS)
        resp = num / denom

        # Gating gradient
        dg = (w - resp) * inv_n  # (B, C)
        gb_g = np.sum(dg, axis=0)
        gW_g = np.zeros_like(self.W_g)
        for j, off in enumerate(self._gate_offsets):
            np.add.at(gW_g, (slice(None), off + regs[:, j]), dg.T)

        # Expert gradients
        gW_e = []
        gb_e = []
        for c, regs_c in enumerate(self.reg_vars):
            de = p_exps[c].copy()
            de[rows, obs] -= 1.0
            de *= resp[:, c : c + 1] * inv_n
            gb_e.append(np.sum(de, axis=0))
            gW_c = np.zeros_like(self.W_e[c])
            eo = self._exp_offsets[c]
            for j, var_i in enumerate(regs_c):
                np.add.at(gW_c, (slice(None), eo[j] + regs[:, var_i - 1]), de.T)
            gW_e.append(gW_c)

        grads = [gW_g, gb_g]
        for c in range(self.n_components):
            grads.append(gW_e[c])
            grads.append(gb_e[c])
        self._opt.step(grads, weight_decay=self.weight_decay)

    def update(self, reg: Sequence[int] | IntArray, obs: int) -> FloatArray:
        reg_arr = np.asarray(reg, dtype=np.int64)
        o = int(obs)
        pred, _, _ = self._forward_single(reg_arr)
        self._buffer.append((reg_arr, o))
        batch = list(self._buffer)
        for _ in range(self.steps_per_update):
            self._grad_step_batch(batch)
        return pred

    def prequential_fit_predict(self, X: NDArray[np.int_], y: NDArray[np.int_]) -> FloatArray:
        preds = np.empty((len(y), self.n_obs), dtype=np.float64)
        for t in range(len(y)):
            preds[t] = self.update(X[t], int(y[t]))
        return preds


class OnlineARMLP:
    """Lightweight discrete autoregressive MLP (one-hot rho_t -> tanh -> softmax).

    Supports strict single-pass online (window_size=1), causal windowed online,
    and offline multi-epoch training via ``fit_offline``.
    """

    def __init__(
        self,
        domains: Sequence[int],
        *,
        hidden_dim: int = 32,
        lr: float = 0.02,
        weight_decay: float = 1e-4,
        window_size: int = 1,
        seed: int = 0,
    ) -> None:
        self.domains = tuple(int(d) for d in domains)
        self.n_obs = self.domains[0]
        self.hidden_dim = int(hidden_dim)
        self.window_size = int(window_size)
        self.weight_decay = float(weight_decay)

        self._offsets: list[int] = []
        off = 0
        for d in self.domains[1:]:
            self._offsets.append(off)
            off += d
        self._in_dim = off

        rng = np.random.default_rng(seed)
        self.W1 = rng.normal(0.0, np.sqrt(1.0 / max(1, self._in_dim)), size=(self.hidden_dim, self._in_dim))
        self.b1 = np.zeros(self.hidden_dim, dtype=np.float64)
        self.W2 = rng.normal(0.0, np.sqrt(1.0 / max(1, self.hidden_dim)), size=(self.n_obs, self.hidden_dim))
        self.b2 = np.zeros(self.n_obs, dtype=np.float64)
        self._opt = _Adam([self.W1, self.b1, self.W2, self.b2], lr=lr)
        self._buffer: deque[tuple[IntArray, int]] = deque(maxlen=max(1, self.window_size))

    @property
    def n_parameters(self) -> int:
        return self.W1.size + self.b1.size + self.W2.size + self.b2.size

    def _encode(self, X: NDArray[np.int_]) -> FloatArray:
        X_arr = np.asarray(X, dtype=np.int64)
        n = X_arr.shape[0]
        out = np.zeros((n, self._in_dim), dtype=np.float64)
        rows = np.arange(n)
        for j, off in enumerate(self._offsets):
            out[rows, off + X_arr[:, j]] = 1.0
        return out

    def predict_proba_batch(self, X: NDArray[np.int_]) -> FloatArray:
        E = self._encode(X)
        h = np.tanh(E @ self.W1.T + self.b1)
        return _softmax_rows(h @ self.W2.T + self.b2)

    def predict_proba_single(self, reg: Sequence[int] | IntArray) -> FloatArray:
        idx = [self._offsets[j] + int(reg[j]) for j in range(len(self._offsets))]
        h = np.tanh(np.sum(self.W1[:, idx], axis=1) + self.b1)
        return _softmax(self.W2 @ h + self.b2)

    def _grad_step_encoded(self, E: FloatArray, y: IntArray) -> None:
        n = E.shape[0]
        inv_n = 1.0 / float(n)
        h = np.tanh(E @ self.W1.T + self.b1)  # (n, H)
        probs = _softmax_rows(h @ self.W2.T + self.b2)  # (n, O)
        dlogits = probs
        dlogits[np.arange(n), y] -= 1.0
        dlogits *= inv_n

        gW2 = dlogits.T @ h
        gb2 = np.sum(dlogits, axis=0)
        dh = (dlogits @ self.W2) * (1.0 - h * h)
        gW1 = dh.T @ E
        gb1 = np.sum(dh, axis=0)
        self._opt.step([gW1, gb1, gW2, gb2], weight_decay=self.weight_decay)

    def update(self, reg: Sequence[int] | IntArray, obs: int) -> FloatArray:
        reg_arr = np.asarray(reg, dtype=np.int64)
        pred = self.predict_proba_single(reg_arr)
        self._buffer.append((reg_arr, int(obs)))
        X_b = np.stack([b[0] for b in self._buffer], axis=0)
        y_b = np.array([b[1] for b in self._buffer], dtype=np.int64)
        self._grad_step_encoded(self._encode(X_b), y_b)
        return pred

    def prequential_fit_predict(self, X: NDArray[np.int_], y: NDArray[np.int_]) -> FloatArray:
        preds = np.empty((len(y), self.n_obs), dtype=np.float64)
        for t in range(len(y)):
            preds[t] = self.update(X[t], int(y[t]))
        return preds

    def fit_offline(
        self,
        X: NDArray[np.int_],
        y: NDArray[np.int_],
        *,
        epochs: int = 40,
        batch_size: int = 64,
        seed: int = 0,
    ) -> OnlineARMLP:
        rng = np.random.default_rng(seed)
        E_all = self._encode(X)
        y_all = np.asarray(y, dtype=np.int64)
        n = E_all.shape[0]
        for _ in range(epochs):
            perm = rng.permutation(n)
            for s in range(0, n, batch_size):
                idx = perm[s : s + batch_size]
                self._grad_step_encoded(E_all[idx], y_all[idx])
        return self


class OnlineFactorizedPC:
    """Tractable discrete Probabilistic Circuit (factorized categorical mixture).

    Represents the joint distribution as a sum-product network with exact
    likelihood evaluation and exact marginalization:
        P(O_t, rho_t) = sum_c pi_c * P_c(O_t) * prod_{j=1}^d P_c(x_j)

    Updated online via single-pass incremental soft-EM (Bayesian Dirichlet smoothing).
    """

    def __init__(
        self,
        domains: Sequence[int],
        *,
        n_components: int = 4,
        prior: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.domains = tuple(int(d) for d in domains)
        self.n_obs = self.domains[0]
        self.n_vars = len(self.domains)
        self.n_components = int(n_components)
        self.prior = float(prior)

        rng = np.random.default_rng(seed)
        self.pi_counts = np.full(self.n_components, self.prior, dtype=np.float64)
        # Small symmetry-breaking jitter on component tables
        self.var_counts = [
            self.prior + rng.uniform(0.0, 0.2, size=(self.n_components, d))
            for d in self.domains
        ]

    @property
    def n_parameters(self) -> int:
        return self.n_components + self.n_components * sum(self.domains)

    def _cond_probs(self, reg: IntArray) -> tuple[FloatArray, FloatArray]:
        pi = self.pi_counts / float(np.sum(self.pi_counts))
        # Compute log P_c(rho_t) for each component c
        log_joint_reg = np.log(np.maximum(pi, EPS))
        for j in range(1, self.n_vars):
            tbl = self.var_counts[j]
            row_sum = np.sum(tbl, axis=1)
            log_joint_reg += np.log(np.maximum(tbl[:, int(reg[j - 1])] / row_sum, EPS))
        log_joint_reg -= np.max(log_joint_reg)
        w = np.exp(log_joint_reg)
        w /= float(np.sum(w))
        obs_tbl = self.var_counts[0]
        p_obs_c = obs_tbl / np.sum(obs_tbl, axis=1, keepdims=True)
        return w @ p_obs_c, w

    def predict_proba_single(self, reg: Sequence[int] | IntArray) -> FloatArray:
        pred, _ = self._cond_probs(np.asarray(reg, dtype=np.int64))
        return pred

    def update(self, reg: Sequence[int] | IntArray, obs: int) -> FloatArray:
        reg_arr = np.asarray(reg, dtype=np.int64)
        o = int(obs)
        pred, w_reg = self._cond_probs(reg_arr)
        obs_tbl = self.var_counts[0]
        p_o_c = obs_tbl[:, o] / np.sum(obs_tbl, axis=1)
        resp = w_reg * p_o_c
        resp_sum = float(np.sum(resp))
        resp = np.full(self.n_components, 1.0 / self.n_components) if resp_sum <= 0.0 else resp / resp_sum

        self.pi_counts += resp
        self.var_counts[0][:, o] += resp
        for j in range(1, self.n_vars):
            self.var_counts[j][:, int(reg_arr[j - 1])] += resp
        return pred

    def prequential_fit_predict(self, X: NDArray[np.int_], y: NDArray[np.int_]) -> FloatArray:
        preds = np.empty((len(y), self.n_obs), dtype=np.float64)
        for t in range(len(y)):
            preds[t] = self.update(X[t], int(y[t]))
        return preds


class OfflineChowLiuTree:
    """Exact Chow-Liu tree (tractable Probabilistic Circuit) fit on a batch."""

    def __init__(self, domains: Sequence[int], *, prior: float = 0.5) -> None:
        self.domains = tuple(int(d) for d in domains)
        self.n_obs = self.domains[0]
        self.n_vars = len(self.domains)
        self.prior = float(prior)
        self.parent: list[int] = [-1] * self.n_vars
        self.order: list[int] = list(range(self.n_vars))
        self.root_prob: FloatArray = np.full(self.domains[0], 1.0 / self.domains[0])
        self.cond_tables: dict[int, FloatArray] = {}

    @property
    def n_parameters(self) -> int:
        total = self.domains[0]
        for i in range(1, self.n_vars):
            p = self.parent[i]
            if p >= 0:
                total += self.domains[p] * self.domains[i]
        return total

    def fit(self, X: NDArray[np.int_], y: NDArray[np.int_]) -> OfflineChowLiuTree:
        data = np.column_stack([np.asarray(y, dtype=np.int64), np.asarray(X, dtype=np.int64)])
        n = float(data.shape[0])
        # Compute pairwise mutual information
        mi = np.zeros((self.n_vars, self.n_vars), dtype=np.float64)
        for i in range(self.n_vars):
            di = self.domains[i]
            pi = np.bincount(data[:, i], minlength=di).astype(np.float64) / n
            for j in range(i + 1, self.n_vars):
                dj = self.domains[j]
                pj = np.bincount(data[:, j], minlength=dj).astype(np.float64) / n
                joint_idx = data[:, i] * dj + data[:, j]
                pij = np.bincount(joint_idx, minlength=di * dj).reshape(di, dj).astype(np.float64) / n
                mask = pij > 0.0
                denom = np.outer(pi, pj)
                val = float(np.sum(pij[mask] * np.log(pij[mask] / denom[mask])))
                mi[i, j] = mi[j, i] = val

        # Prim's algorithm for maximum spanning tree rooted at 0 (O_t)
        in_tree = [False] * self.n_vars
        in_tree[0] = True
        self.parent = [-1] * self.n_vars
        self.order = [0]
        for _ in range(self.n_vars - 1):
            best_w = -1.0
            best_u, best_v = -1, -1
            for u in range(self.n_vars):
                if not in_tree[u]:
                    continue
                for v in range(self.n_vars):
                    if in_tree[v]:
                        continue
                    if mi[u, v] > best_w:
                        best_w = mi[u, v]
                        best_u, best_v = u, v
            in_tree[best_v] = True
            self.parent[best_v] = best_u
            self.order.append(best_v)

        c0 = np.bincount(data[:, 0], minlength=self.domains[0]).astype(np.float64) + self.prior
        self.root_prob = c0 / float(np.sum(c0))
        self.cond_tables = {}
        for v in self.order[1:]:
            u = self.parent[v]
            du, dv = self.domains[u], self.domains[v]
            joint_idx = data[:, u] * dv + data[:, v]
            tbl = (
                np.bincount(joint_idx, minlength=du * dv).reshape(du, dv).astype(np.float64)
                + self.prior
            )
            tbl /= np.sum(tbl, axis=1, keepdims=True)
            self.cond_tables[v] = tbl
        return self

    def predict_proba_single(self, reg: Sequence[int] | IntArray) -> FloatArray:
        # Exact conditional P(O_t | rho_t) via product over children of root 0
        # (non-root-child edges cancel out when normalizing over O_t!)
        log_p = np.log(np.maximum(self.root_prob, EPS))
        for v in self.order[1:]:
            if self.parent[v] == 0:
                xv = int(reg[v - 1])
                log_p += np.log(np.maximum(self.cond_tables[v][:, xv], EPS))
        return _softmax(log_p)

    def predict_proba_batch(self, X: NDArray[np.int_]) -> FloatArray:
        X_arr = np.asarray(X, dtype=np.int64)
        out = np.empty((len(X_arr), self.n_obs), dtype=np.float64)
        for i in range(len(X_arr)):
            out[i] = self.predict_proba_single(X_arr[i])
        return out
