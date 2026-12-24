"""Synthetic non-MR generators (Exp 1) and real-world dataset loaders (Exp 3)."""

from __future__ import annotations

import csv
import io
import urllib.request
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.special import erf

IntArray = NDArray[np.int64]
FloatArray = NDArray[np.float64]

DATA_RAW_DIR = Path("data/raw")


def build_lag_dataset(seq: IntArray, lag: int = 2) -> tuple[IntArray, IntArray]:
    """Convert 1D discrete sequence into (X, y) with X[t] = (O_{t-1}, ..., O_{t-lag})."""
    seq = np.asarray(seq, dtype=np.int64)
    n = len(seq) - lag
    X = np.empty((n, lag), dtype=np.int64)
    for k in range(lag):
        X[:, k] = seq[lag - 1 - k : len(seq) - 1 - k]
    y = seq[lag:]
    return X, y


# ---------------------------------------------------------------------------
# Exp 1: Non-MR Synthetic Data-Generating Processes
# ---------------------------------------------------------------------------


def generate_context_hmm(
    t_steps: int = 1000,
    n_obs: int = 5,
    *,
    lag: int = 2,
    seed: int = 0,
) -> tuple[IntArray, IntArray, FloatArray]:
    """Context-dependent regime-switching HMM (neither MR nor StdMix!).

    3 hidden regimes z_t in {0, 1, 2} evolve according to both z_{t-1} AND
    the recent observations (O_{t-1}, O_{t-2}), and emit O_t through strongly
    distinct state-dependent transition kernels.

    Returns (X, y, true_probs) where true_probs[t] is the oracle filtering
    distribution P(O_t | z_{t-1}, O_{t-1}, O_{t-2}) (used for KL diagnostics).
    """
    rng = np.random.default_rng(seed)
    n_regimes = 3

    # Base hidden regime persistence matrix
    P_z_base = np.array(
        [
            [0.72, 0.18, 0.10],
            [0.15, 0.70, 0.15],
            [0.12, 0.18, 0.70],
        ],
        dtype=np.float64,
    )

    # Distinct emission dynamics per hidden regime (cyclic drift / mean-revert / bimodal)
    idx = np.arange(n_obs)
    dist = np.abs(idx[:, None] - idx[None, :])
    dist_cyc = np.minimum(dist, n_obs - dist)

    # Regime 0: forward cyclic drift +1
    E0 = np.exp(-1.1 * np.minimum(np.abs((idx[None, :] - (idx[:, None] + 1)) % n_obs), n_obs - np.abs((idx[None, :] - (idx[:, None] + 1)) % n_obs)))
    E0 /= E0.sum(axis=1, keepdims=True)

    # Regime 1: sharp lag-2 reversion (depends on O_{t-2}, not O_{t-1})
    E1 = np.exp(-1.4 * dist_cyc)
    E1 /= E1.sum(axis=1, keepdims=True)

    # Regime 2: polarized high/low bimodal jumping depending on parity/extreme
    E2 = np.full((n_obs, n_obs), 0.05, dtype=np.float64)
    for o_prev in range(n_obs):
        if o_prev < n_obs // 2:
            E2[o_prev, -2:] = 0.42
        else:
            E2[o_prev, :2] = 0.42
    E2 /= E2.sum(axis=1, keepdims=True)

    # Initialize
    z = 0
    seq = np.empty(t_steps + lag, dtype=np.int64)
    seq[:lag] = rng.integers(0, n_obs, size=lag)
    true_probs = np.empty((t_steps, n_obs), dtype=np.float64)
    belief_z = np.array([1.0 / n_regimes] * n_regimes, dtype=np.float64)

    high_thr = n_obs - 2
    low_thr = 1

    def transition_z(o1: int, o2: int) -> np.ndarray:
        P_z = P_z_base.copy()
        # Context-dependent gating by observations
        if o1 >= high_thr:
            P_z[:, 2] += 0.55
        elif o1 <= low_thr and o2 <= low_thr:
            P_z[:, 0] += 0.55
        elif abs(o1 - o2) >= max(2, n_obs // 2):
            P_z[:, 1] += 0.65
        P_z /= P_z.sum(axis=1, keepdims=True)
        return P_z

    for t in range(t_steps):
        o1 = int(seq[t + lag - 1])
        o2 = int(seq[t + lag - 2]) if lag >= 2 else o1
        P_z = transition_z(o1, o2)

        # Predictive filtering distribution over O_t given O_{<t}
        pred_z = belief_z @ P_z
        em = np.stack([E0[o1], E1[o2], E2[o1]], axis=0)  # (3, n_obs)
        p_o_marg = pred_z @ em
        p_o_marg /= float(np.sum(p_o_marg))
        true_probs[t] = p_o_marg

        # True latent step
        z = int(rng.choice(n_regimes, p=P_z[z]))
        o_t = int(rng.choice(n_obs, p=em[z]))
        seq[t + lag] = o_t

        # Exact Bayesian filter update for oracle belief_z
        post_z = pred_z * em[:, o_t]
        s = float(np.sum(post_z))
        belief_z = post_z / s if s > 0.0 else np.full(n_regimes, 1.0 / n_regimes)

    X, y = build_lag_dataset(seq, lag=lag)
    return X, y, true_probs


def generate_nonlinear_tar(
    t_steps: int = 1000,
    n_obs: int = 5,
    *,
    lag: int = 2,
    seed: int = 0,
) -> tuple[IntArray, IntArray, FloatArray]:
    """Discretized nonlinear Threshold AR(2) with heteroscedastic noise.

    Continuous latent state y_t is binned with fixed quantile edges computed
    once from an independent stationary sample (zero leakage).
    """
    rng_ref = np.random.default_rng(12345)

    def step_params(y1: float, y2: float) -> tuple[float, float]:
        if y1 < -0.2:
            # Mean-reverting smooth drift, low noise
            mu = 0.72 * y1 + 0.18 * y2 + 0.45
            sigma = 0.35
        elif y1 < 0.6:
            # Nonlinear oscillation (sine-coupled), medium noise
            mu = 0.65 * np.sin(1.4 * y1) - 0.45 * y2
            sigma = 0.65
        else:
            # Sharp downward threshold jump, high heteroscedastic noise
            mu = -0.60 * y1 + 0.35 * y2 - 0.25
            sigma = 0.90
        return mu, sigma

    # Independent reference trajectory for fixed bin edges
    y_ref = np.zeros(5000, dtype=np.float64)
    for t in range(2, 5000):
        mu, sigma = step_params(y_ref[t - 1], y_ref[t - 2])
        y_ref[t] = mu + sigma * rng_ref.standard_normal()
    edges = np.quantile(y_ref[500:], np.linspace(0.0, 1.0, n_obs + 1))[1:-1]

    rng = np.random.default_rng(seed)
    total = t_steps + lag + 100  # 100-step burn-in
    y_cont = np.zeros(total, dtype=np.float64)
    y_cont[0] = float(rng.normal(0.0, 0.5))
    y_cont[1] = float(rng.normal(0.0, 0.5))
    true_probs = np.empty((t_steps, n_obs), dtype=np.float64)

    def normal_cdf(x: np.ndarray) -> np.ndarray:
        return 0.5 * (1.0 + erf(x / np.sqrt(2.0)))

    for t in range(2, total):
        mu, sigma = step_params(y_cont[t - 1], y_cont[t - 2])
        y_cont[t] = mu + sigma * rng.standard_normal()
        if t >= 100 + lag:
            out_i = t - (100 + lag)
            cdfs = normal_cdf((edges - mu) / sigma)
            probs = np.diff(np.concatenate(([0.0], cdfs, [1.0])))
            probs = np.maximum(probs, 1e-12)
            probs /= float(np.sum(probs))
            true_probs[out_i] = probs

    y_slice = y_cont[100:]
    seq = np.digitize(y_slice, edges).astype(np.int64)
    X, y = build_lag_dataset(seq, lag=lag)
    return X, y, true_probs


def generate_abrupt_switch(
    t_steps: int = 1200,
    n_obs: int = 5,
    *,
    lag: int = 2,
    seed: int = 0,
) -> tuple[IntArray, IntArray, FloatArray]:
    """Non-stationary 3-phase abrupt-switch stream: A -> B -> A."""
    rng = np.random.default_rng(seed)
    p1 = t_steps // 3
    p2 = (2 * t_steps) // 3

    idx = np.arange(n_obs)
    # Phase A: strong lag-1 forward cyclic drift
    d_fwd = np.abs((idx[None, :] - (idx[:, None] + 1)) % n_obs)
    d_fwd = np.minimum(d_fwd, n_obs - d_fwd)
    P_A1 = np.exp(-1.5 * d_fwd)
    P_A1 /= P_A1.sum(axis=1, keepdims=True)

    # Phase B: strong lag-2 backward cyclic drift (orthogonal lag & direction!)
    d_bwd = np.abs((idx[None, :] - (idx[:, None] - 1)) % n_obs)
    d_bwd = np.minimum(d_bwd, n_obs - d_bwd)
    P_B2 = np.exp(-1.5 * d_bwd)
    P_B2 /= P_B2.sum(axis=1, keepdims=True)

    seq = np.empty(t_steps + lag, dtype=np.int64)
    seq[:lag] = rng.integers(0, n_obs, size=lag)
    true_probs = np.empty((t_steps, n_obs), dtype=np.float64)

    for t in range(t_steps):
        o1 = int(seq[t + lag - 1])
        o2 = int(seq[t + lag - 2]) if lag >= 2 else o1
        if t < p1 or t >= p2:
            p = P_A1[o1]
        else:
            p = P_B2[o2]
        true_probs[t] = p
        seq[t + lag] = int(rng.choice(n_obs, p=p))

    X, y = build_lag_dataset(seq, lag=lag)
    return X, y, true_probs


# ---------------------------------------------------------------------------
# Exp 3: Real-World Benchmarks (Cached Public Downloads, Zero Leakage)
# ---------------------------------------------------------------------------


def _download_cached(url: str, filename: str, timeout: int = 20) -> Path:
    DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
    path = DATA_RAW_DIR / filename
    if not path.exists() or path.stat().st_size == 0:
        req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            path.write_bytes(resp.read())
    return path


def load_alice_char_sequence(
    max_len: int = 12000,
    *,
    lag: int = 3,
) -> tuple[IntArray, IntArray, tuple[int, ...], list[str]]:
    """Purely discrete English character-class stream (zero binning bias!).

    Uses Alice's Adventures in Wonderland (Project Gutenberg #11), mapped to
    8 natural character symbols: [' ', 'e', 't', 'a', 'o', 'i', 'n', 'other'].
    """
    url = "https://www.gutenberg.org/cache/epub/11/pg11.txt"
    path = _download_cached(url, "alice_pg11.txt")
    text = path.read_text(encoding="utf-8", errors="ignore").lower()
    # Start after Gutenberg header inside the actual book text
    marker = "alice was beginning to get very tired"
    pos = text.find(marker)
    if pos >= 0:
        text = text[pos:]
    text = " ".join(text.split())[:max_len]

    vocab = [" ", "e", "t", "a", "o", "i", "n"]
    char_to_id = {ch: i for i, ch in enumerate(vocab)}
    other_id = len(vocab)
    labels = vocab + ["other"]
    seq = np.array([char_to_id.get(ch, other_id) for ch in text], dtype=np.int64)
    n_obs = len(labels)
    X, y = build_lag_dataset(seq, lag=lag)
    domains = tuple([n_obs] * (lag + 1))
    return X, y, domains, labels


def load_stooq_returns_sequence(
    symbol: str = "^spx",
    *,
    n_bins: int = 5,
    warmup: int = 500,
    max_len: int = 6000,
    lag: int = 2,
) -> tuple[IntArray, IntArray, tuple[int, ...], list[str]]:
    """Daily financial log-returns discretized with strictly causal warmup quantiles.

    Mirrors Paper C Ref. [54] (financial/commodity daily returns).
    Bin edges are fit ONLY on the first ``warmup`` observations.
    """
    safe_name = symbol.replace("^", "").replace(".", "_")
    url = f"https://stooq.com/q/d/l/?s={symbol}&i=d"
    path = _download_cached(url, f"stooq_{safe_name}.csv")
    raw = path.read_text(encoding="utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    closes = []
    for row in reader:
        val = row.get("Close")
        if val:
            try:
                c = float(val)
                if c > 0.0:
                    closes.append(c)
            except ValueError:
                continue
    if len(closes) < warmup + 200:
        raise ValueError(f"Insufficient rows ({len(closes)}) downloaded for {symbol}.")
    closes_arr = np.array(closes[-max_len:], dtype=np.float64)
    rets = np.diff(np.log(closes_arr))

    # Quantile edges fit strictly on initial warmup segment (no future leakage)
    edges = np.quantile(rets[:warmup], np.linspace(0.0, 1.0, n_bins + 1))[1:-1]
    seq = np.digitize(rets, edges).astype(np.int64)
    X, y = build_lag_dataset(seq, lag=lag)
    domains = tuple([n_bins] * (lag + 1))
    labels = [f"q{i}" for i in range(n_bins)]
    return X, y, domains, labels


def load_beijing_pm25_sequence(
    *,
    n_bins: int = 6,
    warmup: int = 500,
    max_len: int = 12000,
    lag: int = 2,
) -> tuple[IntArray, IntArray, tuple[int, ...], list[str]]:
    """Hourly UCI Beijing PM2.5 air-quality levels (strictly causal warmup bins)."""
    url = (
        "https://archive.ics.uci.edu/ml/machine-learning-databases/"
        "00381/PRSA_data_2010.1.1-2014.12.31.csv"
    )
    path = _download_cached(url, "beijing_pm25.csv")
    raw = path.read_text(encoding="utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    vals = []
    for row in reader:
        v = row.get("pm2.5", "")
        if v and v.upper() != "NA":
            try:
                vals.append(float(v))
            except ValueError:
                continue
    if len(vals) < warmup + 500:
        raise ValueError(f"Insufficient PM2.5 rows ({len(vals)}).")
    arr = np.array(vals[:max_len], dtype=np.float64)
    edges = np.quantile(arr[:warmup], np.linspace(0.0, 1.0, n_bins + 1))[1:-1]
    seq = np.digitize(arr, edges).astype(np.int64)
    X, y = build_lag_dataset(seq, lag=lag)
    domains = tuple([n_bins] * (lag + 1))
    labels = [f"q{i}" for i in range(n_bins)]
    return X, y, domains, labels
