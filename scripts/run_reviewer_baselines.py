"""Comprehensive 3-regime benchmark comparing Mixture Ratio vs. all opponent-requested families.

Regime A — Strict O(1)-Memory Single-Pass Online Streaming (apples-to-apples capacity):
  - GMR_t_pair      : sparse 1-lag pairwise components ([[0,1],[0,2]] / [[0,1],[0,2],[0,3]])
  - GMR_t_bigram    : intermediate 2-lag structure ([[0,1,2],[0,1,3]], real streams)
  - GMR_t_full      : full-joint matched capacity ([[0,1,2]]*2 / [[0,1,2,3]]*3)
  - GStdMix_pair    : sparse constant-weight Bayesian mixture
  - GStdMix_full    : full-joint matched constant-weight control
  - GenMoE_OnlineEM : Generative MoE / CWM / GMAR via Online EM (Cappé & Moulines 2009)
  - DiscMoE_1pass   : Discriminative softmax-gated MoE (Jacobs et al. 1991)
  - GaussianPC_Online : 2-layer Gaussian SPN / Probabilistic Circuit (Choi et al. 2020)
  - CondFlow_1pass  : Conditional Mixture-of-Logistics Normalizing Flow (1-pass Adam)
  - LinearAR        : Conjugate Bayesian Linear AR

Regime B — Pure Frozen Offline Train/Test Fairness (same 40% chronological test tail):
  Evaluates BOTH small-data (N_train = 200) AND abundant-data (N_train = 60% prefix)
  comparing 1-pass-trained & FROZEN GMR_t_full / GStdMix_full against multi-restart
  Batch EM (GenMoE_BatchEM) and 40-epoch Adam (CondFlow_Offline).

Regime C — Causal Buffered Multi-Pass EM (O(W) memory):
  - GenMoE_WindowEM : rolling-window multi-pass Batch EM (W=500, refit every 500 steps).
"""

from __future__ import annotations

import json
import os
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mr import GaussianMixtureRatio, GaussianStandardMixture
from mr.data import DATA_RAW_DIR
from mr.gaussian_baselines import ContinuousBayesianLinearAR, ContinuousOnlineMoE
from mr.reviewer_baselines import (
    BatchGenerativeMoE,
    ConditionalNormalizingFlow,
    OnlineGaussianPC,
    OnlineGenerativeMoE,
    WindowedGenerativeMoE,
)
from mr.stats import block_bootstrap_ci, diebold_mariano_test, holm_bonferroni, paired_test

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_continuous_mr_experiments import (  # noqa: E402
    _gen_cont_rare_override,
    _gen_cont_tar,
    _load_pm25_continuous,
)
from run_extended_real_benchmarks import _load_sunspots, _load_wti  # noqa: E402

REPORTS_DIR = Path("reports")
RESULTS_DIR = REPORTS_DIR / "results"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _standardize_causal(
    X: np.ndarray, y: np.ndarray, warmup: int
) -> tuple[np.ndarray, np.ndarray, float]:
    mu_x = np.mean(X[:warmup], axis=0)
    sd_x = np.maximum(np.std(X[:warmup], axis=0), 1e-6)
    mu_y = float(np.mean(y[:warmup]))
    sd_y = max(float(np.std(y[:warmup])), 1e-6)
    return (X - mu_x) / sd_x, (y - mu_y) / sd_y, sd_y


def _try_load_uci_power(max_len: int = 5000, lag: int = 3) -> tuple[np.ndarray, np.ndarray] | None:
    zip_path = DATA_RAW_DIR / "household_power_consumption.zip"
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
    if not zip_path.exists():
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                zip_path.write_bytes(resp.read())
        except Exception as exc:
            print(f"[uci_power] Download unavailable ({exc}); skipping.", flush=True)
            return None

    vals: list[float] = []
    need = max_len + lag
    with zipfile.ZipFile(zip_path, "r") as zf:
        txt_name = zf.namelist()[0]
        with zf.open(txt_name, "r") as raw_f:
            header = raw_f.readline().decode("utf-8", errors="ignore").strip().split(";")
            try:
                col_idx = header.index("Global_active_power")
            except ValueError:
                col_idx = 2
            for line_b in raw_f:
                parts = line_b.decode("utf-8", errors="ignore").strip().split(";")
                if len(parts) <= col_idx:
                    continue
                s = parts[col_idx]
                if s and s != "?":
                    try:
                        vals.append(float(s))
                        if len(vals) >= need:
                            break
                    except ValueError:
                        continue
    if len(vals) < 1000:
        return None
    arr = np.array(vals, dtype=np.float64)
    X = np.column_stack([arr[lag - 1 - k : len(arr) - 1 - k] for k in range(lag)])
    return X, arr[lag:]


def _eval_frozen_bayesian(model: GaussianMixtureRatio | GaussianStandardMixture, X_te: np.ndarray, y_te: np.ndarray) -> np.ndarray:
    nll = np.empty(len(y_te), dtype=np.float64)
    for t in range(len(y_te)):
        nll[t] = -float(model.log_pdf(X_te[t], float(y_te[t])))
    return nll


def _run_online_suite_single(
    X: np.ndarray,
    y: np.ndarray,
    pair_conns: list[list[int]],
    full_conns: list[list[int]],
    *,
    bigram_conns: list[list[int]] | None = None,
    include_window_em: bool = False,
    sd_y: float = 1.0,
    seed: int = 0,
) -> dict[str, dict[str, object]]:
    d = X.shape[1]
    n_comp = len(full_conns)
    jitter = 0.5 if n_comp == 2 else 0.7
    log_sd = float(np.log(max(sd_y, 1e-12)))

    builders: dict[str, object] = {
        "GMR_t_pair": lambda: GaussianMixtureRatio(
            n_regressors=d,
            connections=pair_conns,
            complement_mode="empirical_marginal",
            q_family="student_t",
            init_nu=6.0,
            init_scale=1.0,
            init_v_scale=1.0,
        ),
        "GMR_t_full": lambda: GaussianMixtureRatio(
            n_regressors=d,
            connections=full_conns,
            complement_mode="empirical_marginal",
            q_family="student_t",
            init_nu=6.0,
            init_scale=1.0,
            init_v_scale=1.0,
            init_jitter=jitter,
        ),
        "GStdMix_pair": lambda: GaussianStandardMixture(
            n_regressors=d,
            connections=pair_conns,
            init_nu=6.0,
            init_scale=1.0,
            init_v_scale=1.0,
        ),
        "GStdMix_full": lambda: GaussianStandardMixture(
            n_regressors=d,
            connections=full_conns,
            init_nu=6.0,
            init_scale=1.0,
            init_v_scale=1.0,
            init_jitter=jitter,
        ),
        "GenMoE_OnlineEM": lambda: OnlineGenerativeMoE(
            n_regressors=d,
            n_components=n_comp,
            t0=20.0,
            gamma=0.65,
            ridge=1e-3,
            min_var=1e-4,
            seed=seed,
        ),
        "DiscMoE_1pass": lambda: ContinuousOnlineMoE(
            n_regressors=d,
            connections=pair_conns,
            lr=0.02,
            init_scale=1.0,
            seed=seed,
        ),
        "GaussianPC_Online": lambda: OnlineGaussianPC(
            n_regressors=d,
            n_components=max(4, 2 * n_comp),
            t0=20.0,
            gamma=0.65,
            min_var=1e-3,
            seed=seed,
        ),
        "CondFlow_1pass": lambda: ConditionalNormalizingFlow(
            n_regressors=d,
            hidden=32,
            n_mix=8,
            lr=0.01,
            weight_decay=1e-4,
            seed=seed,
        ),
        "LinearAR": lambda: ContinuousBayesianLinearAR(
            n_regressors=d,
            init_nu=6.0,
            init_scale=1.0,
            init_v_scale=1.0,
        ),
    }
    if bigram_conns is not None:
        builders["GMR_t_bigram"] = lambda: GaussianMixtureRatio(
            n_regressors=d,
            connections=bigram_conns,
            complement_mode="empirical_marginal",
            q_family="student_t",
            init_nu=6.0,
            init_scale=1.0,
            init_v_scale=1.0,
        )
    if include_window_em:
        builders["GenMoE_WindowEM"] = lambda: WindowedGenerativeMoE(
            n_regressors=d,
            n_components=n_comp,
            window_size=500,
            refit_every=500,
            n_init=3,
            max_iter=40,
            ridge=1e-3,
            min_var=1e-4,
            seed=seed,
        )

    out: dict[str, dict[str, object]] = {}
    for name, fn in builders.items():
        m = fn()  # type: ignore[operator]
        t0 = time.perf_counter()
        nll_std, _means = m.prequential_fit_predict(X, y)
        elapsed = time.perf_counter() - t0
        nll_orig = nll_std + log_sd
        out[name] = {
            "nll_seq": nll_orig,
            "ms_per_step": 1000.0 * elapsed / len(y),
            "total_s": elapsed,
            "n_params": int(m.n_parameters),
            "nonconv": int(getattr(m, "nonconverged_count", 0)),
            "damped_frac": float(getattr(m, "taylor_damped_count", 0)) / max(len(y), 1),
            "finite": bool(np.all(np.isfinite(nll_orig))),
        }
    return out


# ---------------------------------------------------------------------------
# Worker Functions (ProcessPoolExecutor-friendly)
# ---------------------------------------------------------------------------


def _synthetic_seed_worker(args: tuple[str, int, int]) -> tuple[str, int, dict[str, dict[str, object]]]:
    cname, seed, t_steps = args
    if cname == "cont_rare_lag2":
        X, y = _gen_cont_rare_override(t_steps, 2, 100 + seed)
    else:
        X, y = _gen_cont_tar(t_steps, 100 + seed)
    pair_conns = [[0, 1], [0, 2]]
    full_conns = [[0, 1, 2], [0, 1, 2]]
    res = _run_online_suite_single(X, y, pair_conns, full_conns, sd_y=1.0, seed=seed)
    compact: dict[str, dict[str, object]] = {}
    for mn, info in res.items():
        seq = info["nll_seq"]
        assert isinstance(seq, np.ndarray)
        compact[mn] = {
            "nll_200": float(np.mean(seq[:200])),
            "nll_T": float(np.mean(seq)),
            "ms_per_step": float(info["ms_per_step"]),
            "n_params": int(info["n_params"]),
            "nonconv": int(info["nonconv"]),
            "damped_frac": float(info["damped_frac"]),
            "cum_curve": np.cumsum(seq).tolist(),
        }
    return cname, seed, compact


def _real_stream_worker(args: tuple[str, np.ndarray, np.ndarray, int]) -> tuple[str, dict[str, object]]:
    name, X_raw, y_raw, warmup = args
    T = len(y_raw)
    split = int(T * 0.6)
    X, y, sd_y = _standardize_causal(X_raw, y_raw, warmup=warmup)
    log_sd = float(np.log(max(sd_y, 1e-12)))

    pair_conns = [[0, 1], [0, 2], [0, 3]]
    bigram_conns = [[0, 1, 2], [0, 1, 3]]
    full_conns = [[0, 1, 2, 3], [0, 1, 2, 3], [0, 1, 2, 3]]

    # Regimes A + C: strictly single-pass online + causal rolling-window EM
    on_res = _run_online_suite_single(
        X,
        y,
        pair_conns,
        full_conns,
        bigram_conns=bigram_conns,
        include_window_em=True,
        sd_y=sd_y,
        seed=0,
    )
    nll_map: dict[str, np.ndarray] = {k: v["nll_seq"] for k, v in on_res.items()}  # type: ignore[misc]

    # Regime B: Pure frozen offline fairness at BOTH N_train = 200 AND N_train = 60% (split)
    X_te, y_te = X[split:], y[split:]
    offline_regimes: dict[str, dict[str, object]] = {}
    offline_nll_seqs: dict[str, dict[str, np.ndarray]] = {}

    for tag, n_tr in [("small_200", 200), ("full_60pct", split)]:
        X_tr, y_tr = X[:n_tr], y[:n_tr]
        reg_out: dict[str, object] = {}
        reg_seqs: dict[str, np.ndarray] = {}

        # 1. GMR_t_full (1 single pass on [0:n_tr], then FROZEN on tail40)
        t0 = time.perf_counter()
        gmr_f = GaussianMixtureRatio(
            n_regressors=3,
            connections=full_conns,
            complement_mode="empirical_marginal",
            q_family="student_t",
            init_nu=6.0,
            init_scale=1.0,
            init_v_scale=1.0,
            init_jitter=0.7,
        )
        gmr_f.prequential_fit_predict(X_tr, y_tr)
        tr_s = time.perf_counter() - t0
        nll_te = _eval_frozen_bayesian(gmr_f, X_te, y_te) + log_sd
        reg_seqs["GMR_t_full_frozen"] = nll_te
        reg_out["GMR_t_full_frozen"] = {
            "test_nll": float(np.mean(nll_te)),
            "train_s": float(tr_s),
            "n_params": int(gmr_f.n_parameters),
            "passes": 1,
            "nonconv": int(gmr_f.nonconverged_count),
        }

        # 2. GStdMix_full (1 single pass on [0:n_tr], then FROZEN on tail40)
        t0 = time.perf_counter()
        gsm_f = GaussianStandardMixture(
            n_regressors=3,
            connections=full_conns,
            init_nu=6.0,
            init_scale=1.0,
            init_v_scale=1.0,
            init_jitter=0.7,
        )
        gsm_f.prequential_fit_predict(X_tr, y_tr)
        tr_s = time.perf_counter() - t0
        nll_te = _eval_frozen_bayesian(gsm_f, X_te, y_te) + log_sd
        reg_seqs["GStdMix_full_frozen"] = nll_te
        reg_out["GStdMix_full_frozen"] = {
            "test_nll": float(np.mean(nll_te)),
            "train_s": float(tr_s),
            "n_params": int(gsm_f.n_parameters),
            "passes": 1,
            "nonconv": int(gsm_f.nonconverged_count),
        }

        # 3. GenMoE_BatchEM (5-restart multi-pass Batch EM on [0:n_tr])
        t0 = time.perf_counter()
        bm = BatchGenerativeMoE(
            n_regressors=3,
            n_components=3,
            n_init=5,
            max_iter=60,
            ridge=1e-3,
            min_var=1e-4,
            seed=0,
        ).fit(X_tr, y_tr)
        tr_s = time.perf_counter() - t0
        nll_te, _ = bm.eval_nll_and_means(X_te, y_te)
        nll_te = nll_te + log_sd
        reg_seqs["GenMoE_BatchEM"] = nll_te
        reg_out["GenMoE_BatchEM"] = {
            "test_nll": float(np.mean(nll_te)),
            "train_s": float(tr_s),
            "n_params": int(bm.n_parameters),
            "passes": 5,
        }

        # 4. CondFlow_Offline (40-epoch Adam on [0:n_tr])
        t0 = time.perf_counter()
        cf = ConditionalNormalizingFlow(
            n_regressors=3,
            hidden=32,
            n_mix=8,
            lr=0.01,
            weight_decay=1e-4,
            seed=0,
        ).fit_offline(X_tr, y_tr, epochs=40, batch_size=min(64, n_tr), lr=0.01)
        tr_s = time.perf_counter() - t0
        nll_te, _ = cf.eval_nll_and_means(X_te, y_te)
        nll_te = nll_te + log_sd
        reg_seqs["CondFlow_Offline"] = nll_te
        reg_out["CondFlow_Offline"] = {
            "test_nll": float(np.mean(nll_te)),
            "train_s": float(tr_s),
            "n_params": int(cf.n_parameters),
            "passes": 40,
        }

        # DM-HAC + Holm vs GMR_t_full_frozen on tail40
        ref_f = reg_seqs["GMR_t_full_frozen"]
        others_f = [k for k in reg_seqs if k != "GMR_t_full_frozen"]
        dm_f: dict[str, dict[str, float]] = {}
        raw_ps = []
        for k in others_f:
            dm = diebold_mariano_test(ref_f, reg_seqs[k])
            dm_f[k] = {kk: float(vv) for kk, vv in dm.items()}
            raw_ps.append(float(dm["p_value"]))
        for k, ap in zip(others_f, holm_bonferroni(raw_ps)):
            dm_f[k]["p_holm"] = float(ap)

        offline_regimes[tag] = {"n_train": n_tr, "models": reg_out, "dm_vs_GMR_t_full_frozen": dm_f}
        offline_nll_seqs[tag] = reg_seqs

    # DM-HAC online post-warmup: compare GMR_t_full vs every other online/window model
    ref_on = nll_map["GMR_t_full"][warmup:]
    others_on = [k for k in nll_map if k != "GMR_t_full"]
    dm_on: dict[str, dict[str, float]] = {}
    raw_ps = []
    for k in others_on:
        dm = diebold_mariano_test(ref_on, nll_map[k][warmup:])
        diff = ref_on - nll_map[k][warmup:]
        _m, lo, hi = block_bootstrap_ci(diff, n_boot=800, seed=0)
        dm["ci_low"] = float(lo)
        dm["ci_high"] = float(hi)
        dm_on[k] = {kk: float(vv) for kk, vv in dm.items()}
        raw_ps.append(float(dm["p_value"]))
    for k, ap in zip(others_on, holm_bonferroni(raw_ps)):
        dm_on[k]["p_holm"] = float(ap)

    # DM-HAC on tail40: streaming GMR_t_full vs offline 60% Batch EM & Offline Flow
    ref_tail = nll_map["GMR_t_full"][split:]
    tail_vs_off: dict[str, dict[str, float]] = {}
    raw_ps = []
    off_keys = ["GenMoE_BatchEM", "CondFlow_Offline", "GMR_t_full_frozen"]
    for k in off_keys:
        dm = diebold_mariano_test(ref_tail, offline_nll_seqs["full_60pct"][k])
        tail_vs_off[k] = {kk: float(vv) for kk, vv in dm.items()}
        raw_ps.append(float(dm["p_value"]))
    for k, ap in zip(off_keys, holm_bonferroni(raw_ps)):
        tail_vs_off[k]["p_holm"] = float(ap)

    # Summarize compact JSON
    models_out: dict[str, dict[str, object]] = {}
    for mname, info in on_res.items():
        seq = info["nll_seq"]
        assert isinstance(seq, np.ndarray)
        running = np.cumsum(seq[warmup:]) / np.arange(1, len(seq[warmup:]) + 1)
        idx = np.linspace(0, len(running) - 1, 60, dtype=int)
        models_out[mname] = {
            "nll_200": float(np.mean(seq[:200])),
            "nll_T": float(np.mean(seq[warmup:])),
            "nll_tail40": float(np.mean(seq[split:])),
            "ms_per_step": float(info["ms_per_step"]),
            "total_s": float(info["total_s"]),
            "n_params": int(info["n_params"]),
            "nonconv": int(info["nonconv"]),
            "damped_frac": float(info["damped_frac"]),
            "finite": bool(info["finite"]),
            "running_nll": [float(running[i]) for i in idx],
            "curve_t": [int(warmup + i + 1) for i in idx],
        }

    return name, {
        "T": T,
        "warmup": warmup,
        "split": split,
        "online_models": models_out,
        "offline_regimes": offline_regimes,
        "dm_hac_online_vs_GMR_t_full": dm_on,
        "dm_hac_tail40_streaming_vs_offline60": tail_vs_off,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _plot_results(data: dict[str, object], out_path: Path) -> None:
    syn = data["synthetic"]
    real = data["real"]

    fig, axes = plt.subplots(2, 3, figsize=(16.0, 9.0))
    fig.suptitle(
        "Comprehensive 3-Regime Comparison: Strict 1-Pass Streaming, Causal Windowed EM, and Pure Offline Frozen Splits",
        fontsize=12.2,
        fontweight="bold",
        y=0.985,
    )

    # Panel (0,0): Synthetic cont_rare_lag2 & cont_tar_lag2 grouped bars (@600, 10 MC)
    ax = axes[0, 0]
    syn_models = [
        ("GMR_t_pair", "GMR\n(pair)", "#2b6cb0"),
        ("GMR_t_full", "GMR\n(full)", "#10375c"),
        ("GStdMix_full", "StdMix\n(full)", "#63b3ed"),
        ("GenMoE_OnlineEM", "GenMoE\n(O-EM)", "#2e8b57"),
        ("DiscMoE_1pass", "DiscMoE\n(1p)", "#ed7d31"),
        ("GaussianPC_Online", "PC\n(O-EM)", "#8e44ad"),
        ("CondFlow_1pass", "Flow\n(1p)", "#c0392b"),
    ]
    x = np.arange(len(syn_models))
    w = 0.37
    rare_vals = [syn["cont_rare_lag2"]["models"][k]["nll_T"] for k, _, _ in syn_models]
    tar_vals = [syn["cont_tar_lag2"]["models"][k]["nll_T"] for k, _, _ in syn_models]
    ax.bar(x - w / 2, rare_vals, width=w, color="#1f4e79", label="cont_rare_lag2")
    ax.bar(x + w / 2, tar_vals, width=w, color="#ed7d31", label="cont_tar_lag2")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for _, lbl, _ in syn_models], fontsize=7.2)
    ax.set_ylabel("Mean NLL @T=600 (10 MC, lower = better)")
    ax.set_title("Regime A (Synthetic): Sparse vs. Matched Capacity")
    ax.set_ylim(0.75, max(max(rare_vals), max(tar_vals)) + 0.14)
    ax.legend(fontsize=8, frameon=False)
    ax.grid(axis="y", alpha=0.25)

    # Panel (0,1): Regime B Small-Data Offline (N_train=200 -> frozen on tail40)
    ax = axes[0, 1]
    real_keys = [k for k in ["uci_power_lag3", "pm25_cont_lag3", "sunspots_lag3"] if k in real]
    off_keys = [
        ("GMR_t_full_frozen", "GMR_t full (1p frozen)", "#10375c"),
        ("GStdMix_full_frozen", "StdMix full (1p frozen)", "#63b3ed"),
        ("GenMoE_BatchEM", "GenMoE (Batch EM)", "#2e8b57"),
        ("CondFlow_Offline", "CondFlow (40 ep)", "#c0392b"),
    ]
    rx = np.arange(len(real_keys))
    bw = 0.19
    for idx_m, (mk, mlbl, mcol) in enumerate(off_keys):
        vals = [real[rk]["offline_regimes"]["small_200"]["models"][mk]["test_nll"] for rk in real_keys]
        # Clip crazy flow overfitting bar cleanly for readable display while annotating true value
        disp = [min(v, 2.8) for v in vals]
        bars = ax.bar(rx + (idx_m - 1.5) * bw, disp, width=bw, color=mcol, label=mlbl)
        for b, v in zip(bars, vals):
            if v > 2.8:
                ax.text(b.get_x() + b.get_width() / 2, 2.72, f"{v:.1f}↑", ha="center", va="top", fontsize=6.5, color="white", fontweight="bold")
    ax.set_xticks(rx)
    ax.set_xticklabels([rk.replace("_lag3", "").replace("_cont", "") for rk in real_keys], fontsize=8.5)
    ax.set_ylabel("Frozen 40% Test-Tail NLL (lower = better)")
    ax.set_title("Regime B (Small-Data Offline: N_train = 200)")
    ax.legend(fontsize=7.2, frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    # Panel (0,2): Regime B Abundant-Data (60% train -> frozen tail40) vs Streaming GMR
    ax = axes[0, 2]
    ab_keys = [
        ("GMR_t_full_stream", "GMR_t full (1p stream)", "#10375c"),
        ("GMR_t_full_frozen", "GMR_t full (1p frozen)", "#2b6cb0"),
        ("GStdMix_full_frozen", "StdMix full (1p frozen)", "#63b3ed"),
        ("GenMoE_BatchEM", "GenMoE (Batch EM 60%)", "#2e8b57"),
        ("CondFlow_Offline", "CondFlow (40 ep 60%)", "#c0392b"),
    ]
    bw2 = 0.16
    for idx_m, (mk, mlbl, mcol) in enumerate(ab_keys):
        vals = []
        for rk in real_keys:
            if mk == "GMR_t_full_stream":
                vals.append(real[rk]["online_models"]["GMR_t_full"]["nll_tail40"])
            else:
                vals.append(real[rk]["offline_regimes"]["full_60pct"]["models"][mk]["test_nll"])
        ax.bar(rx + (idx_m - 2.0) * bw2, vals, width=bw2, color=mcol, label=mlbl)
    ax.set_xticks(rx)
    ax.set_xticklabels([rk.replace("_lag3", "").replace("_cont", "") for rk in real_keys], fontsize=8.5)
    ax.set_ylabel("40% Test-Tail NLL (lower = better)")
    ax.set_title("Regime B (Abundant-Data: N_train = 60%)")
    ax.legend(fontsize=6.9, frameon=True, facecolor="white", framealpha=0.9, loc="lower right")
    ax.grid(axis="y", alpha=0.25)

    # Bottom row: Per-dataset full comparison across Regimes A, C, and B (60%) on tail40
    bar_spec = [
        ("GMR_t_pair", "GMR\npair", "#4a90d9", "on"),
        ("GMR_t_full", "GMR\nfull", "#10375c", "on"),
        ("GStdMix_full", "StdMix\nfull", "#7fb3d5", "on"),
        ("GenMoE_OnlineEM", "GenMoE\nO-EM", "#2e8b57", "on"),
        ("GenMoE_WindowEM", "GenMoE\nWinEM", "#196f3d", "on"),
        ("DiscMoE_1pass", "Disc\nMoE", "#ed7d31", "on"),
        ("CondFlow_1pass", "Flow\n1-pass", "#e74c3c", "on"),
        ("GenMoE_BatchEM", "GenMoE\nBatch*", "#1c2833", "off"),
        ("CondFlow_Offline", "Flow\n40ep*", "#7b241c", "off"),
    ]
    for j, rk in enumerate(real_keys[:3]):
        ax = axes[1, j]
        rinfo = real[rk]
        vals = []
        cols = []
        lbls = []
        for k, lbl, col, kind in bar_spec:
            if kind == "on":
                vals.append(rinfo["online_models"][k]["nll_tail40"])
            else:
                vals.append(rinfo["offline_regimes"]["full_60pct"]["models"][k]["test_nll"])
            cols.append(col)
            lbls.append(lbl)
        bx = np.arange(len(vals))
        ax.bar(bx, vals, color=cols, edgecolor="white", linewidth=0.5)
        ax.set_xticks(bx)
        ax.set_xticklabels(lbls, fontsize=6.4)
        ax.set_ylabel("Mean NLL on 40% test tail")
        ax.set_title(f"{rk} (T={rinfo['T']}) — All 3 Regimes")
        lo, hi = min(vals), max(vals)
        span = max(hi - lo, 0.15)
        ax.set_ylim(lo - 0.12 * span, hi + 0.18 * span)
        ax.axhline(rinfo["online_models"]["GMR_t_full"]["nll_tail40"], color="#10375c", ls="--", lw=0.9, alpha=0.75)
        ax.grid(axis="y", alpha=0.25)

    fig.text(
        0.5,
        0.01,
        "*Offline Batch EM (5 restarts) & Offline Flow (40 epochs) trained on first 60% prefix; WinEM refits Batch EM on a rolling W=500 window; all other models are strictly 1-pass O(1)-memory.",
        ha="center",
        fontsize=8,
        style="italic",
        color="#444444",
    )
    plt.tight_layout(rect=[0.0, 0.03, 1.0, 0.955])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"\nSaved figure to {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    # 1. Parallel synthetic suite (20 tasks = 2 datasets x 10 seeds)
    print("[1/2] Running synthetic non-MR suite (10 MC x 2 datasets, parallel) ...", flush=True)
    syn_jobs = [(c, s, 600) for c in ("cont_rare_lag2", "cont_tar_lag2") for s in range(10)]
    syn_raw: dict[str, list[dict[str, dict[str, object]]]] = {"cont_rare_lag2": [], "cont_tar_lag2": []}
    with ProcessPoolExecutor(max_workers=6) as ex:
        for cname, _seed, compact in ex.map(_synthetic_seed_worker, syn_jobs):
            syn_raw[cname].append(compact)

    synthetic: dict[str, object] = {}
    for cname, runs in syn_raw.items():
        print(f"\n[synthetic] {cname} (10 MC, T=600)", flush=True)
        model_names = list(runs[0].keys())
        ref_name = "GMR_t_pair" if cname == "cont_rare_lag2" else "GMR_t_full"
        ref_arr = np.array([r[ref_name]["nll_T"] for r in runs], dtype=np.float64)
        others = [m for m in model_names if m != ref_name]
        tests: dict[str, dict[str, float]] = {}
        raw_ps = []
        for k in others:
            pt = paired_test(ref_arr, np.array([r[k]["nll_T"] for r in runs], dtype=np.float64))
            tests[k] = {
                "diff_mean": float(pt["mean_diff"]),
                "win_rate": float(pt["win_rate_a"]),
                "p_value": float(pt["wilcoxon_p"]),
            }
            raw_ps.append(float(pt["wilcoxon_p"]))
        for k, ap in zip(others, holm_bonferroni(raw_ps)):
            tests[k]["p_holm"] = float(ap)

        summary = {}
        for m in model_names:
            c_mat = np.stack([np.asarray(r[m]["cum_curve"], dtype=np.float64) for r in runs], axis=0)
            c_mean = np.mean(c_mat, axis=0)
            idx = np.linspace(0, len(c_mean) - 1, 60, dtype=int)
            summary[m] = {
                "nll_200": float(np.mean([r[m]["nll_200"] for r in runs])),
                "nll_T": float(np.mean([r[m]["nll_T"] for r in runs])),
                "nll_T_std": float(np.std([r[m]["nll_T"] for r in runs])),
                "ms_per_step": float(np.mean([r[m]["ms_per_step"] for r in runs])),
                "n_params": int(runs[0][m]["n_params"]),
                "nonconv": int(sum(int(r[m]["nonconv"]) for r in runs)),
                "damped_frac": float(np.mean([r[m]["damped_frac"] for r in runs])),
                "cum_curve": [float(c_mean[i]) for i in idx],
                "curve_t": [int(i + 1) for i in idx],
            }
            ti = tests.get(m, {})
            p_str = f" | vs {ref_name}: win={ti['win_rate']:.0%} p_holm={ti['p_holm']:.2e}" if ti else " [REF]"
            print(
                f"  {m:18s} | @200={summary[m]['nll_200']:.3f} | @T={summary[m]['nll_T']:.3f}"
                f" | {summary[m]['ms_per_step']:.2f}ms/st | p={summary[m]['n_params']}{p_str}",
                flush=True,
            )
        synthetic[cname] = {"ref_model": ref_name, "models": summary, "paired_vs_ref": tests}

    # 2. Parallel real-world streams (all 4 concurrently!)
    print("\n[2/2] Running real-world 3-regime suite (4 streams in parallel) ...", flush=True)
    real_jobs: list[tuple[str, np.ndarray, np.ndarray, int]] = []
    uci_power = _try_load_uci_power(max_len=5000, lag=3)
    if uci_power is not None:
        real_jobs.append(("uci_power_lag3", uci_power[0], uci_power[1], 200))
    X_pm, y_pm = _load_pm25_continuous(max_len=5000, lag=3)
    real_jobs.append(("pm25_cont_lag3", X_pm, y_pm, 200))
    X_sun, y_sun = _load_sunspots(lag=3)
    real_jobs.append(("sunspots_lag3", X_sun, y_sun, 200))
    X_wti, y_wti = _load_wti(max_len=5000, lag=3)
    real_jobs.append(("wti_oil_lag3", X_wti, y_wti, 200))

    real_results: dict[str, object] = {}
    with ProcessPoolExecutor(max_workers=len(real_jobs)) as ex:
        for name, res in ex.map(_real_stream_worker, real_jobs):
            real_results[name] = res
            print(f"\n[real] {name} (T={res['T']})", flush=True)
            for mn, info in res["online_models"].items():
                dm = res["dm_hac_online_vs_GMR_t_full"].get(mn, {})
                p_str = f" | DM_p_holm={dm['p_holm']:.2e}" if dm else " [REF]"
                print(
                    f"  [stream] {mn:17s} | @200={info['nll_200']:.3f} | @T={info['nll_T']:.3f}"
                    f" | tail40={info['nll_tail40']:.3f} | {info['ms_per_step']:.2f}ms/st"
                    f" | nc={info['nonconv']} damp={info['damped_frac']:.4f}{p_str}",
                    flush=True,
                )
            for tag in ("small_200", "full_60pct"):
                off = res["offline_regimes"][tag]
                print(f"  [offline {tag} -> tail40]", flush=True)
                for mn, info in off["models"].items():
                    dm = off["dm_vs_GMR_t_full_frozen"].get(mn, {})
                    p_str = f" | DM_p_holm={dm['p_holm']:.2e}" if dm else " [REF]"
                    print(
                        f"    {mn:20s} | tail40={info['test_nll']:.3f} | train={info['train_s']:.2f}s"
                        f" | p={info['n_params']}{p_str}",
                        flush=True,
                    )

    payload = {
        "meta": {
            "total_seconds": float(time.perf_counter() - t_start),
            "uci_power_included": uci_power is not None,
        },
        "synthetic": synthetic,
        "real": real_results,
    }
    json_path = RESULTS_DIR / "reviewer_baselines.json"
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved JSON to {json_path} ({payload['meta']['total_seconds']:.1f}s total)", flush=True)

    _plot_results(payload, REPORTS_DIR / "reviewer_baselines_comparison.png")


if __name__ == "__main__":
    main()
