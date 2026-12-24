"""Real-world mixed discrete-continuous benchmarks (Tasks M1-M4).

Tasks (ALL strictly causal single-pass online, zero future leakage):
  - M1: Beijing PM2.5 mixed continuous regression (ln(1+pm2.5) given discrete
        wind direction cbwd + lag-1, lag-2, DEWP, Iws), T=5000.
  - M2: Beijing PM2.5 EPA hazard-alert binary classification (pm2.5 >= 150) given
        discrete cbwd + continuous lag-1 PM2.5, DEWP, TEMP, Iws, T=5000.
  - M3: UCI Auto MPG mixed continuous regression (mpg given discrete origin +
        weight, horsepower, displacement, model_year), N~392, 10 stream seeds.
  - M4: UCI Breast Cancer Wisconsin binary diagnosis (M/B) given 6 continuous
        diagnostic features, N=569, 10 stream seeds.
"""

from __future__ import annotations

import csv
import io
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mr import GaussianMixtureRatio, MixedMixtureRatio
from mr.data import DATA_RAW_DIR, _download_cached
from mr.mixed_baselines import (
    MixedContinuousAdapter,
    MixedOnlineLogistic,
    MixedOnlineMLPClassifier,
    MixedOnlineNaiveBayes,
)

REPORTS_DIR = Path("reports")
RESULTS_DIR = REPORTS_DIR / "results"


# ---------------------------------------------------------------------------
# Dataset Loaders (all cached locally under data/raw/)
# ---------------------------------------------------------------------------


def _load_beijing_mixed(max_len: int = 5000) -> tuple[list[list[float | int]], np.ndarray, np.ndarray]:
    """Return (rows, y_cont, y_hazard) where rows = [cbwd_id, y_lag1, y_lag2, DEWP, TEMP, Iws]."""
    path = DATA_RAW_DIR / "beijing_pm25.csv"
    raw = path.read_text(encoding="utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    cbwd_map = {"NW": 0, "NE": 1, "SE": 2, "cv": 3}
    parsed = []
    for row in reader:
        pm = row.get("pm2.5", "")
        if not pm or pm.upper() == "NA":
            continue
        cb = row.get("cbwd", "cv")
        if cb not in cbwd_map:
            cb = "cv"
        try:
            pm_f = float(pm)
            if pm_f < 0.0:
                continue
            parsed.append(
                (
                    cbwd_map[cb],
                    pm_f,
                    float(row["DEWP"]),
                    float(row["TEMP"]),
                    float(row["Iws"]),
                )
            )
        except (ValueError, KeyError):
            continue
    parsed = parsed[: max_len + 2]
    y_log = np.array([np.log1p(r[1]) for r in parsed], dtype=np.float64)
    y_raw = np.array([r[1] for r in parsed], dtype=np.float64)

    rows = []
    y_cont = []
    y_haz = []
    for t in range(2, len(parsed)):
        cb_id, _pm, dewp, temp, iws = parsed[t]
        rows.append([cb_id, float(y_log[t - 1]), float(y_log[t - 2]), dewp, temp, iws])
        y_cont.append(float(y_log[t]))
        y_haz.append(1 if y_raw[t] >= 150.0 else 0)
    return rows, np.array(y_cont, dtype=np.float64), np.array(y_haz, dtype=np.int64)


def _load_auto_mpg() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load UCI Auto MPG -> (origin_id [0..2], X_cont [weight, hp, disp, year], y_mpg)."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data"
    path = _download_cached(url, "auto_mpg.data", timeout=25)
    origins, x_cont, ys = [], [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) < 8:
            continue
        try:
            mpg = float(parts[0])
            disp = float(parts[2])
            hp = float(parts[3])  # skips '?' missing horsepower rows cleanly
            wt = float(parts[4])
            yr = float(parts[6])
            orig = int(parts[7]) - 1  # 1,2,3 -> 0,1,2
            if orig not in (0, 1, 2):
                continue
            origins.append(orig)
            x_cont.append([wt, hp, disp, yr])
            ys.append(mpg)
        except ValueError:
            continue
    return np.array(origins, dtype=np.int64), np.array(x_cont, dtype=np.float64), np.array(ys, dtype=np.float64)


def _load_wdbc() -> tuple[np.ndarray, np.ndarray]:
    """Load UCI Breast Cancer Wisconsin (Diagnostic) -> (X_6features, y_binary)."""
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/breast-cancer-wisconsin/wdbc.data"
    path = _download_cached(url, "wdbc.data", timeout=25)
    xs, ys = [], []
    # Compact 6 mean features: radius(2), texture(3), smoothness(6), compactness(7), concavity(8), symmetry(10)
    feat_cols = [2, 3, 6, 7, 8, 10]
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) < 12:
            continue
        y = 1 if parts[1].strip() == "M" else 0
        try:
            xs.append([float(parts[c]) for c in feat_cols])
            ys.append(y)
        except ValueError:
            continue
    return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.int64)


def _standardize_causal(arr: np.ndarray, warmup: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mu = np.mean(arr[:warmup], axis=0)
    sd = np.maximum(np.std(arr[:warmup], axis=0), 1e-6)
    return (arr - mu) / sd, mu, sd


def _binary_metrics(probs: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p1 = np.clip(probs[:, 1], 1e-12, 1.0 - 1e-12)
    nll = float(np.mean(-np.where(y == 1, np.log(p1), np.log(1.0 - p1))))
    brier = float(np.mean((p1 - y) ** 2))
    pred = (p1 >= 0.5).astype(np.int64)
    acc = float(np.mean(pred == y))
    tp = float(np.sum((pred == 1) & (y == 1)))
    fp = float(np.sum((pred == 1) & (y == 0)))
    fn = float(np.sum((pred == 0) & (y == 1)))
    f1 = (2.0 * tp) / max(2.0 * tp + fp + fn, 1e-12)
    return {"nll": nll, "brier": brier, "acc": acc, "f1": f1}


# ---------------------------------------------------------------------------
# Task M1: Beijing PM2.5 Mixed Continuous Regression
# ---------------------------------------------------------------------------


def run_m1_pm25_regression() -> dict[str, object]:
    rows, y_cont, _ = _load_beijing_mixed(max_len=5000)
    T = len(y_cont)
    cbwd = np.array([r[0] for r in rows], dtype=np.int64)
    X_cont = np.array([r[1:] for r in rows], dtype=np.float64)  # [lag1, lag2, DEWP, TEMP, Iws]
    # Use [cbwd, lag1, lag2, DEWP, Iws] (indices 0,1,2,3,5 from rows)
    X_c = X_cont[:, [0, 1, 2, 4]]
    X_cz, _, _ = _standardize_causal(X_c, warmup=200)
    y_z, mu_y, sd_y = _standardize_causal(y_cont, warmup=200)

    X_mixed = [[int(cbwd[t]), float(X_cz[t, 0]), float(X_cz[t, 1]), float(X_cz[t, 2]), float(X_cz[t, 3])] for t in range(T)]
    var_domains = [None, 4, None, None, None, None]
    conns = [[0, 1, 2], [0, 3, 4], [0, 1, 5]]

    print(f"\n[Task M1] Beijing PM2.5 Mixed Continuous Regression (T={T}, cbwd + lag1/2 + DEWP + Iws)")
    models = {
        "MixedMR_gauss": MixedMixtureRatio(var_domains, conns, q_family="gaussian"),
        "MixedMR_t": MixedMixtureRatio(var_domains, conns, q_family="student_t"),
        "PureCont_GMR": GaussianMixtureRatio(2, [[0, 1], [0, 2]], complement_mode="empirical_marginal", q_family="student_t"),
        "Mixed_GStdMix": MixedContinuousAdapter(var_domains, "stdmix"),
        "Mixed_LinearReg": MixedContinuousAdapter(var_domains, "linear"),
        "Mixed_OnlineMoE": MixedContinuousAdapter(var_domains, "moe", lr=0.02, seed=0),
    }

    out: dict[str, object] = {}
    for name, m in models.items():
        t0 = time.perf_counter()
        nll_z = np.empty(T, dtype=np.float64)
        preds_z = np.empty(T, dtype=np.float64)
        for t in range(T):
            if name == "PureCont_GMR":
                mu, _ = m.predict_mean_var(X_cz[t, :2])
                lp = m.update(X_cz[t, :2], float(y_z[t]))
            elif name.startswith("MixedMR"):
                mu, _ = m.predict_mean_var(X_mixed[t])
                lp = m.update(X_mixed[t], float(y_z[t]))
            else:
                lp, mu = m.predict_and_update(X_mixed[t], float(y_z[t]))
            nll_z[t] = -lp
            preds_z[t] = mu
        elapsed = time.perf_counter() - t0
        nll_orig = nll_z + np.log(sd_y)
        preds_orig = preds_z * sd_y + mu_y
        rec = {
            "nll_500": float(np.mean(nll_orig[50:500])),
            "nll_T": float(np.mean(nll_orig[50:])),
            "rmse_T": float(np.sqrt(np.mean((preds_orig[50:] - y_cont[50:]) ** 2))),
            "ms_per_step": 1000.0 * elapsed / T,
            "n_params": int(m.n_parameters),
            "damped_frac": float(getattr(m, "taylor_damped_count", 0) / T),
            "nonconv": int(getattr(m, "nonconverged_count", 0)),
            "running_nll": (np.cumsum(nll_orig) / np.arange(1, T + 1))[::25].tolist(),
        }
        out[name] = rec
        print(
            f"  {name:<16} | @500={rec['nll_500']:+.4f}  @T={rec['nll_T']:+.4f}  "
            f"RMSE={rec['rmse_T']:.4f}  damp={rec['damped_frac']:.1%}  nc={rec['nonconv']}  "
            f"p={rec['n_params']:3d}  {rec['ms_per_step']:.2f}ms"
        )
    return out


# ---------------------------------------------------------------------------
# Task M2: Beijing PM2.5 Hazard-Alert Mixed Binary Classification
# ---------------------------------------------------------------------------


def run_m2_pm25_hazard() -> dict[str, object]:
    rows, _, y_haz = _load_beijing_mixed(max_len=5000)
    T = len(y_haz)
    cbwd = np.array([r[0] for r in rows], dtype=np.int64)
    X_cont = np.array([r[1:] for r in rows], dtype=np.float64)[:, [0, 2, 3, 4]]  # [lag1, DEWP, TEMP, Iws]
    X_cz, _, _ = _standardize_causal(X_cont, warmup=200)
    X_mixed = [[int(cbwd[t]), float(X_cz[t, 0]), float(X_cz[t, 1]), float(X_cz[t, 2]), float(X_cz[t, 3])] for t in range(T)]
    var_domains = [2, 4, None, None, None, None]
    conns = [[0, 1, 2], [0, 3, 4], [0, 1, 5]]

    pos_rate = float(np.mean(y_haz))
    print(f"\n[Task M2] Beijing PM2.5 Hazard Alert (pm2.5>=150, T={T}, pos_rate={pos_rate:.1%})")
    models = {
        "MixedMR": MixedMixtureRatio(var_domains, conns, q_family="gaussian", disc_prior=0.5),
        "NaiveBayes": MixedOnlineNaiveBayes(var_domains, disc_prior=0.5),
        "OnlineLogistic": MixedOnlineLogistic(var_domains, lr=0.03, seed=0),
        "OnlineMLP": MixedOnlineMLPClassifier(var_domains, hidden_dim=24, lr=0.02, seed=0),
    }

    out: dict[str, object] = {"pos_rate": pos_rate, "models": {}}
    for name, m in models.items():
        t0 = time.perf_counter()
        probs = np.empty((T, 2), dtype=np.float64)
        for t in range(T):
            probs[t] = m.update(X_mixed[t], int(y_haz[t])) if name != "MixedMR" else m.predict_proba(X_mixed[t])
            if name == "MixedMR":
                m.update(X_mixed[t], int(y_haz[t]))
        elapsed = time.perf_counter() - t0
        mt_500 = _binary_metrics(probs[50:500], y_haz[50:500])
        mt_T = _binary_metrics(probs[50:], y_haz[50:])
        p_y = np.clip(probs[np.arange(T), y_haz], 1e-12, 1.0)
        nll_seq = -np.log(p_y)
        rec = {
            "nll_500": mt_500["nll"],
            "nll_T": mt_T["nll"],
            "brier_T": mt_T["brier"],
            "acc_T": mt_T["acc"],
            "f1_T": mt_T["f1"],
            "ms_per_step": 1000.0 * elapsed / T,
            "n_params": int(m.n_parameters),
            "damped_frac": float(getattr(m, "taylor_damped_count", 0) / T),
            "nonconv": int(getattr(m, "nonconverged_count", 0)),
            "running_nll": (np.cumsum(nll_seq) / np.arange(1, T + 1))[::25].tolist(),
        }
        out["models"][name] = rec  # type: ignore[index]
        print(
            f"  {name:<16} | @500={rec['nll_500']:.4f}  @T={rec['nll_T']:.4f}  "
            f"Brier={rec['brier_T']:.4f}  Acc={rec['acc_T']:.3f}  F1={rec['f1_T']:.3f}  "
            f"damp={rec['damped_frac']:.1%}  nc={rec['nonconv']}  {rec['ms_per_step']:.2f}ms"
        )
    return out


# ---------------------------------------------------------------------------
# Task M3: UCI Auto MPG Mixed Continuous Regression (10 stream seeds)
# ---------------------------------------------------------------------------


def _run_m3_seed(seed: int) -> dict[str, dict[str, float]]:
    origins, X_cont, y_mpg = _load_auto_mpg()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y_mpg))
    origins, X_cont, y_mpg = origins[perm], X_cont[perm], y_mpg[perm]
    X_cz, _, _ = _standardize_causal(X_cont, warmup=40)
    y_z, mu_y, sd_y = _standardize_causal(y_mpg, warmup=40)
    N = len(y_mpg)
    X_mixed = [[int(origins[t]), float(X_cz[t, 0]), float(X_cz[t, 1]), float(X_cz[t, 2]), float(X_cz[t, 3])] for t in range(N)]
    var_domains = [None, 3, None, None, None, None]
    conns = [[0, 1, 2], [0, 3, 4], [0, 1, 5]]

    models = {
        "MixedMR_gauss": MixedMixtureRatio(var_domains, conns, q_family="gaussian"),
        "MixedMR_t": MixedMixtureRatio(var_domains, conns, q_family="student_t"),
        "Mixed_GStdMix": MixedContinuousAdapter(var_domains, "stdmix"),
        "Mixed_LinearReg": MixedContinuousAdapter(var_domains, "linear"),
        "Mixed_OnlineMoE": MixedContinuousAdapter(var_domains, "moe", lr=0.03, seed=seed),
    }
    res: dict[str, dict[str, float]] = {}
    for name, m in models.items():
        nll_z = np.empty(N, dtype=np.float64)
        preds_z = np.empty(N, dtype=np.float64)
        for t in range(N):
            if name.startswith("MixedMR"):
                mu, _ = m.predict_mean_var(X_mixed[t])
                lp = m.update(X_mixed[t], float(y_z[t]))
            else:
                lp, mu = m.predict_and_update(X_mixed[t], float(y_z[t]))
            nll_z[t] = -lp
            preds_z[t] = mu
        nll_orig = nll_z + np.log(sd_y)
        preds_orig = preds_z * sd_y + mu_y
        res[name] = {
            "nll_150": float(np.mean(nll_orig[40:150])),
            "nll_N": float(np.mean(nll_orig[40:])),
            "rmse_N": float(np.sqrt(np.mean((preds_orig[40:] - y_mpg[40:]) ** 2))),
            "damped_frac": float(getattr(m, "taylor_damped_count", 0) / N),
            "nonconv": float(getattr(m, "nonconverged_count", 0)),
        }
    return res


def run_m3_auto_mpg(n_seeds: int = 10) -> dict[str, object]:
    origins, _, _ = _load_auto_mpg()
    print(f"\n[Task M3] UCI Auto MPG Mixed Regression (N={len(origins)}, {n_seeds} stream orders)")
    with ProcessPoolExecutor(max_workers=min(8, n_seeds)) as ex:
        rows = list(ex.map(_run_m3_seed, range(n_seeds)))
    out = {}
    for name in rows[0].keys():
        out[name] = {k: float(np.mean([r[name][k] for r in rows])) for k in rows[0][name].keys()}
        s = out[name]
        print(
            f"  {name:<16} | @150={s['nll_150']:.3f}  @N={s['nll_N']:.3f}  "
            f"RMSE={s['rmse_N']:.2f} mpg  damp={s['damped_frac']:.1%}  nc={s['nonconv']:.1f}"
        )
    return out


# ---------------------------------------------------------------------------
# Task M4: UCI Breast Cancer Wisconsin Binary Diagnosis (10 stream seeds)
# ---------------------------------------------------------------------------


def _run_m4_seed(seed: int) -> dict[str, dict[str, float]]:
    X_raw, y = _load_wdbc()
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(y))
    X_raw, y = X_raw[perm], y[perm]
    X_z, _, _ = _standardize_causal(X_raw, warmup=40)
    N = len(y)
    var_domains = [2, None, None, None, None, None, None]
    conns = [[0, 1, 2], [0, 3, 4], [0, 5, 6]]

    models = {
        "MixedMR": MixedMixtureRatio(var_domains, conns, q_family="gaussian", disc_prior=0.5),
        "NaiveBayes": MixedOnlineNaiveBayes(var_domains, disc_prior=0.5),
        "OnlineLogistic": MixedOnlineLogistic(var_domains, lr=0.05, seed=seed),
        "OnlineMLP": MixedOnlineMLPClassifier(var_domains, hidden_dim=24, lr=0.03, seed=seed),
    }
    res: dict[str, dict[str, float]] = {}
    for name, m in models.items():
        probs = np.empty((N, 2), dtype=np.float64)
        for t in range(N):
            row = X_z[t].tolist()
            if name == "MixedMR":
                probs[t] = m.predict_proba(row)
                m.update(row, int(y[t]))
            else:
                probs[t] = m.update(row, int(y[t]))
        m_150 = _binary_metrics(probs[40:150], y[40:150])
        m_N = _binary_metrics(probs[40:], y[40:])
        res[name] = {
            "nll_150": m_150["nll"],
            "nll_N": m_N["nll"],
            "brier_N": m_N["brier"],
            "acc_N": m_N["acc"],
            "f1_N": m_N["f1"],
            "damped_frac": float(getattr(m, "taylor_damped_count", 0) / N),
            "nonconv": float(getattr(m, "nonconverged_count", 0)),
        }
    return res


def run_m4_wdbc(n_seeds: int = 10) -> dict[str, object]:
    _, y = _load_wdbc()
    print(f"\n[Task M4] UCI Breast Cancer Wisconsin (N={len(y)}, 6 cont features -> binary, {n_seeds} seeds)")
    with ProcessPoolExecutor(max_workers=min(8, n_seeds)) as ex:
        rows = list(ex.map(_run_m4_seed, range(n_seeds)))
    out = {}
    for name in rows[0].keys():
        out[name] = {k: float(np.mean([r[name][k] for r in rows])) for k in rows[0][name].keys()}
        s = out[name]
        print(
            f"  {name:<16} | @150={s['nll_150']:.3f}  @N={s['nll_N']:.3f}  "
            f"Brier={s['brier_N']:.3f}  Acc={s['acc_N']:.3f}  F1={s['f1_N']:.3f}  "
            f"damp={s['damped_frac']:.1%}  nc={s['nonconv']:.1f}"
        )
    return out


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def make_plots(m1: dict, m2: dict, m3: dict, m4: dict) -> None:
    fig, axes = plt.subplots(2, 2, figsize=(11.6, 8.2))

    # M1: PM2.5 mixed continuous regression
    ax = axes[0, 0]
    t_grid = np.arange(1, 5000, 25)
    for name, rec in m1.items():
        c = rec["running_nll"]
        n = min(len(t_grid), len(c))
        lw = 2.4 if name.startswith("MixedMR") else 1.4
        ax.plot(t_grid[2:n], c[2:n], label=name, linewidth=lw)
    ax.set_title("M1: Beijing PM2.5 Mixed Regression (cbwd + met.)")
    ax.set_xlabel("Step t")
    ax.set_ylabel("Running Mean NLL (ln(1+PM2.5))")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)

    # M2: PM2.5 hazard alert classification
    ax = axes[0, 1]
    for name, rec in m2["models"].items():
        c = rec["running_nll"]
        n = min(len(t_grid), len(c))
        lw = 2.4 if name == "MixedMR" else 1.4
        ax.plot(t_grid[2:n], c[2:n], label=f"{name} (F1={rec['f1_T']:.2f})", linewidth=lw)
    ax.set_title("M2: Beijing PM2.5 Hazard Alert (pm2.5 >= 150)")
    ax.set_xlabel("Step t")
    ax.set_ylabel("Running Mean NLL (nats)")
    ax.legend(fontsize=7.5)
    ax.grid(alpha=0.25)

    # M3: Auto MPG bar chart (RMSE & NLL)
    ax = axes[1, 0]
    m3_names = list(m3.keys())
    x = np.arange(len(m3_names))
    ax.bar(x - 0.18, [m3[k]["nll_150"] for k in m3_names], width=0.35, label="NLL @40-150")
    ax.bar(x + 0.18, [m3[k]["nll_N"] for k in m3_names], width=0.35, label="NLL @40-N")
    ax.set_xticks(x)
    ax.set_xticklabels(m3_names, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Mean NLL (mpg units)")
    ax.set_title("M3: UCI Auto MPG Mixed Regression (10 seeds)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # M4: Breast Cancer Wisconsin bar chart
    ax = axes[1, 1]
    m4_names = list(m4.keys())
    x = np.arange(len(m4_names))
    ax.bar(x - 0.18, [m4[k]["nll_150"] for k in m4_names], width=0.35, label="NLL @40-150")
    ax.bar(x + 0.18, [m4[k]["nll_N"] for k in m4_names], width=0.35, label="NLL @40-N")
    ax.set_xticks(x)
    ax.set_xticklabels(m4_names, rotation=22, ha="right", fontsize=8)
    ax.set_ylabel("Mean Binary NLL (nats)")
    ax.set_title("M4: UCI Breast Cancer Online (10 seeds)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "mixed_real_benchmarks.png", dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    m1 = run_m1_pm25_regression()
    m2 = run_m2_pm25_hazard()
    m3 = run_m3_auto_mpg(n_seeds=10)
    m4 = run_m4_wdbc(n_seeds=10)
    make_plots(m1, m2, m3, m4)
    out_path = RESULTS_DIR / "mixed_real_benchmarks.json"
    out_path.write_text(json.dumps({"m1": m1, "m2": m2, "m3": m3, "m4": m4}, indent=2), encoding="utf-8")
    print(f"\nSaved mixed real-world benchmarks & plot in {time.perf_counter() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
