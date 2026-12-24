"""Extended real-world benchmarks with DM-HAC, block bootstrap, and Holm-Bonferroni tests.

Time-series streams (chronological, strictly causal single-pass):
  - R1: WTI Crude Oil daily log-returns (lag=3, continuous; echoes Paper C Ref. [54])
  - R2: ETTh1 Electricity Transformer oil temperature (continuous multivariate)
  - R3: Monthly Sunspots (ln(1+sunspots), lag=3, nonlinear cyclical)
  - R4a: Seattle daily weather mixed binary rain classification
  - R4b: Seattle daily weather mixed max-temperature regression

Tabular multi-order benchmarks (15 stream permutations, paired Wilcoxon + Holm):
  - R5: Titanic mixed binary survival classification
  - R6: Pima Indians Diabetes binary classification (6 continuous clinical features)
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

from mr import GaussianMixtureRatio, GaussianStandardMixture, MixedMixtureRatio
from mr.data import _download_cached
from mr.gaussian_baselines import ContinuousBayesianLinearAR, ContinuousOnlineMoE
from mr.mixed_baselines import (
    MixedContinuousAdapter,
    MixedOnlineLogistic,
    MixedOnlineMLPClassifier,
    MixedOnlineNaiveBayes,
)
from mr.stats import (
    block_bootstrap_ci,
    diebold_mariano_test,
    holm_bonferroni,
    paired_test,
)

REPORTS_DIR = Path("reports")
RESULTS_DIR = REPORTS_DIR / "results"


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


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


def _summarize_ts_significance(
    ref_name: str,
    nll_map: dict[str, np.ndarray],
    start: int,
) -> dict[str, dict[str, float]]:
    ref_loss = nll_map[ref_name][start:]
    others = [k for k in nll_map if k != ref_name]
    out: dict[str, dict[str, float]] = {}
    raw_ps = []
    for k in others:
        dm = diebold_mariano_test(ref_loss, nll_map[k][start:])
        diff = ref_loss - nll_map[k][start:]
        _m, lo, hi = block_bootstrap_ci(diff, n_boot=1500, seed=0)
        dm["ci_low"] = lo
        dm["ci_high"] = hi
        out[k] = dm
        raw_ps.append(dm["p_value"])
    adj_ps = holm_bonferroni(raw_ps)
    for k, ap in zip(others, adj_ps):
        out[k]["p_holm"] = ap
    return out


# ---------------------------------------------------------------------------
# Cached Dataset Loaders
# ---------------------------------------------------------------------------


def _load_wti(max_len: int = 5000, lag: int = 3) -> tuple[np.ndarray, np.ndarray]:
    url = "https://raw.githubusercontent.com/datasets/oil-prices/main/data/wti-daily.csv"
    path = _download_cached(url, "wti_daily.csv", timeout=25)
    prices = []
    for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8", errors="ignore"))):
        try:
            p = float(row["Price"])
            if p > 0.0:
                prices.append(p)
        except (ValueError, KeyError, TypeError):
            continue
    arr = np.array(prices[-(max_len + lag + 1) :], dtype=np.float64)
    rets = np.diff(np.log(arr))
    X = np.column_stack([rets[lag - 1 - k : len(rets) - 1 - k] for k in range(lag)])
    return X, rets[lag:]


def _load_etth1(max_len: int = 5000) -> tuple[np.ndarray, np.ndarray]:
    url = "https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv"
    path = _download_cached(url, "etth1.csv", timeout=25)
    rows = []
    for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8", errors="ignore"))):
        try:
            rows.append((float(row["OT"]), float(row["HUFL"]), float(row["MUFL"]), float(row["LUFL"])))
        except (ValueError, KeyError, TypeError):
            continue
    rows = rows[: max_len + 2]
    arr = np.array(rows, dtype=np.float64)
    # Features: [OT_{t-1}, OT_{t-2}, HUFL_t, MUFL_t, LUFL_t]
    X = np.column_stack([arr[1:-1, 0], arr[:-2, 0], arr[2:, 1], arr[2:, 2], arr[2:, 3]])
    y = arr[2:, 0]
    return X, y


def _load_sunspots(lag: int = 3) -> tuple[np.ndarray, np.ndarray]:
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/monthly-sunspots.csv"
    path = _download_cached(url, "monthly_sunspots.csv", timeout=25)
    vals = []
    for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8", errors="ignore"))):
        try:
            v = float(row["Sunspots"])
            if v >= 0.0:
                vals.append(np.log1p(v))
        except (ValueError, KeyError, TypeError):
            continue
    arr = np.array(vals, dtype=np.float64)
    X = np.column_stack([arr[lag - 1 - k : len(arr) - 1 - k] for k in range(lag)])
    return X, arr[lag:]


def _load_seattle_weather() -> tuple[list[list[float | int]], np.ndarray, np.ndarray]:
    url = "https://raw.githubusercontent.com/vega/vega-datasets/main/data/seattle-weather.csv"
    path = _download_cached(url, "seattle_weather.csv", timeout=25)
    w_map = {"sun": 0, "fog": 1, "drizzle": 2, "rain": 3, "snow": 4}
    parsed = []
    for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8", errors="ignore"))):
        try:
            w = row["weather"].strip().lower()
            if w not in w_map:
                continue
            parsed.append(
                (
                    w_map[w],
                    float(row["temp_max"]),
                    float(row["temp_min"]),
                    float(row["wind"]),
                    float(np.log1p(max(0.0, float(row["precipitation"])))),
                )
            )
        except (ValueError, KeyError, TypeError):
            continue
    # Row t uses lag-1 weather, temp_max, temp_min, wind, log1p(precip)
    rows = []
    y_rain = []
    y_tmax = []
    for t in range(1, len(parsed)):
        wp, tm, tn, wd, pr = parsed[t - 1]
        rows.append([wp, tm, tn, wd, pr])
        y_rain.append(1 if parsed[t][0] in (2, 3) else 0)
        y_tmax.append(parsed[t][1])
    return rows, np.array(y_rain, dtype=np.int64), np.array(y_tmax, dtype=np.float64)


def _load_titanic() -> tuple[list[list[float | int]], np.ndarray]:
    url = "https://raw.githubusercontent.com/mwaskom/seaborn-data/master/titanic.csv"
    path = _download_cached(url, "titanic.csv", timeout=25)
    emb_map = {"s": 0, "c": 1, "q": 2}
    rows = []
    ys = []
    for row in csv.DictReader(io.StringIO(path.read_text(encoding="utf-8", errors="ignore"))):
        try:
            age_s = row.get("age", "").strip()
            emb_s = row.get("embarked", "").strip().lower()
            if not age_s or emb_s not in emb_map:
                continue
            pclass = int(row["pclass"]) - 1  # 1,2,3 -> 0,1,2
            sex = 1 if row["sex"].strip().lower() == "female" else 0
            emb = emb_map[emb_s]
            age = float(age_s)
            fare = float(np.log1p(max(0.0, float(row["fare"]))))
            sibsp = float(row["sibsp"])
            surv = int(row["survived"])
            rows.append([pclass, sex, emb, age, fare, sibsp])
            ys.append(surv)
        except (ValueError, KeyError, TypeError):
            continue
    return rows, np.array(ys, dtype=np.int64)


def _load_pima() -> tuple[np.ndarray, np.ndarray]:
    url = "https://raw.githubusercontent.com/jbrownlee/Datasets/master/pima-indians-diabetes.data.csv"
    path = _download_cached(url, "pima_diabetes.csv", timeout=25)
    # 6 clinical features: pregnancies(0), glucose(1), bp(2), bmi(5), pedigree(6), age(7), target(8)
    cols = [0, 1, 2, 5, 6, 7]
    xs, ys = [], []
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        if not line.strip():
            continue
        parts = line.split(",")
        if len(parts) < 9:
            continue
        try:
            xs.append([float(parts[c]) for c in cols])
            ys.append(int(float(parts[8])))
        except ValueError:
            continue
    return np.array(xs, dtype=np.float64), np.array(ys, dtype=np.int64)


# ---------------------------------------------------------------------------
# Continuous Time-Series Runner (R1, R2, R3)
# ---------------------------------------------------------------------------


def _run_cont_ts(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    conns: list[list[int]],
    warmup: int,
    eval_start: int,
    unit_label: str,
) -> dict[str, object]:
    X_z, _, _ = _standardize_causal(X, warmup=warmup)
    y_z, mu_y, sd_y = _standardize_causal(y, warmup=warmup)
    d = X.shape[1]
    T = len(y)
    print(f"\n[{name}] T={T}, d={d}, conns={conns}, eval=[{eval_start}:{T}] ({unit_label})")

    models = {
        "GMR_gauss": GaussianMixtureRatio(d, conns, complement_mode="empirical_marginal", q_family="gaussian"),
        "GMR_t": GaussianMixtureRatio(d, conns, complement_mode="empirical_marginal", q_family="student_t"),
        "GStdMix": GaussianStandardMixture(d, conns),
        "LinearAR": ContinuousBayesianLinearAR(d),
        "OnlineMoE": ContinuousOnlineMoE(d, conns, lr=0.02, seed=0),
    }

    nll_map: dict[str, np.ndarray] = {}
    out_models: dict[str, object] = {}
    for m_name, m in models.items():
        t0 = time.perf_counter()
        nll_z, preds_z = m.prequential_fit_predict(X_z, y_z)
        elapsed = time.perf_counter() - t0
        nll_orig = nll_z + np.log(sd_y)
        preds_orig = preds_z * sd_y + mu_y
        nll_map[m_name] = nll_orig
        rec = {
            "nll_mean": float(np.mean(nll_orig[eval_start:])),
            "rmse": float(np.sqrt(np.mean((preds_orig[eval_start:] - y[eval_start:]) ** 2))),
            "ms_per_step": 1000.0 * elapsed / T,
            "n_params": int(m.n_parameters),
            "damped_frac": float(getattr(m, "taylor_damped_count", 0) / T),
            "nonconv": int(getattr(m, "nonconverged_count", 0)),
            "running_nll": (np.cumsum(nll_orig) / np.arange(1, T + 1))[:: max(1, T // 200)].tolist(),
        }
        out_models[m_name] = rec
        print(
            f"  {m_name:<11} | NLL={rec['nll_mean']:+.4f}  RMSE={rec['rmse']:.4f}  "
            f"damp={rec['damped_frac']:.1%}  nc={rec['nonconv']}  {rec['ms_per_step']:.2f}ms"
        )

    # DM-HAC + block-bootstrap 95% CI relative to best GMR variant
    ref_name = "GMR_t" if out_models["GMR_t"]["nll_mean"] <= out_models["GMR_gauss"]["nll_mean"] else "GMR_gauss"  # type: ignore[index]
    sig = _summarize_ts_significance(ref_name, nll_map, eval_start)
    print(f"  DM-HAC tests ({ref_name} - Other; negative favors {ref_name}):")
    for k, st in sig.items():
        print(
            f"    vs {k:<10}: dNLL={st['mean_diff']:+.4f} [{st['ci_low']:+.4f}, {st['ci_high']:+.4f}]  "
            f"z={st['dm_stat']:+6.2f}  p_holm={st['p_holm']:.2e} (L={st['nw_lag']})"
        )

    return {"T": T, "eval_start": eval_start, "ref_model": ref_name, "models": out_models, "dm_tests": sig}


# ---------------------------------------------------------------------------
# R4: Seattle Daily Weather (Mixed Classification + Mixed Regression)
# ---------------------------------------------------------------------------


def run_r4_seattle() -> tuple[dict[str, object], dict[str, object]]:
    rows, y_rain, y_tmax = _load_seattle_weather()
    T = len(rows)
    w_prev = np.array([r[0] for r in rows], dtype=np.int64)
    X_cont = np.array([r[1:] for r in rows], dtype=np.float64)  # [tmax, tmin, wind, log_precip]
    X_cz, _, _ = _standardize_causal(X_cont, warmup=100)
    eval_start = 100

    # R4a: Mixed binary rain classification
    pos_rate = float(np.mean(y_rain))
    print(f"\n[R4a_seattle_rain] T={T}, pos_rate={pos_rate:.1%}, eval=[{eval_start}:{T}]")
    X_cls = [[int(w_prev[t]), float(X_cz[t, 0]), float(X_cz[t, 1]), float(X_cz[t, 2]), float(X_cz[t, 3])] for t in range(T)]
    vd_cls = [2, 5, None, None, None, None]
    conns_cls = [[0, 1, 5], [0, 2, 3], [0, 1, 4]]
    models_cls = {
        "MixedMR": MixedMixtureRatio(vd_cls, conns_cls, q_family="gaussian", disc_prior=0.5),
        "NaiveBayes": MixedOnlineNaiveBayes(vd_cls, disc_prior=0.5),
        "OnlineLogistic": MixedOnlineLogistic(vd_cls, lr=0.03, seed=0),
        "OnlineMLP": MixedOnlineMLPClassifier(vd_cls, hidden_dim=24, lr=0.02, seed=0),
    }
    nll_cls: dict[str, np.ndarray] = {}
    out_cls: dict[str, object] = {}
    for m_name, m in models_cls.items():
        probs = np.empty((T, 2), dtype=np.float64)
        for t in range(T):
            if m_name == "MixedMR":
                probs[t] = m.predict_proba(X_cls[t])
                m.update(X_cls[t], int(y_rain[t]))
            else:
                probs[t] = m.update(X_cls[t], int(y_rain[t]))
        p_y = np.clip(probs[np.arange(T), y_rain], 1e-12, 1.0)
        nll_seq = -np.log(p_y)
        nll_cls[m_name] = nll_seq
        mt = _binary_metrics(probs[eval_start:], y_rain[eval_start:])
        rec = {
            "nll_mean": mt["nll"],
            "brier": mt["brier"],
            "acc": mt["acc"],
            "f1": mt["f1"],
            "damped_frac": float(getattr(m, "taylor_damped_count", 0) / T),
            "nonconv": int(getattr(m, "nonconverged_count", 0)),
            "running_nll": (np.cumsum(nll_seq) / np.arange(1, T + 1))[:: max(1, T // 200)].tolist(),
        }
        out_cls[m_name] = rec
        print(
            f"  {m_name:<15} | NLL={rec['nll_mean']:.4f}  Brier={rec['brier']:.4f}  "
            f"Acc={rec['acc']:.3f}  F1={rec['f1']:.3f}  damp={rec['damped_frac']:.1%}  nc={rec['nonconv']}"
        )
    sig_cls = _summarize_ts_significance("MixedMR", nll_cls, eval_start)
    print("  DM-HAC tests (MixedMR - Other):")
    for k, st in sig_cls.items():
        print(
            f"    vs {k:<14}: dNLL={st['mean_diff']:+.4f} [{st['ci_low']:+.4f}, {st['ci_high']:+.4f}]  "
            f"z={st['dm_stat']:+6.2f}  p_holm={st['p_holm']:.2e}"
        )

    # R4b: Mixed continuous max-temperature regression
    y_z, mu_y, sd_y = _standardize_causal(y_tmax, warmup=100)
    X_reg = [[int(w_prev[t]), float(X_cz[t, 0]), float(X_cz[t, 1]), float(X_cz[t, 2])] for t in range(T)]
    vd_reg = [None, 5, None, None, None]
    conns_reg = [[0, 1, 2], [0, 2, 3], [0, 1, 4]]
    print(f"\n[R4b_seattle_tmax] T={T}, eval=[{eval_start}:{T}] (deg C)")
    models_reg = {
        "MixedMR_gauss": MixedMixtureRatio(vd_reg, conns_reg, q_family="gaussian"),
        "MixedMR_t": MixedMixtureRatio(vd_reg, conns_reg, q_family="student_t"),
        "Mixed_GStdMix": MixedContinuousAdapter(vd_reg, "stdmix"),
        "Mixed_LinearReg": MixedContinuousAdapter(vd_reg, "linear"),
        "Mixed_OnlineMoE": MixedContinuousAdapter(vd_reg, "moe", lr=0.02, seed=0),
    }
    nll_reg: dict[str, np.ndarray] = {}
    out_reg: dict[str, object] = {}
    for m_name, m in models_reg.items():
        nll_z = np.empty(T, dtype=np.float64)
        preds_z = np.empty(T, dtype=np.float64)
        for t in range(T):
            if m_name.startswith("MixedMR"):
                mu, _ = m.predict_mean_var(X_reg[t])
                lp = m.update(X_reg[t], float(y_z[t]))
            else:
                lp, mu = m.predict_and_update(X_reg[t], float(y_z[t]))
            nll_z[t] = -lp
            preds_z[t] = mu
        nll_orig = nll_z + np.log(sd_y)
        preds_orig = preds_z * sd_y + mu_y
        nll_reg[m_name] = nll_orig
        rec = {
            "nll_mean": float(np.mean(nll_orig[eval_start:])),
            "rmse": float(np.sqrt(np.mean((preds_orig[eval_start:] - y_tmax[eval_start:]) ** 2))),
            "damped_frac": float(getattr(m, "taylor_damped_count", 0) / T),
            "nonconv": int(getattr(m, "nonconverged_count", 0)),
            "running_nll": (np.cumsum(nll_orig) / np.arange(1, T + 1))[:: max(1, T // 200)].tolist(),
        }
        out_reg[m_name] = rec
        print(
            f"  {m_name:<16} | NLL={rec['nll_mean']:.4f}  RMSE={rec['rmse']:.2f} C  "
            f"damp={rec['damped_frac']:.1%}  nc={rec['nonconv']}"
        )
    ref_reg = "MixedMR_t" if out_reg["MixedMR_t"]["nll_mean"] <= out_reg["MixedMR_gauss"]["nll_mean"] else "MixedMR_gauss"  # type: ignore[index]
    sig_reg = _summarize_ts_significance(ref_reg, nll_reg, eval_start)
    print(f"  DM-HAC tests ({ref_reg} - Other):")
    for k, st in sig_reg.items():
        print(
            f"    vs {k:<15}: dNLL={st['mean_diff']:+.4f} [{st['ci_low']:+.4f}, {st['ci_high']:+.4f}]  "
            f"z={st['dm_stat']:+6.2f}  p_holm={st['p_holm']:.2e}"
        )

    return (
        {"T": T, "pos_rate": pos_rate, "models": out_cls, "dm_tests": sig_cls},
        {"T": T, "ref_model": ref_reg, "models": out_reg, "dm_tests": sig_reg},
    )


# ---------------------------------------------------------------------------
# R5 & R6: Tabular Multi-Order Classification (15 Stream Permutations)
# ---------------------------------------------------------------------------


def _run_tabular_seed(args: tuple[str, int]) -> dict[str, dict[str, float]]:
    task, seed = args
    rng = np.random.default_rng(seed)
    warmup = 50
    if task == "titanic":
        raw_rows, y = _load_titanic()
        perm = rng.permutation(len(y))
        y = y[perm]
        disc = np.array([[raw_rows[i][0], raw_rows[i][1], raw_rows[i][2]] for i in perm], dtype=np.int64)
        cont = np.array([[raw_rows[i][3], raw_rows[i][4], raw_rows[i][5]] for i in perm], dtype=np.float64)
        cont_z, _, _ = _standardize_causal(cont, warmup=warmup)
        X = [
            [int(disc[t, 0]), int(disc[t, 1]), int(disc[t, 2]), float(cont_z[t, 0]), float(cont_z[t, 1]), float(cont_z[t, 2])]
            for t in range(len(y))
        ]
        vd = [2, 3, 2, 3, None, None, None]
        conns = [[0, 1, 2], [0, 2, 4], [0, 3, 5], [0, 1, 6]]
    elif task == "pima":
        X_raw, y = _load_pima()
        perm = rng.permutation(len(y))
        X_raw, y = X_raw[perm], y[perm]
        X_z, _, _ = _standardize_causal(X_raw, warmup=warmup)
        X = X_z.tolist()
        vd = [2, None, None, None, None, None, None]
        conns = [[0, 2, 4], [0, 1, 6], [0, 3, 5]]
    else:
        raise ValueError(task)

    N = len(y)
    models = {
        "MixedMR": MixedMixtureRatio(vd, conns, q_family="gaussian", disc_prior=0.5),
        "NaiveBayes": MixedOnlineNaiveBayes(vd, disc_prior=0.5),
        "OnlineLogistic": MixedOnlineLogistic(vd, lr=0.04, seed=seed),
        "OnlineMLP": MixedOnlineMLPClassifier(vd, hidden_dim=24, lr=0.025, seed=seed),
    }
    res: dict[str, dict[str, float]] = {}
    for m_name, m in models.items():
        probs = np.empty((N, 2), dtype=np.float64)
        for t in range(N):
            if m_name == "MixedMR":
                probs[t] = m.predict_proba(X[t])
                m.update(X[t], int(y[t]))
            else:
                probs[t] = m.update(X[t], int(y[t]))
        mt = _binary_metrics(probs[warmup:], y[warmup:])
        mt["damped_frac"] = float(getattr(m, "taylor_damped_count", 0) / N)
        mt["nonconv"] = float(getattr(m, "nonconverged_count", 0))
        res[m_name] = mt
    return res


def run_tabular_task(task: str, n_seeds: int = 15, workers: int = 10) -> dict[str, object]:
    with ProcessPoolExecutor(max_workers=min(workers, n_seeds)) as ex:
        rows = list(ex.map(_run_tabular_seed, [(task, s) for s in range(n_seeds)]))
    mnames = list(rows[0].keys())
    print(f"\n[{task}] ({n_seeds} stream orders)")
    models_out: dict[str, object] = {}
    mr_nlls = np.array([r["MixedMR"]["nll"] for r in rows], dtype=np.float64)
    paired_out: dict[str, dict[str, float]] = {}
    raw_ps = []
    others = [m for m in mnames if m != "MixedMR"]
    for m in mnames:
        rec = {k: float(np.mean([r[m][k] for r in rows])) for k in rows[0][m].keys()}
        models_out[m] = rec
        print(
            f"  {m:<15} | NLL={rec['nll']:.4f}  Brier={rec['brier']:.4f}  "
            f"Acc={rec['acc']:.3f}  F1={rec['f1']:.3f}  damp={rec['damped_frac']:.1%}  nc={rec['nonconv']:.1f}"
        )
    for m in others:
        pt = paired_test(mr_nlls, np.array([r[m]["nll"] for r in rows], dtype=np.float64))
        paired_out[m] = pt
        raw_ps.append(pt["wilcoxon_p"])
    adj_ps = holm_bonferroni(raw_ps)
    print("  Wilcoxon tests (MixedMR - Other):")
    for m, ap in zip(others, adj_ps):
        paired_out[m]["p_holm"] = ap
        pt = paired_out[m]
        print(
            f"    vs {m:<14}: dNLL={pt['mean_diff']:+.4f} [{pt['ci_low']:+.4f}, {pt['ci_high']:+.4f}]  "
            f"p_holm={ap:.2e}  win={pt['win_rate_a']:.0%}"
        )
    return {"n_seeds": n_seeds, "models": models_out, "paired_tests": paired_out}


# ---------------------------------------------------------------------------
# Plotting (6-panel overview)
# ---------------------------------------------------------------------------


def make_plots(results: dict[str, object]) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(14.0, 8.0))

    ts_specs = [
        (axes[0, 0], "R1_wti_oil", "R1: WTI Oil Daily Returns (lag=3)"),
        (axes[0, 1], "R2_etth1_ot", "R2: ETTh1 Transformer Oil Temp"),
        (axes[0, 2], "R3_sunspots", "R3: Monthly Sunspots (ln(1+x))"),
        (axes[1, 0], "R4a_seattle_rain", "R4a: Seattle Rain (Mixed Cls.)"),
    ]
    for ax, key, title in ts_specs:
        d = results[key]
        T = d["T"]  # type: ignore[index]
        step = max(1, T // 200)
        t_grid = np.arange(1, T + 1)[::step]
        for m_name, rec in d["models"].items():  # type: ignore[index]
            c = rec["running_nll"]
            n = min(len(t_grid), len(c))
            lw = 2.4 if m_name.startswith(("GMR", "MixedMR")) else 1.3
            ls = "--" if "StdMix" in m_name else "-"
            ax.plot(t_grid[3:n], c[3:n], label=m_name, linewidth=lw, linestyle=ls)
        ax.set_title(title)
        ax.set_xlabel("Step t")
        ax.set_ylabel("Running Mean NLL")
        ax.legend(fontsize=7)
        ax.grid(alpha=0.25)

    for ax, key, title in [
        (axes[1, 1], "R5_titanic", "R5: Titanic Survival (15 orders)"),
        (axes[1, 2], "R6_pima", "R6: Pima Diabetes (15 orders)"),
    ]:
        d = results[key]
        mnames = list(d["models"].keys())  # type: ignore[index]
        x = np.arange(len(mnames))
        ax.bar(x, [d["models"][m]["nll"] for m in mnames])  # type: ignore[index]
        ax.set_xticks(x)
        ax.set_xticklabels(mnames, rotation=20, ha="right", fontsize=8)
        ax.set_ylabel("Mean Binary NLL (nats)")
        ax.set_title(title)
        ax.grid(axis="y", alpha=0.25)

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "extended_real_benchmarks.png", dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {}

    X_wti, y_wti = _load_wti(max_len=5000, lag=3)
    results["R1_wti_oil"] = _run_cont_ts(
        "R1_wti_oil", X_wti, y_wti, [[0, 1], [0, 2], [0, 3]], warmup=200, eval_start=200, unit_label="log-ret"
    )

    X_ett, y_ett = _load_etth1(max_len=5000)
    results["R2_etth1_ot"] = _run_cont_ts(
        "R2_etth1_ot", X_ett, y_ett, [[0, 1, 2], [0, 3, 4], [0, 1, 5]], warmup=200, eval_start=200, unit_label="deg C"
    )

    X_sun, y_sun = _load_sunspots(lag=3)
    results["R3_sunspots"] = _run_cont_ts(
        "R3_sunspots", X_sun, y_sun, [[0, 1], [0, 2], [0, 3]], warmup=100, eval_start=100, unit_label="ln(1+x)"
    )

    r4a, r4b = run_r4_seattle()
    results["R4a_seattle_rain"] = r4a
    results["R4b_seattle_tmax"] = r4b

    results["R5_titanic"] = run_tabular_task("titanic", n_seeds=15, workers=10)
    results["R6_pima"] = run_tabular_task("pima", n_seeds=15, workers=10)

    make_plots(results)
    out_path = RESULTS_DIR / "extended_real_benchmarks.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved extended real-world benchmarks & plot in {time.perf_counter() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
