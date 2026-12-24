"""Continuous factorized Gaussian/NIG Mixture Ratio experiments (Exp C1-C3).

Tests:
  - Exp C1: Complement theory stress test (heterogeneous dimensions + shifted/
    rescaled exogenous coordinates): empirical_marginal vs. flat_gaussian.
  - Exp C2: Paper C §5.1 Eq. (27) bimodal MR, continuous heteroscedastic TAR(2),
    and continuous rare-event regime override (lag=2 & lag=4).
  - Exp C3: Real-world continuous UCI Beijing PM2.5 (ln(1 + pm2.5), zero
    discretization!), lag=2 and lag=3.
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

from mr import GaussianMixtureRatio, GaussianStandardMixture
from mr.data import DATA_RAW_DIR
from mr.gaussian_baselines import ContinuousBayesianLinearAR, ContinuousOnlineMoE
from mr.stats import bootstrap_ci, paired_test

REPORTS_DIR = Path("reports")
RESULTS_DIR = REPORTS_DIR / "results"


# ---------------------------------------------------------------------------
# Generators
# ---------------------------------------------------------------------------


def _gen_c1_hetero_exog(t_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Non-nested heterogeneous-dimension switching system (d1=1 vs d2=2).

    Connections: [[0, 1], [0, 2, 3]] (3 exogenous regressors):
      - Regime c0 (~55%): x1 ~ N(0, 0.35^2), x2,x3 ~ N(0, 1.5^2), y = 1.5*x1 + 0.25*eps
      - Regime c1 (~45%): x1 ~ N(2.2, 0.5^2), x2 ~ N(-1.2, 0.35^2), x3 ~ N(1.2, 0.35^2),
                          y = 1.2*x2 - 1.0*x3 + 0.25*eps
    """
    rng = np.random.default_rng(seed)
    is_c0 = rng.random(t_steps) < 0.55
    X = np.empty((t_steps, 3), dtype=np.float64)
    n0 = int(np.sum(is_c0))
    n1 = t_steps - n0

    X[is_c0, 0] = rng.normal(0.0, 0.35, size=n0)
    X[is_c0, 1] = rng.normal(0.0, 1.5, size=n0)
    X[is_c0, 2] = rng.normal(0.0, 1.5, size=n0)

    X[~is_c0, 0] = rng.normal(2.2, 0.5, size=n1)
    X[~is_c0, 1] = rng.normal(-1.2, 0.35, size=n1)
    X[~is_c0, 2] = rng.normal(1.2, 0.35, size=n1)

    y = np.where(is_c0, 1.5 * X[:, 0], 1.2 * X[:, 1] - 1.0 * X[:, 2]) + 0.25 * rng.normal(size=t_steps)
    return X, y, is_c0


def _gen_paper_c_51(t_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Paper C §5.1 Eq. (27): 2-component bimodal joint Gaussian MR (O_t, O_{t-1})."""
    rng = np.random.default_rng(seed)
    # Precision square roots omega^{0.5} from Paper C Eq. (27)
    mu1 = np.array([1.0, 1.0])
    mu2 = np.array([-1.0, -1.0])
    w1_sqrt = np.array([[1.0, 3.0], [0.0, 0.5]])
    w2_sqrt = np.array([[1.0, -2.0], [0.0, 0.5]])
    cov1 = np.linalg.inv(w1_sqrt.T @ w1_sqrt)
    cov2 = np.linalg.inv(w2_sqrt.T @ w2_sqrt)

    def cond_params(mu: np.ndarray, cov: np.ndarray, x: float) -> tuple[float, float, float]:
        # Marginal p(x = O_{t-1}) and conditional p(O_t | O_{t-1})
        m_x = mu[1]
        v_x = cov[1, 1]
        gain = cov[0, 1] / v_x
        m_y = mu[0] + gain * (x - m_x)
        v_y = cov[0, 0] - gain * cov[1, 0]
        log_px = -0.5 * (np.log(2.0 * np.pi * v_x) + ((x - m_x) ** 2) / v_x)
        return float(m_y), float(np.sqrt(max(v_y, 1e-8))), float(log_px)

    seq = np.empty(t_steps + 1, dtype=np.float64)
    seq[0] = 0.0
    for t in range(t_steps):
        x = float(seq[t])
        m1, s1, lp1 = cond_params(mu1, cov1, x)
        m2, s2, lp2 = cond_params(mu2, cov2, x)
        mm = max(lp1, lp2)
        p1 = float(np.exp(lp1 - mm) / (np.exp(lp1 - mm) + np.exp(lp2 - mm)))
        if rng.random() < p1:
            seq[t + 1] = m1 + s1 * rng.standard_normal()
        else:
            seq[t + 1] = m2 + s2 * rng.standard_normal()
        # Keep mild clip to guard extreme runaway trajectories
        seq[t + 1] = float(np.clip(seq[t + 1], -8.0, 8.0))
    return seq[:-1, np.newaxis], seq[1:]


def _gen_cont_tar(t_steps: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Continuous nonlinear Threshold AR(2) with heteroscedastic noise (zero binning!)."""
    rng = np.random.default_rng(seed)
    total = t_steps + 2 + 100
    y = np.zeros(total, dtype=np.float64)
    y[0], y[1] = rng.normal(0.0, 0.5, size=2)
    for t in range(2, total):
        y1, y2 = y[t - 1], y[t - 2]
        if y1 < -0.2:
            mu, sig = 0.72 * y1 + 0.18 * y2 + 0.45, 0.35
        elif y1 < 0.6:
            mu, sig = 0.65 * np.sin(1.4 * y1) - 0.45 * y2, 0.65
        else:
            mu, sig = -0.60 * y1 + 0.35 * y2 - 0.25, 0.90
        y[t] = mu + sig * rng.standard_normal()
    ys = y[100:]
    X = np.column_stack([ys[1:-1], ys[:-2]])
    return X, ys[2:]


def _gen_cont_rare_override(t_steps: int, lag: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Continuous rare-event regime override at trigger lag == lag.

    Most steps follow calm AR(1) around 0; when y_{t-lag} > 1.3 (rare spike!),
    dynamics override sharply to y_t ~ -2.0 + 0.5 * y_{t-lag} + 0.25 * noise.
    """
    rng = np.random.default_rng(seed)
    total = t_steps + lag + 50
    y = np.zeros(total, dtype=np.float64)
    y[:lag] = rng.normal(0.0, 0.8, size=lag)
    for t in range(lag, total):
        y1 = y[t - 1]
        yl = y[t - lag]
        if yl > 1.3:
            y[t] = -1.8 + 0.4 * yl + 0.25 * rng.standard_normal()
        elif rng.random() < 0.12:
            # Rare positive spike trigger
            y[t] = 1.9 + 0.35 * rng.standard_normal()
        else:
            y[t] = 0.7 * y1 + 0.35 * rng.standard_normal()
    ys = y[50:]
    X = np.column_stack([ys[lag - 1 - k : len(ys) - 1 - k] for k in range(lag)])
    return X, ys[lag:]


def _load_pm25_continuous(max_len: int = 5000, lag: int = 2) -> tuple[np.ndarray, np.ndarray]:
    """Load cached UCI Beijing PM2.5 as continuous log(1 + pm2.5) (zero binning!)."""
    path = DATA_RAW_DIR / "beijing_pm25.csv"
    raw = path.read_text(encoding="utf-8", errors="ignore")
    reader = csv.DictReader(io.StringIO(raw))
    vals = []
    for row in reader:
        v = row.get("pm2.5", "")
        if v and v.upper() != "NA":
            try:
                fv = float(v)
                if fv >= 0.0:
                    vals.append(np.log1p(fv))
            except ValueError:
                continue
    arr = np.array(vals[:max_len], dtype=np.float64)
    X = np.column_stack([arr[lag - 1 - k : len(arr) - 1 - k] for k in range(lag)])
    return X, arr[lag:]


# ---------------------------------------------------------------------------
# Exp C1: Complement Theory Stress Test
# ---------------------------------------------------------------------------


def _run_c1_seed(seed: int) -> dict[str, dict[str, float]]:
    X, y, is_c0 = _gen_c1_hetero_exog(600, seed)
    # Also construct shifted/rescaled inputs with strictly causal warmup standardization
    scales = np.array([50.0, 0.2, 10.0])
    shifts = np.array([200.0, -5.0, 15.0])
    X_aff = X * scales + shifts
    mu_w = np.mean(X_aff[:50], axis=0)
    sd_w = np.maximum(np.std(X_aff[:50], axis=0), 1e-6)
    X_aff_z = (X_aff - mu_w) / sd_w

    conns = [[0, 1], [0, 2, 3]]
    configs = {
        "emp_marg_gauss": (X, GaussianMixtureRatio(3, conns, complement_mode="empirical_marginal", q_family="gaussian")),
        "emp_marg_t": (X, GaussianMixtureRatio(3, conns, complement_mode="empirical_marginal", q_family="student_t")),
        "emp_aff_z": (X_aff_z, GaussianMixtureRatio(3, conns, complement_mode="empirical_marginal", q_family="gaussian")),
        "flat_sig10": (X, GaussianMixtureRatio(3, conns, complement_mode="flat_gaussian", flat_sigma=10.0)),
        "flat_sig100": (X, GaussianMixtureRatio(3, conns, complement_mode="flat_gaussian", flat_sigma=100.0)),
        "flat_sig1000": (X, GaussianMixtureRatio(3, conns, complement_mode="flat_gaussian", flat_sigma=1000.0)),
    }
    res: dict[str, dict[str, float]] = {}
    for name, (X_use, m) in configs.items():
        w0_list = []
        nll = np.empty(len(y), dtype=np.float64)
        preds = np.empty(len(y), dtype=np.float64)
        for t in range(len(y)):
            w, _, _, _ = m.predict_distribution(X_use[t])
            w0_list.append(float(w[0]))
            mu, _ = m.predict_mean_var(X_use[t])
            preds[t] = mu
            nll[t] = -m.update(X_use[t], float(y[t]))
        w0 = np.array(w0_list)
        # Skip first 50 warmup steps when reporting mean weight & steady-state NLL
        res[name] = {
            "nll_mean": float(np.mean(nll[50:])),
            "rmse": float(np.sqrt(np.mean((preds[50:] - y[50:]) ** 2))),
            "w0_on_c0": float(np.mean(w0[50:][is_c0[50:]])),
            "w0_on_c1": float(np.mean(w0[50:][~is_c0[50:]])),
            "damped_frac": float(m.taylor_damped_count / len(y)),
            "nonconv": float(m.nonconverged_count),
        }
    return res


def run_exp_c1(workers: int = 10, n_mc: int = 15) -> dict[str, object]:
    print(f"\n[Exp C1] Complement Stress Test (heterogeneous d=1 vs d=2, shifted/rescaled, {n_mc} MC)...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        rows = list(ex.map(_run_c1_seed, range(n_mc)))
    summary = {}
    for name in rows[0].keys():
        summary[name] = {
            k: float(np.mean([r[name][k] for r in rows])) for k in rows[0][name].keys()
        }
        s = summary[name]
        print(
            f"  {name:<15} | NLL={s['nll_mean']:6.3f}  RMSE={s['rmse']:.3f}  "
            f"w0|c0={s['w0_on_c0']:.3f}  w0|c1={s['w0_on_c1']:.3f}  "
            f"damped={s['damped_frac']:.1%}  nc={s['nonconv']:.1f}"
        )
    return summary


# ---------------------------------------------------------------------------
# Exp C2: Continuous Synthetic Benchmarks
# ---------------------------------------------------------------------------


def _run_c2_one(args: tuple[str, int]) -> dict[str, object]:
    bench, seed = args
    T = 600
    if bench == "paper_c_51":
        X, y = _gen_paper_c_51(T, seed)
        d = 1
        conns = [[0, 1], [0, 1]]
        comp_mode = "none"
    elif bench == "cont_tar_lag2":
        X, y = _gen_cont_tar(T, seed)
        d = 2
        conns = [[0, 1], [0, 2]]
        comp_mode = "empirical_marginal"
    elif bench == "cont_rare_lag2":
        X, y = _gen_cont_rare_override(T, lag=2, seed=seed)
        d = 2
        conns = [[0, 1], [0, 2]]
        comp_mode = "empirical_marginal"
    elif bench == "cont_rare_lag4":
        X, y = _gen_cont_rare_override(T, lag=4, seed=seed)
        d = 4
        conns = [[0, 1], [0, 2], [0, 3], [0, 4]]
        comp_mode = "empirical_marginal"
    else:
        raise ValueError(bench)

    models = {
        "GMR_gauss": GaussianMixtureRatio(d, conns, complement_mode=comp_mode, q_family="gaussian"),  # type: ignore[arg-type]
        "GMR_t": GaussianMixtureRatio(d, conns, complement_mode=comp_mode, q_family="student_t"),  # type: ignore[arg-type]
        "GStdMix": GaussianStandardMixture(d, conns),
        "LinearAR": ContinuousBayesianLinearAR(d),
        "OnlineMoE": ContinuousOnlineMoE(d, conns, lr=0.02, seed=seed),
    }

    res: dict[str, object] = {"bench": bench, "seed": seed, "models": {}}
    for name, m in models.items():
        t0 = time.perf_counter()
        nll, preds = m.prequential_fit_predict(X, y)
        elapsed = time.perf_counter() - t0
        res["models"][name] = {  # type: ignore[index]
            "nll_total": float(np.sum(nll)),
            "nll_mean": float(np.mean(nll)),
            "nll_200": float(np.mean(nll[:200])),
            "rmse": float(np.sqrt(np.mean((preds - y) ** 2))),
            "ms_per_step": 1000.0 * elapsed / len(y),
            "n_params": int(m.n_parameters),
            "damped_frac": float(getattr(m, "taylor_damped_count", 0) / len(y)),
            "nonconv": int(getattr(m, "nonconverged_count", 0)),
            "nll_curve": np.cumsum(nll)[::10].tolist(),
        }
    return res


def run_exp_c2(workers: int = 10, n_mc: int = 15) -> dict[str, object]:
    benches = ["paper_c_51", "cont_tar_lag2", "cont_rare_lag2", "cont_rare_lag4"]
    tasks = [(b, s) for b in benches for s in range(n_mc)]
    print(f"\n[Exp C2] Continuous Benchmarks ({len(benches)} streams x {n_mc} MC) on {workers} workers...")
    with ProcessPoolExecutor(max_workers=workers) as ex:
        raw = list(ex.map(_run_c2_one, tasks))

    summary: dict[str, object] = {}
    for b in benches:
        runs = [r for r in raw if r["bench"] == b]
        mnames = list(runs[0]["models"].keys())  # type: ignore[union-attr]
        gmr_tots = np.array([r["models"]["GMR_gauss"]["nll_total"] for r in runs])  # type: ignore[index]
        print(f"\n  === {b} ({n_mc} MC, T=600) ===")
        b_out: dict[str, object] = {"models": {}, "curves": {}}
        for m in mnames:
            tots = np.array([r["models"][m]["nll_total"] for r in runs])  # type: ignore[index]
            mu_nll, lo, hi = bootstrap_ci(tots / 600.0)
            n200 = float(np.mean([r["models"][m]["nll_200"] for r in runs]))  # type: ignore[index]
            rmse = float(np.mean([r["models"][m]["rmse"] for r in runs]))  # type: ignore[index]
            ms = float(np.mean([r["models"][m]["ms_per_step"] for r in runs]))  # type: ignore[index]
            df = float(np.mean([r["models"][m]["damped_frac"] for r in runs]))  # type: ignore[index]
            nc = int(sum(r["models"][m]["nonconv"] for r in runs))  # type: ignore[index]
            p_cnt = int(runs[0]["models"][m]["n_params"])  # type: ignore[index]
            pt = paired_test(gmr_tots, tots) if m != "GMR_gauss" else None
            pt_str = (
                f"  dNLL={pt['mean_diff']:+6.1f} (p={pt['wilcoxon_p']:.1e}, win={pt['win_rate_a']:.0%})"
                if pt
                else ""
            )
            print(
                f"    {m:<11} | NLL={mu_nll:6.3f} [{lo:6.3f},{hi:6.3f}]  @200={n200:6.3f}  "
                f"RMSE={rmse:.3f}  damp={df:.1%}  nc={nc}  p={p_cnt:3d}  {ms:.2f}ms{pt_str}"
            )
            b_out["models"][m] = {  # type: ignore[index]
                "nll_mean": mu_nll,
                "nll_ci": [lo, hi],
                "nll_200": n200,
                "rmse": rmse,
                "ms_per_step": ms,
                "n_params": p_cnt,
                "damped_frac": df,
                "nonconv": nc,
                "paired_vs_gmr": pt,
            }
            curves = np.array([r["models"][m]["nll_curve"] for r in runs])  # type: ignore[index]
            b_out["curves"][m] = np.mean(curves, axis=0).tolist()  # type: ignore[index]
        summary[b] = b_out
    return summary


# ---------------------------------------------------------------------------
# Exp C3: Real-World Continuous Beijing PM2.5 (Zero Discretization!)
# ---------------------------------------------------------------------------


def run_exp_c3() -> dict[str, object]:
    summary: dict[str, object] = {}
    for lag in (2, 3):
        X, y = _load_pm25_continuous(max_len=5000, lag=lag)
        # Standardize only using first 200 causal warmup steps for OnlineMoE stability;
        # evaluate ALL models on the exact same post-warmup stream (and keep GMR/GStdMix/LinearAR raw!).
        conns = [[0, j + 1] for j in range(lag)]
        mu0 = float(np.mean(y[:200]))
        sd0 = float(max(np.std(y[:200]), 1e-3))
        y_z = (y - mu0) / sd0
        X_z = (X - mu0) / sd0

        print(f"\n[Exp C3] Continuous UCI Beijing PM2.5 ln(1+pm2.5), lag={lag}, T={len(y)} (zero binning!)")
        models = {
            "GMR_gauss": GaussianMixtureRatio(lag, conns, complement_mode="empirical_marginal", q_family="gaussian", init_scale=1.0),
            "GMR_t": GaussianMixtureRatio(lag, conns, complement_mode="empirical_marginal", q_family="student_t", init_scale=1.0),
            "GStdMix": GaussianStandardMixture(lag, conns, init_scale=1.0),
            "LinearAR": ContinuousBayesianLinearAR(lag, init_scale=1.0),
            "OnlineMoE": ContinuousOnlineMoE(lag, conns, lr=0.02, init_scale=1.0, seed=0),
        }
        out_lag: dict[str, object] = {}
        for name, m in models.items():
            t0 = time.perf_counter()
            nll, preds = m.prequential_fit_predict(X_z, y_z)
            elapsed = time.perf_counter() - t0
            # Report NLL in original ln(1+pm2.5) units via Jacobian +ln(sd0)
            nll_orig = nll + np.log(sd0)
            preds_orig = preds * sd0 + mu0
            rec = {
                "nll_500": float(np.mean(nll_orig[50:500])),
                "nll_T": float(np.mean(nll_orig[50:])),
                "rmse_T": float(np.sqrt(np.mean((preds_orig[50:] - y[50:]) ** 2))),
                "ms_per_step": 1000.0 * elapsed / len(y),
                "n_params": int(m.n_parameters),
                "damped_frac": float(getattr(m, "taylor_damped_count", 0) / len(y)),
                "nonconv": int(getattr(m, "nonconverged_count", 0)),
                "running_nll": (np.cumsum(nll_orig) / np.arange(1, len(y) + 1))[::25].tolist(),
            }
            out_lag[name] = rec
            print(
                f"  {name:<11} | @500={rec['nll_500']:.4f}  @T={rec['nll_T']:.4f}  "
                f"RMSE={rec['rmse_T']:.4f}  damp={rec['damped_frac']:.1%}  "
                f"nc={rec['nonconv']}  {rec['ms_per_step']:.2f}ms"
            )
        summary[f"pm25_cont_lag{lag}"] = out_lag
    return summary


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def make_plot(c1: dict, c2: dict, c3: dict) -> None:
    fig, axes = plt.subplots(2, 3, figsize=(13.8, 7.6))

    # Row 0, Col 0: Exp C1 complement stress test (mean w0 on c0 vs c1)
    ax = axes[0, 0]
    c1_names = list(c1.keys())
    x = np.arange(len(c1_names))
    ax.bar(x - 0.18, [c1[k]["w0_on_c0"] for k in c1_names], width=0.35, label="w0 | true c0 (ideal high)")
    ax.bar(x + 0.18, [c1[k]["w0_on_c1"] for k in c1_names], width=0.35, label="w0 | true c1 (ideal low)")
    ax.set_xticks(x)
    ax.set_xticklabels(c1_names, rotation=22, ha="right", fontsize=7.5)
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Mean Dynamic Weight w0")
    ax.set_title("Exp C1: Complement Stress Test")
    ax.legend(fontsize=7)
    ax.grid(axis="y", alpha=0.25)

    # Row 0, Col 1 & 2: paper_c_51 and cont_tar_lag2
    for ax, key in [(axes[0, 1], "paper_c_51"), (axes[0, 2], "cont_tar_lag2")]:
        t_grid = np.arange(0, 600, 10)
        for m, curve in c2[key]["curves"].items():
            lw = 2.4 if m == "GMR_gauss" else 1.4
            ls = "--" if m == "GStdMix" else "-"
            ax.plot(t_grid[: len(curve)], curve, label=m, linewidth=lw, linestyle=ls)
        ax.set_title(f"Exp C2: {key}")
        ax.set_xlabel("Step t")
        ax.set_ylabel("Cumulative NLL")
        ax.grid(alpha=0.25)
    axes[0, 1].legend(fontsize=7)

    # Row 1, Col 0 & 1: cont_rare_lag2 and cont_rare_lag4
    for ax, key in [(axes[1, 0], "cont_rare_lag2"), (axes[1, 1], "cont_rare_lag4")]:
        t_grid = np.arange(0, 600, 10)
        for m, curve in c2[key]["curves"].items():
            lw = 2.4 if m == "GMR_gauss" else 1.4
            ls = "--" if m == "GStdMix" else "-"
            ax.plot(t_grid[: len(curve)], curve, label=m, linewidth=lw, linestyle=ls)
        ax.set_title(f"Exp C2: {key}")
        ax.set_xlabel("Step t")
        ax.set_ylabel("Cumulative NLL")
        ax.grid(alpha=0.25)

    # Row 1, Col 2: Exp C3 real-world continuous Beijing PM2.5 lag=2
    ax = axes[1, 2]
    pm = c3["pm25_cont_lag2"]
    t_grid = np.arange(1, 5000, 25)
    for m, rec in pm.items():
        curve = rec["running_nll"]
        n = min(len(t_grid), len(curve))
        lw = 2.4 if m == "GMR_gauss" else 1.4
        ls = "--" if m == "GStdMix" else "-"
        # Skip first point where prior variance dominates y-axis
        ax.plot(t_grid[2:n], curve[2:n], label=m, linewidth=lw, linestyle=ls)
    ax.set_title("Exp C3: Continuous PM2.5 (lag=2)")
    ax.set_xlabel("Step t")
    ax.set_ylabel("Running Mean NLL (ln(1+PM2.5))")
    ax.legend(fontsize=7)
    ax.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "continuous_mr_results.png", dpi=150)
    plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    c1 = run_exp_c1(workers=10, n_mc=15)
    c2 = run_exp_c2(workers=10, n_mc=15)
    c3 = run_exp_c3()
    make_plot(c1, c2, c3)
    out_path = RESULTS_DIR / "continuous_mr_results.json"
    out_path.write_text(json.dumps({"c1": c1, "c2": c2, "c3": c3}, indent=2), encoding="utf-8")
    print(f"\nSaved continuous MR results & plot in {time.perf_counter() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
