"""Benchmark Mixture Ratio against all opponent-requested model families.

Covers:
  - Generative MoE / CWM / GMAR (Xu, Jordan & Hinton 1994; Gershenfeld et al. 1999;
    Kalliovirta et al. 2015) — both strict single-pass Online EM and multi-restart Batch EM.
  - Discriminative MoE (Jacobs et al. 1991) — strict single-pass softmax-gated SGD/Adam.
  - Continuous Probabilistic Circuit / Gaussian SPN (Choi et al. 2020) — Online EM.
  - Conditional Normalizing Flow (Papamakarios et al. 2021 / Uria et al. 2016) —
    Mixture-of-Logistics pushforward with exact log-Jacobian, both 1-pass online and
    40-epoch offline Adam.
  - Bayesian Linear AR and constant-weight GaussianStdMix.

Datasets:
  - Synthetic non-MR switching (10 MC runs, T=600): cont_rare_lag2, cont_tar_lag2.
  - Real-world continuous streams (chronological, causal warmup, original units):
      * UCI Household Electric Power Consumption (Ref. [18] Papamakarios et al. 2017)
        if reachable within 15s timeout (else logged and skipped cleanly).
      * UCI Beijing PM2.5 (ln(1+pm2.5), lag=3, T=5000).
      * Monthly Sunspots (ln(1+x), lag=3, T=2817).
      * WTI Crude Oil daily log-returns (lag=3, T=5000).
"""

from __future__ import annotations

import csv
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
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
)
from mr.stats import block_bootstrap_ci, diebold_mariano_test, holm_bonferroni, paired_test

# Reuse exact dataset generators/loaders from existing benchmark scripts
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
    """Attempt cached download of UCI Household Electric Power Consumption (Ref. [18])."""
    zip_path = DATA_RAW_DIR / "household_power_consumption.zip"
    url = "https://archive.ics.uci.edu/ml/machine-learning-databases/00235/household_power_consumption.zip"
    if not zip_path.exists():
        DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
        try:
            print(f"[uci_power] Attempting download (15s timeout): {url}", flush=True)
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = resp.read()
            zip_path.write_bytes(data)
            print(f"[uci_power] Cached {len(data):,} bytes to {zip_path}", flush=True)
        except Exception as exc:
            print(f"[uci_power] Download unavailable ({exc}); skipping cleanly.", flush=True)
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
        print(f"[uci_power] Only {len(vals)} valid rows; skipping.", flush=True)
        return None
    arr = np.array(vals, dtype=np.float64)
    X = np.column_stack([arr[lag - 1 - k : len(arr) - 1 - k] for k in range(lag)])
    return X, arr[lag:]


def _run_online_models(
    X: np.ndarray,
    y: np.ndarray,
    connections: list[list[int]],
    *,
    sd_y: float = 1.0,
    seed: int = 0,
) -> dict[str, dict[str, object]]:
    """Run all 7 strictly single-pass online models on (X, y)."""
    d = X.shape[1]
    n_comp = len(connections)
    log_sd = float(np.log(max(sd_y, 1e-12)))

    builders = {
        "GMR_t": lambda: GaussianMixtureRatio(
            n_regressors=d,
            connections=connections,
            complement_mode="empirical_marginal",
            q_family="student_t",
            init_nu=6.0,
            init_scale=1.0,
            init_v_scale=1.0,
        ),
        "GStdMix": lambda: GaussianStandardMixture(
            n_regressors=d,
            connections=connections,
            init_nu=6.0,
            init_scale=1.0,
            init_v_scale=1.0,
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
            connections=connections,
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

    out: dict[str, dict[str, object]] = {}
    for name, fn in builders.items():
        m = fn()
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
# Synthetic Non-MR Switching (10 MC runs, T=600)
# ---------------------------------------------------------------------------


def _run_synthetic_suite(n_mc: int = 10, t_steps: int = 600) -> dict[str, object]:
    cases = [
        ("cont_rare_lag2", lambda s: _gen_cont_rare_override(t_steps, 2, s), [[0, 1], [0, 2]]),
        ("cont_tar_lag2", lambda s: _gen_cont_tar(t_steps, s), [[0, 1], [0, 2]]),
    ]
    results: dict[str, object] = {}
    for cname, gen, conns in cases:
        print(f"\n[synthetic] {cname} ({n_mc} MC, T={t_steps}) ...", flush=True)
        per_model_200: dict[str, list[float]] = {}
        per_model_T: dict[str, list[float]] = {}
        per_model_ms: dict[str, list[float]] = {}
        per_model_params: dict[str, int] = {}
        per_model_nc: dict[str, int] = {}
        per_model_damp: dict[str, list[float]] = {}
        curves: dict[str, list[np.ndarray]] = {}

        for seed in range(n_mc):
            X, y = gen(100 + seed)
            res = _run_online_models(X, y, conns, sd_y=1.0, seed=seed)
            for mname, info in res.items():
                seq = info["nll_seq"]
                assert isinstance(seq, np.ndarray)
                per_model_200.setdefault(mname, []).append(float(np.mean(seq[:200])))
                per_model_T.setdefault(mname, []).append(float(np.mean(seq)))
                per_model_ms.setdefault(mname, []).append(float(info["ms_per_step"]))
                per_model_params[mname] = int(info["n_params"])
                per_model_nc[mname] = per_model_nc.get(mname, 0) + int(info["nonconv"])
                per_model_damp.setdefault(mname, []).append(float(info["damped_frac"]))
                curves.setdefault(mname, []).append(np.cumsum(seq))

        ref_T = np.array(per_model_T["GMR_t"], dtype=np.float64)
        others = [k for k in per_model_T if k != "GMR_t"]
        raw_ps = []
        tests: dict[str, dict[str, float]] = {}
        for k in others:
            pt = paired_test(ref_T, np.array(per_model_T[k], dtype=np.float64))
            tests[k] = {
                "diff_mean": float(pt["mean_diff"]),
                "win_rate": float(pt["win_rate_a"]),
                "p_value": float(pt["wilcoxon_p"]),
            }
            raw_ps.append(float(pt["wilcoxon_p"]))
        for k, ap in zip(others, holm_bonferroni(raw_ps)):
            tests[k]["p_holm"] = float(ap)

        summary = {}
        for mname in per_model_T:
            mean_curve = np.mean(np.stack(curves[mname], axis=0), axis=0)
            # Downsample curve to 60 points for compact JSON
            idx = np.linspace(0, len(mean_curve) - 1, 60, dtype=int)
            summary[mname] = {
                "nll_200": float(np.mean(per_model_200[mname])),
                "nll_T": float(np.mean(per_model_T[mname])),
                "nll_T_std": float(np.std(per_model_T[mname])),
                "ms_per_step": float(np.mean(per_model_ms[mname])),
                "n_params": per_model_params[mname],
                "nonconv": per_model_nc[mname],
                "damped_frac": float(np.mean(per_model_damp[mname])),
                "cum_curve": [float(mean_curve[i]) for i in idx],
                "curve_t": [int(i + 1) for i in idx],
            }
            t_info = tests.get(mname, {})
            p_str = f" | win={t_info['win_rate']:.0%} p_holm={t_info['p_holm']:.2e}" if t_info else ""
            print(
                f"  {mname:18s} | @200={summary[mname]['nll_200']:.3f} | @T={summary[mname]['nll_T']:.3f}"
                f" | {summary[mname]['ms_per_step']:.2f}ms/st | p={summary[mname]['n_params']}{p_str}",
                flush=True,
            )
        results[cname] = {"models": summary, "paired_vs_GMR_t": tests}
    return results


# ---------------------------------------------------------------------------
# Real-World Streams (Online 1-pass + Offline 60/40 Tail Comparison)
# ---------------------------------------------------------------------------


def _run_real_stream(
    name: str,
    X_raw: np.ndarray,
    y_raw: np.ndarray,
    connections: list[list[int]],
    *,
    warmup: int = 200,
    train_frac: float = 0.6,
) -> dict[str, object]:
    T = len(y_raw)
    split = int(T * train_frac)
    X, y, sd_y = _standardize_causal(X_raw, y_raw, warmup=warmup)
    log_sd = float(np.log(max(sd_y, 1e-12)))
    print(f"\n[real] {name} (T={T}, warmup={warmup}, 60/40 split={split}, sd_y={sd_y:.4f}) ...", flush=True)

    # 1. Strictly single-pass online models
    on_res = _run_online_models(X, y, connections, sd_y=sd_y, seed=0)
    nll_map: dict[str, np.ndarray] = {k: v["nll_seq"] for k, v in on_res.items()}  # type: ignore[misc]

    # 2. Offline multi-epoch / multi-restart EM models trained on [0:split], evaluated on [split:T]
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]

    off_res: dict[str, dict[str, object]] = {}
    t0 = time.perf_counter()
    bm = BatchGenerativeMoE(
        n_regressors=X.shape[1],
        n_components=len(connections),
        n_init=5,
        max_iter=60,
        ridge=1e-3,
        seed=0,
    ).fit(X_tr, y_tr)
    bm_train_s = time.perf_counter() - t0
    bm_nll_te, _ = bm.eval_nll_and_means(X_te, y_te)
    bm_nll_te_orig = bm_nll_te + log_sd
    off_res["GenMoE_BatchEM"] = {
        "test_nll": float(np.mean(bm_nll_te_orig)),
        "train_s": float(bm_train_s),
        "n_params": int(bm.n_parameters),
        "passes": 5,  # 5 restarts
    }

    t0 = time.perf_counter()
    cf = ConditionalNormalizingFlow(
        n_regressors=X.shape[1],
        hidden=32,
        n_mix=8,
        lr=0.01,
        weight_decay=1e-4,
        seed=0,
    ).fit_offline(X_tr, y_tr, epochs=40, batch_size=64, lr=0.01)
    cf_train_s = time.perf_counter() - t0
    cf_nll_te, _ = cf.eval_nll_and_means(X_te, y_te)
    cf_nll_te_orig = cf_nll_te + log_sd
    off_res["CondFlow_Offline"] = {
        "test_nll": float(np.mean(cf_nll_te_orig)),
        "train_s": float(cf_train_s),
        "n_params": int(cf.n_parameters),
        "passes": 40,
    }

    # 3. DM-HAC + block bootstrap + Holm-Bonferroni vs GMR_t (post-warmup online)
    ref_loss = nll_map["GMR_t"][warmup:]
    others = [k for k in nll_map if k != "GMR_t"]
    raw_ps = []
    dm_tests: dict[str, dict[str, float]] = {}
    for k in others:
        dm = diebold_mariano_test(ref_loss, nll_map[k][warmup:])
        diff = ref_loss - nll_map[k][warmup:]
        _m, lo, hi = block_bootstrap_ci(diff, n_boot=1000, seed=0)
        dm["ci_low"] = float(lo)
        dm["ci_high"] = float(hi)
        dm_tests[k] = {kk: float(vv) for kk, vv in dm.items()}
        raw_ps.append(float(dm["p_value"]))
    for k, ap in zip(others, holm_bonferroni(raw_ps)):
        dm_tests[k]["p_holm"] = float(ap)

    # Also DM-HAC on the exact 40% test tail: 1-pass GMR_t vs offline models
    tail_ref = nll_map["GMR_t"][split:]
    tail_map = {"GenMoE_BatchEM": bm_nll_te_orig, "CondFlow_Offline": cf_nll_te_orig}
    tail_tests: dict[str, dict[str, float]] = {}
    tail_raw_ps = []
    for k, tl in tail_map.items():
        dm = diebold_mariano_test(tail_ref, tl)
        tail_tests[k] = {kk: float(vv) for kk, vv in dm.items()}
        tail_raw_ps.append(float(dm["p_value"]))
    for k, ap in zip(list(tail_map.keys()), holm_bonferroni(tail_raw_ps)):
        tail_tests[k]["p_holm"] = float(ap)

    # Summarize compact JSON
    models_out = {}
    for mname, info in on_res.items():
        seq = info["nll_seq"]
        assert isinstance(seq, np.ndarray)
        running = np.cumsum(seq[warmup:]) / np.arange(1, len(seq[warmup:]) + 1)
        idx = np.linspace(0, len(running) - 1, 80, dtype=int)
        models_out[mname] = {
            "nll_200": float(np.mean(seq[:200])),
            "nll_500": float(np.mean(seq[warmup : min(T, warmup + 300)])),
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
        t_info = dm_tests.get(mname, {})
        p_str = f" | DM_p_holm={t_info['p_holm']:.2e}" if t_info else ""
        print(
            f"  [1-pass] {mname:18s} | @200={models_out[mname]['nll_200']:.3f} | @T={models_out[mname]['nll_T']:.3f}"
            f" | tail40={models_out[mname]['nll_tail40']:.3f} | {models_out[mname]['ms_per_step']:.2f}ms/st"
            f" | p={models_out[mname]['n_params']}{p_str}",
            flush=True,
        )
    for mname, info in off_res.items():
        tt = tail_tests[mname]
        print(
            f"  [offline] {mname:17s} | tail40={info['test_nll']:.3f} | train={info['train_s']:.2f}s"
            f" | p={info['n_params']} | vs GMR_t tail40 DM_p_holm={tt['p_holm']:.2e}",
            flush=True,
        )

    return {
        "T": T,
        "warmup": warmup,
        "split": split,
        "online_models": models_out,
        "offline_models": off_res,
        "dm_hac_vs_GMR_t": dm_tests,
        "tail40_dm_vs_GMR_t": tail_tests,
    }


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def _plot_results(data: dict[str, object], out_path: Path) -> None:
    syn = data["synthetic"]
    real = data["real"]
    real_names = list(real.keys())

    model_order = [
        "GMR_t",
        "GStdMix",
        "GenMoE_OnlineEM",
        "DiscMoE_1pass",
        "GaussianPC_Online",
        "CondFlow_1pass",
        "LinearAR",
    ]
    colors = {
        "GMR_t": "#1f4e79",
        "GStdMix": "#5b9bd5",
        "GenMoE_OnlineEM": "#2e8b57",
        "DiscMoE_1pass": "#ed7d31",
        "GaussianPC_Online": "#8e44ad",
        "CondFlow_1pass": "#c0392b",
        "LinearAR": "#7f8c8d",
    }
    labels = {
        "GMR_t": "GMR_t (ours)",
        "GStdMix": "GStdMix",
        "GenMoE_OnlineEM": "GenMoE/CWM (Online EM)",
        "DiscMoE_1pass": "Disc. MoE (1-pass)",
        "GaussianPC_Online": "Gaussian PC (Online)",
        "CondFlow_1pass": "Cond. Flow (1-pass)",
        "LinearAR": "Linear AR",
    }

    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.6))
    fig.suptitle(
        "Mixture Ratio vs. Reviewer-Requested Model Families (Strictly Causal Single-Pass & Offline 60/40 Tail)",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel (0,0): Synthetic cont_rare_lag2 cumulative NLL
    ax = axes[0, 0]
    m_rare = syn["cont_rare_lag2"]["models"]
    for mn in model_order:
        ax.plot(m_rare[mn]["curve_t"], m_rare[mn]["cum_curve"], label=labels[mn], color=colors[mn], lw=1.7)
    ax.set_title("Synthetic: cont_rare_lag2 (10 MC)")
    ax.set_xlabel("Step t")
    ax.set_ylabel("Cumulative NLL (nats)")
    ax.grid(alpha=0.25)

    # Panel (0,1): Synthetic cont_tar_lag2 cumulative NLL
    ax = axes[0, 1]
    m_tar = syn["cont_tar_lag2"]["models"]
    for mn in model_order:
        ax.plot(m_tar[mn]["curve_t"], m_tar[mn]["cum_curve"], label=labels[mn], color=colors[mn], lw=1.7)
    ax.set_title("Synthetic: cont_tar_lag2 (10 MC)")
    ax.set_xlabel("Step t")
    ax.set_ylabel("Cumulative NLL (nats)")
    ax.grid(alpha=0.25)

    # Panel (0,2): Runtime (ms/step) bar chart averaged across real streams
    ax = axes[0, 2]
    avg_ms = [
        float(np.mean([real[rn]["online_models"][mn]["ms_per_step"] for rn in real_names]))
        for mn in model_order
    ]
    bars = ax.barh(
        [labels[mn] for mn in model_order][::-1],
        avg_ms[::-1],
        color=[colors[mn] for mn in model_order][::-1],
    )
    ax.set_xscale("log")
    ax.set_xlabel("Single-core latency (ms / step, log scale)")
    ax.set_title("Online Update Latency (CPU)")
    ax.grid(axis="x", alpha=0.25)
    for b, val in zip(bars, avg_ms[::-1]):
        ax.text(val * 1.08, b.get_y() + b.get_height() / 2, f"{val:.2f}", va="center", fontsize=8)

    # Bottom row: up to 3 real streams — 40% test tail comparison (1-pass vs offline!)
    plot_reals = real_names[:3]
    for j, rn in enumerate(plot_reals):
        ax = axes[1, j]
        rinfo = real[rn]
        bar_names = ["GMR_t", "GStdMix", "GenMoE_OnlineEM", "DiscMoE_1pass", "GaussianPC_Online", "CondFlow_1pass", "GenMoE_BatchEM", "CondFlow_Offline"]
        bar_labels = ["GMR_t\n(1p)", "StdMix\n(1p)", "GenMoE\n(O-EM)", "DiscMoE\n(1p)", "PC\n(O-EM)", "Flow\n(1p)", "GenMoE\n(EM)*", "Flow\n(40e)*"]
        bar_vals = []
        bar_cols = []
        for bn in bar_names:
            if bn in rinfo["online_models"]:
                bar_vals.append(rinfo["online_models"][bn]["nll_tail40"])
                bar_cols.append(colors[bn])
            else:
                bar_vals.append(rinfo["offline_models"][bn]["test_nll"])
                bar_cols.append("#2c3e50" if "Batch" in bn else "#7b241c")
        x = np.arange(len(bar_names))
        ax.bar(x, bar_vals, color=bar_cols, edgecolor="white", linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels(bar_labels, fontsize=6.5)
        ax.set_ylabel("Mean NLL on 40% test tail (lower = better)")
        ax.set_title(f"{rn} (T={rinfo['T']})")
        # Tighten y-limits safely for readability (including negative log-ret NLL like WTI)
        lo, hi = min(bar_vals), max(bar_vals)
        span = max(hi - lo, 0.15)
        ax.set_ylim(lo - 0.12 * span, hi + 0.18 * span)
        ax.axhline(rinfo["online_models"]["GMR_t"]["nll_tail40"], color=colors["GMR_t"], ls="--", lw=0.9, alpha=0.7)
        ax.grid(axis="y", alpha=0.25)

    handles, leg_labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=7, fontsize=8.5, frameon=False, bbox_to_anchor=(0.5, 0.005))
    fig.text(
        0.5,
        0.04,
        "*Offline models trained with multiple passes on the chronological first 60% prefix; all other bars are strictly single-pass online.",
        ha="center",
        fontsize=8,
        style="italic",
        color="#444444",
    )
    plt.tight_layout(rect=[0.0, 0.06, 1.0, 0.95])
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    print(f"\nSaved figure to {out_path}", flush=True)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    synthetic = _run_synthetic_suite(n_mc=10, t_steps=600)

    real_results: dict[str, object] = {}
    conns_lag3 = [[0, 1], [0, 2], [0, 3]]

    # 1. Try UCI Power (Papamakarios et al. 2017 [18])
    uci_power = _try_load_uci_power(max_len=5000, lag=3)
    if uci_power is not None:
        real_results["uci_power_lag3"] = _run_real_stream(
            "uci_power_lag3", uci_power[0], uci_power[1], conns_lag3, warmup=200
        )

    # 2. Cached real-world streams
    X_pm, y_pm = _load_pm25_continuous(max_len=5000, lag=3)
    real_results["pm25_cont_lag3"] = _run_real_stream(
        "pm25_cont_lag3", X_pm, y_pm, conns_lag3, warmup=200
    )

    X_sun, y_sun = _load_sunspots(lag=3)
    real_results["sunspots_lag3"] = _run_real_stream(
        "sunspots_lag3", X_sun, y_sun, conns_lag3, warmup=200
    )

    X_wti, y_wti = _load_wti(max_len=5000, lag=3)
    real_results["wti_oil_lag3"] = _run_real_stream(
        "wti_oil_lag3", X_wti, y_wti, conns_lag3, warmup=200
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
    print(f"Saved JSON to {json_path} ({payload['meta']['total_seconds']:.1f}s total)", flush=True)

    _plot_results(payload, REPORTS_DIR / "reviewer_baselines_comparison.png")


if __name__ == "__main__":
    main()
