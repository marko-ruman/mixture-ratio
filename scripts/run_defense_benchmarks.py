"""Resumable CPU-only defense benchmark runner (Experiments 1, 2, and 3).

Usage:
    $env:PYTHONPATH="src"
    python scripts/run_defense_benchmarks.py --only exp1 --workers 4
    python scripts/run_defense_benchmarks.py --only exp2 --workers 4
    python scripts/run_defense_benchmarks.py --only exp3 --workers 1
    python scripts/run_defense_benchmarks.py --only plots
"""

from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np

# Prevent BLAS thread oversubscription inside multiprocessing workers
for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

from mr import DiscreteMixtureRatio, DiscreteStandardMixture
from mr.baselines import (
    EmpiricalMarkov,
    OfflineChowLiuTree,
    OnlineARMLP,
    OnlineFactorizedPC,
    OnlineMoE,
)
from mr.data import (
    generate_abrupt_switch,
    generate_context_hmm,
    generate_nonlinear_tar,
    load_alice_char_sequence,
    load_beijing_pm25_sequence,
    load_stooq_returns_sequence,
)
from mr.stats import bootstrap_ci, paired_test, prequential_nll

REPORTS_DIR = Path("reports")
RESULTS_DIR = REPORTS_DIR / "results"


def _kl_seq(p_true: np.ndarray, p_pred: np.ndarray) -> np.ndarray:
    p_safe = np.clip(p_pred, 1e-12, 1.0)
    mask = p_true > 0.0
    out = np.zeros(len(p_true), dtype=np.float64)
    for t in range(len(p_true)):
        m = mask[t]
        out[t] = float(np.sum(p_true[t, m] * (np.log(p_true[t, m]) - np.log(p_safe[t, m]))))
    return out


# ---------------------------------------------------------------------------
# Experiment 1: Non-MR Data-Generating Processes
# ---------------------------------------------------------------------------


def _build_exp1_models(domains: tuple[int, ...], lag: int, seed: int) -> dict[str, Any]:
    conns = [[0, j + 1] for j in range(lag)]
    return {
        "MR": DiscreteMixtureRatio(domains, conns, integration="taylor", predict_mode="bayesian"),
        "StdMix": DiscreteStandardMixture(domains, conns),
        "MoE_1pass": OnlineMoE(domains, conns, lr=0.03, window_size=1, seed=seed),
        "MoE_win32": OnlineMoE(domains, conns, lr=0.02, window_size=32, seed=seed),
        "EmpiricalMarkov": EmpiricalMarkov(domains, prior=1.0),
        "AR_MLP_1pass": OnlineARMLP(domains, hidden_dim=32, lr=0.02, window_size=1, seed=seed),
        "Online_PC": OnlineFactorizedPC(domains, n_components=4, prior=1.0, seed=seed),
    }


def _run_exp1_single(args: tuple[str, int, int, int]) -> dict[str, Any]:
    stream_name, n_obs, t_steps, seed = args
    lag = 2
    if stream_name == "context_hmm":
        X, y, p_true = generate_context_hmm(t_steps=t_steps, n_obs=n_obs, lag=lag, seed=seed)
    elif stream_name == "nonlinear_tar":
        X, y, p_true = generate_nonlinear_tar(t_steps=t_steps, n_obs=n_obs, lag=lag, seed=seed)
    elif stream_name == "abrupt_switch":
        X, y, p_true = generate_abrupt_switch(t_steps=t_steps, n_obs=n_obs, lag=lag, seed=seed)
    else:
        raise ValueError(f"Unknown stream: {stream_name}")

    domains = tuple([n_obs] * (lag + 1))
    models = _build_exp1_models(domains, lag=lag, seed=seed)
    out: dict[str, Any] = {"stream": stream_name, "n_obs": n_obs, "seed": seed, "models": {}}

    for name, model in models.items():
        t0 = time.perf_counter()
        preds = model.prequential_fit_predict(X, y)
        elapsed = time.perf_counter() - t0
        nll = prequential_nll(preds, y)
        kl = _kl_seq(p_true, preds)
        rec: dict[str, Any] = {
            "nll_curve": nll.tolist(),
            "kl_curve": kl.tolist(),
            "nll_total": float(np.sum(nll)),
            "nll_100": float(np.sum(nll[:100])),
            "nll_300": float(np.sum(nll[:300])),
            "kl_total": float(np.sum(kl)),
            "ms_per_step": 1000.0 * elapsed / float(t_steps),
            "n_params": int(model.n_parameters),
            "nonconverged": int(getattr(model, "nonconverged_count", 0)),
        }
        if stream_name == "abrupt_switch":
            p1 = t_steps // 3
            p2 = (2 * t_steps) // 3
            rec["post_switch1_100"] = float(np.sum(nll[p1 : p1 + 100]))
            rec["post_switch2_100"] = float(np.sum(nll[p2 : p2 + 100]))
        out["models"][name] = rec
    return out


def run_exp1(workers: int = 4, n_mc: int = 30) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp1_results.json"
    configs = [
        ("context_hmm", 5, 1000),
        ("context_hmm", 8, 1000),
        ("nonlinear_tar", 5, 1000),
        ("nonlinear_tar", 8, 1000),
        ("abrupt_switch", 5, 1200),
    ]
    tasks = []
    for stream, n_obs, t_steps in configs:
        for seed in range(n_mc):
            tasks.append((stream, n_obs, t_steps, seed))

    print(f"[Exp 1] Running {len(tasks)} runs ({n_mc} MC x {len(configs)} streams) on {workers} workers...")
    t_start = time.perf_counter()
    raw: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = [ex.submit(_run_exp1_single, t) for t in tasks]
        for fut in as_completed(futs):
            raw.append(fut.result())

    # Aggregate summary (without storing full 1200-step arrays per seed in JSON summary)
    summary: dict[str, Any] = {}
    for stream, n_obs, t_steps in configs:
        key = f"{stream}_O{n_obs}"
        runs = [r for r in raw if r["stream"] == stream and r["n_obs"] == n_obs]
        model_names = list(runs[0]["models"].keys())
        summary[key] = {
            "stream": stream,
            "n_obs": n_obs,
            "t_steps": t_steps,
            "n_mc": len(runs),
            "models": {},
            "paired_vs_mr": {},
            "mean_cum_nll_curve": {},
        }
        mr_totals = np.array([r["models"]["MR"]["nll_total"] for r in runs])
        for m in model_names:
            tot = np.array([r["models"][m]["nll_total"] for r in runs])
            n100 = np.array([r["models"][m]["nll_100"] for r in runs])
            n300 = np.array([r["models"][m]["nll_300"] for r in runs])
            kl_tot = np.array([r["models"][m]["kl_total"] for r in runs])
            ms = np.array([r["models"][m]["ms_per_step"] for r in runs])
            nc = sum(r["models"][m]["nonconverged"] for r in runs)
            m_mean, m_lo, m_hi = bootstrap_ci(tot)
            n1_mean, n1_lo, n1_hi = bootstrap_ci(n100)
            n3_mean, n3_lo, n3_hi = bootstrap_ci(n300)
            kl_mean, kl_lo, kl_hi = bootstrap_ci(kl_tot)
            entry: dict[str, Any] = {
                "nll_total_mean": m_mean,
                "nll_total_ci": [m_lo, m_hi],
                "nll_100_mean": n1_mean,
                "nll_100_ci": [n1_lo, n1_hi],
                "nll_300_mean": n3_mean,
                "nll_300_ci": [n3_lo, n3_hi],
                "kl_total_mean": kl_mean,
                "kl_total_ci": [kl_lo, kl_hi],
                "ms_per_step_mean": float(np.mean(ms)),
                "n_params": runs[0]["models"][m]["n_params"],
                "nonconverged_total": int(nc),
            }
            if stream == "abrupt_switch":
                ps1 = np.array([r["models"][m]["post_switch1_100"] for r in runs])
                ps2 = np.array([r["models"][m]["post_switch2_100"] for r in runs])
                entry["post_switch1_100_mean"] = float(np.mean(ps1))
                entry["post_switch2_100_mean"] = float(np.mean(ps2))
            summary[key]["models"][m] = entry
            if m != "MR":
                summary[key]["paired_vs_mr"][m] = paired_test(mr_totals, tot)
            # Save mean cumulative NLL curve (downsampled every 10 steps for compactness)
            curves = np.array([np.cumsum(r["models"][m]["nll_curve"]) for r in runs])
            mean_curve = np.mean(curves, axis=0)
            summary[key]["mean_cum_nll_curve"][m] = mean_curve[::10].tolist()

    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Exp 1] Done in {time.perf_counter() - t_start:.1f}s -> {out_path}")
    for key, s in summary.items():
        print(f"\n  Stream: {key} (n_mc={s['n_mc']}, T={s['t_steps']})")
        for m, st in s["models"].items():
            print(
                f"    {m:<16} | NLL@100={st['nll_100_mean']:6.1f}  NLL@300={st['nll_300_mean']:6.1f}  "
                f"NLL@T={st['nll_total_mean']:7.1f}  KL={st['kl_total_mean']:6.2f}  "
                f"ms/step={st['ms_per_step_mean']:.3f}  params={st['n_params']}"
            )


# ---------------------------------------------------------------------------
# Experiment 2: Taylor Projection Accuracy & Scaling Ablation
# ---------------------------------------------------------------------------


def _run_exp2_taylor_vs_mc(args: tuple[int, int, int, int]) -> dict[str, Any]:
    n_obs, n_comp, t_steps, seed = args
    # Build n_comp pairwise components (lag = n_comp)
    lag = n_comp
    X, y, _ = generate_context_hmm(t_steps=t_steps, n_obs=n_obs, lag=lag, seed=seed)
    domains = tuple([n_obs] * (lag + 1))
    conns = [[0, j + 1] for j in range(n_comp)]

    mr_t = DiscreteMixtureRatio(domains, conns, integration="taylor", predict_mode="bayesian")
    mr_a = DiscreteMixtureRatio(domains, conns, integration="taylor_alpha_only", predict_mode="bayesian")
    mr_mc = DiscreteMixtureRatio(
        domains, conns, integration="mc", mc_samples=2000, predict_mode="bayesian", seed=seed
    )

    t0 = time.perf_counter()
    p_t = mr_t.prequential_fit_predict(X, y)
    time_t = time.perf_counter() - t0

    t1 = time.perf_counter()
    p_a = mr_a.prequential_fit_predict(X, y)
    time_a = time.perf_counter() - t1

    t2 = time.perf_counter()
    p_mc = mr_mc.prequential_fit_predict(X, y)
    time_mc = time.perf_counter() - t2

    nll_t = prequential_nll(p_t, y)
    nll_a = prequential_nll(p_a, y)
    nll_mc = prequential_nll(p_mc, y)
    kl_t_mc = _kl_seq(p_mc, p_t)
    kl_a_mc = _kl_seq(p_mc, p_a)

    return {
        "n_obs": n_obs,
        "n_comp": n_comp,
        "seed": seed,
        "nll_taylor": float(np.sum(nll_t)),
        "nll_alpha_only": float(np.sum(nll_a)),
        "nll_mc": float(np.sum(nll_mc)),
        "kl_taylor_vs_mc_mean": float(np.mean(kl_t_mc)),
        "kl_taylor_vs_mc_max": float(np.max(kl_t_mc)),
        "kl_alpha_vs_mc_mean": float(np.mean(kl_a_mc)),
        "ms_taylor": 1000.0 * time_t / float(t_steps),
        "ms_alpha_only": 1000.0 * time_a / float(t_steps),
        "ms_mc": 1000.0 * time_mc / float(t_steps),
        "speedup": time_mc / max(time_t, 1e-12),
        "nonconv_taylor": int(mr_t.nonconverged_count),
    }


def _run_exp2_scaling(n_obs: int, n_comp: int, t_steps: int = 300, n_seeds: int = 5) -> dict[str, Any]:
    lag = n_comp
    domains = tuple([n_obs] * (lag + 1))
    conns = [[0, j + 1] for j in range(n_comp)]
    nlls, times, nonconvs = [], [], 0
    for seed in range(n_seeds):
        X, y, _ = generate_context_hmm(t_steps=t_steps, n_obs=n_obs, lag=lag, seed=1000 + seed)
        mr = DiscreteMixtureRatio(domains, conns, integration="taylor", predict_mode="bayesian")
        t0 = time.perf_counter()
        preds = mr.prequential_fit_predict(X, y)
        times.append(1000.0 * (time.perf_counter() - t0) / float(t_steps))
        nlls.append(float(np.sum(prequential_nll(preds, y))))
        nonconvs += mr.nonconverged_count
    return {
        "n_obs": n_obs,
        "n_comp": n_comp,
        "nll_mean": float(np.mean(nlls)),
        "ms_per_step_mean": float(np.mean(times)),
        "mr_params": int(n_comp + n_comp * n_obs * n_obs),
        "full_markov_params": int(n_obs ** (lag + 1)),
        "nonconverged_total": int(nonconvs),
    }


def run_exp2(workers: int = 4, n_mc: int = 12) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp2_results.json"

    print(f"[Exp 2a] Taylor vs MC integration ({n_mc} MC runs per config) on {workers} workers...")
    configs = [(5, 2), (5, 3), (5, 4), (10, 2)]
    tasks = [(o, c, 250, s) for o, c in configs for s in range(n_mc)]
    raw_tmc = []
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for res in ex.map(_run_exp2_taylor_vs_mc, tasks):
            raw_tmc.append(res)

    tmc_summary = {}
    for o, c in configs:
        runs = [r for r in raw_tmc if r["n_obs"] == o and r["n_comp"] == c]
        key = f"O{o}_c{c}"
        tmc_summary[key] = {
            "n_obs": o,
            "n_comp": c,
            "n_mc": len(runs),
            "kl_taylor_vs_mc_mean": float(np.mean([r["kl_taylor_vs_mc_mean"] for r in runs])),
            "kl_taylor_vs_mc_max": float(np.max([r["kl_taylor_vs_mc_max"] for r in runs])),
            "kl_alpha_vs_mc_mean": float(np.mean([r["kl_alpha_vs_mc_mean"] for r in runs])),
            "nll_diff_taylor_mc": float(np.mean([r["nll_taylor"] - r["nll_mc"] for r in runs])),
            "nll_diff_alpha_mc": float(np.mean([r["nll_alpha_only"] - r["nll_mc"] for r in runs])),
            "ms_taylor": float(np.mean([r["ms_taylor"] for r in runs])),
            "ms_mc": float(np.mean([r["ms_mc"] for r in runs])),
            "speedup": float(np.mean([r["speedup"] for r in runs])),
            "nonconv_taylor": int(sum(r["nonconv_taylor"] for r in runs)),
        }
        s = tmc_summary[key]
        print(
            f"  {key:<7} | KL(Taylor||MC)={s['kl_taylor_vs_mc_mean']:.2e}  "
            f"KL(Alpha||MC)={s['kl_alpha_vs_mc_mean']:.2e}  "
            f"dNLL={s['nll_diff_taylor_mc']:+.4f}  speedup={s['speedup']:.1f}x"
        )

    print("[Exp 2b] Scaling sweep over |c| and |O|...")
    scale_c = [_run_exp2_scaling(5, c, t_steps=300, n_seeds=5) for c in (2, 3, 4, 6)]
    scale_o = [_run_exp2_scaling(o, 2, t_steps=300, n_seeds=5) for o in (5, 10, 20, 40)]

    for label, rows in [("Sweep |c| (|O|=5)", scale_c), ("Sweep |O| (|c|=2)", scale_o)]:
        print(f"  {label}:")
        for r in rows:
            print(
                f"    O={r['n_obs']:2d}, c={r['n_comp']} | ms/step={r['ms_per_step_mean']:.3f}  "
                f"MR_params={r['mr_params']:5d}  Markov_params={r['full_markov_params']:>10d}  "
                f"nonconv={r['nonconverged_total']}"
            )

    payload = {"taylor_vs_mc": tmc_summary, "scale_c": scale_c, "scale_o": scale_o}
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"[Exp 2] Saved -> {out_path}")


# ---------------------------------------------------------------------------
# Experiment 3: Real-World Benchmarks (Online Single-Pass + Offline Split)
# ---------------------------------------------------------------------------


def _eval_real_dataset(
    name: str,
    X: np.ndarray,
    y: np.ndarray,
    domains: tuple[int, ...],
) -> dict[str, Any]:
    lag = len(domains) - 1
    conns = [[0, j + 1] for j in range(lag)]
    T = len(y)
    print(f"\n[Exp 3] Dataset '{name}': T={T}, domains={domains}")

    # Regime 1: Strict single-pass online prequential evaluation
    models_online = {
        "MR": DiscreteMixtureRatio(domains, conns, integration="taylor", predict_mode="bayesian"),
        "StdMix": DiscreteStandardMixture(domains, conns),
        "MoE_1pass": OnlineMoE(domains, conns, lr=0.03, window_size=1, seed=0),
        "MoE_win32": OnlineMoE(domains, conns, lr=0.02, window_size=32, seed=0),
        "EmpiricalMarkov": EmpiricalMarkov(domains, prior=1.0),
        "AR_MLP_1pass": OnlineARMLP(domains, hidden_dim=32, lr=0.02, window_size=1, seed=0),
        "Online_PC": OnlineFactorizedPC(domains, n_components=4, prior=1.0, seed=0),
    }

    online_res: dict[str, Any] = {}
    checkpoints = [cp for cp in (200, 500, 2000, 5000, T) if cp <= T]
    for m_name, model in models_online.items():
        t0 = time.perf_counter()
        preds = model.prequential_fit_predict(X, y)
        elapsed = time.perf_counter() - t0
        nll = prequential_nll(preds, y)
        cum = np.cumsum(nll)
        cp_dict = {str(cp): float(cum[cp - 1] / cp) for cp in checkpoints}
        online_res[m_name] = {
            "mean_nll_at": cp_dict,
            "ms_per_step": 1000.0 * elapsed / float(T),
            "n_params": int(model.n_parameters),
            "mean_nll_curve": (cum / np.arange(1, T + 1))[:: max(1, T // 200)].tolist(),
        }
        cp_str = "  ".join(f"@{cp}={cp_dict[str(cp)]:.4f}" for cp in checkpoints)
        print(f"  [Online]  {m_name:<16} | {cp_str} | {online_res[m_name]['ms_per_step']:.3f} ms/step")

    # Regime 2: Chronological 70% train / 30% test split (1-pass MR vs multi-epoch offline)
    split = int(0.7 * T)
    X_tr, y_tr = X[:split], y[:split]
    X_te, y_te = X[split:], y[split:]

    offline_res: dict[str, Any] = {}

    # MR (1 single pass!)
    t0 = time.perf_counter()
    mr_off = DiscreteMixtureRatio(domains, conns, integration="taylor", predict_mode="bayesian")
    mr_off.fit(X_tr, y_tr)
    t_fit = time.perf_counter() - t0
    p_te = mr_off.predict_proba(X_te)
    offline_res["MR_1pass"] = {
        "test_nll": float(np.mean(prequential_nll(p_te, y_te))),
        "train_sec": t_fit,
        "passes": 1,
        "n_params": int(mr_off.n_parameters),
    }

    # StdMix (1 single pass)
    t0 = time.perf_counter()
    sm_off = DiscreteStandardMixture(domains, conns)
    sm_off.fit(X_tr, y_tr)
    t_fit = time.perf_counter() - t0
    p_te = sm_off.predict_proba(X_te)
    offline_res["StdMix_1pass"] = {
        "test_nll": float(np.mean(prequential_nll(p_te, y_te))),
        "train_sec": t_fit,
        "passes": 1,
        "n_params": int(sm_off.n_parameters),
    }

    # EmpiricalMarkov (1 single pass)
    t0 = time.perf_counter()
    mk_off = EmpiricalMarkov(domains, prior=1.0)
    mk_off.prequential_fit_predict(X_tr, y_tr)
    t_fit = time.perf_counter() - t0
    p_te = np.array([mk_off.predict_proba_single(X_te[i]) for i in range(len(y_te))])
    offline_res["Markov_1pass"] = {
        "test_nll": float(np.mean(prequential_nll(p_te, y_te))),
        "train_sec": t_fit,
        "passes": 1,
        "n_params": int(mk_off.n_parameters),
    }

    # Offline Chow-Liu Tree (Probabilistic Circuit)
    t0 = time.perf_counter()
    cl_off = OfflineChowLiuTree(domains, prior=1.0).fit(X_tr, y_tr)
    t_fit = time.perf_counter() - t0
    p_te = cl_off.predict_proba_batch(X_te)
    offline_res["ChowLiu_PC"] = {
        "test_nll": float(np.mean(prequential_nll(p_te, y_te))),
        "train_sec": t_fit,
        "passes": 1,
        "n_params": int(cl_off.n_parameters),
    }

    # Offline multi-epoch AR-MLP (30 epochs)
    t0 = time.perf_counter()
    mlp_off = OnlineARMLP(domains, hidden_dim=32, lr=0.015, seed=0).fit_offline(
        X_tr, y_tr, epochs=30, batch_size=64, seed=0
    )
    t_fit = time.perf_counter() - t0
    p_te = mlp_off.predict_proba_batch(X_te)
    offline_res["AR_MLP_30ep"] = {
        "test_nll": float(np.mean(prequential_nll(p_te, y_te))),
        "train_sec": t_fit,
        "passes": 30,
        "n_params": int(mlp_off.n_parameters),
    }

    for m_name, st in offline_res.items():
        print(
            f"  [Offline] {m_name:<16} | test_nll={st['test_nll']:.4f}  "
            f"train={st['train_sec']:.2f}s  passes={st['passes']}  params={st['n_params']}"
        )

    return {
        "name": name,
        "T": T,
        "split": split,
        "domains": list(domains),
        "checkpoints": checkpoints,
        "online": online_res,
        "offline": offline_res,
    }


def run_exp3() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    out_path = RESULTS_DIR / "exp3_results.json"
    loaders = [
        ("alice_chars_O8_lag3", lambda: load_alice_char_sequence(max_len=8000, lag=3)),
        ("sp500_returns_O5_lag2", lambda: load_stooq_returns_sequence("^spx", n_bins=5, warmup=500, max_len=5000, lag=2)),
        ("beijing_pm25_O6_lag2", lambda: load_beijing_pm25_sequence(n_bins=6, warmup=500, max_len=8000, lag=2)),
    ]
    results = {}
    for name, fn in loaders:
        try:
            X, y, domains, labels = fn()
            res = _eval_real_dataset(name, X, y, domains)
            res["labels"] = labels
            results[name] = res
        except Exception as exc:
            print(f"[Exp 3] WARNING: Failed to load/run '{name}': {exc}")
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\n[Exp 3] Saved -> {out_path}")


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------


def make_plots() -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    # Exp 1 plots (exclude dropped MoE_win32 strawman)
    DROP_MODELS = {"MoE_win32"}
    e1_path = RESULTS_DIR / "exp1_results.json"
    if e1_path.exists():
        e1 = json.loads(e1_path.read_text(encoding="utf-8"))
        keys = list(e1.keys())
        fig, axes = plt.subplots(1, len(keys), figsize=(4.2 * len(keys), 3.6), squeeze=False)
        for ax, key in zip(axes[0], keys):
            s = e1[key]
            t_grid = np.arange(0, s["t_steps"], 10)
            for m, curve in s["mean_cum_nll_curve"].items():
                if m in DROP_MODELS:
                    continue
                n = min(len(t_grid), len(curve))
                lw = 2.3 if m == "MR" else 1.3
                ax.plot(t_grid[:n], curve[:n], label=m, linewidth=lw)
            ax.set_title(key)
            ax.set_xlabel("Step t")
            ax.set_ylabel("Cumulative NLL (lower is better)")
            ax.grid(alpha=0.25)
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "exp1_prequential_curves.png", dpi=150)
        plt.close(fig)

        # Small-data bar chart (t=100, 300) in readable 2x3 grid
        fig, axes = plt.subplots(2, 3, figsize=(11.0, 5.6))
        flat_axes = axes.ravel()
        for ax, key in zip(flat_axes, keys):
            s = e1[key]
            mnames = [m for m in s["models"].keys() if m not in DROP_MODELS]
            x = np.arange(len(mnames))
            vals100 = [s["models"][m]["nll_100_mean"] / 100.0 for m in mnames]
            vals300 = [s["models"][m]["nll_300_mean"] / 300.0 for m in mnames]
            ax.bar(x - 0.18, vals100, width=0.35, label="Early prefix (t <= 100)", color="#1f77b4")
            ax.bar(x + 0.18, vals300, width=0.35, label="Medium prefix (t <= 300)", color="#ff7f0e")
            ax.set_xticks(x)
            ax.set_xticklabels(mnames, rotation=28, ha="right", fontsize=8)
            ax.set_ylabel("Mean NLL / step (lower is better)", fontsize=8)
            ax.set_title(f"{key} (30 MC)", fontsize=9.5, fontweight="bold")
            ymin = max(0.0, min(vals100 + vals300) - 0.15)
            ymax = max(vals100 + vals300) + 0.08
            ax.set_ylim(ymin, ymax)
            ax.grid(axis="y", alpha=0.25)
        # Put shared legend & note in the 6th panel
        if len(keys) < len(flat_axes):
            leg_ax = flat_axes[len(keys)]
            leg_ax.axis("off")
            handles, labels = flat_axes[0].get_legend_handles_labels()
            leg_ax.legend(handles, labels, loc="center", fontsize=10, frameon=True, title="Evaluation Horizon", title_fontsize=10.5)
            leg_ax.text(
                0.5, 0.18,
                "All models: strictly 1-pass causal\nPairwise MR & StdMix (V0=1, lambda=1)\nLower mean NLL/step = better",
                ha="center", va="center", fontsize=8.5, color="#333333",
                transform=leg_ax.transAxes,
            )
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "exp1_small_data_bars.png", dpi=160)
        plt.close(fig)

    # Exp 2 plots
    e2_path = RESULTS_DIR / "exp2_results.json"
    if e2_path.exists():
        e2 = json.loads(e2_path.read_text(encoding="utf-8"))
        tmc = list(e2["taylor_vs_mc"].values())
        labels = [f"O={r['n_obs']},c={r['n_comp']}" for r in tmc]
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
        x = np.arange(len(labels))
        ax1.bar(x - 0.18, [r["kl_taylor_vs_mc_mean"] for r in tmc], width=0.35, label="Full Taylor")
        ax1.bar(x + 0.18, [r["kl_alpha_vs_mc_mean"] for r in tmc], width=0.35, label="Alpha-only (legacy)")
        ax1.set_yscale("log")
        ax1.set_xticks(x)
        ax1.set_xticklabels(labels)
        ax1.set_ylabel("Mean KL(MC || Approx)")
        ax1.set_title("Taylor Accuracy vs. Monte Carlo (S=2000)")
        ax1.legend(fontsize=8)
        ax1.grid(axis="y", alpha=0.25)

        ax2.bar(x, [r["speedup"] for r in tmc])
        ax2.set_xticks(x)
        ax2.set_xticklabels(labels)
        ax2.set_ylabel("Speedup (MC time / Taylor time)")
        ax2.set_title("Taylor Speedup Factor")
        ax2.grid(axis="y", alpha=0.25)
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "exp2_taylor_vs_mc.png", dpi=150)
        plt.close(fig)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.2, 3.6))
        sc = e2["scale_c"]
        ax1.plot([r["n_comp"] for r in sc], [r["ms_per_step_mean"] for r in sc], "o-", label="ms/step")
        ax1.set_xlabel("Components |c| (|O|=5)")
        ax1.set_ylabel("ms/step")
        ax1.set_title("Runtime vs. |c|")
        ax1.grid(alpha=0.25)

        so = e2["scale_o"]
        ax2.semilogy([r["n_obs"] for r in so], [r["mr_params"] for r in so], "o-", label="MR params")
        ax2.semilogy([r["n_obs"] for r in so], [r["full_markov_params"] for r in so], "s--", label="Full Markov table")
        ax2.set_xlabel("Alphabet size |O| (|c|=2)")
        ax2.set_ylabel("Parameter count (log)")
        ax2.set_title("Memory Scaling vs. |O|")
        ax2.legend(fontsize=8)
        ax2.grid(alpha=0.25)
        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "exp2_scaling_O_c.png", dpi=150)
        plt.close(fig)

    # Exp 3 plots (exclude dropped MoE_win32 strawman)
    e3_path = RESULTS_DIR / "exp3_results.json"
    if e3_path.exists():
        e3 = json.loads(e3_path.read_text(encoding="utf-8"))
        if e3:
            keys = list(e3.keys())
            titles = {
                "alice_chars_O8_lag3": "Alice's Adventures (|O|=8, lag-3, T=7997)",
                "beijing_pm25_O6_lag2": "Beijing PM2.5 Binned (|O|=6, lag-2, T=7998)",
            }
            fig, axes = plt.subplots(1, len(keys), figsize=(5.2 * len(keys), 3.9), squeeze=False)
            for ax, key in zip(axes[0], keys):
                ds = e3[key]
                T = ds["T"]
                step = max(1, T // 200)
                t_grid = np.arange(1, T + 1)[::step]
                for m, st in ds["online"].items():
                    if m in DROP_MODELS:
                        continue
                    curve = st["mean_nll_curve"]
                    n = min(len(t_grid), len(curve))
                    lw = 2.4 if m == "MR" else 1.4
                    ls = "--" if m == "StdMix" else "-"
                    ax.plot(t_grid[:n], curve[:n], label=m, linewidth=lw, linestyle=ls)
                ax.set_title(titles.get(key, key), fontsize=9.5, fontweight="bold")
                ax.set_xlabel("Stream step t")
                ax.set_ylabel("Running mean NLL (lower is better)")
                ax.grid(alpha=0.25)
                ax.legend(fontsize=8, loc="upper right", framealpha=0.92)
            fig.tight_layout()
            fig.savefig(REPORTS_DIR / "exp3_real_benchmarks.png", dpi=160)
            plt.close(fig)
    print(f"[Plots] Generated figures in {REPORTS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=["exp1", "exp2", "exp3", "plots", "all"],
        default="all",
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--mc-exp1", type=int, default=30)
    parser.add_argument("--mc-exp2", type=int, default=12)
    args = parser.parse_args()

    if args.only in ("exp1", "all"):
        run_exp1(workers=args.workers, n_mc=args.mc_exp1)
    if args.only in ("exp2", "all"):
        run_exp2(workers=args.workers, n_mc=args.mc_exp2)
    if args.only in ("exp3", "all"):
        run_exp3()
    if args.only in ("plots", "all"):
        make_plots()


if __name__ == "__main__":
    main()
