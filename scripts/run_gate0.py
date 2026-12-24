"""Gate 0: Reproduce Paper C (IJACSP 2021) §5.3 Table 1 sanity check.

Compares DiscreteMixtureRatio (MR) against DiscreteStandardMixture (StdMix)
on the exact Paper C §5.3 setting:
    |O| = 5, rho_t = (O_{t-1}, O_{t-2}), |c| = 2, |t| = 500, 200 MC runs.
Three simulated environments:
    1. E = M (random Theta_M per MC run)
    2. E = S (random Theta_S per MC run)
    3. E = M_fixed (fixed Theta_M producing strongly dynamic weights w_c(rho_t))

Note: Forgetting is disabled (lambda = 1) in this baseline core check.
"""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from mr import DiscreteMixtureRatio, DiscreteStandardMixture

N_OBS = 5
T_STEPS = 500
N_MC = 200
CONNECTIONS = [[0, 1], [0, 2]]
DOMAINS = [N_OBS, N_OBS, N_OBS]


def _kl_div(p_true: np.ndarray, p_pred: np.ndarray) -> float:
    p_pred_safe = np.maximum(p_pred, 1e-15)
    mask = p_true > 0.0
    return float(np.sum(p_true[mask] * (np.log(p_true[mask]) - np.log(p_pred_safe[mask]))))


def _mr_true_probs(
    o_prev1: int,
    o_prev2: int,
    alpha: float,
    J1: np.ndarray,
    J2: np.ndarray,
) -> np.ndarray:
    """Compute M(O_t | O_{t-1}, O_{t-2}) where J1, J2 have shape (|O|, |O|) indexed [reg, obs]."""
    num = alpha * J1[o_prev1] + (1.0 - alpha) * J2[o_prev2]
    return num / float(np.sum(num))


def _std_true_probs(
    o_prev1: int,
    o_prev2: int,
    alpha: float,
    S1: np.ndarray,
    S2: np.ndarray,
) -> np.ndarray:
    """Compute S(O_t | O_{t-1}, O_{t-2}) where S1, S2 have shape (|O|, |O|) indexed [reg, obs]."""
    return alpha * S1[o_prev1] + (1.0 - alpha) * S2[o_prev2]


def _make_dynamic_weight_mr() -> tuple[float, np.ndarray, np.ndarray]:
    """Deterministic MR parameters yielding strongly regressor-dependent weights w_c(rho_t)."""
    # Component 1 dominates when O_{t-1} in {0, 1} (sharp mass in rows 0, 1);
    # Component 2 dominates when O_{t-2} in {3, 4} (sharp mass in rows 3, 4).
    J1 = np.full((N_OBS, N_OBS), 0.005, dtype=np.float64)
    J1[0] = [0.22, 0.14, 0.02, 0.01, 0.01]
    J1[1] = [0.02, 0.22, 0.14, 0.01, 0.01]
    J1[2] = [0.01, 0.01, 0.02, 0.01, 0.01]
    J1[3] = [0.005, 0.005, 0.005, 0.005, 0.005]
    J1[4] = [0.005, 0.005, 0.005, 0.005, 0.005]
    J1 /= J1.sum()

    J2 = np.full((N_OBS, N_OBS), 0.005, dtype=np.float64)
    J2[0] = [0.005, 0.005, 0.005, 0.005, 0.005]
    J2[1] = [0.005, 0.005, 0.005, 0.005, 0.005]
    J2[2] = [0.01, 0.01, 0.01, 0.02, 0.01]
    J2[3] = [0.01, 0.01, 0.02, 0.22, 0.14]
    J2[4] = [0.05, 0.01, 0.01, 0.09, 0.24]
    J2 /= J2.sum()

    return 0.5, J1, J2


def _run_one_mc(args: tuple[str, int, str, str, int]) -> dict[str, object]:
    case, t_steps, integration, predict_mode, run_seed = args
    rng = np.random.default_rng(run_seed)
    fixed_params = _make_dynamic_weight_mr()

    if case == "E=M":
        alpha = float(rng.uniform(0.1, 0.9))
        J1 = rng.dirichlet(np.ones(N_OBS * N_OBS)).reshape(N_OBS, N_OBS)
        J2 = rng.dirichlet(np.ones(N_OBS * N_OBS)).reshape(N_OBS, N_OBS)
        params = (alpha, J1, J2)
    elif case == "E=M_fixed":
        params = fixed_params
    elif case == "E=S":
        alpha = float(rng.uniform(0.1, 0.9))
        S1 = rng.dirichlet(np.ones(N_OBS), size=N_OBS)
        S2 = rng.dirichlet(np.ones(N_OBS), size=N_OBS)
        params = (alpha, S1, S2)
    else:
        raise ValueError(f"Unknown case: {case}")

    o_prev2 = int(rng.integers(0, N_OBS))
    o_prev1 = int(rng.integers(0, N_OBS))

    mr = DiscreteMixtureRatio(
        DOMAINS,
        CONNECTIONS,
        integration=integration,  # type: ignore[arg-type]
        predict_mode=predict_mode,  # type: ignore[arg-type]
    )
    sm = DiscreteStandardMixture(DOMAINS, CONNECTIONS)

    kl_mr = 0.0
    kl_std = 0.0
    mr_time = 0.0
    std_time = 0.0
    w1_min, w1_max = 1.0, 0.0

    for _t in range(t_steps):
        if case in ("E=M", "E=M_fixed"):
            alpha, J1, J2 = params
            n1 = alpha * float(J1[o_prev1].sum())
            n2 = (1.0 - alpha) * float(J2[o_prev2].sum())
            w1 = n1 / (n1 + n2)
            w1_min = min(w1_min, w1)
            w1_max = max(w1_max, w1)
            p_true = _mr_true_probs(o_prev1, o_prev2, alpha, J1, J2)
        else:
            alpha, S1, S2 = params
            p_true = _std_true_probs(o_prev1, o_prev2, alpha, S1, S2)

        obs = int(rng.choice(N_OBS, p=p_true))
        reg = (o_prev1, o_prev2)

        t0 = time.perf_counter()
        p_mr = mr.update(reg, obs)
        mr_time += time.perf_counter() - t0

        t1 = time.perf_counter()
        p_std = sm.update(reg, obs)
        std_time += time.perf_counter() - t1

        kl_mr += _kl_div(p_true, p_mr)
        kl_std += _kl_div(p_true, p_std)

        o_prev2 = o_prev1
        o_prev1 = obs

    return {
        "kl_mr": kl_mr,
        "kl_std": kl_std,
        "delta": kl_mr - kl_std,
        "mr_time": mr_time,
        "std_time": std_time,
        "nonconv_mr": int(mr.nonconverged_count),
        "nonconv_std": int(sm.nonconverged_count),
        "w1_range": (w1_max - w1_min) if case == "E=M_fixed" else None,
    }


def run_case(
    case: str,
    *,
    n_mc: int = N_MC,
    t_steps: int = T_STEPS,
    integration: str = "taylor",
    predict_mode: str = "bayesian",
    seed: int = 2021,
    workers: int = 8,
) -> dict[str, object]:
    tasks = [
        (case, t_steps, integration, predict_mode, seed * 10000 + run)
        for run in range(n_mc)
    ]
    if workers > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            rows = list(ex.map(_run_one_mc, tasks))
    else:
        rows = [_run_one_mc(t) for t in tasks]

    deltas = np.array([r["delta"] for r in rows], dtype=np.float64)
    kl_mr_all = np.array([r["kl_mr"] for r in rows], dtype=np.float64)
    kl_std_all = np.array([r["kl_std"] for r in rows], dtype=np.float64)
    mr_time = float(sum(r["mr_time"] for r in rows))
    std_time = float(sum(r["std_time"] for r in rows))
    nonconv_mr = int(sum(r["nonconv_mr"] for r in rows))
    nonconv_std = int(sum(r["nonconv_std"] for r in rows))
    w1_ranges = [float(r["w1_range"]) for r in rows if r["w1_range"] is not None]

    return {
        "case": case,
        "integration": integration,
        "predict_mode": predict_mode,
        "n_mc": n_mc,
        "t_steps": t_steps,
        "delta_mean": float(np.mean(deltas)),
        "delta_median": float(np.median(deltas)),
        "delta_min": float(np.min(deltas)),
        "delta_max": float(np.max(deltas)),
        "delta_std": float(np.std(deltas, ddof=1)),
        "kl_mr_mean": float(np.mean(kl_mr_all)),
        "kl_std_mean": float(np.mean(kl_std_all)),
        "mr_ms_per_step": 1000.0 * mr_time / (n_mc * t_steps),
        "std_ms_per_step": 1000.0 * std_time / (n_mc * t_steps),
        "mr_sec_per_run": mr_time / n_mc,
        "nonconv_mr": nonconv_mr,
        "nonconv_std": nonconv_std,
        "w1_range_mean": float(np.mean(w1_ranges)) if w1_ranges else None,
    }


def main() -> None:
    print("Running Gate 0: Paper C Table 1 Sanity Check (lambda = 1, no forgetting)")
    print("Paper C Table 1 reference (mean / median / std):")
    print("  E=M      : -0.7001 / -0.7818 / 1.0583")
    print("  E=S      : -0.5729 / -0.5957 / 0.9377")
    print("  E=M_fixed: -9.1191 / -9.0598 / 2.0317")
    print("-" * 78)

    results = []
    for case in ("E=M", "E=S", "E=M_fixed"):
        res = run_case(case, n_mc=N_MC, t_steps=T_STEPS, integration="taylor", predict_mode="bayesian")
        results.append(res)
        print(
            f"{res['case']:<10} | mean={res['delta_mean']:+8.4f}  med={res['delta_median']:+8.4f}  "
            f"std={res['delta_std']:6.4f}  [{res['delta_min']:+7.3f}, {res['delta_max']:+7.3f}] | "
            f"MR={res['mr_sec_per_run']:.3f}s/run ({res['mr_ms_per_step']:.3f} ms/step) | "
            f"nonconv={res['nonconv_mr']}/{res['nonconv_std']}"
        )

    # Diagnostic comparison: taylor vs taylor_alpha_only & bayesian vs plugin on 50 runs
    print("-" * 78)
    print("Diagnostic (50 MC runs): full Taylor vs legacy alpha-only & Bayesian vs plug-in")
    for integ, pmode in [
        ("taylor", "bayesian"),
        ("taylor", "plugin"),
        ("taylor_alpha_only", "plugin"),
    ]:
        res = run_case("E=M_fixed", n_mc=50, t_steps=T_STEPS, integration=integ, predict_mode=pmode, seed=99)
        print(
            f"  {integ:<18} {pmode:<9} | mean={res['delta_mean']:+8.4f}  "
            f"KL_MR={res['kl_mr_mean']:7.3f}  KL_Std={res['kl_std_mean']:7.3f}"
        )

    out_dir = Path("reports")
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "gate0_results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved Gate 0 results to {out_path}")


if __name__ == "__main__":
    main()
