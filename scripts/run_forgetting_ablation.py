"""Compare forgetting rules on stationary, abrupt-switch, and real-world streams."""

from __future__ import annotations

import json
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np

from mr import (
    DiscreteMixtureRatio,
    DiscreteStandardMixture,
    NoForgetting,
    PaperCForgetting,
    StabilizedExponentialForgetting,
)
from mr.baselines import OnlineMoE
from mr.data import (
    generate_abrupt_switch,
    generate_context_hmm,
    load_alice_char_sequence,
    load_beijing_pm25_sequence,
)
from mr.stats import prequential_nll


def _eval_stream(args: tuple[str, int, int, int]) -> dict[str, dict[str, float]]:
    stream, n_obs, t_steps, seed = args
    lag = 2
    if stream == "context_hmm":
        X, y, _ = generate_context_hmm(t_steps=t_steps, n_obs=n_obs, lag=lag, seed=seed)
    elif stream == "abrupt_switch":
        X, y, _ = generate_abrupt_switch(t_steps=t_steps, n_obs=n_obs, lag=lag, seed=seed)
    else:
        raise ValueError(stream)

    domains = tuple([n_obs] * (lag + 1))
    conns = [[0, 1], [0, 2]]
    models = {
        "MR_no_forget": DiscreteMixtureRatio(domains, conns, forgetting=NoForgetting()),
        "MR_PaperC": DiscreteMixtureRatio(domains, conns, forgetting=PaperCForgetting()),
        "MR_exp_0.99": DiscreteMixtureRatio(domains, conns, forgetting=StabilizedExponentialForgetting(0.99)),
        "MR_exp_0.98": DiscreteMixtureRatio(domains, conns, forgetting=StabilizedExponentialForgetting(0.98)),
        "StdMix_no_forget": DiscreteStandardMixture(domains, conns, forgetting=NoForgetting()),
        "StdMix_PaperC": DiscreteStandardMixture(domains, conns, forgetting=PaperCForgetting()),
        "StdMix_exp_0.99": DiscreteStandardMixture(domains, conns, forgetting=StabilizedExponentialForgetting(0.99)),
        "StdMix_exp_0.98": DiscreteStandardMixture(domains, conns, forgetting=StabilizedExponentialForgetting(0.98)),
        "MoE_1pass": OnlineMoE(domains, conns, lr=0.03, window_size=1, seed=seed),
    }

    res: dict[str, dict[str, float]] = {}
    for name, m in models.items():
        lam_as = []
        lam_cs = []
        nll_list = []
        for t in range(len(y)):
            p = m.update(X[t], int(y[t]))
            nll_list.append(-float(np.log(max(p[int(y[t])], 1e-12))))
            if hasattr(m, "last_lambda_alpha"):
                lam_as.append(m.last_lambda_alpha)
                lam_cs.append(float(np.mean(m.last_lambda_components)))
        nll = np.array(nll_list)
        entry = {
            "nll_total": float(np.sum(nll)),
            "nll_300": float(np.sum(nll[:300])),
            "nonconv": float(getattr(m, "nonconverged_count", 0)),
        }
        if stream == "abrupt_switch":
            p1, p2 = t_steps // 3, (2 * t_steps) // 3
            entry["post_sw1_100"] = float(np.sum(nll[p1 : p1 + 100]))
            entry["post_sw2_100"] = float(np.sum(nll[p2 : p2 + 100]))
        if lam_as:
            entry["lam_a_mean"] = float(np.mean(lam_as))
            entry["lam_c_mean"] = float(np.mean(lam_cs))
        res[name] = entry
    return res


def main() -> None:
    t0 = time.perf_counter()
    summary: dict[str, object] = {}

    for stream, n_obs, t_steps in [
        ("context_hmm", 5, 1000),
        ("context_hmm", 8, 1000),
        ("abrupt_switch", 5, 1200),
    ]:
        tasks = [(stream, n_obs, t_steps, s) for s in range(20)]
        with ProcessPoolExecutor(max_workers=10) as ex:
            rows = list(ex.map(_eval_stream, tasks))
        key = f"{stream}_O{n_obs}"
        print(f"\n=== {key} (20 MC, T={t_steps}) ===")
        agg = {}
        for m in rows[0].keys():
            tot = float(np.mean([r[m]["nll_total"] for r in rows]))
            n300 = float(np.mean([r[m]["nll_300"] for r in rows]))
            nc = int(sum(r[m]["nonconv"] for r in rows))
            d = {"nll_total": tot, "nll_300": n300, "nonconv": nc}
            extra = ""
            if "post_sw1_100" in rows[0][m]:
                s1 = float(np.mean([r[m]["post_sw1_100"] for r in rows]))
                s2 = float(np.mean([r[m]["post_sw2_100"] for r in rows]))
                d["post_sw1_100"] = s1
                d["post_sw2_100"] = s2
                extra += f"  sw1={s1:5.1f}  sw2={s2:5.1f}"
            if "lam_a_mean" in rows[0][m]:
                la = float(np.mean([r[m]["lam_a_mean"] for r in rows]))
                lc = float(np.mean([r[m]["lam_c_mean"] for r in rows]))
                d["lam_a_mean"] = la
                d["lam_c_mean"] = lc
                extra += f"  lam=({la:.3f},{lc:.3f})"
            agg[m] = d
            print(f"  {m:<17} | NLL@300={n300:6.1f}  NLL@T={tot:7.1f}  nc={nc}{extra}")
        summary[key] = agg

    # Real-world quick check (cached locally)
    for name, loader in [
        ("alice_chars_O8_lag3", lambda: load_alice_char_sequence(max_len=8000, lag=3)),
        ("beijing_pm25_O6_lag2", lambda: load_beijing_pm25_sequence(n_bins=6, warmup=500, max_len=8000, lag=2)),
    ]:
        X, y, domains, _ = loader()
        lag = len(domains) - 1
        conns = [[0, j + 1] for j in range(lag)]
        print(f"\n=== {name} (T={len(y)}) ===")
        agg = {}
        for m_name, model in [
            ("MR_no_forget", DiscreteMixtureRatio(domains, conns, forgetting=NoForgetting())),
            ("MR_PaperC", DiscreteMixtureRatio(domains, conns, forgetting=PaperCForgetting())),
            ("MR_exp_0.995", DiscreteMixtureRatio(domains, conns, forgetting=StabilizedExponentialForgetting(0.995))),
            ("MR_exp_0.99", DiscreteMixtureRatio(domains, conns, forgetting=StabilizedExponentialForgetting(0.99))),
            ("StdMix_no_forget", DiscreteStandardMixture(domains, conns, forgetting=NoForgetting())),
            ("StdMix_PaperC", DiscreteStandardMixture(domains, conns, forgetting=PaperCForgetting())),
        ]:
            preds = model.prequential_fit_predict(X, y)
            nll = prequential_nll(preds, y)
            agg[m_name] = {
                "mean_nll_500": float(np.mean(nll[:500])),
                "mean_nll_T": float(np.mean(nll)),
                "nonconv": int(model.nonconverged_count),
            }
            print(
                f"  {m_name:<17} | @500={agg[m_name]['mean_nll_500']:.4f}  "
                f"@T={agg[m_name]['mean_nll_T']:.4f}  nc={agg[m_name]['nonconv']}"
            )
        summary[name] = agg

    out_path = Path("reports/results/forgetting_ablation.json")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved forgetting ablation in {time.perf_counter() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
