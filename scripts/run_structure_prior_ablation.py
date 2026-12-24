"""Honest structure and prior-concentration ablation (Exp 1 & Exp 3) + plots."""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mr import (
    DiscreteMixtureRatio,
    DiscreteStandardMixture,
    NoForgetting,
    PaperCForgetting,
    StabilizedExponentialForgetting,
)
from mr.baselines import EmpiricalMarkov, OnlineMoE
from mr.data import (
    generate_context_hmm,
    load_alice_char_sequence,
    load_beijing_pm25_sequence,
)
from mr.stats import prequential_nll

REPORTS_DIR = Path("reports")
RESULTS_DIR = REPORTS_DIR / "results"


def _make_V_init(domains: tuple[int, ...], conns: list[list[int]], prior: float) -> list[np.ndarray]:
    out = []
    for c in conns:
        sz = int(np.prod([domains[i] for i in c]))
        out.append(np.full(sz, prior, dtype=np.float64))
    return out


def _make_V_init_std(domains: tuple[int, ...], conns: list[list[int]], prior: float) -> list[np.ndarray]:
    out = []
    n_obs = domains[0]
    for c in conns:
        r_card = int(np.prod([domains[i] for i in c if i != 0]))
        out.append(np.full((r_card, n_obs), prior, dtype=np.float64))
    return out


def run_alice_structure_ablation() -> dict[str, object]:
    X, y, domains, _ = load_alice_char_sequence(max_len=8000, lag=3)
    T = len(y)
    structures = [
        ("pair_01_02_03", [[0, 1], [0, 2], [0, 3]]),
        ("tri_012_03", [[0, 1, 2], [0, 3]]),
        ("tri_012_013", [[0, 1, 2], [0, 1, 3]]),
        ("full_0123", [[0, 1, 2, 3]]),
    ]
    print(f"\n=== Alice Structure Ablation (O=8, lag=3, T={T}, prior=1.0) ===")
    out: dict[str, object] = {}
    for label, conns in structures:
        row: dict[str, dict[str, float]] = {}
        mr = DiscreteMixtureRatio(domains, conns)
        p_mr = mr.prequential_fit_predict(X, y)
        nll_mr = prequential_nll(p_mr, y)
        row["MR"] = {
            "at_200": float(np.mean(nll_mr[:200])),
            "at_500": float(np.mean(nll_mr[:500])),
            "at_2000": float(np.mean(nll_mr[:2000])),
            "at_T": float(np.mean(nll_mr)),
            "params": float(mr.n_parameters),
            "nonconv": float(mr.nonconverged_count),
        }

        sm = DiscreteStandardMixture(domains, conns)
        p_sm = sm.prequential_fit_predict(X, y)
        nll_sm = prequential_nll(p_sm, y)
        row["StdMix"] = {
            "at_200": float(np.mean(nll_sm[:200])),
            "at_500": float(np.mean(nll_sm[:500])),
            "at_2000": float(np.mean(nll_sm[:2000])),
            "at_T": float(np.mean(nll_sm)),
            "params": float(sm.n_parameters),
            "nonconv": float(sm.nonconverged_count),
        }

        if len(conns) > 1:
            moe = OnlineMoE(domains, conns, lr=0.03, window_size=1, seed=0)
            p_moe = moe.prequential_fit_predict(X, y)
            nll_moe = prequential_nll(p_moe, y)
            row["MoE_1pass"] = {
                "at_200": float(np.mean(nll_moe[:200])),
                "at_500": float(np.mean(nll_moe[:500])),
                "at_2000": float(np.mean(nll_moe[:2000])),
                "at_T": float(np.mean(nll_moe)),
                "params": float(moe.n_parameters),
            }

        out[label] = row
        print(f"  {label:<15} {conns}:")
        for m, st in row.items():
            print(
                f"    {m:<10} | @200={st['at_200']:.4f}  @500={st['at_500']:.4f}  "
                f"@2000={st['at_2000']:.4f}  @T={st['at_T']:.4f}  params={int(st['params'])}"
            )
    return out


def run_prior_ablation() -> dict[str, object]:
    priors = [0.1, 0.25, 0.5, 1.0, 2.0]
    out: dict[str, object] = {}

    # 1. Alice (pairwise and trigram+unigram)
    X_a, y_a, dom_a, _ = load_alice_char_sequence(max_len=8000, lag=3)
    for label, conns in [
        ("alice_pair_01_02_03", [[0, 1], [0, 2], [0, 3]]),
        ("alice_tri_012_03", [[0, 1, 2], [0, 3]]),
    ]:
        print(f"\n=== Prior Ablation: {label} ===")
        rows = {}
        for pr in priors:
            mr = DiscreteMixtureRatio(dom_a, conns, V_init=_make_V_init(dom_a, conns, pr))
            sm = DiscreteStandardMixture(dom_a, conns, V_init=_make_V_init_std(dom_a, conns, pr))
            n_mr = prequential_nll(mr.prequential_fit_predict(X_a, y_a), y_a)
            n_sm = prequential_nll(sm.prequential_fit_predict(X_a, y_a), y_a)
            rows[str(pr)] = {
                "MR_200": float(np.mean(n_mr[:200])),
                "MR_500": float(np.mean(n_mr[:500])),
                "MR_T": float(np.mean(n_mr)),
                "MR_nc": int(mr.nonconverged_count),
                "Std_200": float(np.mean(n_sm[:200])),
                "Std_500": float(np.mean(n_sm[:500])),
                "Std_T": float(np.mean(n_sm)),
            }
            print(
                f"  prior={pr:<4} | MR @200={rows[str(pr)]['MR_200']:.4f}  @500={rows[str(pr)]['MR_500']:.4f}  "
                f"@T={rows[str(pr)]['MR_T']:.4f} (nc={mr.nonconverged_count}) | "
                f"Std @200={rows[str(pr)]['Std_200']:.4f}  @T={rows[str(pr)]['Std_T']:.4f}"
            )
        out[label] = rows

    # 2. Beijing PM2.5 (O=6, lag=2)
    X_p, y_p, dom_p, _ = load_beijing_pm25_sequence(n_bins=6, warmup=500, max_len=8000, lag=2)
    conns_p = [[0, 1], [0, 2]]
    print("\n=== Prior Ablation: beijing_pm25_O6_lag2 ===")
    rows_p = {}
    for pr in priors:
        mr = DiscreteMixtureRatio(dom_p, conns_p, V_init=_make_V_init(dom_p, conns_p, pr))
        sm = DiscreteStandardMixture(dom_p, conns_p, V_init=_make_V_init_std(dom_p, conns_p, pr))
        mk = EmpiricalMarkov(dom_p, prior=pr)
        n_mr = prequential_nll(mr.prequential_fit_predict(X_p, y_p), y_p)
        n_sm = prequential_nll(sm.prequential_fit_predict(X_p, y_p), y_p)
        n_mk = prequential_nll(mk.prequential_fit_predict(X_p, y_p), y_p)
        rows_p[str(pr)] = {
            "MR_200": float(np.mean(n_mr[:200])),
            "MR_500": float(np.mean(n_mr[:500])),
            "MR_T": float(np.mean(n_mr)),
            "MR_nc": int(mr.nonconverged_count),
            "Std_200": float(np.mean(n_sm[:200])),
            "Std_500": float(np.mean(n_sm[:500])),
            "Std_T": float(np.mean(n_sm)),
            "Markov_200": float(np.mean(n_mk[:200])),
            "Markov_T": float(np.mean(n_mk)),
        }
        print(
            f"  prior={pr:<4} | MR @200={rows_p[str(pr)]['MR_200']:.4f}  @T={rows_p[str(pr)]['MR_T']:.4f} "
            f"(nc={mr.nonconverged_count}) | Std @200={rows_p[str(pr)]['Std_200']:.4f}  "
            f"@T={rows_p[str(pr)]['Std_T']:.4f} | Mk @200={rows_p[str(pr)]['Markov_200']:.4f}  @T={rows_p[str(pr)]['Markov_T']:.4f}"
        )
    out["beijing_pm25_O6_lag2"] = rows_p

    # 3. Context HMM O=8 (5 seeds average)
    dom_h = (8, 8, 8)
    conns_h = [[0, 1], [0, 2]]
    print("\n=== Prior Ablation: context_hmm_O8 (5 seeds, T=1000) ===")
    rows_h = {}
    for pr in priors:
        mr_100, mr_T, sm_100, sm_T, nc = [], [], [], [], 0
        for s in range(5):
            X_h, y_h, _ = generate_context_hmm(t_steps=1000, n_obs=8, lag=2, seed=s)
            mr = DiscreteMixtureRatio(dom_h, conns_h, V_init=_make_V_init(dom_h, conns_h, pr))
            sm = DiscreteStandardMixture(dom_h, conns_h, V_init=_make_V_init_std(dom_h, conns_h, pr))
            nm = prequential_nll(mr.prequential_fit_predict(X_h, y_h), y_h)
            ns = prequential_nll(sm.prequential_fit_predict(X_h, y_h), y_h)
            mr_100.append(float(np.mean(nm[:100])))
            mr_T.append(float(np.mean(nm)))
            sm_100.append(float(np.mean(ns[:100])))
            sm_T.append(float(np.mean(ns)))
            nc += mr.nonconverged_count
        rows_h[str(pr)] = {
            "MR_100": float(np.mean(mr_100)),
            "MR_T": float(np.mean(mr_T)),
            "MR_nc": int(nc),
            "Std_100": float(np.mean(sm_100)),
            "Std_T": float(np.mean(sm_T)),
        }
        print(
            f"  prior={pr:<4} | MR @100={rows_h[str(pr)]['MR_100']:.4f}  @T={rows_h[str(pr)]['MR_T']:.4f} "
            f"(nc={nc}) | Std @100={rows_h[str(pr)]['Std_100']:.4f}  @T={rows_h[str(pr)]['Std_T']:.4f}"
        )
    out["context_hmm_O8"] = rows_h
    return out


def make_ablation_plots(struct_res: dict, prior_res: dict) -> None:
    # 1. Structure & prior plot
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(13.2, 3.8))

    labels = list(struct_res.keys())
    x = np.arange(len(labels))
    mr_T = [struct_res[k]["MR"]["at_T"] for k in labels]
    sm_T = [struct_res[k]["StdMix"]["at_T"] for k in labels]
    ax1.bar(x - 0.18, mr_T, width=0.35, label="MR")
    ax1.bar(x + 0.18, sm_T, width=0.35, label="StdMix")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=20, ha="right", fontsize=8)
    ax1.set_ylabel("Mean NLL/step (@T=7997)")
    ax1.set_title("Alice Structure Ablation")
    ax1.legend(fontsize=8)
    ax1.grid(axis="y", alpha=0.25)

    prs = [0.1, 0.25, 0.5, 1.0, 2.0]
    pstr = [str(p) for p in prs]
    ap = prior_res["alice_pair_01_02_03"]
    at = prior_res["alice_tri_012_03"]
    ax2.plot(prs, [ap[p]["MR_200"] for p in pstr], "o-", label="MR pair @200")
    ax2.plot(prs, [at[p]["MR_200"] for p in pstr], "s-", label="MR tri @200")
    ax2.plot(prs, [ap[p]["Std_200"] for p in pstr], "o--", label="Std pair @200")
    ax2.set_xscale("log")
    ax2.set_xticks(prs)
    ax2.set_xticklabels([str(p) for p in prs])
    ax2.set_xlabel("Prior pseudo-count V_0")
    ax2.set_ylabel("Mean NLL/step (@200)")
    ax2.set_title("Alice Small-Data Prior Sensitivity")
    ax2.legend(fontsize=7)
    ax2.grid(alpha=0.25)

    bp = prior_res["beijing_pm25_O6_lag2"]
    ax3.plot(prs, [bp[p]["MR_200"] for p in pstr], "o-", label="MR @200")
    ax3.plot(prs, [bp[p]["Std_200"] for p in pstr], "s--", label="Std @200")
    ax3.plot(prs, [bp[p]["Markov_200"] for p in pstr], "^:", label="Markov @200")
    ax3.set_xscale("log")
    ax3.set_xticks(prs)
    ax3.set_xticklabels([str(p) for p in prs])
    ax3.set_xlabel("Prior pseudo-count V_0")
    ax3.set_ylabel("Mean NLL/step (@200)")
    ax3.set_title("PM2.5 Small-Data Prior Sensitivity")
    ax3.legend(fontsize=7)
    ax3.grid(alpha=0.25)

    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "ablation_structure_prior.png", dpi=150)
    plt.close(fig)

    # 2. Forgetting ablation plot from saved JSON
    f_path = RESULTS_DIR / "forgetting_ablation.json"
    if f_path.exists():
        f_data = json.loads(f_path.read_text(encoding="utf-8"))
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 3.8))
        sw = f_data["abrupt_switch_O5"]
        sw_models = ["MR_no_forget", "MR_PaperC", "MR_exp_0.99", "MR_exp_0.98", "StdMix_no_forget", "MoE_1pass"]
        x = np.arange(len(sw_models))
        ax1.bar(x, [sw[m]["nll_total"] for m in sw_models])
        ax1.set_xticks(x)
        ax1.set_xticklabels(sw_models, rotation=25, ha="right", fontsize=8)
        ax1.set_ylabel("Cumulative NLL (T=1200)")
        ax1.set_title("Abrupt Switch (A -> B -> A): Forgetting")
        ax1.set_ylim(1400, 1660)
        ax1.grid(axis="y", alpha=0.25)

        ch = f_data["context_hmm_O8"]
        ch_models = ["MR_no_forget", "MR_PaperC", "MR_exp_0.99", "MR_exp_0.98", "StdMix_no_forget", "MoE_1pass"]
        ax2.bar(x, [ch[m]["nll_total"] for m in ch_models])
        ax2.set_xticks(x)
        ax2.set_xticklabels(ch_models, rotation=25, ha="right", fontsize=8)
        ax2.set_ylabel("Cumulative NLL (T=1000)")
        ax2.set_title("Stationary Context HMM (O=8): Forgetting")
        ax2.set_ylim(1790, 1980)
        ax2.grid(axis="y", alpha=0.25)

        fig.tight_layout()
        fig.savefig(REPORTS_DIR / "ablation_forgetting.png", dpi=150)
        plt.close(fig)


def main() -> None:
    t0 = time.perf_counter()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    struct_res = run_alice_structure_ablation()
    prior_res = run_prior_ablation()
    make_ablation_plots(struct_res, prior_res)
    out_path = RESULTS_DIR / "structure_prior_ablation.json"
    out_path.write_text(
        json.dumps({"structure": struct_res, "prior": prior_res}, indent=2), encoding="utf-8"
    )
    print(f"\nSaved structure/prior ablation & plots in {time.perf_counter() - t0:.1f}s -> {out_path}")


if __name__ == "__main__":
    main()
