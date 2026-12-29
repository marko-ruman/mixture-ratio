# Mixture Ratios

**Single-pass, tuning-free Bayesian online inference with zero-parameter dynamic gating — unified across discrete, continuous (Gaussian / Student-*t*), and mixed discrete–continuous data.**

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/)
[![Dependencies](https://img.shields.io/badge/deps-NumPy%20%7C%20SciPy-013243.svg)](pyproject.toml)
[![Tests](https://img.shields.io/badge/tests-33%2F33%20passing-brightgreen.svg)](tests/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Paper](https://img.shields.io/badge/IJACSP%202021-10.1002%2Facs.3219-orange.svg)](https://doi.org/10.1002/acs.3219)

A clean, modern, vectorized Python library implementing and extending the Bayesian **Mixture Ratio (MR)** framework of **Kárný & Ruman (*IJACSP* 2021, 35:660–675)**. The original 2018–2021 prototype is preserved untouched on the [`legacy-v0`](https://github.com/marko-ruman/mixture-ratio/tree/legacy-v0) branch.

---

## Why Mixture Ratios?

Standard finite mixtures hold component weights $\alpha_c$ **constant** across all inputs $\rho_t$. Neural Mixtures of Experts (`MoE`) learn input-dependent gates via gradient descent, requiring learning rates, tuning, and careful calibration.

**Mixture Ratios take a different path:** place a finite mixture over the **joint** space $(O_t, \rho_t)$ with sparse component subsets $S_c$, then condition on $\rho_t$:

$$
M(O_t \mid \rho_t, \Theta)
= \sum_{c=1}^{C}
  \underbrace{\frac{\alpha_c \, N_c(\rho_{t;c}, \Theta_c) \, G_{t;c}(\underline{\rho}_{t;c})}
                   {\sum_{\tilde c=1}^{C} \alpha_{\tilde c} \, N_{\tilde c}(\rho_{t;\tilde c}, \Theta_{\tilde c}) \, G_{t;\tilde c}(\underline{\rho}_{t;\tilde c})}}_{w_c(\rho_t, \Theta)}
  \; M_c(O_t \mid \rho_{t;c}, \Theta_c)
$$

- **Parameter-free dynamic gating:** $w_c(\rho_t, \Theta)$ automatically boosts whichever sparse component best explains the *current regressor context* — zero extra gating parameters.
- **Strictly causal single-pass updates:** $O(1)$ memory in stream length $T$; conjugate Dirichlet + Normal-Inverse-Gamma (NIG) posteriors updated online via Kerridge projection.
- **Unified API:** One factory — `MixtureRatio(var_domains, connections)` — dispatches pure discrete, pure continuous, or arbitrary mixed discrete–continuous models.
- **Battle-tested numerics:** `0` non-converged updates across **> 500,000** recursive updates and Taylor damping `<= 0.1%` on every real-world benchmark.

---

## Installation

Core runtime dependencies are just `numpy>=1.24` and `scipy>=1.10`.

```bash
# Install directly from GitHub
pip install git+https://github.com/marko-ruman/mixture-ratio.git

# Or clone for tutorials, benchmarks, and development
git clone https://github.com/marko-ruman/mixture-ratio.git
cd mixture-ratio
pip install -e ".[dev]"
```

*(You can also run directly without installing by setting `PYTHONPATH=src`.)*

---

## Quickstart

Run all four complete tutorials right away:

```bash
python examples/quickstart_tutorials.py
# PowerShell: $env:PYTHONPATH="src"; python examples/quickstart_tutorials.py
```

### 1. Discrete Switching Sequence (Lag-1 vs. Lag-2)

```python
import numpy as np
from mr import MixtureRatio

# var_domains[0] is the target; None marks continuous, int K marks {0,...,K-1}
model = MixtureRatio(
    var_domains=[5, 5, 5],
    connections=[[0, 1], [0, 2]],   # two sparse pairwise components
)
# Prequential loop: predict first, then update
probs = model.predict_proba_single((1, 4))
model.update((1, 4), obs=4)
# model.n_parameters == 52  (vs. 125 for a full lag-2 table; 500x smaller at |O|=5, |c|=6)
```

### 2. Continuous Rare-Event Regime Switching

```python
from mr import MixtureRatio

model = MixtureRatio(
    var_domains=[None, None, None],
    connections=[[0, 1], [0, 2]],
    complement_mode="empirical_marginal",  # affine-invariant causal 1D NIG reference
    q_family="student_t",                  # Student-t predictive (or "gaussian")
)
log_pred = model.update([0.2, 2.0], target=1.7)
weights, means, scales, dfs = model.predict_distribution([0.2, 2.0])
```

In Tutorial 2, dynamic weights automatically flip from **`[0.774, 0.226]`** in calm regimes to **`[0.411, 0.589]`** during lag-2 spikes with **`damped=0, nonconv=0`**.

### 3. Mixed Discrete + Continuous Online Classification

```python
from mr import MixtureRatio

# Target: binary (2). Regressors: discrete mode (3), continuous x1, x2
model = MixtureRatio(
    var_domains=[2, 3, None, None],
    connections=[[0, 1, 2], [0, 1, 3]],
    disc_prior=0.5,
)
probs = model.predict_proba([mode, x1, x2])
model.update([mode, x1, x2], y)
```

### 4. Pluggable Forgetting for Non-Stationary Streams

```python
from mr import DiscreteMixtureRatio, PaperCForgetting, StabilizedExponentialForgetting

# Default is NoForgetting (lambda=1). Swap rules cleanly via forgetting=
m = DiscreteMixtureRatio(
    [5, 5, 5], [[0, 1], [0, 2]],
    forgetting=StabilizedExponentialForgetting(0.985),
)
```

---

## The Math in 30 Seconds

Three concrete mathematical and numerical ingredients make the unified library stable:

1. **Affine-Invariant Complement $G_{t;c}(\underline{\rho}_{t;c})$:** When component $c$ models only a subset $S_c$ of variables, the missing variables $\underline{S}_c$ need a proper complement density. Replacing a flat Gaussian (which suffers **Bartlett–Lindley collapse** $\sigma_0^{-(d_2-d_1)}\to 0$ when component dimensions differ) with a **causal shared 1D NIG reference marginal** $q_{t-1}(x_j)$ makes the joint density proper, parameter-free w.r.t. $\Theta$, and **exactly affine-invariant** even when $d_1 \ne d_2$.
2. **Natural-Precision ($\tau = 1/r$) Taylor Expansion:** Expanding the denominator $H(\rho_t, \Theta)$ in variance $r$ diverges as $\nu \to 2^+$ because of $1/(\nu-2)^2$ terms. Expanding in **natural precision** $\tau = 1/r \sim \mathrm{Gamma}(\nu/2, \Lambda/2)$ eliminates every singularity, satisfies the exact DoF conservation identity $\Delta s_1^{(d)} + \Delta s_2^{(d)}/\tilde\tau = 0$, and cut continuous Beijing PM2.5 NLL from `+0.0502` to **`-0.0570`** (`0.0%` damping).
3. **$O(K)$ Sherman–Morrison Dirichlet Solver:** The Kerridge projection Hessian is diagonal minus rank-1, so every damped Newton step runs in exact linear time in log-space (with $\eta \in \{1, 0.5, 0.25, 0\}$ backtracking fallback).

Full derivations and proofs:
- Technical write-up (LaTeX + PDF): [`reports/latex/mixture_ratio_technical_note.tex`](reports/latex/mixture_ratio_technical_note.tex)
- Continuous complement & precision-Taylor derivation: [`docs/CONTINUOUS_MR_THEORY.md`](docs/CONTINUOUS_MR_THEORY.md)

---

## Benchmarks, Datasets & Honest Results

All evaluations are **strictly causal, single-pass, prequential** (predict $O_t$ before observing it; causal warmup only for continuous standardization; original target units for regression; `lambda=1` unless stated).
Time-series comparisons use **Diebold–Mariano tests with Newey–West HAC variance** ($L = \lfloor T^{1/3}\rfloor$) and **Holm–Bonferroni** adjustment ($p_{\mathrm{Holm}}$); multi-order tabular tasks use **paired Wilcoxon signed-rank tests** across 15 random stream orders.

### 1. Real-World Online Benchmarks (11 Continuous/Mixed Tasks)

| Task | Type & Size | Source / Domain | MR (ours) | `StdMix`/`NB` | `Lin`/`Log` | `MoE`/`MLP` | Result & Significance ($p_{\mathrm{Holm}}$) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **M2** PM2.5 hazard | Mixed cls ($T=5000$, 22%+) | UCI Beijing PM2.5 (EPA threshold) | **0.2210** | 0.3494 | 0.3221 | 0.6633 | **#1** NLL, Brier (`0.0628`), Acc (`0.921`), F1 (`0.812`); single stream (`Log` better `@500`) |
| **R4a** Seattle rain | Mixed cls ($T=1460$, 48%+) | Seattle daily weather | **0.5930** | 0.7105 | 0.6313 | 0.6809 | **#1** NLL, Brier (`0.2023`), F1 (`0.703`); DM-HAC beats all 3 ($p_{\mathrm{Holm}} \le 1.8\times 10^{-2}$) |
| **R5** Titanic | Mixed cls ($N=712$, 15 ord) | Survival classification | **0.4663** | 0.5386 | 0.5170 | 0.5660 | **#1** NLL, Brier (`0.1498`), Acc (`0.778`); Wilcoxon **100% win** ($p_{\mathrm{Holm}} = 1.8\times 10^{-4}$) |
| **R6** Pima diabetes | Cont cls ($N=768$, 15 ord) | Medical diagnosis | **0.5090** | 0.5694 | 0.5441 | 0.5878 | **#1** NLL, Brier (`0.1687`); Wilcoxon **100% win** ($p_{\mathrm{Holm}} = 1.8\times 10^{-4}$); lower F1 (`0.571` vs `NB 0.632`) |
| **M4** Breast Cancer | Cont cls ($N=569$, 10 ord) | UCI Wisconsin diagnostic | 0.2468 | 0.3770 | **0.1894** | 0.2478 | Linear logistic dominates sparse 2D comps (`Acc 0.922` vs `0.909`) |
| **R3** Sunspots | Cont reg ($T=2817$, $\ln(1{+}x)$) | Monthly astrophysics | **0.6246** | 0.6383 | 0.7284 | 0.7750 | **#1** NLL; DM-HAC beats `Lin` ($2.6\times 10^{-10}$), `MoE` ($1.6\times 10^{-10}$); ties `StdMix` |
| **R1** WTI crude oil | Cont reg ($T=5000$, log-ret) | Daily finance (2020 shock) | -2.2243 | -2.3092 | -2.0576 | **-2.3179** | Beats `Lin` (`0.038`); loses to `StdMix` (`0.030`), `MoE` (`0.039`) |
| **R2** ETTh1 OT | Cont reg ($T=5000$, °C) | Transformer oil temp | 1.4807 | **1.4324** | 1.4927 | 1.6593 | Beats `MoE` ($3.0\times 10^{-18}$); loses to `StdMix` ($9.5\times 10^{-9}$) |
| **R4b** Seattle $T_{\max}$ | Mixed reg ($T=1460$, °C) | Daily max temperature | 2.4652 | 2.4584 | **2.4467** | 2.4580 | All DM-HAC diffs non-significant ($p_{\mathrm{Holm}} \ge 0.20$) |
| **M1** PM2.5 mixed | Mixed reg ($T=5000$, $\ln(1{+}x)$) | `cbwd` wind + meteorology | +0.0434 | **-0.0650** | +0.0500 | +0.0509 | Sparse `cbwd` split hurts vs. pure-cont `GMR` (`-0.0568`) |
| **M3** Auto MPG | Mixed reg ($N=392$, 10 ord) | UCI fuel efficiency | 2.7718 | 2.8635 | **2.6499** | 2.6560 | Beats `StdMix`; loses to additive global linear (`3.41` vs `3.82 mpg`) |

*Purely discrete real-world benchmarks (`reports/results/exp3_results.json`):*
- **`alice_chars_O8_lag3`** ($T=7997$, *Alice's Adventures in Wonderland* character classes): default pairwise MR (`1.5421`) loses to `MoE_1pass` (`1.4893`) and full `EmpiricalMarkov` (`1.4376`), showing **structure matters** — switching to the bigram grouping `[[0,1,2],[0,1,3]]` drops MR to `1.4492` (ahead of `MoE_1pass`, `1.5069`).
- **`beijing_pm25_O6_lag2`** ($T=7998$, binned PM2.5): `StdMix` leads at `@200` across all tested priors; MR (`V_0=0.5`) reaches `0.7408` at `@T` (vs. `StdMix 0.7443`, `EmpiricalMarkov 0.7449`).

![Extended Real-World Benchmarks](reports/extended_real_benchmarks.png)

### 2. Reviewer-Requested Model Families (Comprehensive 3-Regime Comparison)

To evaluate both streaming and offline paradigms fairly — with matched component capacity (`GMR_t_full` and `GStdMix_full` matching full-covariance `GenMoE`) — we compare across **three regimes** on synthetic switching + real-world streams including **UCI Household Electric Power Consumption (`uci_power_lag3`, Papamakarios et al. 2017 `[18]`)**:

- **Regime A — Strict $O(1)$-Memory 1-Pass Streaming:** With matched capacity, `GMR_t_full` (`nc=0`, `damp ≤ 0.38%`) ranks **#1 overall** on `cont_rare_lag2` (`0.881`), `cont_tar_lag2` (`0.958`, 100% win over every baseline, `p_holm=0.0156`), **UCI `Power` `[18]`** (`-0.581` vs matched `GStdMix_full -0.427`, `p_holm=4.7e-26`; `GenMoE_OnlineEM +0.481`, `1.7e-10`; `CondFlow_1pass +1.020`), and **Sunspots** (`0.502` vs `GStdMix_full 0.557`, `1.4e-10`, and `@200: 0.539 vs GenMoE 0.822`). On PM2.5, `GenMoE_OnlineEM` (`-0.130`) leads full-stream over `GMR_t_bigram` (`-0.114`) and `GMR_t_full` (`-0.101`), while `GMR_t` leads at `@200` (`0.030/0.050` vs `0.111`). On 2020-shock WTI oil, un-forgotten `GMR_t` (`-2.207`) loses to `OnlineGaussianPC` (`-2.354`) and `GStdMix` (`-2.309`).
- **Regime C — Causal Rolling-Window Multi-Pass EM (`WindowedGenerativeMoE`, $W=500$):** Buffering 500 points and refitting multi-pass Batch EM still loses to 1-pass `GMR_t_full` on UCI `Power` (`-0.330`, `p_holm=5.4e-7`), PM2.5 (`+0.781`), Sunspots (`1.767`), and WTI (`-1.672`) due to out-of-window point-estimate variance spikes.
- **Regime B — Pure Frozen Offline Splits (`N_train = 200` vs. `N_train = 60%` → `tail40`):**
  - *Small data (`N_train = 200`):* 1-pass **frozen** `GMR_t_full` beats 5-restart `GenMoE_BatchEM` and 40-epoch `CondFlow_Offline` on **UCI `Power`** (`2.521` vs `4.948` and `3.453`, `p_holm ≤ 7.5e-54`) and **Sunspots** (`0.538` vs `0.587` and `0.656`), and avoids Batch EM's collapse on WTI (`-2.072` vs `-0.175`).
  - *Abundant data (`N_train = 60%`):* Multi-restart `GenMoE_BatchEM` wins honestly on UCI `Power` (`-1.045`), PM2.5 (`-0.246`), and Sunspots (`0.417`), yet strictly **frozen** 1-pass `GMR_t_full` still beats 40-epoch `CondFlow_Offline` on UCI `Power` (`-0.776` vs `-0.661`, `p_holm=4.5e-7`) and ties it on PM2.5 (`p_holm=0.52`) and Sunspots (`p_holm=0.49`).

- **Offline 5-Fold Tabular CV & 5-Seed Verification (`scripts/run_cv_and_multiseed_checks.py`):** On i.i.d. tabular datasets (inside-fold scaling, nested 3-fold L2-CV for batch Logistic/Ridge), 1-pass frozen `MixedMR` shows minimal finite-sample order sensitivity (`±0.0044–0.0190` nats across training permutations), beats nested-CV `BatchLogistic_CV` on **Titanic** (`0.4468` vs `0.4573`, tying 40-epoch `OfflineMLP 0.4462`), beats 40-epoch `OfflineMLP` on **Pima** (`0.4862` vs `0.5063`), beats nested-CV `BatchRidge_CV` on **Auto MPG** NLL (`2.6076` vs `2.6330`), and loses to dense global models on **Breast Cancer** (`0.2154` vs `0.1417`). Re-running all stochastic baselines across 5 random seeds on the 4 real streams confirms every ranking (`UCI Power`: `CondFlow_Offline60 = -0.480 ± 0.254` vs deterministic frozen 1-pass `GMR_t_full = -0.776`; `Sunspots`: `GenMoE_OnlineEM = 0.525 ± 0.009` vs `GMR_t_full = 0.502`).

![Reviewer Baselines Comparison](reports/reviewer_baselines_comparison.png)

### 3. Continuous Synthetic & Complement Stress Tests (Exp C1–C3)

- **Exp C1 (heterogeneous-dim complement, `[[0,1],[0,2,3]]`, 15 MC):** `flat_sig1000` collapses component 0's weight to **`0.259`** (`NLL=1.220, RMSE=1.016`). Our `empirical_marginal` keeps **`0.835`** (`0.718, 0.623`) and survives $\times 50/\times 0.2/\times 10$ rescaling + shifts (`emp_aff_z`: **`0.846`**, `NLL=0.644`).
- **Exp C2 (15 MC, $T=600$):** `GMR` beats `GStdMix` significantly on all three non-MR streams ($p \le 0.0084$), ranking **#1 overall** on `paper_c_51` (`-0.630` vs `GStdMix -0.602`, `LinearAR 2.250`, `OnlineMoE 1.397`), `cont_rare_lag2` (`0.935`, 93% win vs both), and `cont_rare_lag4` (`0.934`, 93% win vs `GStdMix`, 87% vs `MoE`). On smooth `cont_tar_lag2`, `OnlineMoE` wins (`1.041` vs `1.115`).
- **Exp C3 (continuous Beijing PM2.5, zero binning, $T\approx 5000$):** `lag=2` `GMR_t -0.0572` ties `GStdMix -0.0584`; `lag=3` `GMR_t -0.0629` ranks **#1** (`GStdMix -0.0617`, `MoE +0.0235`, `Lin +0.0650`).

![Continuous MR Results](reports/continuous_mr_results.png)

### 4. Discrete Switching, Taylor Accuracy & Fair Forgetting

- **Gate 0 (Paper C §5.3 Table 1, 200 MC, $\lambda=1$):** `E=M`: `-0.5250/-0.4908/1.2669` (Paper C: `-0.7001/-0.7818/1.0583`); `E=S`: `-0.2713/-0.2803/1.2315` (Paper C: `-0.5729/-0.5957/0.9377`); `E=M_fixed` (reconstructed; literal matrix unpublished): `-1.7904/-1.4838/1.8639`.
- **Taylor vs. MC ($S=2000$) & scaling:** `KL(Taylor||MC) = 2.49e-3` to `5.97e-3` at **`11.3x–34.1x` speedup**. At `|O|=5, |c|=6`: **`156` params vs. `78,125`** for a full Markov table (**`500.8x` compression**).
- **Non-MR switching (vs. `StdMix`, `V_0=0.5`):** `-18.4 nats` (**100% win**) on `rare_fault_O5_lag2`, `-16.5 nats` (**95% win**) on `state_lag_switch`, and `-41.1 nats` (**100% win**) on `rare_fault_O5_lag4` (and `-83.2 nats` vs. full 3,125-state Markov; note `MoE_1pass` wins deterministic `rare_fault_O5_lag4` at `113.55` vs `166.43`).
- **Fair forgetting ablation (`abrupt_switch_O5`, 20 MC):** Giving `StdMix` the *exact same* exponential decay beats MR (`StdMix_exp_0.98 = 1406.7`, `StdMix_exp_0.99 = 1413.5` vs `MR_exp_0.99 = 1462.7`, `MR_exp_0.98 = 1500.3`) because global decay erodes unvisited contexts in MR's joint table faster than row-wise decay. `PaperCForgetting` (`1614.0`, `lambda ≈ 0.52`) acts as ~2× learning-rate damping rather than true exponential forgetting.

![Discrete MR Advantage Showcase](reports/mr_advantage_showcase.png)

---

## When to Use Mixture Ratios (and When Not To)

| Use **Mixture Ratios** when... | Prefer an alternative when... |
| :--- | :--- |
| You want **calibrated, single-pass, tuning-free** online probabilities on small-to-medium mixed tabular or time-series data (**4/5 classification wins**). | All covariates contribute **linearly & additively** together (global `OnlineLogistic` / `LinearAR` wins **M3**, **M4**). |
| Underlying dynamics exhibit **sparse, regressor-dependent regime switching** or rare-event overrides (**100% win** over `StdMix` on `rare_fault` & `state_lag_switch`). | The stream is smooth/stationary with minimal switching — constant-weight **`StdMix`** is ~1.5–2× faster and often ties or wins (**R1**, **R2**, `alice_chars`). |
| State space explodes exponentially ($|O|^{n+1}$), so sparse pairwise factors give **100×–500× fewer parameters** than a full Markov table. | You have **abrupt regime shifts** (currently row-wise exponential decay in `StdMix` beats global decay in `MR`) or massive offline datasets where deep nets / flows dominate. |

---

## Notable Corrections vs. Paper C & Legacy Prototype

1. **Paper C Eq. (21) typo:** Printed $\beta_{t;c}$ divides by $G_c(\underline{\rho}_{t;c})$; Eq. (20) correctly puts $G_c$ in the numerator (implemented here).
2. **Legacy discrete code omission:** The original prototype omitted $\partial H/\partial \Theta_{\tilde c}$ in `L[c+1]`. Restoring it reduced Gate 0 cumulative KL by **`0.667` nats**.
3. **MSc 2018 Ch. 6 NIG typos fixed:** Added explicit intercept `1` in $\tilde\psi_{ci}$, factor `1/2` in $\partial H/\partial r_{ci}$, fixed $\mathrm{Cov}(r,1/r)=-2/(\nu-2)$ and added missing $\mathrm{Cov}(r,\ln r)=2\Lambda/(\nu-2)^2$, and removed the stray $\Gamma$ in Eq. (6.34) — then replaced variance-$r$ Taylor with precision-$\tau$ Taylor.
4. **Paper C §4.3 forgetting diagnosis:** Analytical cancellation of $\mathrm{Be}(\cdot)$ eliminates overflow completely, revealing why $\lambda \approx 0.52\text{–}0.54$ behaves as ~2× LR damping rather than exponential forgetting (also explaining Paper D Table II).

---

## Repository Layout & Reproducibility

```text
src/mr/
  unified.py              # MixtureRatio(var_domains, connections) factory
  dirichlet.py            # Log-space Beta/digamma + O(K) Sherman-Morrison Newton
  nig.py                  # Conjugate NIGFactor + causal 1D OnlineScalarMarginal
  forgetting.py           # NoForgetting, PaperCForgetting, StabilizedExponentialForgetting
  discrete_mr.py          # DiscreteMixtureRatio (full/legacy Taylor, exact MC)
  gaussian_mr.py          # GaussianMixtureRatio (causal marginal + tau-Taylor)
  mixed_mr.py             # MixedMixtureRatio (discrete & continuous targets)
  discrete_std_mix.py     # Constant-weight discrete Bayesian mixture (StdMix)
  gaussian_std_mix.py     # Constant-weight continuous/mixed mixture (GStdMix)
  baselines.py            # EmpiricalMarkov, OnlineMoE, OnlineARMLP, Online_PC, ChowLiu
  gaussian_baselines.py   # ContinuousBayesianLinearAR, OnlineMoE
  mixed_baselines.py      # MixedOnlineNaiveBayes, MixedOnlineLogistic, MixedOnlineMLP
  reviewer_baselines.py   # GenMoE/CWM (Online & Batch EM), Gaussian PC/SPN, Cond. Flow
  data.py                 # Synthetic generators & cached real-world loaders
  stats.py                # Diebold-Mariano (Newey-West HAC), block bootstrap, Wilcoxon, Holm
examples/
  quickstart_tutorials.py # 4 runnable tutorials (discrete, continuous, mixed, forgetting)
scripts/                  # All benchmark & ablation runners
tests/                    # 33 unit tests (exact reductions, FD checks, affine invariance, baselines, stats)
docs/                     # CONTINUOUS_MR_THEORY.md & agent brief
reports/                  # Plots, JSON results, defense report, LaTeX technical note
```

Reproduce everything from the repo root:

```bash
# 28/28 unit tests (~7 s)
PYTHONPATH=src python -m unittest discover -s tests -v

# 4 runnable tutorials
PYTHONPATH=src python examples/quickstart_tutorials.py

# Gate 0 & discrete benchmarks / ablations
PYTHONPATH=src python scripts/run_gate0.py
PYTHONPATH=src python scripts/run_defense_benchmarks.py --only all --workers 4
PYTHONPATH=src python scripts/run_forgetting_ablation.py
PYTHONPATH=src python scripts/run_structure_prior_ablation.py
PYTHONPATH=src python scripts/run_mr_advantage_showcase.py

# Continuous, mixed, and extended real-world benchmarks
PYTHONPATH=src python scripts/run_continuous_mr_experiments.py
PYTHONPATH=src python scripts/run_mixed_real_benchmarks.py
PYTHONPATH=src python scripts/run_extended_real_benchmarks.py
PYTHONPATH=src python scripts/run_reviewer_baselines.py
PYTHONPATH=src python scripts/run_cv_and_multiseed_checks.py
```

*(On Windows PowerShell, prefix with `$env:PYTHONPATH="src"; ` instead of `PYTHONPATH=src `.)*

---

## Citation & License

If you build on this code or methodology, please cite:

```bibtex
@article{karny2021mixture,
  title   = {Mixture ratio modeling of dynamic systems},
  author  = {K{\'a}rn{\'y}, Miroslav and Ruman, Marko},
  journal = {International Journal of Adaptive Control and Signal Processing},
  volume  = {35},
  number  = {5},
  pages   = {660--675},
  year    = {2021},
  doi     = {10.1002/acs.3219}
}
```

Released under the [MIT License](LICENSE). The original pre-refactor repository is preserved on branch [`legacy-v0`](https://github.com/marko-ruman/mixture-ratio/tree/legacy-v0).
