# Global-Agent Handoff Summary — Mixture Ratio Defense Experiments

> **Repo:** `c:\Users\marko\PycharmProjects\Mixture-Ratios` (git branch `master`, untouched `legacy/mixture-ratio/` reference clone ignored in `.gitignore`).  
> **Paper:** Kárný & Ruman (2021), *"Mixture ratio modeling of dynamic systems"*, IJACSP 35:660–675, `DOI: 10.1002/acs.3219` (Paper C).  
> **Scope:** Modern vectorized **discrete-only** Python/NumPy/SciPy implementation + CPU-only defense benchmarks closing **Straka #4/#5/#6**, **Novotný §3.2**, and **Pevný §3.2**.  
> **Full details & figures:** `reports/mr_defense_report.md` (raw JSONs under `reports/` and `reports/results/`).

---

## 1. What Was Built

- **`src/mr/dirichlet.py`** — log-space Beta/digamma helpers + $O(K)$ damped Newton/Sherman-Morrison Dirichlet projection solver (replaces fragile `fsolve`).
- **`src/mr/forgetting.py`** — pluggable `ForgettingRule` interface with 3 rules:
  - `NoForgetting` ($\lambda = 1$, baseline default),
  - `PaperCForgetting` (exact §4.3 `[1 + F/F_hat]^(-1)` with analytical cancellation of $\operatorname{Be}(\cdot)$ against $I_{-1}$ — zero gamma overflow),
  - `StabilizedExponentialForgetting(decay)` (exponential decay toward prior for non-stationary streams).
- **`src/mr/discrete_mr.py`** — vectorized `DiscreteMixtureRatio` with:
  - C-order `(R_c, |O|)` contiguous slices and precomputed strides,
  - Cached unchanged $\tilde c \ne c$ moments (Paper C §4.2 Remark 2),
  - Toggleable `integration ∈ {"taylor", "taylor_alpha_only", "mc"}` and `predict_mode ∈ {"bayesian", "plugin"}`,
  - Note on Paper C Eq. (21) typo: `G_c` belongs in the numerator (consistent with Eq. 20), implemented accordingly.
- **`src/mr/discrete_std_mix.py`** — constant-weight Bayesian dynamic mixture (`StdMix`, Kárný 2014).
- **`src/mr/baselines.py`** — `EmpiricalMarkov`, vectorized `OnlineMoE` (1-pass & `win32`), `OnlineARMLP` (1-pass & offline 30-epoch), `OnlineFactorizedPC`, `OfflineChowLiuTree`.
- **`src/mr/data.py`** — 3 non-MR synthetic streams (`context_hmm`, `nonlinear_tar`, `abrupt_switch`) + real-world loaders (`alice_chars_O8_lag3` pure discrete, `beijing_pm25_O6_lag2` UCI PRSA w/ strictly causal warmup quantile bins; Stooq `^spx` returned 0 rows and was skipped cleanly).
- **`tests/test_mr_core.py`** — `10/10` unit tests passing in ~2.9 s.

---

## 2. Key Technical Findings & Computed Results

**Numerical reliability:** `nonconverged = 0`, zero `NaN`/`inf`, exact simplex normalization across >500,000 updates (including `prior = 0.1`, `|O| = 40`, `|c| = 6`, and all forgetting rules).

1. **Gate 0 — Paper C §5.3 Table 1 (`200 MC, |O|=5, |c|=2, T=500`, `λ=1`):**
   - `E=M`: `mean=-0.5250, med=-0.4908, std=1.2669` (Paper C: `-0.7001 / -0.7818 / 1.0583`)
   - `E=S`: `mean=-0.2713, med=-0.2803, std=1.2315` (Paper C: `-0.5729 / -0.5957 / 0.9377`)
   - `E=M_fixed` (reconstructed dynamic weights): `mean=-1.7904, med=-1.4838, std=1.8639` (Paper C: `-9.1191 / -9.0598 / 2.0317`; Paper C did not publish its literal matrix).
   - **Legacy bug fix:** Adding the omitted $\partial H/\partial\Theta_{\tilde c}$ Taylor term lowered `KL_MR` by **0.67 nats** (52% larger advantage over `StdMix`).
   - Speed: `0.58–0.64 s` per 500-step run (`~0.79–1.28 ms/step` uncontended single-process).

2. **Exp 1 — Non-MR Synthetic Streams (`30 MC`, strict 1-pass prequential, untuned pairwise structure, `V_0=1.0`):**
   - `context_hmm_O5`: **MR #1** (`KL=71.06`, 52 params) — beats `StdMix` (`74.05`, win `97%`, `p=2.61e-08`), `EmpiricalMarkov` (`86.92`), `MoE_1pass` (`114.32`), `AR_MLP` (`202.30`), `Online_PC` (`210.42`) (`100%` win rate, `p=1.86e-09`).
   - `context_hmm_O8`: **MR #1** (`KL=141.55`, 130 params) — beats `StdMix` (`145.84`, win `97%`, `p=3.73e-09`), `EmpiricalMarkov` (`193.30`, 512p), `MoE_1pass` (`198.56`).
   - `nonlinear_tar_O5 / O8`: MR ties `StdMix` (`O5: 167.59 vs 168.00, p=0.612`; `O8: 186.75 vs 186.52`), beats all other baselines (`100%` win rate vs `MoE`, `AR_MLP`, `Online_PC`).
   - `abrupt_switch_O5` (`A→B→A`, `T=1200`): Without forgetting (`λ=1`), MR loses (`1583.5` vs `MoE_1pass 1479.6`).

3. **Exp 2 — Taylor vs. Monte Carlo (`S=2000`) & Scaling (Straka #5):**
   - Full Taylor beats legacy α-only Taylor on every tested `(O, c)`: `KL(Taylor||MC) = 2.49e-3` to `5.97e-3`, **`11.3×–34.1×` faster** than MC.
   - Memory compression vs. full Markov table: at `|O|=5, |c|=6`, MR uses **156 params vs. 78,125 (`500.8×` smaller)** at `1.81 ms/step`; at `|O|=40, |c|=2`, **3,202 vs. 64,000 (`20.0×` smaller)** at `3.92 ms/step`.

4. **Exp 3 — Real-World Benchmarks (online 1-pass + 70/30 offline split, untuned defaults):**
   - `beijing_pm25_O6_lag2` (`T=7998`): Online MR (`@200=1.1464, @500=0.9746, @T=0.7506`) strongly beats `MoE_1pass` (`1.3804/1.0989/0.7861`), `AR_MLP` (`1.3655/1.2246/0.9228`), `Online_PC` (`1.4697/1.3266/0.9946`), and early `EmpiricalMarkov` (`1.1951`). Offline `MR_1pass` (`0.6747`, 74p) beats `StdMix` (`0.6762`) and `ChowLiu_PC` (`0.6765`), trails `AR_MLP_30ep` (`0.6641`, 614p, 30ep) and `Markov_1pass` (`0.6642`, 216p).
   - `alice_chars_O8_lag3` (`T=7997`, pure discrete): With naive pairwise `[[0,1],[0,2],[0,3]]` & `V_0=1.0`, MR (`@200=1.8445, @T=1.5421`) loses to `MoE_1pass` (`1.7378 / 1.4893`) and full `Markov` (`@T=1.4376`).

5. **Forgetting Ablation (`20 MC` / single pass real data):**
   - **`PaperCForgetting` (§4.3)** is completely stable (`nonconv=0`) with $\lambda_t, \lambda_{t;c} \approx 0.52\text{–}0.54$, **but mathematically acts as ~2× learning-rate damping rather than exponential forgetting** — slightly hurting stationary streams (`context_hmm_O5`: `1438.5 → 1445.3`) and failing abrupt switches (`abrupt_switch_O5`: `1583.5 → 1614.0`).
   - **`StabilizedExponentialForgetting(0.99)`** flips `abrupt_switch_O5` from `1583.5` → **`1462.7` (#1 overall, beating `MoE_1pass 1479.6` and `StdMix 1541.0`!)**, cutting post-switch NLL from `192.5 → 155.9`.

6. **Structure & Prior Ablation (explains `alice_chars` + improves `beijing_pm25`):**
   - Adding a bigram interaction on `alice_chars` (`[[0,1,2],[0,1,3]]`, `prior=1.0`) drops MR from `1.5421` → **`1.4492`** (beats `MoE_1pass 1.5069` with 4× fewer params than `full_0123`).
   - **Jeffreys prior (`V_0 = 0.5`)** consistently beats uniform `V_0 = 1.0` on every dataset — pushing MR on `beijing_pm25` to **`@T = 0.7408` (#1 overall, beating `StdMix 0.7443` and `EmpiricalMarkov 0.7449`)** and `context_hmm_O8` to `@100=1.9351, @T=1.8169`.

---

## 3. Defense Readiness & Remaining Optional Items

- **Strength for PhD defense:** **Strong (~90% done)** — closes every empirical objection honestly, including failure modes, real-world benchmarks, exact Wilcoxon tests, and 2 genuinely new diagnostic findings (missing $\partial H/\partial\Theta_{\tilde c}$ term + §4.3 damping vs. exponential forgetting).
- **For a *new standalone journal article*:** Not sufficient alone; would need continuous NIW / mixed discrete-continuous MR, adaptive structure learning ($\rho_{t;c}, |c|$), and/or tighter Taylor/UT error theory + larger benchmark suite.
- **Small remaining defense polish:**
  1. Fill `[TODO]` fields in `reports/mr_msc_delta_template.md` from `legacy/mixture-ratio/publications/` (MSc thesis 2018 & ICCAIRO 2019 PDFs — Novotný Q1).
  2. Optionally add 1 financial/energy dataset replacing Stooq `^spx`.

---

## 4. Artifacts & Key Scripts

- `reports/mr_defense_report.md` (full report)
- `reports/HANDOFF_SUMMARY.md` (this file)
- `reports/mr_msc_delta_template.md` (lineage checklist)
- `reports/*.png`: `exp1_prequential_curves.png`, `exp1_small_data_bars.png`, `exp2_taylor_vs_mc.png`, `exp2_scaling_O_c.png`, `exp3_real_benchmarks.png`, `ablation_forgetting.png`, `ablation_structure_prior.png`
- `scripts/`: `run_gate0.py`, `run_defense_benchmarks.py`, `run_forgetting_ablation.py`, `run_structure_prior_ablation.py`
