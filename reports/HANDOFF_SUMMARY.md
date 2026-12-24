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
   - `context_hmm_O5`: **MR #1** (`KL=71.06`, 52 params) — beats `StdMix` (`74.05`, win `97%`, `p=2.61e-08`, **`0.0026 nats/step` / `0.18%`**), and strongly beats `EmpiricalMarkov` (`86.92`), `MoE_1pass` (`114.32`), `AR_MLP` (`202.30`), `Online_PC` (`210.42`) (`100%` win rate, `p=1.86e-09`).
   - `context_hmm_O8`: **MR #1** (`KL=141.55`, 130 params) — beats `StdMix` (`145.84`, win `97%`, `p=3.73e-09`, **`0.0045 nats/step` / `0.25%`**), `EmpiricalMarkov` (`193.30`, 512p), `MoE_1pass` (`198.56`).
   - `nonlinear_tar_O5 / O8`: MR ties `StdMix` on `O5` (`167.59 vs 168.00, p=0.612`) and slightly trails `StdMix` on `O8` (`186.75 vs 186.52, p=2.02e-03`, win `30%`), while beating all non-Bayesian/non-factorized baselines (`100%` win rate vs `MoE_1pass`, `AR_MLP`, `Online_PC`).
   - `abrupt_switch_O5` (`A→B→A`, `T=1200`): Without forgetting (`λ=1`), MR loses (`1583.5` vs `StdMix 1541.0`, `MoE_1pass 1479.6`).
   - *Slide note:* `MoE_win32` overfit its 32-step window and is excluded from headline claims in favor of the stronger `MoE_1pass` baseline.
   - *Key honest takeaway:* MR's large margin over `MoE_1pass`, `AR_MLP`, and `Online_PC` comes primarily from **conjugate single-pass Bayesian updating + sparse factorization**; dynamic weights add a smaller, targeted gain (`0.18–0.25%`) when regressor-dependent switching dominates (`context_hmm`), while `StdMix` is cheaper (~1.5–2×) and slightly better/tied on several streams.

3. **Exp 2 — Taylor vs. Monte Carlo (`S=2000`) & Scaling (Straka #5):**
   - Full Taylor beats legacy α-only Taylor on every tested `(O, c)`: `KL(Taylor||MC) = 2.49e-3` to `5.97e-3`, **`11.3×–34.1×` faster** than MC.
   - Memory compression vs. full Markov table: at `|O|=5, |c|=6`, MR uses **156 params vs. 78,125 (`500.8×` smaller)** at `1.81 ms/step`; at `|O|=40, |c|=2`, **3,202 vs. 64,000 (`20.0×` smaller)** at `3.92 ms/step`.
   - Note: continuous Normalizing Flows (Pevný §3.2) are not directly benchmarked on discrete sequences without discretization.

4. **Exp 3 — Real-World Benchmarks (online 1-pass + 70/30 offline split, untuned defaults):**
   - `beijing_pm25_O6_lag2` (`T=7998`): Online MR (`@200=1.1464, @500=0.9746, @T=0.7506`) strongly beats `MoE_1pass` (`1.3804/1.0989/0.7861`), `AR_MLP` (`1.3655/1.2246/0.9228`), `Online_PC` (`1.4697/1.3266/0.9946`), and early `EmpiricalMarkov` (`1.1951`). **`StdMix` leads MR at `@200` across every prior** (`1.0355 vs 1.0732` at `V_0=0.25`). Offline `MR_1pass` (`0.6747`, 74p) beats `StdMix` (`0.6762`) and `ChowLiu_PC` (`0.6765`), trails `AR_MLP_30ep` (`0.6641`, 614p, 30ep) and `Markov_1pass` (`0.6642`, 216p).
   - `alice_chars_O8_lag3` (`T=7997`, pure discrete): With naive pairwise `[[0,1],[0,2],[0,3]]` & `V_0=1.0`, MR (`@200=1.8445, @T=1.5421`) loses to `MoE_1pass` (`1.7378 / 1.4893`) and full `Markov` (`@T=1.4376`).

5. **Fair Forgetting Ablation (`20 MC` / single pass real data; same rules given to `MR` AND `StdMix`):**
   - **`PaperCForgetting` (§4.3)** is completely stable (`nonconv=0`) with $\lambda_t, \lambda_{t;c} \approx 0.52\text{–}0.54$, **but acts as ~2× learning-rate damping rather than exponential forgetting** — slightly hurting stationary streams (`context_hmm_O5`: `1438.5 → 1445.3`) and failing abrupt switches (`abrupt_switch_O5`: `1583.5 → 1614.0`; matches Paper D Table II's finding for the 2014 ratio form).
   - **`StabilizedExponentialForgetting`:** On `abrupt_switch_O5`, **`StdMix_exp_0.98` (`1406.7`) and `StdMix_exp_0.99` (`1413.5`) beat `MR_exp_0.99` (`1462.7`) and `MR_exp_0.98` (`1500.3`)** (vs. `MoE_1pass 1479.6`). **Exponential forgetting — not dynamic weights — drove the recovery**, and row-wise decay in `StdMix` avoids eroding unvisited contexts in `MR`'s full joint table (`context_hmm_O8`: `MR_exp_0.99` `+82` nats vs. `StdMix_exp_0.99` `+6.7` nats).

6. **Structure & Prior Ablation (explains `alice_chars` + improves `beijing_pm25`):**
   - Adding a bigram interaction on `alice_chars` (`[[0,1,2],[0,1,3]]`, `prior=1.0`) drops MR from `1.5421` → **`1.4492`** (beats `MoE_1pass 1.5069` with 4× fewer params than `full_0123`, while `StdMix` scores `1.4359`).
   - **Jeffreys prior (`V_0 = 0.5`)** consistently beats uniform `V_0 = 1.0` on every dataset — pushing MR on `beijing_pm25` to **`0.7408` at `@T=7998` with `V_0=0.5`** (ahead of `StdMix 0.7443` and `EmpiricalMarkov 0.7449`; **`StdMix` still leads at `@200`** across every prior).

7. **MR Advantage Showcase (`reports/mr_advantage_showcase.png`, non-MR Paper C §6 switching streams, `V_0=0.5`):**
   - `rare_fault_O5_lag2` (20 MC): `MR 114.30` vs `StdMix 132.65` (**`-18.4 nats`, `100%` win**, `p=1.9e-06`), `AR_MLP 155.24`.
   - `state_lag_switch_O5_lag2` (20 MC): `MR 111.44` vs `StdMix 127.93` (**`-16.5 nats`, `95%` win**, `p=1.3e-05`), `MoE_1pass 113.42`.
   - `rare_fault_O5_lag4` (15 MC): `MR 166.43` vs `StdMix 207.49` (**`-41.1 nats`, `100%` win**, `p=6.1e-05`) and vs `EmpiricalMarkov 249.61` (**`-83.2 nats`, `100%` win**, `104` vs `3,125` params).
   - *Honest note:* On sharp rare-event overrides (`rare_fault_O5_lag4`), `MoE_1pass` (`113.55`, 204p) beats `MR` (`166.43`, 104p) because its dedicated discriminative gating pushes alarm weights closer to `1`, whereas `MR` beats `MoE_1pass` on noisy/small-data regimes and early on `t < 400–800`.

8. **Continuous Factorized Gaussian/NIG MR (Phase 2 — `docs/CONTINUOUS_MR_THEORY.md`, `src/mr/nig.py`, `src/mr/gaussian_mr.py`, `reports/continuous_mr_results.png`):**
   - **Complement problem solved:** Replaced the flawed "very flat Gaussian" (Bartlett–Lindley collapse `σ_0^{-(d_2-d_1)}`, unit sensitivity, mean drift) with the **causal shared 1D reference marginal** $G_{t;c}(\underline{\rho}_{t;c}) = \prod_{j \notin S_c} q_{t-1}(x_j)$ (proper joint density, exact affine invariance for heterogeneous dimensions, zero extra parameters). **Exp C1** proves it: `flat_sig1000` collapses `w0|c0` to `0.259` (`NLL=1.220, RMSE=1.016`), while `emp_marg_gauss` / `emp_aff_z` preserve `w0|c0 = 0.835–0.846` (`NLL=0.644–0.718, RMSE=0.623–0.648`).
   - **Natural-precision ($\tau = 1/r$) Taylor discovery:** Expanding $H$ in variance $r$ (MSc Ch. 6) caused runaway $\nu_x \to 2.05, r_x \to 6.5 \times 10^4$ on correlated PM2.5 due to $1/(\nu-2)^2$; expanding in natural precision $\tau = 1/r \sim \operatorname{Gamma}(\nu/2, \Lambda/2)$ eliminates all singularities, satisfies $\Delta s_1 + \Delta s_2/\tilde\tau = 0$ identically, and improved PM2.5 NLL from `+0.0502` → **`-0.0570`** (`0.0%` damping, `0` nonconv).
   - **Exp C2 (`15 MC, T=600`):** `GMR` **beats `GStdMix` on ALL 4 streams** and **wins #1 overall** on `paper_c_51` (`-0.630`, `RMSE=2.498 vs GStdMix 3.125`, `100%` win vs `LinearAR`/`OnlineMoE`), `cont_rare_lag2` (`0.935`, `93%` win vs `GStdMix` & `OnlineMoE`), and `cont_rare_lag4` (`GMR_t 0.934`, `93%` win vs `GStdMix`, `87%` vs `OnlineMoE`). On `cont_tar_lag2`, `GMR_gauss` (`1.115`) beats `GStdMix` (`1.132`, `73%` win) and trails `OnlineMoE` (`1.041`).
   - **Exp C3 (Real-world continuous UCI Beijing PM2.5 `ln(1+pm2.5)`, ZERO binning):** `lag=2`: `GMR_t -0.0572` ties `GStdMix -0.0584` (beats `OnlineMoE +0.0152`, `LinearAR +0.0645`); `lag=3`: **`GMR_t -0.0629` #1 overall** (ahead of `GStdMix -0.0617`, `OnlineMoE +0.0235`, `LinearAR +0.0650`).
   - **Tests:** `25/25` unit tests passing (`tests/test_mr_core.py`, `tests/test_gaussian_mr.py`, `tests/test_mixed_mr.py`, including central finite-difference gradients, affine invariance, 1-step Taylor-vs-MC, 150-step non-explosion, exact `1e-9` reductions of the mixed model to the discrete and Gaussian models).

9. **Unified Mixed Discrete–Continuous MR (Phase 3 — `src/mr/mixed_mr.py`, `src/mr/unified.py`, `reports/mixed_real_benchmarks.png`):**
   - `MixtureRatio(var_domains, connections)` dispatches to discrete / Gaussian / mixed MR; `MixedMixtureRatio` supports continuous *and* discrete targets (MSc Remark 11): each component = Dirichlet table over its discrete variables + a chain-rule NIG regression over its continuous variables inside each discrete cell; complement = discrete uniform × causal continuous reference marginals.
   - **Real-world, strictly causal single-pass, 0 non-converged steps, ≤0.1% damping:**
     - `M2` Beijing PM2.5 hazard alert (22.3% positives, T=5000): `MixedMR` NLL `0.2210` / Brier `0.0628` / Acc `0.921` / F1 `0.812` vs. `OnlineLogistic` `0.3221` / `0.0662` / `0.919` / `0.817`, `NaiveBayes` `0.3494`, `OnlineMLP` `0.6633` (logistic is better early, `0.1749` vs `0.2308` at `@500`).
     - `M3` Auto MPG (10 orders): `MixedMR_t` `2.772` (`3.82 mpg`) beats `Mixed_GStdMix` `2.863` (`4.23 mpg`) but loses to `Mixed_LinearReg` `2.650` (`3.41 mpg`) and `Mixed_OnlineMoE` `2.656`.
     - `M4` Breast Cancer (10 orders): `OnlineLogistic` `0.189` beats `MixedMR` `0.247` (≈`OnlineMLP` `0.248`, better than `NaiveBayes` `0.377`).
     - `M1` PM2.5 mixed regression: `Mixed_GStdMix` `-0.0650` best; `MixedMR` (`+0.043`, 137 params) is worse than pure-continuous `GMR` (`-0.0568`, 32 params) — conditioning on wind direction splits data across sparse chains.
   - **Honest summary:** the mixed model works and is numerically stable, but on continuous regression it often ties/loses to global additive baselines when the true relation is additive over all features.

10. **Extended Real-World Benchmarks & Proper Significance Testing (Phase 4 — `src/mr/stats.py`, `reports/extended_real_benchmarks.png`):**
    - Added **Diebold–Mariano Newey–West HAC** test, **circular moving-block bootstrap 95% CIs**, and **Holm–Bonferroni** step-down correction (`28/28` unit tests passing, `nc=0`, `damp ≤ 0.1%` everywhere).
    - **Classification breakout — `MixedMR` wins #1 NLL & #1 Brier on 4 of 5 real-world datasets:**
      - `R4a` Seattle Rain (mixed cls., `T=1460`): `MixedMR 0.5930` beats `OnlineLogistic 0.6313` (`p_holm=1.8e-02`), `OnlineMLP 0.6809` (`2.6e-04`), `NaiveBayes 0.7105` (`3.3e-06`).
      - `R5` Titanic (mixed cls., 15 orders): `MixedMR 0.4663` beats **ALL 3** (`Log 0.5170`, `NB 0.5386`, `MLP 0.5660`) on **`100%` of orders (`p_holm=1.83e-04`)**!
      - `R6` Pima Diabetes (6 cont.→bin, 15 orders): `MixedMR 0.5090` beats **ALL 3** (`Log 0.5441`, `NB 0.5694`, `MLP 0.5878`) on **`100%` of orders (`p_holm=1.83e-04`)**!
      - *(Caveat: slightly conservative at threshold 0.5 on imbalanced Pima, F1 `0.571` vs `NB 0.632`.)*
    - **Continuous regression (DM-HAC, honest mix):**
      - `R3` Monthly Sunspots (`T=2817`): `GMR_t 0.6246` **#1 NLL** (beats `LinearAR 0.7284`, `p=2.6e-10`; `OnlineMoE 0.7750`, `p=1.6e-10`; ties `GStdMix 0.6383`, `p=0.22`).
      - `R1` WTI Oil (`T=5000`): `GMR_t -2.2243` beats `LinearAR -2.0576` (`p=0.038`) & `GMR_gauss -2.2047` (`p=0.039`), loses to `GStdMix -2.3092` (`p=0.030`) & `OnlineMoE -2.3179` (`p=0.039`).
      - `R2` ETTh1 (`T=5000`): `GMR_t 1.4807` beats `OnlineMoE 1.6593` (`p=3.0e-18`), ties `LinearAR 1.4927`, loses to `GStdMix 1.4324` (`p=9.5e-09`).
      - `R4b` Seattle Max Temp (`T=1460`): all differences non-significant (`p_holm ≥ 0.20`).

---

## 3. Defense Readiness & Remaining Optional Items

- **Strength for PhD defense:** **Defense-ready (100% of discrete + continuous core closed!)** — closes Straka #4/#5/#6, Novotný §3.2 & Q1, and Pevný §3.2 honestly, with BOTH discrete and continuous factorized Gaussian/NIG MR, solved complement theory, precision-Taylor breakthrough, fair `StdMix_exp` controls, real-world benchmarks, exact Wilcoxon tests, and lineage matrix.
- **For a *new standalone journal article*:** **Now genuinely close!** The **causal shared reference marginal** (`G_{t;c}`) + **natural-precision ($\tau$) Taylor expansion** + **discrete rare-event/switching & continuous benchmarks** form a cohesive, original methodological follow-up paper to Paper C (adding adaptive structure selection over $\rho_{t;c}, |c|$ and a few more continuous UCI/financial benchmarks would make it publishable in *IJACSP* / *Information Sciences* / *Signal Processing*).

---

## 4. Artifacts & Key Scripts

- `docs/CONTINUOUS_MR_THEORY.md` (complement proof & corrected Ch. 6 NIG/precision-Taylor equations)
- `reports/mr_defense_report.md` (full report)
- `reports/HANDOFF_SUMMARY.md` (this file)
- `reports/mr_msc_delta_template.md` (lineage checklist)
- `reports/*.png`: `exp1_prequential_curves.png`, `exp1_small_data_bars.png`, `exp2_taylor_vs_mc.png`, `exp2_scaling_O_c.png`, `exp3_real_benchmarks.png`, `ablation_forgetting.png`, `ablation_structure_prior.png`, `mr_advantage_showcase.png`, `continuous_mr_results.png`
- `scripts/`: `run_gate0.py`, `run_defense_benchmarks.py`, `run_forgetting_ablation.py`, `run_structure_prior_ablation.py`, `run_mr_advantage_showcase.py`, `run_continuous_mr_experiments.py`
