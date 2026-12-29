# Verified Lineage & Delta Matrix: MSc Thesis (2018) → Paper D (2019) → Paper C (2021) → New PhD Extensions

> **Purpose:** Directly answers **Assoc. Prof. Petr Novotný (Q1, §3.2, and Recommendation #3)** and **doc. Ondřej Straka (#4)** with complete transparency — clearly disclosing every overlap with the candidate's May 2018 MSc thesis (*Ruman 2018, "Mixture Ratios for Decision Making", FJFI ČVUT*) and separating it from:
> 1. **Paper D** (*Ruman & Kárný, ICCAIRO 2019*, IEEE, pp. 92–99),
> 2. **Paper C** (*Kárný & Ruman, IJACSP 2021*, 35:660–675, `DOI: 10.1002/acs.3219`),
> 3. **Post-Paper-C PhD extensions** implemented and verified in this repository (`Mixture-Ratios` and `reports/latex/mixture_ratio_technical_note.pdf`), and
> 4. Prior **MoE / CWM / GMAR** literature (Jacobs et al. 1991; Xu, Jordan & Hinton 1994; Gershenfeld et al. 1999; Kalliovirta et al. 2015).
>
> **Note for the defense:** Provide the MSc thesis PDF (`legacy/mixture-ratio/publications/Mixture Ratios for Decision Making[Master's thesis].pdf`) alongside this sheet. Every cell below was verified verbatim against the PDFs.

---

## 1. Transparent Overlap Disclosure (No Spin)

- Paper C (§1.3, p. 661) explicitly cites the 2018 MSc thesis (`[35]`) and ICCAIRO 2019 (`[36]`) as *"direct predecessors of this paper."* However, Section 3.2 of the main PhD thesis summary omitted an explicit disclosure of which results originated in the MSc thesis.
- **Exact overlapping figures/tables:**
  - **Gaussian dynamic-weight simulation:** MSc 2018 §7.1 (Eq. 7.1, **Fig. 7.1**, pp. 41–42) = Paper C §5.1 (Eq. 27, **Fig. 1**, pp. 668–669) — *same parameters & simulation*.
  - **Discrete 200-MC Markov Table (`E=M / E=S / E=M_fixed`):** MSc 2018 §7.2 (**Table 7.1**, pp. 45–47: `-0.7001 / -0.6029 / -9.1191`, med `-0.7818 / -0.5957 / -9.0598`, std `1.0583 / 0.9377 / 2.0317`) = Paper D §V (**Table I**, pp. 96–97: identical) = Paper C §5.3 (**Table 1**, p. 672: `-0.7001 / -0.5729 / -9.1191`, identical medians/mins/maxes/stds!).
- **Do NOT claim Papers C & D introduced those 200-MC simulations.** State the overlap upfront, then state accurately what Paper D, Paper C, and the new doctoral extension below actually added.

---

## 2. Exact Four-Stage Lineage Comparison Matrix

| Aspect | MSc Thesis (May 2018) | Paper D (ICCAIRO 2019) | Paper C (IJACSP 2021, Q2) | New PhD Extension (This Repo, 2026) |
|---|---|---|---|---|
| **Core framing & theory** | Dynamic DM under natural conditions of control (Ch. 2–3) | High-order discrete Markov MR under natural conditions of control (§II–IV) | Unifies general EF MR around **conditioning closure / universal approximation** of dynamic models (§3, Eq. 14) | **Unified discrete + continuous + mixed MR** for *both* continuous & discrete outputs (`MixtureRatio` factory) |
| **Model families implemented & tested** | Discrete Markov only (Ch. 5). Ch. 6 Gaussian/NIG derived on paper **with 4 algebraic typos**, never run (p. 41: *"under preparation"*) | Discrete Markov only (§IV–V) | Discrete Markov simulated (§5.3); NIW & mixed listed as future work (§6, p. 673) | **Discrete, continuous (chain-rule NIG), and arbitrary mixed discrete–continuous** (`28+` unit tests, `0` nonconv across `>500k` steps) |
| **Complement $G_{t;c}(\underline{\rho}_{t;c})$** | Uniform for discrete; flat Gaussian idea unresolved for continuous | Uniform $1/\|\underline{\psi}_c^c\|$ (discrete only) | Abstract parameter-free $G_c(\underline{\rho}_{t;c})$ (Eq. 15; uniform in §5.3) | **NEW Proposition 1:** Proved flat Gaussian suffers Bartlett–Lindley collapse ($\sigma_0^{-(d_2-d_1)}\to 0$); derived **proper, parameter-free, affine-invariant causal 1D NIG marginal** $q_{t-1}(x_j)$ |
| **Approximate Bayesian update / Taylor** | Kerridge projection + 1st-order Taylor (Ch. 4); legacy code omitted $\partial H/\partial\Theta_{\tilde c}$ | Summarizes Kárný (2014) projection framework | Self-contained derivation (Eqs. 18–26), component caching (Remark 2); printed Eq. (21) typo (`/G_c`) | **NEW Proposition 2:** Natural-precision ($\tau=1/r$) Taylor removing $1/(\nu-2)^2$ explosion (`+0.0502 → -0.0570` on PM2.5), DoF conservation, $O(K)$ Sherman–Morrison solver, fixed $\partial H/\partial\Theta_{\tilde c}$ (`-0.67` nats) & Eq. (21) typo |
| **Forgetting rule** | Remark 3 (p. 23): briefly notes 2014 rule was dropped ($\lambda=1$); **no table or plots** | **NEW: Table II & Fig. 4** — 100-MC quantitative test of 2014 ratio rule (`+0.5733` nats) | **NEW theory (§4.3):** replaced 2014 ratio rule with **Kárný's 2020** bounded rule $\lambda_t = [1 + F/\hat F]^{-1}$ (citing ECC 2020 `[43]`) | Diagnosed both: $\lambda \approx 0.52\text{–}0.54$ acts as **~2× LR damping** rather than exponential forgetting (explaining Paper D Table II!), plus fair `StdMix_exp` ablation |
| **Empirical validation** | §7.1 Fig. 7.1, §7.2 Table 7.1, §7.3 discrete commodity futures trading strategy | Table I (= MSc Table 7.1) + **new Table II** forgetting study | Fig. 1 (= MSc Fig. 7.1) + Table 1 (= MSc Table 7.1); cites `[35,36]` for futures & predecessors | **Non-MR switching streams**, **Taylor-vs-MC ($S=2000$) & scaling** (`500.8×` compression), **13+ real-world benchmarks**, **reviewer baselines** (GenMoE/CWM Online & Batch EM, DiscMoE, GaussianPC/SPN, Cond. Normalizing Flow), **DM-HAC & Holm–Bonferroni Wilcoxon** tests |

---

## 3. Exact Positioning vs. Prior Literature (Novotný Q1 & p. 4, Straka #4, Pevný §3.2)

- **Historical dating correction (Novotný p. 4):** Section 1.1.1 of the thesis mistakenly described Mixtures of Experts as *"modern deep learning alternatives"* relying on *"massive datasets and batch backpropagation."* Acknowledge this slip immediately: **classical MoE** dates to **Jacobs et al. (1991)** and **generative MoE / alternative MoE** to **Xu, Jordan & Hinton (1994)** (trained with EM), whereas **sparse neural MoE layers** are their modern deep-learning descendants.
- **vs. Discriminative MoE (Jacobs et al. 1991):** Adds an explicit parametric gating network $w_c(\rho_t; \gamma)$ trained via EM/SGD; generally lacks closed-form single-pass conjugate Bayesian posteriors.
- **vs. Generative MoE (Xu, Jordan & Hinton 1994), CWM (Gershenfeld et al. 1999), and GMAR (Kalliovirta et al. 2015):** All induce regressor-dependent weights via conditioning a joint mixture — typically on the **full** regressor space with batch EM/MLE. Mixture Ratio's distinct combination is: (1) **sparse component subspaces** joined via parameter-free affine-invariant complements $G_{t;c}$ (zero extra gating parameters), and (2) **single-pass approximate Bayesian recursive updating** via Kerridge projection with closed-form conjugate parameter uncertainty and $O(1)$ stream memory.
- **vs. Probabilistic Circuits (Choi et al. 2020), Normalizing Flows (Papamakarios et al. 2021), and Neural AR (Uria et al. 2016):** Directly benchmarked in `scripts/run_reviewer_baselines.py` (`reports/results/reviewer_baselines.json`, `reports/reviewer_baselines_comparison.png`). See Section 5.4 of `reports/latex/mixture_ratio_technical_note.pdf` for the complete qualitative property matrix and quantitative online (1-pass) vs. offline (multi-epoch / batch EM) results.
- **Relationship to N-to-1 RL (Straka #1, Novotný p. 4, Pevný §3.2):** Do *not* oversell Part I (low-D Bayesian online modeling) and Part II (high-D deep RL transfer) as one implemented unified agent. State honestly that they address distinct regimes of resource-constrained MDPs, and that integrating MR as an uncertainty-aware dynamics model inside $N$-to-1 policy selection is future work for low-dimensional / non-visual domains.
