# Delta Template: MSc Thesis (2018) vs. ICCAIRO 2019 (Paper D) vs. IJACSP 2021 (Paper C)

> **Purpose:** Directly answers **Assoc. Prof. Petr Novotný (Q1 / §3.2)** — clearly separating what is new in **Paper C (IJACSP 2021)** relative to:
> 1. Your 2018 MSc thesis (*Ruman 2018, "Mixture Ratios for Decision Making", FJFI ČVUT*),
> 2. **Paper D** (*Ruman & Kárný, ICCAIRO 2019, "Dynamic Mixture Ratio Model", pp. 92–99*), and
> 3. Prior **MoE / CWM** literature (Xu, Jordan & Hinton 1994; Gershenfeld et al. 1999).
>
> Fill in the bracketed `[TODO]` fields directly from your thesis and Paper D PDFs (both are available locally under `legacy/mixture-ratio/publications/`).

## 1. Lineage Comparison Matrix

| Aspect | MSc Thesis (Ruman 2018) | Paper D (ICCAIRO 2019) | Paper C (IJACSP 2021, `10.1002/acs.3219`) |
|---|---|---|---|
| **Problem formulation** | `[TODO: static vs. dynamic?]` | `[TODO: dynamic regression / notation]` | Closed-loop dynamic Markov model under natural conditions of control (Eq. 2) |
| **Model class / components** | `[TODO: discrete / NIW / mixed?]` | `[TODO: discrete / Gaussian?]` | General EF joint mixture ratio with parameter-free complement factors $G_c$ (Eqs. 13–15) |
| **Universal approximation argument** | `[TODO: stated / proved / informal?]` | `[TODO]` | Explicit link: smooth joint pd $\to$ finite EF mixture $\to$ conditioning closure |
| **Approximate recursive learning** | `[TODO: projection / Taylor / solver?]` | `[TODO]` | Full Kerridge projection onto product family $\mathcal{P}$ (Eqs. 18–24) + first-order Taylor expansion (Eqs. 25–26) + caching Remark 2 |
| **Forgetting mechanism** | `[TODO: none / scalar / partial?]` | `[TODO]` | Component-wise data-dependent forgetting $\lambda_t, \lambda_{t;c} \in (0, 1)$ via `[1 + F/F_hat]^(-1)` (§4.3) |
| **Empirical validation** | `[TODO: commodity futures (Carter 1999)?]` | `[TODO: datasets & baselines]` | Synthetic dynamic-weight visual (§5.1) + discrete 200-MC Table 1 (§5.3) |
| **Code status** | `[TODO]` | `[TODO: legacy/mixture-ratio]` | Clean vectorized Python (`src/mr/`) + defense benchmark suite (this repo) |

## 2. Explicit Delta vs. Generative MoE / CWM (Novotný Q1)

- **Parameterization & gating:**
  - *MoE (Xu, Jordan & Hinton 1994):* Explicit discriminative gating network $w_c(\rho_t; \gamma)$ trained with EM/SGD — introduces extra gating parameters $\gamma$ and generally lacks conjugate single-pass Bayesian posteriors.
  - *CWM (Gershenfeld et al. 1999):* Joint density $P(O, \rho) = \sum_c \alpha_c P_c(O \mid \rho) P_c(\rho)$ typically fit offline via batch EM.
  - *Mixture Ratio (Paper C):* Defines the conditional model as a ratio of finite EF joint mixtures with parameter-free complement factors $G_c(\underline{\rho}_{t;c})$. The regressor-dependent weights $w_c(\rho_t, \Theta) = \frac{\alpha_c N_c(\rho_t, \Theta_c)}{\sum_{\tilde c} \alpha_{\tilde c} N_{\tilde c}(\rho_t, \Theta_{\tilde c})}$ emerge **automatically** with **zero extra gating parameters**, and admit single-pass approximate Bayesian recursive updating via KL projection.
- **Exact methodological novelty (Straka #4):**
  - `[TODO: Summarize in 2–3 sentences which specific theorem/derivation/algorithm step is Paper C's core contribution vs. CWM/MoE and vs. Ruman 2018 & Paper D.]`

## 3. Honest Positioning (Limitations & Scope)

- Current defense benchmark repo evaluates the **discrete** MR model first (with forgetting disabled in baseline runs; §4.3 forgetting to be toggled on in follow-up once core comparisons are verified).
- `[TODO: Summarize exact conditions under which Paper C is recommended (small-data, online single-pass, tabular/low-order dynamic streams, interpretability) vs. not recommended (large offline continuous image/audio datasets).]`
