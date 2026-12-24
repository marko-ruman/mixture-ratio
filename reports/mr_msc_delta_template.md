# Delta Template: MSc Thesis (2018) vs. ICCAIRO 2019 (Paper D) vs. IJACSP 2021 (Paper C)

> **Purpose:** Directly answers **Assoc. Prof. Petr Novotný (Q1 / §3.2)** — clearly separating what is new in **Paper C (IJACSP 2021)** relative to:
> 1. **MSc Thesis** (*Ruman 2018, "Mixture Ratios for Decision Making", FJFI ČVUT*),
> 2. **Paper D** (*Ruman & Kárný, ICCAIRO 2019, "Dynamic Mixture Ratio Model", pp. 92–99*), and
> 3. Prior **MoE / CWM** literature (Xu, Jordan & Hinton 1994; Gershenfeld et al. 1999).
>
> *Auto-populated from the PDFs in `legacy/mixture-ratio/publications/` — review items marked `[VERIFY]` against full chapters before finalizing slides.*

## 1. Lineage Comparison Matrix

| Aspect | MSc Thesis (Ruman 2018) | Paper D (ICCAIRO 2019) | Paper C (IJACSP 2021, `10.1002/acs.3219`) |
|---|---|---|---|
| **Problem formulation** | Dynamic DM under natural conditions of control (Ch. 2–3); includes decision strategy design for futures trading (Ch. 7.3) | Dynamic DM focusing on high-order discrete Markov chains under natural conditions of control (§II–IV) | Closed-loop dynamic Markov model under natural conditions of control (Eq. 2), framed as universal approximator of dynamic systems |
| **Model class / components** | General EF joint mixture ratio (Ch. 3); **both** Markov chain/Dirichlet (Ch. 5) **and** factorized Gaussian/NIG (Ch. 6, Cholesky `V^{-1}=GG^T`) | Discrete Markov chain mixture ratio with uniform complement $G_c$ and Dirichlet conjugate priors (§III–IV) | General EF joint mixture ratio with parameter-free complement factors $G_c(\underline{\rho}_{t;c})$ (Eqs. 13–15); covers Markov & NIW conceptually |
| **Universal approximation argument** | Stated via density of finite Gaussian mixtures (Ch. 3) | Stated via finite Gaussian mixtures approximating joint pd (§III) | Emphasized as core thesis: constant-weight dynamic mixtures violate conditioning closure; ratios restore universal approximation (Eq. 14) |
| **Approximate recursive learning** | Kerridge projection + first-order Taylor expansion of `L`'s (Ch. 4, Appendix Derivations 5.11–5.16) | Summarizes Kárný (2014) projection framework citing draft NN manuscript [32] | Full self-contained derivation: Kerridge projection onto product family $\mathcal{P}$ (Eqs. 18–24), Taylor expansion (Eqs. 25–26), caching Remark 2 |
| **Forgetting mechanism** | Dynamic forgetting derived (Ch. 4.2); `[VERIFY exact formula vs. 2014/2021]` | **2014 ratio form:** $\lambda_t = (\int M P)^2 / \int M^2 P$ (§II Remark 1); tested on 100 MC runs (Table II): hurt by `+0.5733` nats (left open!) | **Updated form (§4.3):** $\lambda_t^{-1} = 1 + F / \hat F$, component-wise $\lambda_t, \lambda_{t;c} \in (0, 1)$ (our ablation shows it acts as ~2× LR damping, not exponential forgetting) |
| **Empirical validation** | §7.1 Gaussian dynamic-weight visual; §7.2 200-MC Markov Table; §7.3 real commodity futures trading strategy | §V 200-MC Markov vs. `StdMix` (Table I: `-0.7001 / -0.6029 / -9.1191`) + Table II forgetting study (100 MC, `T=200`) | §5.1 Gaussian dynamic-weight visual; §5.3 200-MC discrete Table 1 (`-0.7001 / -0.5729 / -9.1191`); cites [35,36] for futures & earlier results |
| **Post-Paper-C defense validation (this repo)** | — | — | Vectorized Python + full $\partial H/\partial\Theta_{\tilde c}$ fix (`-0.67` nats) + non-MR streams + Taylor-vs-MC + scaling + real-world benchmarks + forgetting/structure/prior ablations |

## 2. Explicit Delta vs. Generative MoE / CWM (Novotný Q1)

- **Parameterization & gating:**
  - *MoE (Xu, Jordan & Hinton 1994):* Explicit discriminative gating network $w_c(\rho_t; \gamma)$ trained with EM/SGD — introduces extra gating parameters $\gamma$ and generally lacks conjugate single-pass Bayesian posteriors.
  - *CWM (Gershenfeld et al. 1999):* Joint density $P(O, \rho) = \sum_c \alpha_c P_c(O \mid \rho) P_c(\rho)$ typically fit offline via batch EM.
  - *Mixture Ratio (Paper C):* Defines the conditional model as a ratio of finite EF joint mixtures with parameter-free complement factors $G_c(\underline{\rho}_{t;c})$. The regressor-dependent weights $w_c(\rho_t, \Theta) = \frac{\alpha_c N_c(\rho_t, \Theta_c)}{\sum_{\tilde c} \alpha_{\tilde c} N_{\tilde c}(\rho_t, \Theta_{\tilde c})}$ emerge **automatically** with **zero extra gating parameters**, and admit single-pass approximate Bayesian recursive updating via KL projection.
- **Exact methodological novelty across your own lineage (Novotný Q1 / Straka #4):**
  - *Ruman (2018 MSc thesis)* introduced the MR parameterization, derived the discrete and factorized Gaussian/NIG approximate Bayesian updates, and prototyped a futures trading decision strategy.
  - *Paper D (ICCAIRO 2019)* condensed the discrete Markov-chain formulation, evaluated the 200-MC simulation against `StdMix`, and explicitly documented (Table II) that the 2014 dynamic forgetting rule degraded performance on stationary data.
  - *Paper C (IJACSP 2021)* unified the journal presentation around **conditioning closure / universal approximation**, refined the recursive Bayesian forgetting formulation to the bounded $[1 + F/\hat F]^{-1}$ form (§4.3), and established the general EF product-family projection with caching (Remark 2).

## 3. Honest Positioning (Limitations & Scope)

- This defense benchmark suite evaluates the **discrete** MR model (continuous factorized Gaussian/NIG from MSc Ch. 6 is left as future work — estimated ~2–4 hours to port using Cholesky `G` updates).
- Paper C's dynamic-weight advantage over constant-weight `StdMix` is strongest when **regressor-dependent component switching dominates** (`context_hmm`, 97% win rate, though modest magnitude `0.0026–0.0045 nats/step`), whereas its large advantage over `MoE_1pass`, `AR_MLP_1pass`, and `Online_PC` comes primarily from **conjugate single-pass Bayesian updating and sparse factorization** (up to `500.8×` fewer parameters than a full Markov table).
- Continuous Normalizing Flows (Pevný §3.2) are not directly benchmarked on discrete sequences without discretization; discrete comparisons cover `Online_PC`, `ChowLiu_PC`, `OnlineMoE`, `AR_MLP`, `EmpiricalMarkov`, and `StdMix`.
