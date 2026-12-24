# Mixture Ratios (Modern Implementation & Defense Benchmarks)

Clean, modern, vectorized Python implementation of the **discrete Bayesian Mixture Ratio (MR)** model from:

> Kárný, M., & Ruman, M. (2021). *Mixture ratio modeling of dynamic systems.*  
> International Journal of Adaptive Control and Signal Processing, 35:660–675.  
> DOI: `10.1002/acs.3219`

The original legacy prototype is kept untouched in `legacy/mixture-ratio/` (git-ignored) strictly as a historical reference.

## Project Layout

- `src/mr/`
  - `dirichlet.py` — log-space Beta/digamma utilities and $O(K)$ damped Newton + Sherman-Morrison Dirichlet projection solver (Minka 2000).
  - `forgetting.py` — pluggable `ForgettingRule` protocol (defaults to `NoForgetting`, $\lambda = 1$, ready for Paper C §4.3 forgetting later).
  - `discrete_mr.py` — vectorized `DiscreteMixtureRatio` supporting full first-order Taylor expansion, legacy $\alpha$-only Taylor, and exact Monte Carlo integration; Bayesian predictive (Eq. 29) and plug-in predictive modes.
  - `discrete_std_mix.py` — constant-weight Bayesian dynamic mixture baseline (`StdMix`, Kárný 2014).
  - `baselines.py` — CPU-fast fair baselines: `EmpiricalMarkov`, `OnlineMoE` (strict 1-pass & windowed), `OnlineARMLP` (1-pass & offline multi-epoch), `OnlineFactorizedPC`, and `OfflineChowLiuTree`.
  - `data.py` — non-MR synthetic streams (Exp 1) and cached real-world dataset loaders (Exp 3).
  - `stats.py` — prequential NLL, nonparametric bootstrap 95% CIs, and paired Wilcoxon tests.
- `tests/` — core math, canonicalization, stability, and Taylor-vs-MC unit tests.
- `scripts/`
  - `run_gate0.py` — reproduces Paper C §5.3 Table 1 sanity check.
  - `run_defense_benchmarks.py` — resumable CPU-only runner for Experiments 1–3 and plots.
- `docs/MIXTURE_RATIO_AGENT_BRIEF.md` — PhD defense context and experiment specification.
- `reports/` — benchmark JSON outputs, plots, and defense report templates.

## Quickstart

```powershell
$env:PYTHONPATH = "src"
python -m unittest discover -s tests -v
python scripts/run_gate0.py
python scripts/run_defense_benchmarks.py --only all --workers 4
```

## Notes on Implementation vs. Paper C

- **Forgetting:** Intentionally disabled by default (`forgetting=None` → `NoForgetting`, $\lambda = 1$). Paper C §4.3 component-wise forgetting can be added later by implementing `ForgettingRule`.
- **Paper C Eq. (21) typo:** The published PDF writes `/G_c(rho_{t;-c})` in $\beta_{t;c}$, whereas Eq. (20) places $G_c$ in the numerator. The numerator placement is algebraically consistent and used here.
