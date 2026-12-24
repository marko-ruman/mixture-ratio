# Mixture Ratios (Modern Implementation & Defense Benchmarks)

Clean, modern, vectorized Python implementation of **discrete, continuous (Gaussian/NIG), and mixed discrete–continuous Bayesian Mixture Ratio (MR)** models extending:

> Kárný, M., & Ruman, M. (2021). *Mixture ratio modeling of dynamic systems.*  
> International Journal of Adaptive Control and Signal Processing, 35:660–675.  
> DOI: `10.1002/acs.3219`

The original legacy prototype is kept untouched in `legacy/mixture-ratio/` (git-ignored) strictly as a historical reference.

## Project Layout

- `src/mr/`
  - `unified.py` — unified `MixtureRatio(var_domains, connections)` factory dispatching discrete, continuous, or mixed MR automatically.
  - `dirichlet.py` — log-space Beta/digamma utilities and $O(K)$ damped Newton + Sherman-Morrison Dirichlet projection solver (Minka 2000).
  - `nig.py` — conjugate Normal-Inverse-Gamma (`NIGFactor`) factor, unique 1D $\nu$ solver, and causal 1D `OnlineScalarMarginal` complement tracker.
  - `forgetting.py` — pluggable `ForgettingRule` protocol (`NoForgetting`, `PaperCForgetting`, `StabilizedExponentialForgetting`).
  - `discrete_mr.py` — vectorized `DiscreteMixtureRatio` (full Taylor, legacy $\alpha$-only Taylor, and exact MC; Bayesian predictive Eq. 29 and plug-in modes).
  - `gaussian_mr.py` — `GaussianMixtureRatio` with causal shared reference marginal complements $G_{t;c}$ and natural-precision ($\tau = 1/r$) Taylor expansion.
  - `mixed_mr.py` — `MixedMixtureRatio` (MSc Remark 11) supporting both continuous and discrete targets with arbitrary mixed discrete/continuous regressors (reduces identically to `DiscreteMixtureRatio` and `GaussianMixtureRatio`).
  - `discrete_std_mix.py` / `gaussian_std_mix.py` — constant-weight Bayesian dynamic mixture baselines (`StdMix`).
  - `baselines.py` / `gaussian_baselines.py` / `mixed_baselines.py` — fair single-pass CPU baselines (`EmpiricalMarkov`, `OnlineMoE`, `OnlineARMLP`, `OnlineFactorizedPC`, `OfflineChowLiuTree`, `ContinuousBayesianLinearAR`, `MixedOnlineNaiveBayes`, `MixedOnlineLogistic`, `MixedOnlineMLPClassifier`).
  - `data.py` — non-MR synthetic streams and cached real-world dataset loaders.
  - `stats.py` — prequential NLL, nonparametric bootstrap 95% CIs, and paired Wilcoxon tests.
- `tests/` — `25/25` unit tests (exact reductions, finite-difference gradient checks, affine invariance, Taylor-vs-MC, non-explosion, stability).
- `docs/` — `MIXTURE_RATIO_AGENT_BRIEF.md` and `CONTINUOUS_MR_THEORY.md` (complement proof + precision-Taylor derivation).
- `scripts/` — `run_gate0.py`, `run_defense_benchmarks.py`, `run_forgetting_ablation.py`, `run_structure_prior_ablation.py`, `run_mr_advantage_showcase.py`, `run_continuous_mr_experiments.py`, `run_mixed_real_benchmarks.py`.
- `reports/` — benchmark JSON outputs, PNG figures, `mr_defense_report.md`, `HANDOFF_SUMMARY.md`, and `mr_msc_delta_template.md`.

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
