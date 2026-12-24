"""Four runnable Mixture Ratio tutorials (discrete, continuous, mixed, forgetting).

Run from the repository root:
    PYTHONPATH=src python examples/quickstart_tutorials.py   # Linux/macOS
    $env:PYTHONPATH="src"; python examples/quickstart_tutorials.py   # PowerShell
"""

from __future__ import annotations

import numpy as np

from mr import (
    DiscreteMixtureRatio,
    MixtureRatio,
    PaperCForgetting,
    StabilizedExponentialForgetting,
)


def tutorial_1_discrete() -> None:
    print("=== 1. Discrete Switching Sequence (zero-parameter dynamic gating) ===")
    rng = np.random.default_rng(0)
    n_obs, T = 5, 400
    seq = rng.integers(0, n_obs, size=T + 2)
    for t in range(T):
        o1, o2 = int(seq[t + 1]), int(seq[t])
        # Follows lag-1 when o1 is in {0, 1}, otherwise follows lag-2
        p = np.full(n_obs, 0.02)
        p[(o1 + 1) % n_obs if o1 in (0, 1) else o2] = 0.92
        seq[t + 2] = int(rng.choice(n_obs, p=p / p.sum()))

    # Unified factory automatically returns DiscreteMixtureRatio
    model = MixtureRatio(
        var_domains=[n_obs, n_obs, n_obs],
        connections=[[0, 1], [0, 2]],
    )
    nlls = []
    for t in range(T):
        reg = (int(seq[t + 1]), int(seq[t]))
        obs = int(seq[t + 2])
        probs = model.predict_proba_single(reg)
        nlls.append(-np.log(max(float(probs[obs]), 1e-12)))
        model.update(reg, obs)

    print(f"  Class: {type(model).__name__} | params={model.n_parameters} (vs {n_obs**3} full table)")
    print(f"  Mean NLL: first 100={np.mean(nlls[:100]):.3f} -> last 100={np.mean(nlls[-100:]):.3f}")
    print(f"  Sample P(O_t | o1=1, o2=4) = {np.round(model.predict_proba_single((1, 4)), 3)}")


def tutorial_2_continuous() -> None:
    print("\n=== 2. Continuous Rare-Event Regime Switching (affine-invariant complement) ===")
    rng = np.random.default_rng(1)
    T = 400
    y = np.zeros(T + 2)
    for t in range(2, T + 2):
        if y[t - 2] > 1.2:
            y[t] = -1.7 + 0.4 * y[t - 2] + 0.25 * rng.standard_normal()
        elif rng.random() < 0.12:
            y[t] = 1.9 + 0.35 * rng.standard_normal()
        else:
            y[t] = 0.7 * y[t - 1] + 0.35 * rng.standard_normal()

    # None denotes a continuous variable; empirical_marginal handles sparse complements
    model = MixtureRatio(
        var_domains=[None, None, None],
        connections=[[0, 1], [0, 2]],
        complement_mode="empirical_marginal",
        q_family="student_t",
    )
    nlls = []
    for t in range(T):
        reg = [float(y[t + 1]), float(y[t])]
        nlls.append(-model.update(reg, float(y[t + 2])))

    w_calm, _, _, _ = model.predict_distribution([0.2, 0.0])
    w_spike, _, _, _ = model.predict_distribution([0.2, 2.0])
    print(f"  Class: {type(model).__name__} | damped={model.taylor_damped_count}, nonconv={model.nonconverged_count}")
    print(f"  Mean NLL: first 100={np.mean(nlls[:100]):.3f} -> last 100={np.mean(nlls[-100:]):.3f}")
    print(f"  Dynamic weights (calm [0.2, 0.0])  = {np.round(w_calm, 3)}")
    print(f"  Dynamic weights (spike [0.2, 2.0]) = {np.round(w_spike, 3)}")


def tutorial_3_mixed_classifier() -> None:
    print("\n=== 3. Mixed Discrete + Continuous Online Classification ===")
    rng = np.random.default_rng(2)
    T = 400
    nlls, correct = [], []

    # Target: binary (2). Regressors: discrete mode (3), continuous x1, continuous x2
    model = MixtureRatio(
        var_domains=[2, 3, None, None],
        connections=[[0, 1, 2], [0, 1, 3]],
        disc_prior=0.5,
    )
    for _ in range(T):
        mode = int(rng.integers(0, 3))
        x1, x2 = float(rng.normal()), float(rng.normal())
        logit = (1.8 * x1 if mode == 0 else -1.6 * x2) + (0.6 if mode == 2 else -0.3)
        y = int(rng.random() < 1.0 / (1.0 + np.exp(-logit)))
        reg = [mode, x1, x2]
        probs = model.predict_proba(reg)
        nlls.append(-np.log(max(float(probs[y]), 1e-12)))
        correct.append(int(np.argmax(probs) == y))
        model.update(reg, y)

    print(f"  Class: {type(model).__name__} | nonconv={model.nonconverged_count}")
    print(f"  Mean NLL: first 100={np.mean(nlls[:100]):.3f} -> last 100={np.mean(nlls[-100:]):.3f}")
    print(f"  Accuracy: first 100={np.mean(correct[:100]):.1%} -> last 100={np.mean(correct[-100:]):.1%}")


def tutorial_4_forgetting() -> None:
    print("\n=== 4. Pluggable Forgetting on an Abrupt Regime Shift ===")
    rng = np.random.default_rng(3)
    n_obs, T = 5, 600
    seq = rng.integers(0, n_obs, size=T + 2)
    for t in range(T):
        o1, o2 = int(seq[t + 1]), int(seq[t])
        p = np.full(n_obs, 0.02)
        if t < T // 2:
            p[(o1 + 1) % n_obs] = 0.92  # Phase A: lag-1 forward
        else:
            p[(o2 - 1) % n_obs] = 0.92  # Phase B: lag-2 backward
        seq[t + 2] = int(rng.choice(n_obs, p=p / p.sum()))

    for name, rule in [
        ("NoForgetting (lambda=1)", None),
        ("PaperCForgetting (§4.3 damping)", PaperCForgetting()),
        ("StabilizedExpForgetting(0.985)", StabilizedExponentialForgetting(0.985)),
    ]:
        m = DiscreteMixtureRatio([n_obs, n_obs, n_obs], [[0, 1], [0, 2]], forgetting=rule)
        nlls = []
        for t in range(T):
            reg = (int(seq[t + 1]), int(seq[t]))
            obs = int(seq[t + 2])
            p = m.update(reg, obs)
            nlls.append(-np.log(max(float(p[obs]), 1e-12)))
        print(
            f"  {name:<33} | total NLL={np.sum(nlls):6.1f} | post-switch 100={np.mean(nlls[T//2:T//2+100]):.3f}"
        )


if __name__ == "__main__":
    tutorial_1_discrete()
    tutorial_2_continuous()
    tutorial_3_mixed_classifier()
    tutorial_4_forgetting()
