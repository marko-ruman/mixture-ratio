"""Methodological rigor checks:
1. Stratified 5-Fold Offline Cross-Validation on i.i.d. tabular datasets
   (Titanic, Pima, Breast Cancer, Auto MPG) with strictly inside-fold scaling,
   nested inner-CV L2 tuning for batch Logistic/Ridge baselines, offline 40-epoch
   MLP / Batch EM baselines, AND explicit order-sensitivity std for 1-pass MixedMR
   across 3 training-fold permutations per fold.
2. 5-Seed verification (seeds 0..4) for all stochastic baselines on the 4 real
   time-series streams (UCI Power, Beijing PM2.5, Monthly Sunspots, WTI Oil).
"""

from __future__ import annotations

import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_var, "1")

import numpy as np
from scipy.optimize import minimize

from mr import MixedMixtureRatio
from mr.gaussian_baselines import ContinuousOnlineMoE
from mr.reviewer_baselines import (
    BatchGenerativeMoE,
    ConditionalNormalizingFlow,
    OnlineGaussianPC,
    OnlineGenerativeMoE,
)

SCRIPTS_DIR = Path(__file__).resolve().parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from run_continuous_mr_experiments import _load_pm25_continuous  # noqa: E402
from run_extended_real_benchmarks import _load_pima, _load_sunspots, _load_titanic, _load_wti  # noqa: E402
from run_mixed_real_benchmarks import _binary_metrics, _load_auto_mpg, _load_wdbc  # noqa: E402
from run_reviewer_baselines import _standardize_causal, _try_load_uci_power  # noqa: E402

RESULTS_DIR = Path("reports/results")


# ---------------------------------------------------------------------------
# Helpers: Stratified K-Fold & Batch Baselines (Zero Test Leakage)
# ---------------------------------------------------------------------------


def _stratified_kfold_indices(y: np.ndarray, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    folds: list[list[int]] = [[] for _ in range(n_splits)]
    for cls in np.unique(y):
        idx = np.where(y == cls)[0]
        rng.shuffle(idx)
        for k, part in enumerate(np.array_split(idx, n_splits)):
            folds[k].extend(part.tolist())
    out = []
    all_idx = np.arange(len(y))
    for k in range(n_splits):
        te = np.array(sorted(folds[k]), dtype=np.int64)
        mask = np.ones(len(y), dtype=bool)
        mask[te] = False
        tr = all_idx[mask]
        out.append((tr, te))
    return out


def _kfold_indices(n: int, n_splits: int = 5, seed: int = 42) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    perm = rng.permutation(n)
    parts = np.array_split(perm, n_splits)
    out = []
    for k in range(n_splits):
        te = np.sort(parts[k])
        tr = np.sort(np.concatenate([parts[j] for j in range(n_splits) if j != k]))
        out.append((tr, te))
    return out


def _encode_mixed_design(
    disc: np.ndarray | None,
    disc_cards: list[int],
    cont: np.ndarray,
) -> np.ndarray:
    """One-hot encode discrete features + append continuous features (no intercept)."""
    parts = []
    if disc is not None and len(disc_cards) > 0:
        N = disc.shape[0]
        for j, K in enumerate(disc_cards):
            oh = np.zeros((N, K), dtype=np.float64)
            oh[np.arange(N), disc[:, j]] = 1.0
            parts.append(oh)
    parts.append(cont)
    return np.hstack(parts)


def _fit_l2_logistic(X: np.ndarray, y: np.ndarray, lam: float) -> np.ndarray:
    N, d = X.shape
    Xa = np.hstack([np.ones((N, 1)), X])

    def loss_and_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        z = np.clip(Xa @ w, -30.0, 30.0)
        p = 1.0 / (1.0 + np.exp(-z))
        # Negative log-likelihood + L2 penalty (excluding intercept)
        nll = -np.mean(y * np.log(np.clip(p, 1e-12, 1.0)) + (1.0 - y) * np.log(np.clip(1.0 - p, 1e-12, 1.0)))
        reg = 0.5 * lam * float(np.dot(w[1:], w[1:])) / N
        grad = (Xa.T @ (p - y)) / N
        grad[1:] += (lam / N) * w[1:]
        return float(nll + reg), grad

    res = minimize(loss_and_grad, np.zeros(d + 1), jac=True, method="L-BFGS-B")
    return res.x


def _predict_logistic(w: np.ndarray, X: np.ndarray) -> np.ndarray:
    Xa = np.hstack([np.ones((len(X), 1)), X])
    p1 = 1.0 / (1.0 + np.exp(-np.clip(Xa @ w, -30.0, 30.0)))
    return np.column_stack([1.0 - p1, p1])


def _fit_logistic_nested_cv(X_tr: np.ndarray, y_tr: np.ndarray, seed: int = 0) -> tuple[np.ndarray, float]:
    grid = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
    inner_folds = _stratified_kfold_indices(y_tr, n_splits=3, seed=seed)
    best_lam = 1.0
    best_nll = np.inf
    for lam in grid:
        fold_nlls = []
        for itr, iva in inner_folds:
            w = _fit_l2_logistic(X_tr[itr], y_tr[itr], lam)
            probs = _predict_logistic(w, X_tr[iva])
            fold_nlls.append(_binary_metrics(probs, y_tr[iva])["nll"])
        m_nll = float(np.mean(fold_nlls))
        if m_nll < best_nll:
            best_nll = m_nll
            best_lam = lam
    return _fit_l2_logistic(X_tr, y_tr, best_lam), best_lam


def _fit_predict_batch_nb(
    disc_tr: np.ndarray | None,
    disc_te: np.ndarray | None,
    disc_cards: list[int],
    cont_tr: np.ndarray,
    cont_te: np.ndarray,
    y_tr: np.ndarray,
) -> np.ndarray:
    N_te = len(cont_te)
    log_p = np.zeros((N_te, 2), dtype=np.float64)
    for cls in (0, 1):
        mask = y_tr == cls
        n_c = float(np.sum(mask))
        lp = np.full(N_te, np.log((n_c + 0.5) / (len(y_tr) + 1.0)), dtype=np.float64)
        if disc_tr is not None and disc_te is not None:
            for j, K in enumerate(disc_cards):
                counts = np.bincount(disc_tr[mask, j], minlength=K).astype(np.float64) + 0.5
                probs_j = counts / np.sum(counts)
                lp += np.log(probs_j[disc_te[:, j]])
        mu = np.mean(cont_tr[mask], axis=0)
        var = np.maximum(np.var(cont_tr[mask], axis=0), 1e-3)
        lp += -0.5 * np.sum(np.log(2.0 * np.pi * var) + ((cont_te - mu) ** 2) / var, axis=1)
        log_p[:, cls] = lp
    m = np.max(log_p, axis=1, keepdims=True)
    probs = np.exp(log_p - m)
    probs /= np.sum(probs, axis=1, keepdims=True)
    return probs


def _fit_predict_offline_mlp(X_tr: np.ndarray, y_tr: np.ndarray, X_te: np.ndarray, seed: int = 0) -> np.ndarray:
    import torch
    import torch.nn as nn

    torch.set_num_threads(1)
    torch.manual_seed(seed)
    net = nn.Sequential(
        nn.Linear(X_tr.shape[1], 24),
        nn.Tanh(),
        nn.Linear(24, 24),
        nn.Tanh(),
        nn.Linear(24, 2),
    )
    opt = torch.optim.Adam(net.parameters(), lr=0.015, weight_decay=1e-3)
    loss_fn = nn.CrossEntropyLoss()
    Xt = torch.tensor(X_tr, dtype=torch.float32)
    yt = torch.tensor(y_tr, dtype=torch.long)
    rng = np.random.default_rng(seed)
    for _ in range(40):
        perm = rng.permutation(len(y_tr))
        for start in range(0, len(y_tr), 32):
            idx = perm[start : start + 32]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(net(Xt[idx]), yt[idx])
            loss.backward()
            opt.step()
    with torch.no_grad():
        logits = net(torch.tensor(X_te, dtype=torch.float32))
        probs = torch.softmax(logits, dim=-1).numpy().astype(np.float64)
    return probs


# ---------------------------------------------------------------------------
# 1. Stratified 5-Fold Offline CV on Tabular Datasets
# ---------------------------------------------------------------------------


def _run_cls_5fold(
    name: str,
    disc: np.ndarray | None,
    disc_cards: list[int],
    cont: np.ndarray,
    y: np.ndarray,
    vd: list[int | None],
    conns: list[list[int]],
) -> dict[str, object]:
    folds = _stratified_kfold_indices(y, n_splits=5, seed=42)
    metrics: dict[str, list[dict[str, float]]] = {
        "MixedMR_1pass": [],
        "BatchLogistic_CV": [],
        "BatchNaiveBayes": [],
        "OfflineMLP_40ep": [],
    }
    order_stds: list[float] = []

    for f_idx, (tr, te) in enumerate(folds):
        # Strictly inside-fold standardization
        mu = np.mean(cont[tr], axis=0)
        sd = np.maximum(np.std(cont[tr], axis=0), 1e-6)
        cont_tr = (cont[tr] - mu) / sd
        cont_te = (cont[te] - mu) / sd
        disc_tr = disc[tr] if disc is not None else None
        disc_te = disc[te] if disc is not None else None

        def _make_rows(d_arr: np.ndarray | None, c_arr: np.ndarray) -> list[list[float | int]]:
            if d_arr is None:
                return c_arr.tolist()
            return [
                [int(d_arr[i, j]) for j in range(d_arr.shape[1])] + [float(v) for v in c_arr[i]]
                for i in range(len(c_arr))
            ]

        rows_tr = _make_rows(disc_tr, cont_tr)
        rows_te = _make_rows(disc_te, cont_te)

        # Evaluate 1-pass frozen MixedMR over 3 training permutations to measure exact order sensitivity
        perm_nlls = []
        perm_metrics = []
        for p_seed in range(3):
            rng = np.random.default_rng(100 * f_idx + p_seed)
            order = rng.permutation(len(tr))
            m = MixedMixtureRatio(vd, conns, q_family="gaussian", disc_prior=0.5)
            for idx_i in order:
                m.update(rows_tr[int(idx_i)], int(y[tr[int(idx_i)]]))
            probs_te = np.array([m.predict_proba(r) for r in rows_te], dtype=np.float64)
            mt = _binary_metrics(probs_te, y[te])
            mt["nonconv"] = float(m.nonconverged_count)
            perm_nlls.append(mt["nll"])
            perm_metrics.append(mt)
        order_stds.append(float(np.std(perm_nlls)))
        # Record permutation-averaged fold metrics (order-marginalized 1-pass score)
        metrics["MixedMR_1pass"].append(
            {k: float(np.mean([pm[k] for pm in perm_metrics])) for k in perm_metrics[0]}
        )

        # Batch Logistic with nested 3-fold L2 CV
        X_tr_d = _encode_mixed_design(disc_tr, disc_cards, cont_tr)
        X_te_d = _encode_mixed_design(disc_te, disc_cards, cont_te)
        w_log, _lam = _fit_logistic_nested_cv(X_tr_d, y[tr], seed=f_idx)
        metrics["BatchLogistic_CV"].append(_binary_metrics(_predict_logistic(w_log, X_te_d), y[te]))

        # Batch Naive Bayes
        p_nb = _fit_predict_batch_nb(disc_tr, disc_te, disc_cards, cont_tr, cont_te, y[tr])
        metrics["BatchNaiveBayes"].append(_binary_metrics(p_nb, y[te]))

        # Offline 40-epoch MLP
        p_mlp = _fit_predict_offline_mlp(X_tr_d, y[tr], X_te_d, seed=f_idx)
        metrics["OfflineMLP_40ep"].append(_binary_metrics(p_mlp, y[te]))

    summary = {}
    print(f"\n[5-Fold Stratified CV] {name} (N={len(y)}, MR order-std={np.mean(order_stds):.4f})")
    for mn, fold_list in metrics.items():
        rec = {
            "nll_mean": float(np.mean([x["nll"] for x in fold_list])),
            "nll_std": float(np.std([x["nll"] for x in fold_list])),
            "brier_mean": float(np.mean([x["brier"] for x in fold_list])),
            "acc_mean": float(np.mean([x["acc"] for x in fold_list])),
            "f1_mean": float(np.mean([x["f1"] for x in fold_list])),
        }
        if mn == "MixedMR_1pass":
            rec["order_sensitivity_nll_std"] = float(np.mean(order_stds))
            rec["nonconv_total"] = int(sum(int(x["nonconv"]) for x in fold_list))
        summary[mn] = rec
        print(
            f"  {mn:18s} | NLL={rec['nll_mean']:.4f} ± {rec['nll_std']:.4f} | "
            f"Brier={rec['brier_mean']:.4f} | Acc={rec['acc_mean']:.3f} | F1={rec['f1_mean']:.3f}"
        )
    return summary


def _run_autompg_5fold() -> dict[str, object]:
    origins, x_cont, y_mpg = _load_auto_mpg()
    folds = _kfold_indices(len(y_mpg), n_splits=5, seed=42)
    vd = [None, 3, None, None, None, None]
    conns = [[0, 1, 2, 5], [0, 1, 3, 4]]

    metrics: dict[str, list[dict[str, float]]] = {
        "MixedMR_t_1pass": [],
        "BatchRidge_CV": [],
        "BatchGenMoE_5init": [],
    }
    order_stds: list[float] = []

    for f_idx, (tr, te) in enumerate(folds):
        mu_x = np.mean(x_cont[tr], axis=0)
        sd_x = np.maximum(np.std(x_cont[tr], axis=0), 1e-6)
        mu_y = float(np.mean(y_mpg[tr]))
        sd_y = max(float(np.std(y_mpg[tr])), 1e-6)
        log_sd = float(np.log(sd_y))

        xc_tr = (x_cont[tr] - mu_x) / sd_x
        xc_te = (x_cont[te] - mu_x) / sd_x
        y_tr = (y_mpg[tr] - mu_y) / sd_y
        y_te = (y_mpg[te] - mu_y) / sd_y

        rows_tr = [[int(origins[tr[i]])] + xc_tr[i].tolist() for i in range(len(tr))]
        rows_te = [[int(origins[te[i]])] + xc_te[i].tolist() for i in range(len(te))]

        # 1-pass frozen MixedMR_t over 3 orders
        perm_nlls, perm_rmses = [], []
        for p_seed in range(3):
            rng = np.random.default_rng(200 * f_idx + p_seed)
            order = rng.permutation(len(tr))
            m = MixedMixtureRatio(vd, conns, q_family="student_t", disc_prior=0.5)
            for idx_i in order:
                m.update(rows_tr[int(idx_i)], float(y_tr[int(idx_i)]))
            nll_te = np.array([-m.log_pdf(rows_te[i], float(y_te[i])) for i in range(len(te))]) + log_sd
            pred_te = np.array([m.predict_mean_var(rows_te[i])[0] for i in range(len(te))]) * sd_y + mu_y
            perm_nlls.append(float(np.mean(nll_te)))
            perm_rmses.append(float(np.sqrt(np.mean((pred_te - y_mpg[te]) ** 2))))
        order_stds.append(float(np.std(perm_nlls)))
        metrics["MixedMR_t_1pass"].append(
            {"nll": float(np.mean(perm_nlls)), "rmse": float(np.mean(perm_rmses))}
        )

        # Batch Ridge with nested 3-fold inner CV
        X_tr_d = _encode_mixed_design(origins[tr, None], [3], xc_tr)
        X_te_d = _encode_mixed_design(origins[te, None], [3], xc_te)
        inner = _kfold_indices(len(tr), n_splits=3, seed=f_idx)
        best_lam, best_mse = 1.0, np.inf
        for lam in [1e-3, 1e-2, 1e-1, 1.0, 10.0]:
            mses = []
            for itr, iva in inner:
                Xa = np.hstack([np.ones((len(itr), 1)), X_tr_d[itr]])
                P = np.eye(Xa.shape[1]) * lam
                P[0, 0] = 0.0
                beta = np.linalg.solve(Xa.T @ Xa + P, Xa.T @ y_tr[itr])
                pred_va = np.hstack([np.ones((len(iva), 1)), X_tr_d[iva]]) @ beta
                mses.append(float(np.mean((pred_va - y_tr[iva]) ** 2)))
            if float(np.mean(mses)) < best_mse:
                best_mse = float(np.mean(mses))
                best_lam = lam
        Xa = np.hstack([np.ones((len(tr), 1)), X_tr_d])
        P = np.eye(Xa.shape[1]) * best_lam
        P[0, 0] = 0.0
        beta = np.linalg.solve(Xa.T @ Xa + P, Xa.T @ y_tr)
        res_tr = y_tr - Xa @ beta
        var_mle = max(float(np.mean(res_tr * res_tr)), 1e-4)
        pred_z = np.hstack([np.ones((len(te), 1)), X_te_d]) @ beta
        nll_r = 0.5 * (np.log(2.0 * np.pi * var_mle) + ((y_te - pred_z) ** 2) / var_mle) + log_sd
        rmse_r = float(np.sqrt(np.mean((pred_z * sd_y + mu_y - y_mpg[te]) ** 2)))
        metrics["BatchRidge_CV"].append({"nll": float(np.mean(nll_r)), "rmse": rmse_r})

        # 5-restart Batch EM Generative MoE
        bm = BatchGenerativeMoE(X_tr_d.shape[1], n_components=2, n_init=5, max_iter=60, ridge=1e-2, seed=f_idx)
        bm.fit(X_tr_d, y_tr)
        nll_bm, pred_bm = bm.eval_nll_and_means(X_te_d, y_te)
        metrics["BatchGenMoE_5init"].append(
            {
                "nll": float(np.mean(nll_bm + log_sd)),
                "rmse": float(np.sqrt(np.mean((pred_bm * sd_y + mu_y - y_mpg[te]) ** 2))),
            }
        )

    summary = {}
    print(f"\n[5-Fold CV] Auto MPG (N={len(y_mpg)}, MR order-std={np.mean(order_stds):.4f})")
    for mn, fold_list in metrics.items():
        rec = {
            "nll_mean": float(np.mean([x["nll"] for x in fold_list])),
            "nll_std": float(np.std([x["nll"] for x in fold_list])),
            "rmse_mean": float(np.mean([x["rmse"] for x in fold_list])),
            "rmse_std": float(np.std([x["rmse"] for x in fold_list])),
        }
        if mn == "MixedMR_t_1pass":
            rec["order_sensitivity_nll_std"] = float(np.mean(order_stds))
        summary[mn] = rec
        print(
            f"  {mn:18s} | NLL={rec['nll_mean']:.4f} ± {rec['nll_std']:.4f} | "
            f"RMSE={rec['rmse_mean']:.2f} ± {rec['rmse_std']:.2f} mpg"
        )
    return summary


# ---------------------------------------------------------------------------
# 2. 5-Seed Verification for Stochastic Baselines on 4 Real Time Series
# ---------------------------------------------------------------------------


def _multiseed_real_worker(args: tuple[str, np.ndarray, np.ndarray, int]) -> tuple[str, dict[str, object]]:
    name, X_raw, y_raw, warmup = args
    T = len(y_raw)
    split = int(T * 0.6)
    X, y, sd_y = _standardize_causal(X_raw, y_raw, warmup=warmup)
    log_sd = float(np.log(max(sd_y, 1e-12)))
    pair_conns = [[0, 1], [0, 2], [0, 3]]
    seeds = [0, 1, 2, 3, 4]

    rec: dict[str, list[float]] = {
        "GenMoE_OnlineEM_T": [],
        "DiscMoE_1pass_T": [],
        "GaussianPC_Online_T": [],
        "CondFlow_1pass_T": [],
        "CondFlow_Offline60_tail40": [],
    }
    for s in seeds:
        nll, _ = OnlineGenerativeMoE(3, 3, t0=20.0, gamma=0.65, ridge=1e-3, min_var=1e-4, seed=s).prequential_fit_predict(X, y)
        rec["GenMoE_OnlineEM_T"].append(float(np.mean(nll[warmup:] + log_sd)))

        nll, _ = ContinuousOnlineMoE(3, pair_conns, lr=0.02, init_scale=1.0, seed=s).prequential_fit_predict(X, y)
        rec["DiscMoE_1pass_T"].append(float(np.mean(nll[warmup:] + log_sd)))

        nll, _ = OnlineGaussianPC(3, 6, t0=20.0, gamma=0.65, min_var=1e-3, seed=s).prequential_fit_predict(X, y)
        rec["GaussianPC_Online_T"].append(float(np.mean(nll[warmup:] + log_sd)))

        nll, _ = ConditionalNormalizingFlow(3, hidden=32, n_mix=8, lr=0.01, weight_decay=1e-4, seed=s).prequential_fit_predict(X, y)
        rec["CondFlow_1pass_T"].append(float(np.mean(nll[warmup:] + log_sd)))

        cf = ConditionalNormalizingFlow(3, hidden=32, n_mix=8, lr=0.01, weight_decay=1e-4, seed=s).fit_offline(
            X[:split], y[:split], epochs=40, batch_size=64, lr=0.01
        )
        nll_te, _ = cf.eval_nll_and_means(X[split:], y[split:])
        rec["CondFlow_Offline60_tail40"].append(float(np.mean(nll_te + log_sd)))

    summary = {
        k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "seeds": [float(x) for x in v]}
        for k, v in rec.items()
    }
    return name, summary


def main() -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()

    # 1. 5-Fold Offline CV on all 4 i.i.d. tabular datasets
    print("=== PART 1: 5-Fold Offline Cross-Validation (i.i.d. Tabular Datasets) ===", flush=True)
    cv_results: dict[str, object] = {}

    raw_tit, y_tit = _load_titanic()
    disc_tit = np.array([[r[0], r[1], r[2]] for r in raw_tit], dtype=np.int64)
    cont_tit = np.array([[r[3], r[4], r[5]] for r in raw_tit], dtype=np.float64)
    cv_results["titanic"] = _run_cls_5fold(
        "Titanic", disc_tit, [3, 2, 3], cont_tit, y_tit,
        [2, 3, 2, 3, None, None, None], [[0, 1, 2], [0, 2, 4], [0, 3, 5], [0, 1, 6]],
    )

    X_pima, y_pima = _load_pima()
    cv_results["pima"] = _run_cls_5fold(
        "Pima Diabetes", None, [], X_pima, y_pima,
        [2, None, None, None, None, None, None], [[0, 2, 4], [0, 1, 6], [0, 3, 5]],
    )

    X_wdbc, y_wdbc = _load_wdbc()
    cv_results["wdbc"] = _run_cls_5fold(
        "Breast Cancer Wisconsin", None, [], X_wdbc, y_wdbc,
        [2, None, None, None, None, None, None], [[0, 1, 2], [0, 3, 4], [0, 5, 6]],
    )

    cv_results["auto_mpg"] = _run_autompg_5fold()

    # 2. 5-Seed Stochastic Baseline Verification on 4 Real Time Series
    print("\n=== PART 2: 5-Seed Verification for Stochastic Baselines on 4 Real Streams ===", flush=True)
    jobs: list[tuple[str, np.ndarray, np.ndarray, int]] = []
    uci_p = _try_load_uci_power(5000, 3)
    if uci_p is not None:
        jobs.append(("uci_power_lag3", uci_p[0], uci_p[1], 200))
    X_pm, y_pm = _load_pm25_continuous(5000, 3)
    jobs.append(("pm25_cont_lag3", X_pm, y_pm, 200))
    X_sun, y_sun = _load_sunspots(3)
    jobs.append(("sunspots_lag3", X_sun, y_sun, 200))
    X_wti, y_wti = _load_wti(5000, 3)
    jobs.append(("wti_oil_lag3", X_wti, y_wti, 200))

    ms_results: dict[str, object] = {}
    with ProcessPoolExecutor(max_workers=len(jobs)) as ex:
        for name, summary in ex.map(_multiseed_real_worker, jobs):
            ms_results[name] = summary
            print(f"\n[5-Seed Real Stream] {name}", flush=True)
            for k, v in summary.items():
                print(f"  {k:28s}: {v['mean']:+.4f} ± {v['std']:.4f}", flush=True)

    payload = {
        "total_seconds": float(time.perf_counter() - t0),
        "tabular_5fold_cv": cv_results,
        "real_ts_5seed_stochastic": ms_results,
    }
    out_path = RESULTS_DIR / "cv_and_multiseed_checks.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {out_path} ({payload['total_seconds']:.1f}s total)", flush=True)


if __name__ == "__main__":
    main()
