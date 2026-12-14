"""Inner-Fold Nested Cross-Validation, Normative W-Scores, Calibration & DCA.

Leakage-free nested validation:
  - Median imputation, z-score standardization, HC-normative Ridge W-Score regression (Eq. 5),
    hyperparameter tuning (inner 3-fold log-loss), and 90%/80%-specificity threshold selection
    are all fit inside each outer training fold.
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import average_precision_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier


def fit_normative_wscore(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    C_tr: np.ndarray,
    X_te: np.ndarray,
    C_te: np.ndarray,
    alpha: float = 10.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Eq. 5: Fit Ridge regression on inner-training healthy controls only and compute W-Scores."""
    hc_mask = y_tr == 0
    c_imp = SimpleImputer(strategy="median").fit(C_tr[hc_mask])
    c_sc = StandardScaler().fit(c_imp.transform(C_tr[hc_mask]))
    C_hc = c_sc.transform(c_imp.transform(C_tr[hc_mask]))
    C_tr_s = c_sc.transform(c_imp.transform(C_tr))
    C_te_s = c_sc.transform(c_imp.transform(C_te))

    reg = Ridge(alpha=alpha).fit(C_hc, X_tr[hc_mask])
    hc_res = X_tr[hc_mask] - reg.predict(C_hc)
    sigma = np.maximum(np.std(hc_res, axis=0), 1e-6)

    W_tr = (X_tr - reg.predict(C_tr_s)) / sigma
    W_te = (X_te - reg.predict(C_te_s)) / sigma
    w_sc = StandardScaler().fit(W_tr)
    return w_sc.transform(W_tr), w_sc.transform(W_te)


def compute_ece_5q(y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 5) -> float:
    """Five-quantile expected calibration error."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    edges = np.quantile(y_prob, np.linspace(0.0, 1.0, n_bins + 1))
    edges[0] -= 1e-9
    edges[-1] += 1e-9
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        mask = (y_prob > edges[b]) & (y_prob <= edges[b + 1])
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_prob[mask])) - float(np.mean(y_true[mask])))
    return float(ece)


def compute_dca_curve(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    thresholds: Optional[np.ndarray] = None,
) -> Dict[str, np.ndarray]:
    """Decision curve analysis net benefit across threshold probabilities."""
    if thresholds is None:
        thresholds = np.linspace(0.05, 0.75, 71)
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    n = len(y_true)
    prev = float(np.mean(y_true))

    nb_model = np.zeros_like(thresholds)
    nb_all = np.zeros_like(thresholds)
    for i, pt in enumerate(thresholds):
        pred = y_prob >= pt
        tp = float(np.sum(pred & (y_true == 1)))
        fp = float(np.sum(pred & (y_true == 0)))
        w = pt / (1.0 - pt)
        nb_model[i] = (tp / n) - (fp / n) * w
        nb_all[i] = prev - (1.0 - prev) * w
    nb_none = np.zeros_like(thresholds)
    wins = int(np.sum((nb_model > nb_all) & (nb_model > nb_none)))
    return {
        "thresholds": thresholds,
        "nb_model": nb_model,
        "nb_all": nb_all,
        "nb_none": nb_none,
        "mean_nb": float(np.mean(nb_model)),
        "wins": wins,
    }


def _build_estimator(model_type: str, params: Dict[str, object], seed: int):
    if model_type == "l2_lr":
        return LogisticRegression(C=float(params["C"]), max_iter=2000, solver="lbfgs")
    if model_type == "rbf_svm":
        return SVC(C=float(params["C"]), kernel="rbf", gamma="scale", probability=True, random_state=seed)
    if model_type == "rf":
        return RandomForestClassifier(
            n_estimators=int(params.get("n_estimators", 300)),
            max_depth=params["max_depth"],
            min_samples_leaf=int(params["min_samples_leaf"]),
            random_state=seed,
            n_jobs=1,
        )
    if model_type == "lgbm":
        from lightgbm import LGBMClassifier
        return LGBMClassifier(
            num_leaves=int(params["num_leaves"]),
            learning_rate=float(params["learning_rate"]),
            reg_lambda=float(params["reg_lambda"]),
            min_child_samples=int(params.get("min_child_samples", 8)),
            n_estimators=int(params.get("n_estimators", 150)),
            random_state=seed,
            n_jobs=1,
            verbose=-1,
        )
    raise ValueError(f"Unsupported model_type: {model_type}")


def _param_grid(model_type: str) -> List[Dict[str, object]]:
    if model_type == "l2_lr":
        return [{"C": c} for c in (0.01, 0.03, 0.1, 0.3, 1.0, 3.0)]
    if model_type == "rbf_svm":
        return [{"C": c} for c in (0.5, 1.0, 3.0)]
    if model_type == "rf":
        return [
            {"max_depth": 4, "min_samples_leaf": 2},
            {"max_depth": 6, "min_samples_leaf": 2},
            {"max_depth": 10, "min_samples_leaf": 1},
            {"max_depth": None, "min_samples_leaf": 3},
        ]
    if model_type == "lgbm":
        return [
            {"num_leaves": 7, "learning_rate": 0.05, "reg_lambda": 1.0},
            {"num_leaves": 15, "learning_rate": 0.03, "reg_lambda": 5.0},
            {"num_leaves": 7, "learning_rate": 0.03, "reg_lambda": 10.0},
        ]
    raise ValueError(f"Unsupported model_type: {model_type}")


def _fit_strict_inner(
    X_tr_raw: np.ndarray,
    y_tr: np.ndarray,
    X_te_raw: np.ndarray,
    model_type: str,
    seed: int,
    cov_tr: Optional[np.ndarray] = None,
    cov_te: Optional[np.ndarray] = None,
    use_wscore: bool = False,
) -> np.ndarray:
    """Strict inner 3-fold log-loss tuning + preprocessing fit strictly inside X_tr_raw."""
    grid = _param_grid(model_type)
    inner_cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    best_ll = np.inf
    best_params = grid[0]

    for params in grid:
        inner_oof = np.zeros(len(y_tr), dtype=float)
        for itr, iva in inner_cv.split(X_tr_raw, y_tr):
            imp = SimpleImputer(strategy="median").fit(X_tr_raw[itr])
            X_itr = imp.transform(X_tr_raw[itr])
            X_iva = imp.transform(X_tr_raw[iva])
            if use_wscore and cov_tr is not None:
                X_itr, X_iva = fit_normative_wscore(X_itr, y_tr[itr], cov_tr[itr], X_iva, cov_tr[iva])
            else:
                sc = StandardScaler().fit(X_itr)
                X_itr, X_iva = sc.transform(X_itr), sc.transform(X_iva)
            est = _build_estimator(model_type, params, seed=seed)
            est.fit(X_itr, y_tr[itr])
            inner_oof[iva] = est.predict_proba(X_iva)[:, 1]
        ll = float(log_loss(y_tr, np.clip(inner_oof, 1e-6, 1.0 - 1e-6)))
        if ll < best_ll:
            best_ll = ll
            best_params = params

    imp = SimpleImputer(strategy="median").fit(X_tr_raw)
    X_tr = imp.transform(X_tr_raw)
    X_te = imp.transform(X_te_raw)
    if use_wscore and cov_tr is not None and cov_te is not None:
        X_tr, X_te = fit_normative_wscore(X_tr, y_tr, cov_tr, X_te, cov_te)
    else:
        sc = StandardScaler().fit(X_tr)
        X_tr, X_te = sc.transform(X_tr), sc.transform(X_te)

    est = _build_estimator(model_type, best_params, seed=seed)
    est.fit(X_tr, y_tr)
    return est.predict_proba(X_te)[:, 1]


def fit_predict_nested_cv(
    X: np.ndarray,
    y: np.ndarray,
    model_type: str = "rbf_svm",
    n_splits: int = 5,
    n_repeats: int = 5,
    strata: Optional[np.ndarray] = None,
    covariates: Optional[np.ndarray] = None,
    use_wscore: bool = False,
    target_spec: float = 0.90,
    base_seed: int = 2026,
) -> Dict[str, object]:
    """Run strict inner-fold repeated nested CV and dedicated inner-5-fold threshold calibration."""
    n = len(y)
    strat_key = y if strata is None else (y.astype(int) * 10 + strata.astype(int))
    oof_repeats = np.zeros((n_repeats, n), dtype=float)
    vote_repeats = np.zeros((n_repeats, n), dtype=int)
    fold_thresholds: List[float] = []
    single_split_aucs: List[float] = []

    outer_cv = RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats, random_state=base_seed)

    for split_idx, (tr_idx, te_idx) in enumerate(outer_cv.split(X, strat_key)):
        rep = split_idx // n_splits
        X_tr_raw, X_te_raw = X[tr_idx], X[te_idx]
        y_tr = y[tr_idx]
        cov_tr = covariates[tr_idx] if covariates is not None else None
        cov_te = covariates[te_idx] if covariates is not None else None

        # Outer-fold probability predictions (strictly inner 3-fold tuned)
        probs = _fit_strict_inner(
            X_tr_raw, y_tr, X_te_raw, model_type, seed=100 + split_idx,
            cov_tr=cov_tr, cov_te=cov_te, use_wscore=use_wscore,
        )

        # Dedicated inner 5-fold OOF on X_tr_raw ONLY for fold-specific specificity threshold
        thr_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=500 + split_idx)
        p_in = np.zeros(len(tr_idx), dtype=float)
        for itr, iva in thr_cv.split(X_tr_raw, y_tr):
            p_in[iva] = _fit_strict_inner(
                X_tr_raw[itr], y_tr[itr], X_tr_raw[iva], model_type, seed=600 + split_idx,
                cov_tr=cov_tr[itr] if cov_tr is not None else None,
                cov_te=cov_tr[iva] if cov_tr is not None else None,
                use_wscore=use_wscore,
            )
        thr = float(np.quantile(p_in[y_tr == 0], target_spec))
        fold_thresholds.append(thr)

        oof_repeats[rep, te_idx] = probs
        vote_repeats[rep, te_idx] = (probs >= thr).astype(int)

    for rep in range(n_repeats):
        single_split_aucs.append(float(roc_auc_score(y, oof_repeats[rep])))

    oof_mean = oof_repeats.mean(axis=0)
    mv_pred = (vote_repeats.mean(axis=0) >= 0.5).astype(int)
    tp = int(np.sum((mv_pred == 1) & (y == 1)))
    tn = int(np.sum((mv_pred == 0) & (y == 0)))
    fp = int(np.sum((mv_pred == 1) & (y == 0)))
    fn = int(np.sum((mv_pred == 0) & (y == 1)))

    return {
        "oof_prob": oof_mean,
        "oof_repeats": oof_repeats,
        "mv_pred": mv_pred,
        "auroc": float(roc_auc_score(y, oof_mean)),
        "single_split_auroc_mean": float(np.mean(single_split_aucs)),
        "single_split_auroc_sd": float(np.std(single_split_aucs, ddof=1)) if len(single_split_aucs) > 1 else 0.0,
        "auprc": float(average_precision_score(y, oof_mean)),
        "log_loss": float(log_loss(y, np.clip(oof_mean, 1e-6, 1.0 - 1e-6))),
        "brier": float(brier_score_loss(y, oof_mean)),
        "ece_5q": compute_ece_5q(y, oof_mean),
        "sens": tp / max(1, tp + fn),
        "spec": tn / max(1, tn + fp),
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "thr_mean": float(np.mean(fold_thresholds)),
        "thr_sd": float(np.std(fold_thresholds)) if len(fold_thresholds) > 1 else 0.0,
        "dca": compute_dca_curve(y, oof_mean),
    }
