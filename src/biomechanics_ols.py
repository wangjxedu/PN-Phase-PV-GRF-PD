"""Multivariable Biomechanical OLS Analysis with Independent BH-FDR (Eq. 6, Table III).

Models each candidate GRF feature y_i as:
    y_i = b0 + b_PD * I(PD_i) + b1*Age_i + b2*Sex_i + b3*I(Rate_2000,i) + b4*Dur_i + b5*Cad_i + eps_i
Computes standardized beta_PD (in SD units of y), 2,000-draw bootstrap 95% CIs, and separate
Benjamini-Hochberg FDR corrections for unadjusted Mann-Whitney (q_MW) and adjusted OLS (q_OLS).
"""
from __future__ import annotations

from typing import List
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu


def bh_fdr(p_values: np.ndarray) -> np.ndarray:
    """Benjamini-Hochberg FDR correction."""
    p = np.asarray(p_values, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order]
    q = ranked * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    q = np.clip(q, 0.0, 1.0)
    out = np.empty_like(q)
    out[order] = q
    return out


def _ols_beta_pd(y_std: np.ndarray, X_design: np.ndarray) -> float:
    coef, *_ = np.linalg.lstsq(X_design, y_std, rcond=None)
    return float(coef[1])


def run_multivariable_ols_audit(
    df: pd.DataFrame,
    feature_cols: List[str],
    group_col: str = "is_pd",
    covariate_cols: List[str] = ("age", "sex", "rate_2000", "dur_s", "cadence"),
    n_boot: int = 2000,
    seed: int = 42,
) -> pd.DataFrame:
    """Run unadjusted Mann-Whitney and covariate-adjusted OLS with separate BH-FDR."""
    g = df[group_col].to_numpy(dtype=float)
    cov = df[list(covariate_cols)].to_numpy(dtype=float).copy()
    # Impute any missing covariate values (e.g., sparse expanded-cohort cadence) via column medians
    for j in range(cov.shape[1]):
        nan_mask = ~np.isfinite(cov[:, j])
        if np.any(nan_mask):
            finite_vals = cov[~nan_mask, j]
            cov[nan_mask, j] = float(np.median(finite_vals)) if len(finite_vals) > 0 else 0.0
    X_design = np.column_stack([np.ones(len(df)), g, cov])

    rows = []
    n = len(df)
    for col in feature_cols:
        y = df[col].to_numpy(dtype=float)
        y_hc = y[g == 0]
        y_pd = y[g == 1]
        _, p_mw = mannwhitneyu(y_pd, y_hc, alternative="two-sided")

        sd = max(1e-8, float(np.std(y, ddof=0)))
        beta = _ols_beta_pd(y, X_design) / sd

        rng = np.random.default_rng(seed)
        boot_betas = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            idx = rng.choice(n, n, replace=True)
            boot_betas[b] = _ols_beta_pd(y[idx], X_design[idx]) / sd
        ci_lo, ci_hi = np.percentile(boot_betas, [2.5, 97.5])
        # Two-sided bootstrap p-value matching formal OLS audit
        p_ols = float(max(2.0 * min(np.mean(boot_betas >= 0.0), np.mean(boot_betas <= 0.0)), 1.0 / n_boot))

        hc_mean = float(np.mean(y_hc))
        pd_mean = float(np.mean(y_pd))
        ratio = float(pd_mean / hc_mean) if abs(hc_mean) > 1e-6 else float("nan")
        rows.append(
            {
                "feature": col,
                "hc_mean": hc_mean,
                "pd_mean": pd_mean,
                "ratio_pd_hc": ratio,
                "p_mw": float(p_mw),
                "beta_pd_sd": beta,
                "ci_lo": float(ci_lo),
                "ci_hi": float(ci_hi),
                "p_ols": p_ols,
            }
        )

    res = pd.DataFrame(rows)
    res["q_mw"] = bh_fdr(res["p_mw"].to_numpy())
    res["q_ols"] = bh_fdr(res["p_ols"].to_numpy())
    return res
