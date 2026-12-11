"""Multivariable Biomechanical OLS Audit with Independent BH-FDR (Eq. 6, Table V).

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
    n_boot: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Run unadjusted Mann-Whitney and covariate-adjusted OLS with separate BH-FDR."""
    rng = np.random.default_rng(seed)
    g = df[group_col].to_numpy(dtype=float)
    cov = df[list(covariate_cols)].to_numpy(dtype=float)
    # Standardize continuous covariates for numerical stability
    cov_s = (cov - np.mean(cov, axis=0)) / np.maximum(np.std(cov, axis=0), 1e-8)
    X_design = np.column_stack([np.ones(len(df)), g, cov_s])

    rows = []
    n = len(df)
    for col in feature_cols:
        y = df[col].to_numpy(dtype=float)
        y_hc = y[g == 0]
        y_pd = y[g == 1]
        _, p_mw = mannwhitneyu(y_pd, y_hc, alternative="two-sided")

        y_std = (y - np.mean(y)) / max(1e-8, float(np.std(y, ddof=1)))
        beta = _ols_beta_pd(y_std, X_design)

        boot_betas = np.empty(n_boot, dtype=float)
        for b in range(n_boot):
            idx = rng.integers(0, n, size=n)
            boot_betas[b] = _ols_beta_pd(y_std[idx], X_design[idx])
        ci_lo, ci_hi = np.percentile(boot_betas, [2.5, 97.5])
        # Two-sided bootstrap p-value
        p_ols = float(2.0 * min(np.mean(boot_betas >= 0.0), np.mean(boot_betas <= 0.0)))
        p_ols = max(p_ols, 1.0 / (n_boot + 1))

        rows.append(
            {
                "feature": col,
                "hc_mean": float(np.mean(y_hc)),
                "pd_mean": float(np.mean(y_pd)),
                "ratio_pd_hc": float(np.mean(y_pd) / max(1e-8, float(np.mean(y_hc)))),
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
