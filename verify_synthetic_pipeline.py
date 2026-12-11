"""Zero-Patient-Data End-to-End Synthetic Verification for PN-Phase-PV (|Fx|).

Verifies all four stages of the IEEE JBHI pipeline on synthetic dual-plate 3D GRF shuttle-walking trials:
  1. Six-rule full-stance QC eliminating HC partial-contact mid-stance Fz dropouts
  2. Quiet unloaded-margin baseline zeroing & 90-feature PN-Phase-PV (|Fx|) extraction
  3. Strict inner-fold nested CV (RBF-SVM, L2-LR, W-Score LR, Fz+Fy ablation, ±5 deg yaw, PyTorch deep baselines)
  4. Multivariable OLS biomechanical audit with independent q_OLS BH-FDR
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd
import torch

from src.qc_rules import QCConfig, G_ACCEL, segment_and_filter_steps
from src.pn_phase_pv import extract_pn_phase_pv, get_feature_names
from src.nested_cv import fit_predict_nested_cv
from src.biomechanics_ols import run_multivariable_ols_audit
from src.deep_baselines import MultiScale1DCNN, CNNBiLSTMAttention, FourLayerBNMLP


def _synth_step_waveforms(
    n_samples: int,
    is_pd: bool,
    direction: float,
    speed_proxy: float,
    rng: np.random.Generator,
    partial_contact: bool = False,
) -> np.ndarray:
    """Generate one synthetic 3D GRF stance step in BW units [n_samples, 3] = [Fx, Fy, Fz]."""
    u = np.linspace(0.0, 1.0, n_samples)

    # Bimodal vertical Fz modulated by speed_proxy (classical speed confounding)
    p_amp = 1.02 + 0.14 * speed_proxy + rng.normal(0.0, 0.025)
    trough = 0.78 - 0.05 * speed_proxy + rng.normal(0.0, 0.02)
    fz = (
        p_amp * np.exp(-((u - 0.22) / 0.14) ** 2)
        + (p_amp - 0.03) * np.exp(-((u - 0.78) / 0.14) ** 2)
        + trough * np.exp(-((u - 0.50) / 0.22) ** 2)
    )
    fz = np.clip(fz * np.sin(np.pi * u) ** 0.35, 0.0, None)
    if partial_contact:
        # Simulate HC partial plate strike with mid-stance vertical dropout
        fz *= 0.45

    # Biphasic AP Fy reversed by shuttle walking direction
    fy_core = -0.15 * np.sin(2.0 * np.pi * u) * (0.9 + 0.15 * speed_proxy)
    fy = direction * (fy_core + rng.normal(0.0, 0.008, size=n_samples))

    # Physiological arch-shaped mediolateral Fx:
    # PD exhibits elevated adjusted mid-stance |Fx| magnitude and contracted step-to-step mid-stance IQR
    if is_pd:
        mid_amp = 0.044 + rng.normal(0.0, 0.004)
    else:
        mid_amp = 0.035 + rng.normal(0.0, 0.014)
    fx_env = mid_amp * np.sin(np.pi * u) ** 0.85
    fx = direction * fx_env + rng.normal(0.0, 0.002, size=n_samples)
    return np.column_stack([fx, fy, fz])


def generate_synthetic_cohort(n_hc: int = 70, n_pd: int = 30, seed: int = 42):
    rng = np.random.default_rng(seed)
    cfg = QCConfig()
    rows_meta, X_list, bio_list = [], [], []
    raw_hc_mid_iqr, clean_hc_mid_iqr = [], []
    yaw_steps_all = []

    for idx in range(n_hc + n_pd):
        is_pd = int(idx >= n_hc)
        mass_kg = float(rng.normal(66.0, 9.0))
        bw = mass_kg * G_ACCEL
        age = float(rng.normal(64.0 if is_pd else 54.0, 7.5))
        sex = int(rng.integers(0, 2))
        height_cm = float(rng.normal(166.0, 7.5))
        rate_2000 = int(rng.random() < (0.25 if is_pd else 0.70))
        dur_base = float(rng.normal(0.85 if is_pd else 0.76, 0.07))
        speed_proxy = float(np.clip((0.90 - dur_base) / 0.25, -0.5, 1.2))
        cadence = float(1.0 / max(0.45, dur_base * 0.68))

        # Static unloaded electronic offset per plate (small realistic drift ~0.002 BW)
        dc_l = float(rng.normal(0.0, 0.0025))
        dc_r = float(rng.normal(0.0, 0.0025))

        # Build dual-plate continuous time series with 14 clean candidate steps + partial HC edge strikes
        n_total = 3600
        plate_l = np.zeros((n_total, 3), dtype=float)
        plate_r = np.zeros((n_total, 3), dtype=float)
        plate_l[:, 0] = dc_l * bw + rng.normal(0.0, 0.3, size=n_total)
        plate_r[:, 0] = dc_r * bw + rng.normal(0.0, 0.3, size=n_total)
        plate_l[:, 2] = rng.normal(0.0, 0.5, size=n_total)
        plate_r[:, 2] = rng.normal(0.0, 0.5, size=n_total)

        raw_mid_vals = []
        cursor = 40
        for s_i in range(16):
            side_is_left = (s_i % 2 == 0)
            direction = 1.0 if ((s_i // 2) % 2 == 0) else -1.0
            # Inject partial edge contacts predominantly in faster HC (25% vs 0%)
            is_partial = (not is_pd) and (s_i >= 12)
            dur_s = float(np.clip(dur_base + rng.normal(0.0, 0.03), 0.48, 1.15))
            n_samp = int(round(dur_s * cfg.fs_hz))
            if cursor + n_samp + 30 >= n_total:
                break
            wave_bw = _synth_step_waveforms(n_samp, bool(is_pd), direction, speed_proxy, rng, partial_contact=is_partial)
            raw_mid_vals.append(float(np.mean(wave_bw[int(0.2 * n_samp) : int(0.8 * n_samp), 2])))

            target = plate_l if side_is_left else plate_r
            target[cursor : cursor + n_samp, 0] += wave_bw[:, 0] * bw
            target[cursor : cursor + n_samp, 1] += wave_bw[:, 1] * bw
            target[cursor : cursor + n_samp, 2] += wave_bw[:, 2] * bw
            cursor += n_samp + 110

        if not is_pd and len(raw_mid_vals) >= 4:
            q75, q25 = np.percentile(raw_mid_vals, [75, 25])
            raw_hc_mid_iqr.append(float(q75 - q25))

        clean_steps = segment_and_filter_steps(plate_l, plate_r, mass_kg, cfg=cfg)
        left_s = [s for s in clean_steps if s["side"] == "L"][:6]
        right_s = [s for s in clean_steps if s["side"] == "R"][:6]
        assert len(left_s) == 6 and len(right_s) == 6, f"Expected 6L+6R clean steps, got {len(left_s)}L+{len(right_s)}R"
        sel = left_s + right_s

        if not is_pd:
            clean_mids = [float(np.mean(s["fz_150_bw"][30:120])) for s in sel]
            q75, q25 = np.percentile(clean_mids, [75, 25])
            clean_hc_mid_iqr.append(float(q75 - q25))

        feat_90, bio = extract_pn_phase_pv(sel, zero_mode="unloaded")
        X_list.append(feat_90)
        bio_list.append(bio)
        yaw_steps_all.append(sel)
        rows_meta.append(
            {
                "subject_id": f"SYN_{idx:03d}",
                "is_pd": is_pd,
                "age": age,
                "sex": sex,
                "height_cm": height_cm,
                "rate_2000": rate_2000,
                "dur_s": bio["median_dur_s"],
                "cadence": cadence,
            }
        )

    X = np.vstack(X_list)
    df = pd.concat([pd.DataFrame(rows_meta), pd.DataFrame(bio_list)], axis=1)
    return X, df, yaw_steps_all, float(np.mean(raw_hc_mid_iqr)), float(np.mean(clean_hc_mid_iqr))


def main() -> None:
    print("=== PN-Phase-PV (|Fx|) Zero-Patient-Data Synthetic Verification ===")
    t0 = time.perf_counter()

    # Stage 1 & 2: Six-Rule QC + Unloaded-Baseline Extraction
    X, df, yaw_steps_all, raw_iqr, clean_iqr = generate_synthetic_cohort(n_hc=70, n_pd=30, seed=42)
    assert len(get_feature_names()) == 90 and X.shape == (100, 90)
    assert clean_iqr < raw_iqr * 0.5, f"Expected QC to remove HC dropout inflation ({raw_iqr:.4f} -> {clean_iqr:.4f})"
    print(f"[PASS] Stage 1 (Six-Rule QC): HC mid-stance Fz IQR reduced {raw_iqr:.4f} -> {clean_iqr:.4f} BW; N={len(df)} (12 steps/subj)")
    print(f"[PASS] Stage 2 (Unloaded-Baseline PN-Phase-PV): X shape={X.shape}, median |delta_unld|={df['unloaded_offset_abs_bw'].median():.5f} BW")

    # Stage 3: Strict Inner-Fold Nested CV + Axis Ablation + Normative W-Score + Yaw Audit + Deep Models
    y = df["is_pd"].to_numpy(dtype=int)
    strata = df["rate_2000"].to_numpy(dtype=int)
    cov_w = df[["age", "sex", "height_cm", "rate_2000"]].to_numpy(dtype=float)

    res_svm = fit_predict_nested_cv(X, y, model_type="rbf_svm", n_splits=5, n_repeats=2, strata=strata)
    res_lr = fit_predict_nested_cv(X, y, model_type="l2_lr", n_splits=5, n_repeats=2, strata=strata)
    res_w = fit_predict_nested_cv(X, y, model_type="l2_lr", n_splits=5, n_repeats=2, strata=strata, covariates=cov_w, use_wscore=True)
    res_no_fx = fit_predict_nested_cv(X[:, 30:90], y, model_type="rbf_svm", n_splits=5, n_repeats=2, strata=strata)

    assert res_svm["auroc"] > res_no_fx["auroc"] + 0.05, "Expected |Fx| to improve identical-classifier RBF-SVM AUROC"
    assert res_w["auroc"] > 0.80, "Expected normative W-Score LR to preserve strong discrimination"
    print(
        f"[PASS] Stage 3a (Strict Nested CV): RBF-SVM 90f AUROC={res_svm['auroc']:.3f} (ECE={res_svm['ece_5q']:.3f}, "
        f"DCA wins={res_svm['dca']['wins']}/71) vs Fz+Fy 60f={res_no_fx['auroc']:.3f} | "
        f"L2-LR={res_lr['auroc']:.3f} | W-Score LR={res_w['auroc']:.3f}"
    )

    # Yaw +5 deg perturbation check
    X_yaw = np.vstack([extract_pn_phase_pv(sel, zero_mode="unloaded", yaw_deg=5.0)[0] for sel in yaw_steps_all])
    res_yaw = fit_predict_nested_cv(X_yaw, y, model_type="rbf_svm", n_splits=5, n_repeats=1, strata=strata)
    assert res_yaw["auroc"] > 0.85
    print(f"[PASS] Stage 3b (±5 deg Horizontal Yaw Audit): RBF-SVM AUROC={res_yaw['auroc']:.3f}")

    # PyTorch GPU/CPU Deep Baselines architecture & parameter verification
    dummy = torch.randn(4, 3, 150)
    m_cnn = MultiScale1DCNN()
    m_bilstm = CNNBiLSTMAttention()
    m_mlp = FourLayerBNMLP()
    with torch.no_grad():
        assert m_cnn(dummy).shape == (4,)
        assert m_bilstm(dummy).shape == (4, 2)
        assert m_mlp(dummy).shape == (4, 2)
    mlp_params = sum(p.numel() for p in m_mlp.parameters())
    assert 1_000_000 < mlp_params < 1_200_000
    print(f"[PASS] Stage 3c (PyTorch Deep Baselines): 1D-CNN, CNN-BiLSTM-Attn, 4-Layer BN-MLP ({mlp_params:,} params) verified")

    # Stage 4: Multivariable OLS Biomechanical Audit with Independent q_OLS
    ols_cols = ["absfx_mid_iqr", "absfx_mid_med", "fz_p1_peak", "fz_p2_peak", "fz_impulse"]
    ols_df = run_multivariable_ols_audit(df, ols_cols, n_boot=400, seed=42)
    row_iqr = ols_df.loc[ols_df["feature"] == "absfx_mid_iqr"].iloc[0]
    row_fzp2 = ols_df.loc[ols_df["feature"] == "fz_p2_peak"].iloc[0]
    assert row_iqr["beta_pd_sd"] < -0.5 and row_iqr["q_ols"] < 0.05
    assert row_fzp2["q_ols"] > 0.05
    print(
        f"[PASS] Stage 4 (Multivariable OLS): mid-stance |Fx| IQR beta={row_iqr['beta_pd_sd']:.3f} SD (q_OLS={row_iqr['q_ols']:.4f}) "
        f"vs Fz_P2 beta={row_fzp2['beta_pd_sd']:.3f} SD (q_OLS={row_fzp2['q_ols']:.3f})"
    )

    elapsed = time.perf_counter() - t0
    print(f"\nALL 4 PIPELINE STAGES PASSED ZERO-PATIENT-DATA VERIFICATION ({elapsed:.2f} s).")


if __name__ == "__main__":
    main()
