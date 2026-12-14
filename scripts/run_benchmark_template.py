"""Modular reproduction template for institutional dual force-plate 3D GRF archives."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.qc_rules import QCConfig, segment_and_filter_steps
from src.pn_phase_pv import estimate_clean_cadence, extract_pn_phase_pv, get_feature_names
from src.nested_cv import fit_predict_nested_cv
from src.biomechanics_ols import run_multivariable_ols_audit


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PN-Phase-PV (|Fx|) benchmark on an institutional GRF archive.")
    parser.add_argument("--data-root", type=Path, required=True, help="Directory with cohort_metadata.csv and trials/*.npz")
    parser.add_argument("--out-dir", type=Path, default=Path("./outputs"))
    parser.add_argument("--min-steps-per-side", type=int, default=6, help="Primary cohort uses 6L + 6R = 12 clean steps")
    args = parser.parse_args()

    meta_df = pd.read_csv(args.data_root / "cohort_metadata.csv")
    cfg = QCConfig()

    X_rows, bio_rows, valid_meta = [], [], []
    for _, row in meta_df.iterrows():
        sid = str(row["subject_id"])
        mass_kg = float(row["body_mass_kg"])
        trial_files = sorted((args.data_root / "trials").glob(f"{sid}_*.npz"))
        subj_steps = []
        seen_fp = set()
        for tf in trial_files:
            d = np.load(tf)
            for st in segment_and_filter_steps(d["plate_left"], d["plate_right"], mass_kg, cfg=cfg):
                fp = st.get("phase_fp")
                if fp is not None and fp in seen_fp:
                    continue
                if fp is not None:
                    seen_fp.add(fp)
                st["trial_id"] = tf.stem
                subj_steps.append(st)

        left_steps = [s for s in subj_steps if s["side"] == "L"]
        right_steps = [s for s in subj_steps if s["side"] == "R"]
        if len(left_steps) < args.min_steps_per_side or len(right_steps) < args.min_steps_per_side:
            continue

        selected = left_steps[: args.min_steps_per_side] + right_steps[: args.min_steps_per_side]
        feat_90, bio = extract_pn_phase_pv(selected, zero_mode="unloaded")
        bio["clean_cadence_spm"] = estimate_clean_cadence(selected)
        X_rows.append(feat_90)
        bio_rows.append(bio)
        valid_meta.append(row.to_dict())

    X = np.vstack(X_rows)
    df_meta = pd.DataFrame(valid_meta).reset_index(drop=True)
    df_bio = pd.DataFrame(bio_rows).reset_index(drop=True)
    df_all = pd.concat([df_meta, df_bio], axis=1)
    df_all["dur_s"] = df_all["median_dur_s"]
    df_all["cadence"] = df_all["clean_cadence_spm"]

    y = df_all["is_pd"].to_numpy(dtype=int)
    strata = df_all["rate_2000"].to_numpy(dtype=int)
    cov_w = df_all[["age", "sex", "height_cm", "rate_2000"]].to_numpy(dtype=float)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = []
    for name, cols, mtype, use_w in [
        ("PN-Phase-PV (|Fx|) + RBF-SVM (90f)", slice(0, 90), "rbf_svm", False),
        ("PN-Phase-PV (|Fx|) + L2-LR (90f)", slice(0, 90), "l2_lr", False),
        ("PN-Phase-PV (|Fx|) + RF (90f)", slice(0, 90), "rf", False),
        ("PN-Phase-PV (|Fx|) + W-Score LR (90f)", slice(0, 90), "l2_lr", True),
        ("Fz + Fy Only + RBF-SVM (60f)", slice(30, 90), "rbf_svm", False),
        ("Single-Axis |Fx| + L2-LR (30f)", slice(0, 30), "l2_lr", False),
    ]:
        out = fit_predict_nested_cv(
            X[:, cols], y, model_type=mtype, n_splits=5, n_repeats=5,
            strata=strata, covariates=cov_w if use_w else None, use_wscore=use_w,
        )
        results.append({
            "model": name, "auroc": out["auroc"], "auprc": out["auprc"],
            "log_loss": out["log_loss"], "brier": out["brier"], "ece_5q": out["ece_5q"],
            "sens_90spec": out["sens"], "spec_90spec": out["spec"],
        })

    pd.DataFrame(results).to_csv(args.out_dir / "nested_cv_summary.csv", index=False)

    ols_cols = [
        "absfx_mid_iqr", "absfx_mid_med", "absfx_end_mid_ratio", "absfx_late_iqr",
        "absfx_early_med", "absfx_early_iqr", "absfx_late_med",
        "fy_braking_early", "fy_propulsion_late", "fz_p1_peak", "fz_p2_peak", "fz_impulse",
    ]
    ols_df = run_multivariable_ols_audit(df_all, ols_cols, n_boot=2000)
    ols_df.to_csv(args.out_dir / "biomechanics_ols_audit.csv", index=False)
    print(f"Done. Retained N={len(df_all)} subjects. Saved outputs to {args.out_dir}")


if __name__ == "__main__":
    main()
