# Reproduction Scripts Guide

## Expected Institutional Archive Format

To run `run_benchmark_template.py` on an institutional dual force-plate archive (no patient files are shipped in this repository):

```text
<DATA_ROOT>/
├── cohort_metadata.csv          # Columns: subject_id, is_pd, body_mass_kg, age, sex, height_cm, rate_2000, cadence
└── trials/
    ├── <subject_id>_trial01.npz # Keys: plate_left [N, 3] (N), plate_right [N, 3] (N), fs_hz (100.0 after anti-alias resampling)
    └── ...
```

## Example Usage

```bash
python scripts/run_benchmark_template.py --data-root /path/to/deidentified_grf_archive --out-dir ./outputs
```

The script applies:
1. Deterministic six-rule full-stance QC (`src/qc_rules.py`)
2. Quiet unloaded-margin zeroing & 90-feature `PN-Phase-PV (|Fx|)` extraction (`src/pn_phase_pv.py`)
3. Strict inner-fold $5\times 5$ repeated nested CV across `RBF-SVM`, `L2-LR`, `RF`, `W-Score LR`, and identical-classifier $F_z + F_y$ ablation (`src/nested_cv.py`)
4. Multivariable OLS biomechanical audit with independent $q_{\mathrm{MW}}$ and $q_{\mathrm{OLS}}$ BH-FDR (`src/biomechanics_ols.py`)
