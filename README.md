# Physics-Anchored Quality Control & Unloaded-Baseline Three-Axis GRF Modeling (`PN-Phase-PV (|Fx|)`)

Official modular Python implementation for:

> **Physics-Anchored Quality Control and Unloaded-Baseline Three-Axis Ground Reaction Force Modeling Reveal Incremental Mediolateral Discrimination in Parkinson's Disease**  
> Jinxuan Wang\*, Hua Huo, Ganqin Du, Wei Si, Chen Zhang  
> *School of Artificial Intelligence, Luoyang Institute of Science and Technology; School of Information Engineering & First Affiliated Hospital, Henan University of Science and Technology.*

---

## Overview

This repository provides the complete, privacy-preserving algorithmic pipeline for single-step three-dimensional ground reaction force (3D GRF) gait analysis in Parkinson's disease (PD):

1. **Deterministic Six-Rule Full-Stance Quality Control (`src/qc_rules.py`)**: Enforces 20 N smoothed/sub-sample-interpolated contact segmentation, physiological stance duration ($0.40\text{--}1.25\text{ s}$), bimodal vertical loading ($F_{z,\mathrm{P1}}, F_{z,\mathrm{P2}} \ge 0.85\text{ BW}$), continuous mid-stance support ($\min_{u\in[20\%,80\%]} F_z(u) \ge 0.60\text{ BW}$), contralateral temporal overlap $\le 0.35$, biphasic anteroposterior (AP) braking-to-propulsion transition ($\ge 0.05\text{ BW}$), and stance-fingerprint deduplication.
2. **Unloaded-Baseline Phase-Normalized Representation (`src/pn_phase_pv.py`)**: Implements body-weight scaling ($F/mg$), bidirectional shuttle-walking AP progression alignment, static electronic zero-offset estimation strictly from quiet unloaded margins (up to six available samples on either side: `[t_on-8, t_on-2)` and `[t_off+2, t_off+8)`), polarity-invariant mediolateral magnitude ($|F_x - \delta^{\mathrm{unld}}|$), 150-point stance-phase interpolation, per-plate 15-bin Median/IQR aggregation averaged equally across left-plate and right-plate channels (`PN-Phase-PV (|Fx|)`, 90 features), axis ablations, and horizontal-plane yaw perturbation tests ($\pm 5^\circ / \pm 10^\circ$).
3. **Strict Inner-Fold Nested CV, Normative W-Scores & Clinical Auditing (`src/nested_cv.py`)**: Runs subject-level stratified $5\times 5$ repeated nested CV (plus 50 independent random splits without repeat-averaging) with strictly in-fold imputation, standardization, healthy-control normative Ridge W-Scores ($\alpha=10.0$), inner 3-fold log-loss hyperparameter tuning (`L2-LR`, `RBF-SVM` with Platt scaling, `RF`, `LightGBM`), fold-specific 90%/80%-specificity majority-vote operating points, five-quantile ECE, Brier score, and decision curve analysis (DCA).
4. **Multivariable Biomechanical OLS Audit (`src/biomechanics_ols.py`) & GPU Deep Baselines (`src/deep_baselines.py`)**: Computes covariate-adjusted OLS effect sizes ($\beta_{\mathrm{PD}}$ in SD units with 2,000-draw bootstrap CIs and separate BH-FDR $q_{\mathrm{MW}}$ vs. $q_{\mathrm{OLS}}$) alongside PyTorch implementations of Multi-Scale 1D-CNN, CNN-BiLSTM-Attention, and 4-Layer BN-MLP.

---

## Quickstart (Zero-Patient-Data Synthetic Verification)

Verify all four computational stages end-to-end on synthetic dual-plate 3D GRF shuttle-walking trials without any clinical data:

```bash
pip install -r requirements.txt
python verify_synthetic_pipeline.py
```

The smoke test verifies:
- Deterministic six-rule full-stance QC removing partial-contact vertical force artifacts
- Quiet unloaded-margin baseline estimation, AP progression alignment, and 90-feature `PN-Phase-PV (|Fx|)` extraction
- Strict inner-fold nested CV comparing `PN-Phase-PV (|Fx|)` against identical-classifier $F_z+F_y$ (no $|F_x|$), HC-normative W-Scores, fold-calibrated operating points, $\pm 5^\circ$ yaw perturbation, and PyTorch deep baseline parameter/forward checks
- Multivariable OLS with independent $q_{\mathrm{OLS}}$ BH-FDR recovering mid-stance $|F_x|$ variability contraction alongside null vertical scalars

---

## Repository Structure

```text
.
├── verify_synthetic_pipeline.py       # End-to-end synthetic verification (zero patient data)
├── requirements.txt                   # Python dependencies
├── LICENSE                            # MIT License
├── src/
│   ├── __init__.py
│   ├── qc_rules.py                    # Six-rule full-stance QC & sub-sample segmentation
│   ├── pn_phase_pv.py                 # Unloaded-baseline zeroing, PN-Phase-PV (|Fx|) & yaw audit
│   ├── nested_cv.py                   # Strict inner-fold nested CV, W-Score, Platt, ECE & DCA
│   ├── biomechanics_ols.py            # Multivariable OLS with bootstrap CIs & independent q_OLS
│   └── deep_baselines.py              # Multi-Scale 1D-CNN, CNN-BiLSTM-Attention & 4-Layer BN-MLP
└── scripts/
    ├── README.md                      # Institutional archive format & reproduction guide
    └── run_benchmark_template.py      # Modular CLI template for institutional 3D GRF archives
```

---

## Data Availability & Ethics Governance

This study was approved by the Medical Ethics Committee of the First Affiliated Hospital of Henan University of Science and Technology (**Project No. 2023-03-K0029; Ref. No. 2023-469; approved June 8, 2023**) and conducted in accordance with the Declaration of Helsinki with written informed consent.

To protect patient privacy, **no raw clinical force-plate recordings, subject-level waveforms, or clinical registry tables are included in this repository**. Qualified academic researchers may submit controlled-access requests to the corresponding author (`wangjxedu@163.com`), subject to institutional data-custodian and Ethics Committee approval (No. 2023-03-K0029) and a formal data-use agreement.

---

## License

Released under the [MIT License](LICENSE).
