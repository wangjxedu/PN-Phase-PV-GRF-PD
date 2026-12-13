"""Unloaded-Baseline Normalization & PN-Phase-PV (|Fx|) Representation (Eqs. 1-4).

Implements:
  - True quiet unloaded-margin baseline estimation (pre/post-contact outside 20 N window)
  - Bidirectional AP progression alignment (Eq. 2)
  - Polarity-invariant mediolateral magnitude |Fx - delta_unld| (Eq. 3)
  - 15-bin phase-normalized Median & IQR aggregation -> 90-feature vector (Eq. 4)
  - Horizontal-plane yaw rotation helper (±5 deg / ±10 deg)
  - Classical vertical/AP/ML scalar extraction for multivariable OLS & baseline benchmarks
"""
from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np


def get_feature_names(n_bins: int = 15) -> List[str]:
    names: List[str] = []
    for axis in ("absFx", "Fy", "Fz"):
        for stat in ("med", "iqr"):
            for b in range(n_bins):
                names.append(f"{axis}_{stat}_bin{b:02d}")
    return names


def rotate_horizontal_xy(fx: np.ndarray, fy: np.ndarray, angle_deg: float) -> Tuple[np.ndarray, np.ndarray]:
    """Rotate horizontal force components (Fx, Fy) in-plane by angle_deg."""
    rad = np.deg2rad(angle_deg)
    c, s = np.cos(rad), np.sin(rad)
    fx_rot = c * fx - s * fy
    fy_rot = s * fx + c * fy
    return fx_rot, fy_rot


def estimate_unloaded_fx_offset(
    steps: List[Dict[str, object]],
    strict_quiet_fz_n: Optional[float] = None,
) -> Dict[str, float]:
    """Estimate per-foot static ML electronic baseline via two-level median (step margin median -> per-foot median)."""
    offsets: Dict[str, float] = {}
    for side in ("L", "R"):
        step_medians: List[float] = []
        for st in steps:
            if st["side"] != side:
                continue
            m_fx = np.asarray(st["margin_fx_bw"], dtype=float)
            m_fz = np.asarray(st["margin_fz_n"], dtype=float)
            if strict_quiet_fz_n is not None:
                mask = np.abs(m_fz) <= strict_quiet_fz_n
                if np.any(mask):
                    step_medians.append(float(np.median(m_fx[mask])))
            elif len(m_fx) > 0:
                step_medians.append(float(np.median(m_fx)))
        offsets[side] = float(np.median(step_medians)) if step_medians else 0.0
    return offsets


def extract_pn_phase_pv(
    steps: List[Dict[str, object]],
    n_bins: int = 15,
    zero_mode: str = "unloaded",
    yaw_deg: float = 0.0,
    strict_quiet_fz_n: Optional[float] = None,
) -> Tuple[np.ndarray, Dict[str, float]]:
    """Compute 90-feature PN-Phase-PV (|Fx|) vector and summary biomechanical scalars for one subject.

    Parameters
    ----------
    steps : list of clean full-stance step dicts from `segment_and_filter_steps`
    n_bins : number of equal stance-phase bins (default 15 -> 6.7% stance each)
    zero_mode : 'unloaded' (default paper method) or 'none' (delta=0 audit)
    yaw_deg : optional horizontal-plane yaw rotation in degrees (default 0.0)
    """
    if len(steps) == 0:
        raise ValueError("Cannot extract PN-Phase-PV features from empty step list.")

    offsets = (
        estimate_unloaded_fx_offset(steps, strict_quiet_fz_n=strict_quiet_fz_n)
        if zero_mode == "unloaded"
        else {"L": 0.0, "R": 0.0}
    )

    absfx_bins, fy_bins, fz_bins = [], [], []
    fz_p1_list, fz_p2_list, fz_imp_list = [], [], []
    fy_brk_list, fy_prp_list, dur_list = [], [], []

    for st in steps:
        fx = np.asarray(st["fx_150_bw"], dtype=float) - offsets[str(st["side"])]
        fy = np.asarray(st["fy_150_bw"], dtype=float)
        fz = np.asarray(st["fz_150_bw"], dtype=float)

        if abs(yaw_deg) > 1e-9:
            fx, fy = rotate_horizontal_xy(fx, fy, yaw_deg)

        # Eq. 2: AP progression alignment
        d_sign = 1.0 if (np.mean(fy[90:135]) - np.mean(fy[15:60])) >= 0.0 else -1.0
        fy_aligned = d_sign * fy

        # Eq. 3: polarity-invariant mediolateral magnitude
        abs_fx = np.abs(fx)

        # 15 equal phase bins (10 samples/bin for 150-point grid)
        absfx_bins.append(abs_fx.reshape(n_bins, -1).mean(axis=1))
        fy_bins.append(fy_aligned.reshape(n_bins, -1).mean(axis=1))
        fz_bins.append(fz.reshape(n_bins, -1).mean(axis=1))

        # Classical scalars for OLS biomechanical audit
        dur_s = float(st["dur_s"])
        dur_list.append(dur_s)
        fz_p1_list.append(float(np.max(fz[:68])))
        fz_p2_list.append(float(np.max(fz[82:])))
        fz_imp_list.append(float(np.mean(fz) * dur_s))
        fy_brk_list.append(float(np.min(fy_aligned[:75])))
        fy_prp_list.append(float(np.max(fy_aligned[75:])))

    A_fx = np.vstack(absfx_bins)  # [K, 15]
    A_fy = np.vstack(fy_bins)
    A_fz = np.vstack(fz_bins)

    def _med_iqr(mat: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        med = np.median(mat, axis=0)
        q75, q25 = np.percentile(mat, [75, 25], axis=0)
        return med, q75 - q25

    fx_med, fx_iqr = _med_iqr(A_fx)
    fy_med, fy_iqr = _med_iqr(A_fy)
    fz_med, fz_iqr = _med_iqr(A_fz)

    # Eq. 4: 90-feature vector
    feat_90 = np.concatenate([fx_med, fx_iqr, fy_med, fy_iqr, fz_med, fz_iqr])

    # Table V direction-order-independent biomechanical summaries (exact bin slices)
    # Early = bins 0-1 (0-13.3%), Mid = bins 3-11 (20-80%), Late = bins 13-14 (86.7-100%)
    mid_med = float(np.mean(fx_med[3:12]))
    late_med = float(np.mean(fx_med[13:15]))
    early_med = float(np.mean(fx_med[0:2]))
    end_mid_ratio = float(0.5 * (early_med + late_med) / max(1e-6, mid_med))

    biomech = {
        "absfx_mid_iqr": float(np.mean(fx_iqr[3:12])),
        "absfx_mid_med": mid_med,
        "absfx_end_mid_ratio": end_mid_ratio,
        "absfx_late_iqr": float(np.mean(fx_iqr[13:15])),
        "absfx_early_med": early_med,
        "absfx_early_iqr": float(np.mean(fx_iqr[0:2])),
        "absfx_late_med": late_med,
        "fy_braking_early": float(np.median(fy_brk_list)),
        "fy_propulsion_late": float(np.median(fy_prp_list)),
        "fz_p1_peak": float(np.median(fz_p1_list)),
        "fz_p2_peak": float(np.median(fz_p2_list)),
        "fz_impulse": float(np.median(fz_imp_list)),
        "median_dur_s": float(np.median(dur_list)),
        "unloaded_offset_abs_bw": float(np.mean([abs(offsets["L"]), abs(offsets["R"])])),
    }
    return feat_90, biomech
