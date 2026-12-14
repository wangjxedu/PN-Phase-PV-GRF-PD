"""Unloaded-Baseline Normalization & PN-Phase-PV (|Fx|) Representation (Eqs. 1-4).

Implements:
  - True quiet unloaded-margin baseline estimation (pre/post-contact outside 20 N window)
  - Bidirectional AP progression alignment (Eq. 2)
  - Polarity-invariant mediolateral magnitude |Fx - delta_unld| (Eq. 3)
  - Per-plate 15-bin phase-normalized Median & IQR averaged equally across L/R plates -> 90-feature vector (Eq. 4)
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
    """Estimate per-plate static ML electronic baseline via two-level median (step margin median -> per-plate median)."""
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


def estimate_clean_cadence(steps: List[Dict[str, object]]) -> float:
    """Estimate inter-plate step cadence (steps/min) strictly from selected clean steps within each trial."""
    by_trial: Dict[str, List[Dict[str, object]]] = {}
    for st in steps:
        tid = str(st.get("trial_id", "default"))
        by_trial.setdefault(tid, []).append(st)
    gaps: List[float] = []
    for t_steps in by_trial.values():
        ordered = sorted(t_steps, key=lambda x: float(x["t_on_s"]))
        for i in range(len(ordered) - 1):
            if ordered[i]["side"] != ordered[i + 1]["side"]:
                dt = float(ordered[i + 1]["t_on_s"]) - float(ordered[i]["t_on_s"])
                if 0.25 <= dt <= 1.00:
                    gaps.append(dt)
    return float(60.0 / np.median(gaps)) if len(gaps) >= 2 else float("nan")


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

    side_bins: Dict[str, Dict[str, List[np.ndarray]]] = {
        "L": {"fx": [], "fy": [], "fz": []},
        "R": {"fx": [], "fy": [], "fz": []},
    }
    side_scalars: Dict[str, Dict[str, List[float]]] = {
        "L": {"dur": [], "fz_p1": [], "fz_p2": [], "fz_imp": [], "fy_brk": [], "fy_prp": []},
        "R": {"dur": [], "fz_p1": [], "fz_p2": [], "fz_imp": [], "fy_brk": [], "fy_prp": []},
    }

    for st in steps:
        side = str(st["side"])
        if side not in side_bins:
            raise ValueError(f"Unsupported step side '{side}'; expected 'L' or 'R'.")

        fx = np.asarray(st["fx_150_bw"], dtype=float) - offsets[side]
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
        side_bins[side]["fx"].append(abs_fx.reshape(n_bins, -1).mean(axis=1))
        side_bins[side]["fy"].append(fy_aligned.reshape(n_bins, -1).mean(axis=1))
        side_bins[side]["fz"].append(fz.reshape(n_bins, -1).mean(axis=1))

        # Classical scalars for OLS biomechanical audit
        dur_s = float(st["dur_s"])
        side_scalars[side]["dur"].append(dur_s)
        side_scalars[side]["fz_p1"].append(float(np.max(fz[:68])))
        side_scalars[side]["fz_p2"].append(float(np.max(fz[82:])))
        side_scalars[side]["fz_imp"].append(float(np.trapz(fz, dx=1.0 / max(1, len(fz) - 1)) * dur_s))
        side_scalars[side]["fy_brk"].append(float(np.min(fy_aligned[:75])))
        side_scalars[side]["fy_prp"].append(float(np.max(fy_aligned[75:])))

    active_sides = [s for s in ("L", "R") if len(side_bins[s]["fx"]) > 0]

    def _per_foot_med_iqr(axis_key: str) -> Tuple[np.ndarray, np.ndarray]:
        meds, iqrs = [], []
        for s in active_sides:
            mat = np.vstack(side_bins[s][axis_key])  # [K_s, 15]
            meds.append(np.median(mat, axis=0))
            q75, q25 = np.percentile(mat, [75, 25], axis=0)
            iqrs.append(q75 - q25)
        return np.mean(meds, axis=0), np.mean(iqrs, axis=0)

    def _per_foot_scalar_med(sc_key: str) -> float:
        return float(np.mean([np.median(side_scalars[s][sc_key]) for s in active_sides]))

    fx_med, fx_iqr = _per_foot_med_iqr("fx")
    fy_med, fy_iqr = _per_foot_med_iqr("fy")
    fz_med, fz_iqr = _per_foot_med_iqr("fz")

    # Eq. 4: 90-feature vector (per-plate Median & IQR averaged equally across L/R plate channels)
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
        "fy_braking_early": float(np.mean(fy_med[1:3])),
        "fy_propulsion_late": float(np.mean(fy_med[12:14])),
        "fz_p1_peak": _per_foot_scalar_med("fz_p1"),
        "fz_p2_peak": _per_foot_scalar_med("fz_p2"),
        "fz_impulse": _per_foot_scalar_med("fz_imp"),
        "median_dur_s": _per_foot_scalar_med("dur"),
        "unloaded_offset_abs_bw": float(np.mean([abs(offsets[s]) for s in active_sides])),
    }
    return feat_90, biomech
