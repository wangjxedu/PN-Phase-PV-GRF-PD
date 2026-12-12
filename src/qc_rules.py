"""Deterministic Six-Rule Full-Stance Quality Control for Dual Force-Plate GRF Recordings.

Implements:
  Rule 1: Contact onset/liftoff segmentation at Fz >= 20 N (10 ms Gaussian smoothing + sub-sample linear interpolation)
  Rule 2: Physiological stance duration T_st in [0.40, 1.25] s
  Rule 3: Intact bimodal vertical loading Fz_P1 >= 0.85 BW and Fz_P2 >= 0.85 BW
  Rule 4: Continuous mid-stance support min_{u in [20%, 80%]} Fz(u) >= 0.60 BW
  Rule 5: Contralateral temporal overlap <= 0.35 of stance duration
  Rule 6: Biphasic AP braking-to-propulsion transition |mean(Fy_60-90%) - mean(Fy_10-40%)| >= 0.05 BW
          followed by stance-fingerprint deduplication.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import hashlib
import numpy as np
from scipy.ndimage import gaussian_filter1d

G_ACCEL = 9.80665


@dataclass(frozen=True)
class QCConfig:
    fs_hz: float = 100.0
    threshold_n: float = 20.0
    smooth_sigma_ms: float = 10.0
    min_dur_s: float = 0.40
    max_dur_s: float = 1.25
    min_fz_peak_bw: float = 0.85
    min_fz_mid_bw: float = 0.60
    max_overlap_ratio: float = 0.35
    min_ap_delta_bw: float = 0.05
    n_phase_pts: int = 150
    margin_inner_samples: int = 2
    margin_outer_samples: int = 8


def gaussian_smooth_1d(sig: np.ndarray, fs_hz: float = 100.0, sigma_ms: float = 10.0) -> np.ndarray:
    sigma_samples = max(1e-6, (sigma_ms / 1000.0) * fs_hz)
    return gaussian_filter1d(np.asarray(sig, dtype=float), sigma=sigma_samples, mode="nearest")


def _detect_intervals(fz_smooth: np.ndarray, threshold_n: float) -> List[Tuple[int, int, float, float]]:
    """Detect contiguous intervals where fz_smooth >= threshold_n with sub-sample boundaries."""
    above = fz_smooth >= threshold_n
    if not np.any(above):
        return []
    padded = np.concatenate([[False], above, [False]])
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    stops = np.where(diff == -1)[0] - 1

    intervals: List[Tuple[int, int, float, float]] = []
    n = len(fz_smooth)
    for s, e in zip(starts, stops):
        if e - s < 5:
            continue
        # Sub-sample linear boundary interpolation
        if s > 0 and fz_smooth[s] > fz_smooth[s - 1]:
            t_on = (s - 1) + (threshold_n - fz_smooth[s - 1]) / (fz_smooth[s] - fz_smooth[s - 1])
        else:
            t_on = float(s)
        if e + 1 < n and fz_smooth[e] > fz_smooth[e + 1]:
            t_off = e + (fz_smooth[e] - threshold_n) / (fz_smooth[e] - fz_smooth[e + 1])
        else:
            t_off = float(e)
        intervals.append((int(s), int(e), float(t_on), float(t_off)))
    return intervals


def _overlap_ratio(interval: Tuple[float, float], contra_intervals: List[Tuple[float, float]]) -> float:
    s0, e0 = interval
    dur = max(1e-6, e0 - s0)
    ov = 0.0
    for s1, e1 in contra_intervals:
        inter = max(0.0, min(e0, e1) - max(s0, s1))
        ov += inter
    return ov / dur


def _stance_fingerprint(fx: np.ndarray, fy: np.ndarray, fz: np.ndarray) -> str:
    arr = np.round(np.vstack([fx, fy, fz]), 4).astype(np.float32)
    return hashlib.sha1(arr.tobytes()).hexdigest()[:16]


def evaluate_six_rule_qc(
    grf_step_n: np.ndarray,
    body_mass_kg: float,
    overlap_ratio: float = 0.0,
    cfg: QCConfig = QCConfig(),
) -> Tuple[bool, Dict[str, float]]:
    """Evaluate Rules 2-6 on a single segmented step (shape [T, 3] in Newtons: Fx, Fy, Fz)."""
    bw = body_mass_kg * G_ACCEL
    n_samples = grf_step_n.shape[0]
    dur_s = (n_samples - 1) / cfg.fs_hz

    fx_bw = grf_step_n[:, 0] / bw
    fy_bw = grf_step_n[:, 1] / bw
    fz_bw = grf_step_n[:, 2] / bw

    # Interpolate onto uniform 150-point stance grid for phase-locked checks
    u_src = np.linspace(0.0, 1.0, n_samples)
    u_dst = np.linspace(0.0, 1.0, cfg.n_phase_pts)
    fz_150 = np.interp(u_dst, u_src, fz_bw)
    fy_150 = np.interp(u_dst, u_src, fy_bw)

    p1 = float(np.max(fz_150[: int(0.45 * cfg.n_phase_pts)]))
    p2 = float(np.max(fz_150[int(0.55 * cfg.n_phase_pts) :]))
    mid_min = float(np.min(fz_150[int(0.20 * cfg.n_phase_pts) : int(0.80 * cfg.n_phase_pts)]))

    ap_early = float(np.mean(fy_150[int(0.10 * cfg.n_phase_pts) : int(0.40 * cfg.n_phase_pts)]))
    ap_late = float(np.mean(fy_150[int(0.60 * cfg.n_phase_pts) : int(0.90 * cfg.n_phase_pts)]))
    ap_delta = abs(ap_late - ap_early)

    passed = (
        (cfg.min_dur_s <= dur_s <= cfg.max_dur_s)
        and (p1 >= cfg.min_fz_peak_bw)
        and (p2 >= cfg.min_fz_peak_bw)
        and (mid_min >= cfg.min_fz_mid_bw)
        and (overlap_ratio <= cfg.max_overlap_ratio)
        and (ap_delta >= cfg.min_ap_delta_bw)
    )
    metrics = {
        "dur_s": dur_s,
        "fz_p1_bw": p1,
        "fz_p2_bw": p2,
        "fz_mid_min_bw": mid_min,
        "overlap_ratio": float(overlap_ratio),
        "ap_delta_bw": ap_delta,
        "ap_sign": 1.0 if (ap_late - ap_early) >= 0.0 else -1.0,
    }
    return passed, metrics


def segment_and_filter_steps(
    plate_left_n: np.ndarray,
    plate_right_n: np.ndarray,
    body_mass_kg: float,
    cfg: QCConfig = QCConfig(),
) -> List[Dict[str, object]]:
    """Segment dual force-plate trials (shape [N, 3] each) and retain clean deduplicated full-stance steps."""
    bw = body_mass_kg * G_ACCEL
    fz_l_sm = gaussian_smooth_1d(plate_left_n[:, 2], cfg.fs_hz, cfg.smooth_sigma_ms)
    fz_r_sm = gaussian_smooth_1d(plate_right_n[:, 2], cfg.fs_hz, cfg.smooth_sigma_ms)

    int_l = _detect_intervals(fz_l_sm, cfg.threshold_n)
    int_r = _detect_intervals(fz_r_sm, cfg.threshold_n)

    bounds_l = [(x[2], x[3]) for x in int_l]
    bounds_r = [(x[2], x[3]) for x in int_r]

    seen_fp = set()
    clean_steps: List[Dict[str, object]] = []

    for side, plate, intervals, contra_bounds in [
        ("L", plate_left_n, int_l, bounds_r),
        ("R", plate_right_n, int_r, bounds_l),
    ]:
        n_total = plate.shape[0]
        for s_idx, e_idx, t_on, t_off in intervals:
            ov = _overlap_ratio((t_on, t_off), contra_bounds)
            step_n = plate[s_idx : e_idx + 1]
            passed, meta = evaluate_six_rule_qc(step_n, body_mass_kg, overlap_ratio=ov, cfg=cfg)
            if not passed:
                continue

            # Extract quiet unloaded margins outside the contact window (6 samples/side: [t_on-8, t_on-2) and [t_off+2, t_off+8))
            pre_a = max(0, s_idx - cfg.margin_outer_samples)
            pre_b = max(0, s_idx - cfg.margin_inner_samples)
            post_a = min(n_total, e_idx + cfg.margin_inner_samples)
            post_b = min(n_total, e_idx + cfg.margin_outer_samples)
            margin_fx_bw = np.concatenate([
                plate[pre_a:pre_b, 0] / bw,
                plate[post_a:post_b, 0] / bw,
            ])
            margin_fz_n = np.concatenate([
                plate[pre_a:pre_b, 2],
                plate[post_a:post_b, 2],
            ])

            # Sub-sample interpolated stance grid (150 points)
            t_grid = np.linspace(t_on, t_off, cfg.n_phase_pts)
            idx_src = np.arange(n_total, dtype=float)
            fx_150 = np.interp(t_grid, idx_src, plate[:, 0] / bw)
            fy_150 = np.interp(t_grid, idx_src, plate[:, 1] / bw)
            fz_150 = np.interp(t_grid, idx_src, plate[:, 2] / bw)

            fp = _stance_fingerprint(fx_150, fy_150, fz_150)
            if fp in seen_fp:
                continue
            seen_fp.add(fp)

            clean_steps.append(
                {
                    "side": side,
                    "t_on_s": t_on / cfg.fs_hz,
                    "t_off_s": t_off / cfg.fs_hz,
                    "dur_s": (t_off - t_on) / cfg.fs_hz,
                    "fx_150_bw": fx_150,
                    "fy_150_bw": fy_150,
                    "fz_150_bw": fz_150,
                    "margin_fx_bw": margin_fx_bw,
                    "margin_fz_n": margin_fz_n,
                    "ap_sign": meta["ap_sign"],
                    "qc_metrics": meta,
                }
            )
    return clean_steps
