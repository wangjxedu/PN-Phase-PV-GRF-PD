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
    """Discrete 3-sigma edge-padded Gaussian smoother matching formal extraction."""
    sigma_s = max(1e-6, sigma_ms / 1000.0)
    radius = round(3.0 * sigma_s * fs_hz)
    offsets = np.arange(-radius, radius + 1) / fs_hz
    kernel = np.exp(-0.5 * (offsets / sigma_s) ** 2)
    kernel /= kernel.sum()
    return np.convolve(np.pad(np.asarray(sig, dtype=float), radius, mode="edge"), kernel, mode="valid")


def _detect_contacts(
    fz_smooth: np.ndarray,
    fs_hz: float,
    threshold_n: float,
    body_mass_kg: float,
) -> List[Tuple[int, int]]:
    """Detect candidate complete contacts (start inclusive, stop exclusive) with 30 ms quiet margins."""
    edges = np.diff((fz_smooth >= threshold_n).astype(np.int8), prepend=0, append=0)
    peak_floor = max(100.0, 0.30 * body_mass_kg * G_ACCEL)
    pad = max(1, round(0.03 * fs_hz))
    return [
        (int(a), int(b))
        for a, b in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))
        if a >= pad
        and b <= len(fz_smooth) - pad
        and 0.20 <= (b - a) / fs_hz <= 2.00
        and float(np.max(fz_smooth[a:b])) >= peak_floor
        and not np.any(fz_smooth[a - pad : a] >= threshold_n)
        and not np.any(fz_smooth[b : b + pad] >= threshold_n)
    ]


def _extract_contact_window(
    plate_n: np.ndarray,
    fz_smooth: np.ndarray,
    start: int,
    stop: int,
    cfg: QCConfig,
) -> Tuple[float, float, np.ndarray]:
    """Sub-sample linear boundary interpolation and 150-point stance phase resampling (in Newtons)."""
    before = (cfg.threshold_n - fz_smooth[start - 1]) / (fz_smooth[start] - fz_smooth[start - 1])
    after = (fz_smooth[stop - 1] - cfg.threshold_n) / (fz_smooth[stop - 1] - fz_smooth[stop])
    start_val = plate_n[start - 1] + before * (plate_n[start] - plate_n[start - 1])
    stop_val = plate_n[stop - 1] + after * (plate_n[stop] - plate_n[stop - 1])
    extended = np.vstack((start_val, plate_n[start:stop], stop_val))
    grid = np.r_[start - 1 + before, np.arange(start, stop), stop - 1 + after] / cfg.fs_hz
    phase_time = np.linspace(grid[0], grid[-1], cfg.n_phase_pts)
    phase_n = np.column_stack([np.interp(phase_time, grid, extended[:, ch]) for ch in range(3)]).astype(np.float32)
    return float(grid[0]), float(grid[-1]), phase_n


def _overlap_ratio(interval: Tuple[float, float], contra_intervals: List[Tuple[float, float]]) -> float:
    s0, e0 = interval
    dur = max(1e-6, e0 - s0)
    ov = 0.0
    for s1, e1 in contra_intervals:
        inter = max(0.0, min(e0, e1) - max(s0, s1))
        ov += inter
    return ov / dur


def _stance_fingerprint(phase_n: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(phase_n, dtype=np.float32).tobytes()).hexdigest()[:16]


def evaluate_six_rule_qc(
    phase_n_150: np.ndarray,
    dur_s: float,
    body_mass_kg: float,
    overlap_ratio: float = 0.0,
    cfg: QCConfig = QCConfig(),
) -> Tuple[bool, Dict[str, float]]:
    """Evaluate Rules 2-6 on a 150-point interpolated stance waveform (shape [150, 3] in Newtons: Fx, Fy, Fz)."""
    bw = body_mass_kg * G_ACCEL
    p_bw = np.asarray(phase_n_150, dtype=float) / bw
    fy_150 = p_bw[:, 1]
    fz_150 = p_bw[:, 2]

    p1 = float(np.max(fz_150[10:70]))
    p2 = float(np.max(fz_150[80:140]))
    mid_min = float(np.min(fz_150[30:120]))

    ap_early = float(np.mean(fy_150[15:60]))
    ap_late = float(np.mean(fy_150[90:135]))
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
        "dur_s": float(dur_s),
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

    raw_l = _detect_contacts(fz_l_sm, cfg.fs_hz, cfg.threshold_n, body_mass_kg)
    raw_r = _detect_contacts(fz_r_sm, cfg.fs_hz, cfg.threshold_n, body_mass_kg)

    win_l = [(a, b, *_extract_contact_window(plate_left_n, fz_l_sm, a, b, cfg)) for a, b in raw_l]
    win_r = [(a, b, *_extract_contact_window(plate_right_n, fz_r_sm, a, b, cfg)) for a, b in raw_r]

    bounds_l = [(t_on, t_off) for _, _, t_on, t_off, _ in win_l]
    bounds_r = [(t_on, t_off) for _, _, t_on, t_off, _ in win_r]

    seen_fp = set()
    clean_steps: List[Dict[str, object]] = []

    for side, plate, windows, contra_bounds in [
        ("L", plate_left_n, win_l, bounds_r),
        ("R", plate_right_n, win_r, bounds_l),
    ]:
        n_total = plate.shape[0]
        for s_idx, e_idx, t_on_s, t_off_s, phase_n in windows:
            dur_s = t_off_s - t_on_s
            ov = _overlap_ratio((t_on_s, t_off_s), contra_bounds)
            passed, meta = evaluate_six_rule_qc(phase_n, dur_s, body_mass_kg, overlap_ratio=ov, cfg=cfg)
            if not passed:
                continue

            fp = _stance_fingerprint(phase_n)
            if fp in seen_fp:
                continue
            seen_fp.add(fp)

            # Quiet unloaded margins outside [s_idx, e_idx) (up to 6 samples per side)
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

            phase_bw = phase_n.astype(float) / bw
            clean_steps.append(
                {
                    "side": side,
                    "start_sample": s_idx,
                    "stop_sample": e_idx,
                    "t_on_s": t_on_s,
                    "t_off_s": t_off_s,
                    "dur_s": dur_s,
                    "fx_150_bw": phase_bw[:, 0],
                    "fy_150_bw": phase_bw[:, 1],
                    "fz_150_bw": phase_bw[:, 2],
                    "margin_fx_bw": margin_fx_bw,
                    "margin_fz_n": margin_fz_n,
                    "ap_sign": meta["ap_sign"],
                    "phase_fp": fp,
                    "qc_metrics": meta,
                }
            )
    return clean_steps
