#!/usr/bin/env python3
"""
Backfill ch19 (opticalSubFootRopeEnergy) into training/dataset/poses/*.tsv
from raw MP4 videos with 1:1 parity to Jumpvex Rust/Android optical DSP.

Reference implementations mirrored 1:1:
- app/src/main/rust/src/lib.rs (evaluate_optical_roi_radon_3frame)
- app/src/main/java/com/jumpropeai/ai/OpticalRopeTracker.kt (sub-foot & overhead ROI)

Usage (Google Colab with Drive mounted):
    python3 training/vm_pipeline/backfill_ch19_optical.py \
        --mp4-dir "/content/drive/MyDrive/Jumpvex" \
        --poses-dir training/dataset/poses

Zero-leakage baseline/post-backfill AUROC audit (Pure Freestyle training only):
    python3 training/vm_pipeline/backfill_ch19_optical.py --audit-auroc
"""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import shutil
from typing import Iterable, Mapping, Optional, Sequence
import zipfile

import numpy as np

try:
    import jumpvex_core as _jumpvex_core  # type: ignore[import-not-found]
except Exception:
    _jumpvex_core = None

# ---------------------------------------------------------------------------
# Exact Rust (lib.rs) and Android (OpticalRopeTracker.kt) parity constants
# ---------------------------------------------------------------------------
ROI_W = 80
ROI_H = 24
ARC_W = 64
ARC_H = 20

OPTICAL_ROI_MAX_W = 120
OPTICAL_ROI_MAX_H = 60
OPTICAL_FLICKER_HISTORY = 8

RADON_SLOPES: tuple[int, ...] = (-2, -1, 0, 1, 2)
RADON_SLOPE_DIVISOR = 8

STATIC_EDGE_THRESHOLD = 28
STATIC_MASK_ATTENUATION = 0.25
STATIC_MASK_CALIB_WINDOW_MS = 1000

RADON_TOP2_PRIMARY_WEIGHT = 0.65
RADON_TOP2_SECONDARY_WEIGHT = 0.35
RADON_MEAN_SUBTRACT_WEIGHT = 0.38
BROAD_BAND_ROW_RATIO_THRESH = 0.45
BROAD_BAND_ATTENUATION = 0.15

AC_SIGN_FLIP_PRODUCT_THRESH = -16.0
AC_OSCILLATION_MIN_FLIPS = 3
FLICKER_SUPPRESS_OSCILLATION_STREAK_THRESH = 12.0
FLICKER_SUPPRESS_GLOBAL_DELTA_THRESH = 10.0
FLICKER_SUPPRESS_GLOBAL_STREAK_THRESH = 6.0

MIN_VALID_LUMA = 22.0
MAX_VALID_LUMA = 242.0
MIN_VALID_EDGE_CONTRAST = 2.5
MIN_WHIP_STREAK_ENERGY = 13.5

# Matches extract_poses.py:515 and OpticalRopeTracker.kt:55
CH19_SCALE_DIVISOR = 10.0
CH19_CLIP_MAX = 6.0
AUROC_GATE_THRESHOLD = 0.75

TRACKED_LANDMARKS: tuple[str, ...] = (
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_HIP",
    "RIGHT_HIP",
    "NOSE",
)


@dataclass
class FlickerHistoryState:
    """Ring buffer mirroring lib.rs OPTICAL_FLICKER_HISTORY state."""

    luma_delta_hist: np.ndarray = field(
        default_factory=lambda: np.zeros(OPTICAL_FLICKER_HISTORY, dtype=np.float32)
    )
    hist_head: int = 0
    hist_count: int = 0

    def reset(self) -> None:
        self.luma_delta_hist.fill(0.0)
        self.hist_head = 0
        self.hist_count = 0


@dataclass(frozen=True)
class RadonRopeResult:
    """Output mirroring OpticalRoiRadonResult in lib.rs + OpticalRopeTracker uncertainty gate."""

    streak_energy: float = 0.0
    raw_diff_energy: float = 0.0
    mean_luma: float = 0.0
    edge_contrast: float = 0.0
    flicker_ratio: float = 0.0
    is_flicker_suppressed: bool = False
    is_broad_band: bool = False
    best_slope: int = 0
    is_optical_uncertain: bool = True


def flush_denormal(x: float) -> float:
    """Anti-denormal guard mirroring lib.rs::flush_denormal."""
    if not math.isfinite(x) or abs(x) < 1e-12:
        return 0.0
    return float(x)


def rust_round_i32(val: float) -> int:
    """Round half-away-from-zero to match Rust f32::round() as i32."""
    if not math.isfinite(val):
        return 0
    return int(math.copysign(math.floor(abs(val) + 0.5), val))


def _to_luma_int32(roi: np.ndarray) -> np.ndarray:
    arr = np.asarray(roi)
    if arr.ndim != 2:
        raise ValueError(f"Expected 2D ROI array, got shape {arr.shape}")
    if arr.dtype == np.uint8:
        return arr.astype(np.int32, copy=False)
    return np.clip(np.rint(arr.astype(np.float32)), 0.0, 255.0).astype(np.int32)


def median_row_signed_delta(cur_i32: np.ndarray, ref_i32: np.ndarray) -> int:
    """Mirror lib.rs::median_row_signed_delta exactly."""
    row_means = np.mean((cur_i32 - ref_i32).astype(np.float32), axis=1, dtype=np.float32)
    sorted_means = np.sort(row_means)
    h = sorted_means.shape[0]
    mid = h // 2
    if (h & 1) == 1:
        med = float(sorted_means[mid])
    else:
        med = 0.5 * (float(sorted_means[mid - 1]) + float(sorted_means[mid]))
    return rust_round_i32(med)


def compute_radon_rope_energy(
    cur_roi: np.ndarray,
    prev_roi: np.ndarray,
    prev2_roi: Optional[np.ndarray] = None,
    static_mask: Optional[np.ndarray] = None,
    flicker_delta: Optional[float] = None,
    *,
    learn_static_mask: bool = False,
    use_3frame: bool = True,
    flicker_state: Optional[FlickerHistoryState] = None,
    dt_ms: float = 33.333,
) -> RadonRopeResult:
    """
    Pure-NumPy 1:1 implementation of lib.rs::evaluate_optical_roi_radon_3frame.

    Features matched 1:1:
    - 1-second static floor grout calibration mask (dx + dy >= 28 with 4-neighbor dilation,
      0.25x attenuation on masked pixels).
    - Median row signed delta subtraction + 8-frame AC flicker sign-flip guard.
    - 3-frame temporal min-diff: min(|cur - prev - med1|, |cur - prev2 - med2|) killing
      departure ghosts with zero latency.
    - 5-slope Radon slant-stack (slopes in {-2, -1, 0, +1, +2}, divisor = 8, Rust truncating
      integer division) with top-2 weighted contrast (0.65 * peak + 0.35 * second - 0.38 * mean).
    - Thin-cable broad_band concentration gate: attenuates blobs spanning >45% of valid rows
      by 0.15x while passing thin 1-4 row horizontal/angled cables unattenuated.
    """
    cur = _to_luma_int32(cur_roi)
    prev = _to_luma_int32(prev_roi)
    h, w = cur.shape
    if (
        w == 0
        or h == 0
        or w > OPTICAL_ROI_MAX_W
        or h > OPTICAL_ROI_MAX_H
        or prev.shape != (h, w)
    ):
        return RadonRopeResult()

    eff_3frame = bool(use_3frame and prev2_roi is not None)
    prev2: Optional[np.ndarray] = None
    if eff_3frame:
        prev2 = _to_luma_int32(prev2_roi)  # type: ignore[arg-type]
        if prev2.shape != (h, w):
            return RadonRopeResult()

    if static_mask is not None and static_mask.shape != (h, w):
        return RadonRopeResult()

    # Fast single-source Rust PyO3 path (lib.rs::evaluate_optical_roi_radon_3frame)
    if (
        flicker_delta is None
        and _jumpvex_core is not None
        and hasattr(_jumpvex_core, "py_evaluate_optical_roi_radon_3frame")
    ):
        cur_u8 = np.clip(cur, 0, 255).astype(np.uint8, copy=False).ravel().tolist()
        prev_u8 = np.clip(prev, 0, 255).astype(np.uint8, copy=False).ravel().tolist()
        prev2_u8 = (
            np.clip(prev2, 0, 255).astype(np.uint8, copy=False).ravel().tolist()
            if (eff_3frame and prev2 is not None)
            else []
        )
        mask_u8 = (
            np.clip(static_mask, 0, 255).astype(np.uint8, copy=False).ravel().tolist()
            if static_mask is not None
            else [0] * (h * w)
        )
        hist_in = flicker_state.luma_delta_hist.astype(np.float32).tolist() if flicker_state is not None else None
        head_in = int(flicker_state.hist_head) if flicker_state is not None else 0
        count_in = int(flicker_state.hist_count) if flicker_state is not None else 0
        (
            streak_energy,
            raw_diff_energy,
            mean_luma_clean,
            edge_contrast,
            flicker_ratio,
            is_flicker_suppressed,
            broad_band,
            best_slope,
            mask_out,
            hist_out,
            head_out,
            count_out,
        ) = _jumpvex_core.py_evaluate_optical_roi_radon_3frame(
            cur_u8,
            prev_u8,
            prev2_u8,
            mask_u8,
            int(w),
            int(h),
            bool(learn_static_mask),
            bool(eff_3frame),
            hist_in,
            head_in,
            count_in,
            float(dt_ms),
        )
        if static_mask is not None and learn_static_mask:
            static_mask[:, :] = np.asarray(mask_out, dtype=np.uint8).reshape((h, w))
        if flicker_state is not None:
            flicker_state.luma_delta_hist[:] = np.asarray(hist_out, dtype=np.float32)[:OPTICAL_FLICKER_HISTORY]
            flicker_state.hist_head = int(head_out)
            flicker_state.hist_count = int(count_out)
        is_optical_uncertain = (
            not math.isfinite(mean_luma_clean)
            or not math.isfinite(edge_contrast)
            or mean_luma_clean < MIN_VALID_LUMA
            or mean_luma_clean > MAX_VALID_LUMA
            or edge_contrast < MIN_VALID_EDGE_CONTRAST
        )
        return RadonRopeResult(
            streak_energy=float(streak_energy),
            raw_diff_energy=float(raw_diff_energy),
            mean_luma=float(mean_luma_clean),
            edge_contrast=float(edge_contrast),
            flicker_ratio=float(flicker_ratio),
            is_flicker_suppressed=bool(is_flicker_suppressed),
            is_broad_band=bool(broad_band),
            best_slope=int(best_slope),
            is_optical_uncertain=bool(is_optical_uncertain),
        )

    # 1. Mean luma, edge contrast, and optional 4-neighbor static floor grout learning
    curr_mean = float(np.mean(cur, dtype=np.float64))
    prev_mean = float(np.mean(prev, dtype=np.float64))

    dx = np.zeros((h, w), dtype=np.int32)
    dy = np.zeros((h, w), dtype=np.int32)
    if w > 1:
        dx[:, 1:] = np.abs(cur[:, 1:] - cur[:, :-1])
    if h > 1:
        dy[1:, :] = np.abs(cur[1:, :] - cur[:-1, :])
    edge = dx + dy

    if w > 1 and h > 1:
        edge_sum = float(np.sum(edge[1:, 1:], dtype=np.float64))
        edge_denom = float((w - 1) * (h - 1))
    else:
        edge_sum = 0.0
        edge_denom = float(w * h)
    edge_contrast = flush_denormal(edge_sum / edge_denom)

    if learn_static_mask and static_mask is not None:
        if static_mask.dtype == np.bool_:
            strong_bool = edge >= STATIC_EDGE_THRESHOLD
            static_mask |= strong_bool
            if w > 1:
                static_mask[:, :-1] |= strong_bool[:, 1:]
                static_mask[:, 1:] |= strong_bool[:, :-1]
            if h > 1:
                static_mask[:-1, :] |= strong_bool[1:, :]
                static_mask[1:, :] |= strong_bool[:-1, :]
        else:
            strong = np.where(
                edge >= STATIC_EDGE_THRESHOLD, np.minimum(edge, 255), 0
            ).astype(np.uint8)
            np.maximum(static_mask, strong, out=static_mask)
            if w > 1:
                np.maximum(static_mask[:, :-1], strong[:, 1:], out=static_mask[:, :-1])
                np.maximum(static_mask[:, 1:], strong[:, :-1], out=static_mask[:, 1:])
            if h > 1:
                np.maximum(static_mask[:-1, :], strong[1:, :], out=static_mask[:-1, :])
                np.maximum(static_mask[1:, :], strong[:-1, :], out=static_mask[1:, :])

    # 2. Median row signed delta & 8-frame AC flicker sign-flip tracker
    median_delta1_round = median_row_signed_delta(cur, prev)
    median_delta2_round = (
        median_row_signed_delta(cur, prev2) if (eff_3frame and prev2 is not None) else 0
    )

    if flicker_delta is not None and math.isfinite(flicker_delta):
        global_delta = float(flicker_delta)
    else:
        global_delta = float(curr_mean - prev_mean)

    state = flicker_state if flicker_state is not None else FlickerHistoryState()
    h_idx = state.hist_head % OPTICAL_FLICKER_HISTORY
    state.luma_delta_hist[h_idx] = global_delta if math.isfinite(global_delta) else 0.0
    state.hist_head = (h_idx + 1) % OPTICAL_FLICKER_HISTORY
    if state.hist_count < OPTICAL_FLICKER_HISTORY:
        state.hist_count += 1
    active = min(state.hist_count, OPTICAL_FLICKER_HISTORY)

    sign_flips = 0
    if active >= 2:
        first_pos = (state.hist_head + OPTICAL_FLICKER_HISTORY - active) % OPTICAL_FLICKER_HISTORY
        prev_d = float(state.luma_delta_hist[first_pos])
        for idx in range(1, active):
            pos = (
                state.hist_head + OPTICAL_FLICKER_HISTORY - active + idx
            ) % OPTICAL_FLICKER_HISTORY
            cur_d = float(state.luma_delta_hist[pos])
            if prev_d * cur_d < AC_SIGN_FLIP_PRODUCT_THRESH:
                sign_flips += 1
            prev_d = cur_d

    # 3. 3-frame min-diff + static floor grout attenuation
    d1 = np.abs((cur - prev) - median_delta1_round)
    if eff_3frame and prev2 is not None:
        d2 = np.abs((cur - prev2) - median_delta2_round)
        mag = np.minimum(d1, d2).astype(np.float32)
    else:
        mag = d1.astype(np.float32)

    if static_mask is not None:
        if static_mask.dtype == np.bool_:
            masked = static_mask
        else:
            masked = static_mask >= STATIC_EDGE_THRESHOLD
        mag = np.where(masked, mag * np.float32(STATIC_MASK_ATTENUATION), mag)

    raw_diff_energy = flush_denormal(float(np.mean(mag, dtype=np.float64)))

    # 4. 5-slope Radon slant-stack (truncating integer division matching Rust i32)
    half_w = w // 2
    min_valid_cols = max(w // 2, 1)
    cols = np.arange(w, dtype=np.int32)
    col_offsets = cols - half_w
    rows_base = np.arange(h, dtype=np.int32)[:, None]

    best_raw_streak = 0.0
    best_slope = 0
    best_peak_line = 0.0
    best_broad_rows = 0
    best_valid_rows = 0

    for slope in RADON_SLOPES:
        # Rust i32 division truncates toward zero, unlike Python floor division
        slope_shift = np.trunc((slope * col_offsets) / float(RADON_SLOPE_DIVISOR)).astype(np.int32)
        rr = rows_base + slope_shift[None, :]
        valid = (rr >= 0) & (rr < h)
        valid_counts = np.sum(valid, axis=1)
        keep_rows = valid_counts >= min_valid_cols
        valid_rows = int(np.sum(keep_rows))
        if valid_rows == 0:
            continue

        rr_clipped = np.clip(rr[keep_rows], 0, h - 1)
        valid_sub = valid[keep_rows]
        sampled = np.where(valid_sub, mag[rr_clipped, cols[None, :]], np.float32(0.0))
        line_avgs = (
            np.sum(sampled, axis=1, dtype=np.float64)
            / valid_counts[keep_rows].astype(np.float64)
        ).astype(np.float32)

        mean_line = float(np.mean(line_avgs, dtype=np.float64))
        if valid_rows == 1:
            peak_line = float(line_avgs[0])
            second_line = 0.0
        else:
            top2_idx = np.argpartition(line_avgs, -2)[-2:]
            v0 = float(line_avgs[top2_idx[0]])
            v1 = float(line_avgs[top2_idx[1]])
            if v0 >= v1:
                peak_line, second_line = v0, v1
            else:
                peak_line, second_line = v1, v0

        top2 = (
            RADON_TOP2_PRIMARY_WEIGHT * peak_line
            + RADON_TOP2_SECONDARY_WEIGHT * second_line
        )
        slope_streak = flush_denormal(max(top2 - mean_line * RADON_MEAN_SUBTRACT_WEIGHT, 0.0))

        if peak_line > 1.0:
            thresh = BROAD_BAND_ROW_RATIO_THRESH * peak_line
            broad_rows = int(np.sum(line_avgs >= thresh))
        else:
            broad_rows = 0

        if slope_streak > best_raw_streak or (best_valid_rows == 0 and slope == 0):
            best_raw_streak = slope_streak
            best_slope = slope if slope_streak > 0.0 else 0
            best_peak_line = peak_line
            best_broad_rows = broad_rows
            best_valid_rows = valid_rows

    # 5. Thin-cable broad_band gate & AC flicker suppression
    _ = dt_ms if (math.isfinite(dt_ms) and dt_ms > 0.0) else 33.333
    flicker_ratio = flush_denormal(
        float(
            np.clip(
                abs(global_delta) / (abs(global_delta) + best_raw_streak + 1e-4),
                0.0,
                1.0,
            )
        )
    )
    broad_band = (
        best_peak_line > 1.0
        and best_valid_rows > 0
        and (best_broad_rows * 100 > best_valid_rows * 45)
    )
    is_ac_oscillation = sign_flips >= AC_OSCILLATION_MIN_FLIPS
    is_flicker_suppressed = (
        is_ac_oscillation
        and (broad_band or best_raw_streak < FLICKER_SUPPRESS_OSCILLATION_STREAK_THRESH)
    ) or (
        abs(global_delta) >= FLICKER_SUPPRESS_GLOBAL_DELTA_THRESH
        and best_raw_streak < FLICKER_SUPPRESS_GLOBAL_STREAK_THRESH
    )

    if is_flicker_suppressed:
        streak_energy = 0.0
    elif broad_band:
        streak_energy = flush_denormal(best_raw_streak * BROAD_BAND_ATTENUATION)
    else:
        streak_energy = best_raw_streak

    mean_luma_clean = flush_denormal(curr_mean)
    is_optical_uncertain = (
        not math.isfinite(mean_luma_clean)
        or not math.isfinite(edge_contrast)
        or mean_luma_clean < MIN_VALID_LUMA
        or mean_luma_clean > MAX_VALID_LUMA
        or edge_contrast < MIN_VALID_EDGE_CONTRAST
    )

    return RadonRopeResult(
        streak_energy=streak_energy,
        raw_diff_energy=raw_diff_energy,
        mean_luma=mean_luma_clean,
        edge_contrast=edge_contrast,
        flicker_ratio=flicker_ratio,
        is_flicker_suppressed=is_flicker_suppressed,
        is_broad_band=broad_band,
        best_slope=0 if is_flicker_suppressed else best_slope,
        is_optical_uncertain=is_optical_uncertain,
    )


def compute_directional_cable_streak(curr_roi: np.ndarray, prev_roi: np.ndarray) -> float:
    """Mirror OpticalRopeTracker.kt::computeDirectionalCableStreak for overhead 64x20 arc."""
    cur = _to_luma_int32(curr_roi)
    prev = _to_luma_int32(prev_roi)
    if cur.shape != prev.shape or cur.size == 0:
        return 0.0
    row_avgs = np.mean(np.abs(cur - prev).astype(np.float32), axis=1, dtype=np.float32)
    mean_energy = float(np.mean(row_avgs, dtype=np.float64))
    if row_avgs.shape[0] == 1:
        peak = float(row_avgs[0])
        second = 0.0
    else:
        top2_idx = np.argpartition(row_avgs, -2)[-2:]
        v0 = float(row_avgs[top2_idx[0]])
        v1 = float(row_avgs[top2_idx[1]])
        peak, second = (v0, v1) if v0 >= v1 else (v1, v0)
    top2 = RADON_TOP2_PRIMARY_WEIGHT * peak + RADON_TOP2_SECONDARY_WEIGHT * second
    return max(0.0, top2 - mean_energy * RADON_MEAN_SUBTRACT_WEIGHT)


def _valid_landmark(
    lm: Mapping[str, tuple[float, float, float]],
    key: str,
    min_conf: float = 0.25,
) -> Optional[tuple[float, float, float]]:
    pt = lm.get(key)
    if pt is None or len(pt) < 3:
        return None
    x, y, conf = pt[0], pt[1], pt[2]
    if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(conf)):
        return None
    if conf < min_conf:
        return None
    return (float(x), float(y), float(conf))


def compute_torso_scale(
    lm: Mapping[str, tuple[float, float, float]],
    img_h: int,
    min_conf: float = 0.25,
) -> tuple[float, float]:
    """Return (sh_y, torso_scale) mirroring OpticalRopeTracker.kt:164-180."""
    l_sh = _valid_landmark(lm, "LEFT_SHOULDER", min_conf)
    r_sh = _valid_landmark(lm, "RIGHT_SHOULDER", min_conf)
    l_hip = _valid_landmark(lm, "LEFT_HIP", min_conf)
    r_hip = _valid_landmark(lm, "RIGHT_HIP", min_conf)

    if l_sh is not None and r_sh is not None:
        sh_y = 0.5 * (l_sh[1] + r_sh[1])
    elif l_sh is not None:
        sh_y = l_sh[1]
    elif r_sh is not None:
        sh_y = r_sh[1]
    else:
        sh_y = float(img_h) * 0.30

    if l_hip is not None and r_hip is not None:
        hip_y = 0.5 * (l_hip[1] + r_hip[1])
    elif l_hip is not None:
        hip_y = l_hip[1]
    elif r_hip is not None:
        hip_y = r_hip[1]
    else:
        hip_y = sh_y + float(img_h) * 0.22

    torso_scale = max(abs(hip_y - sh_y), float(img_h) * 0.08)
    return sh_y, torso_scale


def compute_subfoot_roi_box(
    lm: Mapping[str, tuple[float, float, float]],
    img_w: int,
    img_h: int,
    min_conf: float = 0.25,
) -> Optional[tuple[int, int, int, int]]:
    """
    Compute (sub_x0, sub_y0, sub_x1, sub_y1) mirroring OpticalRopeTracker.kt:152-232.

    Uses max(HEEL, FOOT_INDEX) when available (falling back to ANKLE) and places
    rawSubY0 = maxFootY + 0.02 * torsoScale so shoes are excluded from the sub-foot ROI.
    """
    if img_w <= 8 or img_h <= 8:
        return None

    l_heel = _valid_landmark(lm, "LEFT_HEEL", min_conf)
    l_foot = _valid_landmark(lm, "LEFT_FOOT_INDEX", min_conf)
    l_ankle = _valid_landmark(lm, "LEFT_ANKLE", min_conf)
    r_heel = _valid_landmark(lm, "RIGHT_HEEL", min_conf)
    r_foot = _valid_landmark(lm, "RIGHT_FOOT_INDEX", min_conf)
    r_ankle = _valid_landmark(lm, "RIGHT_ANKLE", min_conf)

    l_anchor = l_heel or l_foot or l_ankle
    r_anchor = r_heel or r_foot or r_ankle
    if l_anchor is None and r_anchor is None:
        return None

    _, torso_scale = compute_torso_scale(lm, img_h, min_conf=min_conf)

    if l_anchor is not None and r_anchor is not None:
        foot_center_x = 0.5 * (l_anchor[0] + r_anchor[0])
    elif l_anchor is not None:
        foot_center_x = l_anchor[0]
    else:
        assert r_anchor is not None
        foot_center_x = r_anchor[0]

    # Prefer HEEL / FOOT_INDEX for sole bottom; fall back to ANKLE when unavailable
    foot_ys = [p[1] for p in (l_heel, l_foot, r_heel, r_foot) if p is not None]
    if not foot_ys:
        foot_ys = [p[1] for p in (l_ankle, r_ankle) if p is not None]
    if not foot_ys:
        return None
    max_foot_y = max(foot_ys)

    max_x0 = max(img_w - 5, 0)
    max_y0 = max(img_h - 5, 0)

    sub_x0 = max(0, min(max_x0, rust_round_i32(foot_center_x - torso_scale * 0.75)))
    sub_x1 = max(
        min(sub_x0 + 4, img_w - 1),
        min(img_w - 1, rust_round_i32(foot_center_x + torso_scale * 0.75)),
    )

    raw_sub_y0 = max_foot_y + torso_scale * 0.02
    raw_sub_y1 = max_foot_y + torso_scale * 0.24
    sub_y0 = max(0, min(max_y0, rust_round_i32(raw_sub_y0)))
    sub_y1 = max(
        min(sub_y0 + 4, img_h - 1),
        min(img_h - 1, rust_round_i32(raw_sub_y1)),
    )
    return (sub_x0, sub_y0, sub_x1, sub_y1)


def compute_overhead_roi_box(
    lm: Mapping[str, tuple[float, float, float]],
    img_w: int,
    img_h: int,
    min_conf: float = 0.25,
) -> Optional[tuple[int, int, int, int]]:
    """Compute (arc_x0, arc_y0, arc_x1, arc_y1) mirroring OpticalRopeTracker.kt:251-258."""
    if img_w <= 8 or img_h <= 8:
        return None
    nose = _valid_landmark(lm, "NOSE", min_conf)
    if nose is None:
        return None
    sh_y, torso_scale = compute_torso_scale(lm, img_h, min_conf=min_conf)
    head_x = nose[0]
    head_y = nose[1] if math.isfinite(nose[1]) else (sh_y - torso_scale * 0.35)

    max_x0 = max(img_w - 5, 0)
    max_y0 = max(img_h - 5, 0)
    arc_x0 = max(0, min(max_x0, rust_round_i32(head_x - torso_scale * 0.70)))
    arc_x1 = max(
        min(arc_x0 + 4, img_w - 1),
        min(img_w - 1, rust_round_i32(head_x + torso_scale * 0.70)),
    )
    arc_y0 = max(0, min(max_y0, rust_round_i32(head_y - torso_scale * 0.65)))
    arc_y1 = max(
        min(arc_y0 + 4, img_h - 1),
        min(img_h - 1, rust_round_i32(head_y - torso_scale * 0.18)),
    )
    return (arc_x0, arc_y0, arc_x1, arc_y1)


def find_mp4_index(mp4_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for root, _, files in os.walk(mp4_dir):
        for fn in files:
            if fn.lower().endswith(".mp4"):
                stem = Path(fn).stem
                full_path = Path(root) / fn
                index[stem] = full_path
                index[stem.replace(" ", "_").replace("[", "").replace("]", "")] = full_path
    return index


def parse_pose_landmarks(tsv_path: Path) -> list[tuple[int, list[str], dict[str, tuple[float, float, float]]]]:
    """Parse pose TSV rows extracting heel, foot_index, ankle, shoulder, hip, and nose landmarks."""
    rows: list[tuple[int, list[str], dict[str, tuple[float, float, float]]]] = []
    tracked = set(TRACKED_LANDMARKS)
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw or raw.startswith("#") or raw.startswith("ts_ms"):
                continue
            parts = raw.split("\t")
            if len(parts) < 3:
                continue
            ts_ms = int(float(parts[0]))
            lm: dict[str, tuple[float, float, float]] = {}
            for tok in parts[1:]:
                if ":" not in tok:
                    continue
                k, v = tok.split(":", 1)
                if k in tracked:
                    vals = v.split(",")
                    if len(vals) >= 3:
                        lm[k] = (float(vals[0]), float(vals[1]), float(vals[2]))
            rows.append((ts_ms, parts, lm))
    return rows


# Backward-compatible alias for callers using the previous function name
parse_ankle_and_head_coords = parse_pose_landmarks


def extract_optical_series(
    mp4_path: Path,
    rows: Sequence[tuple[int, list[str], dict[str, tuple[float, float, float]]]],
) -> list[tuple[float, float]]:
    """Extract (sub_foot_radon_energy, overhead_arc_energy) per TSV frame from raw MP4."""
    import cv2  # Lazy import so pure-NumPy unit tests and --audit-auroc need no OpenCV

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {mp4_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    target_frames = [max(0, int(round((ts_ms / 1000.0) * fps))) for ts_ms, _, _ in rows]
    max_target = max(target_frames) if target_frames else 0

    results: list[tuple[float, float]] = [(0.0, 0.0)] * len(rows)
    frame_to_row_idxs: dict[int, list[int]] = {}
    for r_idx, f_idx in enumerate(target_frames):
        frame_to_row_idxs.setdefault(f_idx, []).append(r_idx)

    prev_sub: Optional[np.ndarray] = None
    prev2_sub: Optional[np.ndarray] = None
    prev_ovh: Optional[np.ndarray] = None
    prev_frame_was_transient = False
    bg_mask = np.zeros((ROI_H, ROI_W), dtype=np.uint8)
    flicker_state = FlickerHistoryState()
    static_calib_start_ms: Optional[int] = None
    last_ts_ms: Optional[int] = None

    f_idx = 0
    while f_idx <= max_target:
        ok, frame = cap.read()
        if not ok:
            break
        if f_idx in frame_to_row_idxs:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            for r_idx in frame_to_row_idxs[f_idx]:
                ts_ms, _, lm = rows[r_idx]
                if static_calib_start_ms is None:
                    static_calib_start_ms = ts_ms
                dt_ms = (
                    float(np.clip(ts_ms - last_ts_ms, 5.0, 200.0))
                    if (last_ts_ms is not None and ts_ms > last_ts_ms)
                    else 33.333
                )
                last_ts_ms = ts_ms

                sub_e = 0.0
                ovh_e = 0.0

                sub_box = compute_subfoot_roi_box(lm, w, h)
                if sub_box is not None:
                    sx0, sy0, sx1, sy1 = sub_box
                    sub_patch = gray[sy0 : sy1 + 1, sx0 : sx1 + 1]
                    if sub_patch.shape[0] > 0 and sub_patch.shape[1] > 0:
                        roi = cv2.resize(
                            sub_patch, (ROI_W, ROI_H), interpolation=cv2.INTER_AREA
                        )
                        learn_mask = (
                            0 <= (ts_ms - static_calib_start_ms) <= STATIC_MASK_CALIB_WINDOW_MS
                        )
                        if prev_sub is None:
                            # Warm static floor mask on frame 0 (mirrors OpticalRopeTracker.kt:312-336)
                            compute_radon_rope_energy(
                                cur_roi=roi,
                                prev_roi=roi,
                                prev2_roi=roi,
                                static_mask=bg_mask,
                                learn_static_mask=True,
                                use_3frame=False,
                                flicker_state=flicker_state,
                                dt_ms=33.333,
                            )
                            prev_sub = roi.copy()
                            prev2_sub = roi.copy()
                            prev_frame_was_transient = False
                        else:
                            res = compute_radon_rope_energy(
                                cur_roi=roi,
                                prev_roi=prev_sub,
                                prev2_roi=prev2_sub,
                                static_mask=bg_mask,
                                learn_static_mask=learn_mask,
                                use_3frame=(prev2_sub is not None),
                                flicker_state=flicker_state,
                                dt_ms=dt_ms,
                            )
                            sub_e = 0.0 if res.is_optical_uncertain else res.streak_energy
                            curr_was_transient = (
                                (not res.is_optical_uncertain)
                                and (not res.is_flicker_suppressed)
                                and (res.streak_energy >= MIN_WHIP_STREAK_ENERGY)
                            )
                            if not prev_frame_was_transient:
                                prev2_sub = prev_sub.copy()
                            prev_sub = roi.copy()
                            prev_frame_was_transient = curr_was_transient

                ovh_box = compute_overhead_roi_box(lm, w, h)
                if ovh_box is not None:
                    ox0, oy0, ox1, oy1 = ovh_box
                    ovh_patch = gray[oy0 : oy1 + 1, ox0 : ox1 + 1]
                    if ovh_patch.shape[0] > 0 and ovh_patch.shape[1] > 0:
                        roi_o = cv2.resize(
                            ovh_patch, (ARC_W, ARC_H), interpolation=cv2.INTER_AREA
                        )
                        if prev_ovh is not None:
                            ovh_e = compute_directional_cable_streak(roi_o, prev_ovh)
                        prev_ovh = roi_o.copy()

                results[r_idx] = (sub_e, ovh_e)
        f_idx += 1

    cap.release()
    return results


CHECKPOINT_LEDGER_FILENAME = "radon_v2_checkpoint.json"


def atomic_write_text(target_path: Path, content: str) -> None:
    """Atomically write UTF-8 text via sibling .tmp + os.replace to survive disconnects."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.name}.tmp")
    with open(tmp_path, "w", encoding="utf-8") as f:
        f.write(content)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp_path, target_path)


def update_tsv_opt(
    tsv_path: Path,
    opt_series: Sequence[tuple[float, float]],
    rows: Sequence[tuple[int, list[str], dict[str, tuple[float, float, float]]]],
    out_path: Optional[Path] = None,
) -> None:
    out_lines = []
    for (_, parts, _), (sub_e, ovh_e) in zip(rows, opt_series):
        opt_tok = f"OPT:{sub_e:.2f},{ovh_e:.2f}"
        body = [p for p in parts[1:] if not p.startswith("OPT:")]
        out_lines.append("\t".join([parts[0], opt_tok] + body))
    dest = out_path if out_path is not None else tsv_path
    atomic_write_text(dest, "\n".join(out_lines) + "\n")


def load_checkpoint_ledger(checkpoint_dir: Path) -> dict[str, dict[str, object]]:
    """Load per-video completion ledger from checkpoint_dir (safe on missing/corrupt file)."""
    ledger_path = checkpoint_dir / CHECKPOINT_LEDGER_FILENAME
    completed: dict[str, dict[str, object]] = {}
    if ledger_path.exists():
        try:
            payload = json.loads(ledger_path.read_text(encoding="utf-8"))
            if isinstance(payload, dict) and isinstance(payload.get("completed"), dict):
                for stem, meta in payload["completed"].items():
                    if isinstance(stem, str) and isinstance(meta, dict):
                        completed[stem] = meta
        except (OSError, json.JSONDecodeError):
            pass
    # Also recognize any non-empty .tsv already persisted in checkpoint_dir
    if checkpoint_dir.exists():
        for ckpt_tsv in checkpoint_dir.glob("*.tsv"):
            if ckpt_tsv.stat().st_size > 0 and ckpt_tsv.stem not in completed:
                completed[ckpt_tsv.stem] = {"recovered_from_tsv": True}
    return completed


def save_checkpoint_ledger_atomic(
    checkpoint_dir: Path, completed: Mapping[str, dict[str, object]]
) -> Path:
    """Atomically persist the checkpoint ledger to Google Drive / checkpoint_dir."""
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    ledger_path = checkpoint_dir / CHECKPOINT_LEDGER_FILENAME
    payload = {
        "schema": "radon_v2_ch19_checkpoint_v1",
        "completed_count": len(completed),
        "completed": dict(sorted(completed.items())),
    }
    atomic_write_text(ledger_path, json.dumps(payload, indent=2) + "\n")
    return ledger_path


def is_video_checkpointed(
    stem: str,
    completed: Mapping[str, dict[str, object]],
    checkpoint_dir: Optional[Path],
) -> bool:
    """Return True only when stem is recorded done and its persisted TSV is valid."""
    if stem not in completed:
        return False
    if checkpoint_dir is None:
        return True
    ckpt_tsv = checkpoint_dir / f"{stem}.tsv"
    return ckpt_tsv.exists() and ckpt_tsv.stat().st_size > 0


def package_checkpoint_zip(
    source_dir: Path,
    zip_out: Path,
    stems: Optional[Iterable[str]] = None,
) -> tuple[Path, int]:
    """Atomically bundle completed TSVs into a single zip archive."""
    zip_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = zip_out.with_name(f"{zip_out.name}.tmp")
    allowed = set(stems) if stems is not None else None
    tsv_files = sorted(source_dir.glob("*.tsv"))
    written = 0
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for tsv_p in tsv_files:
            if allowed is not None and tsv_p.stem not in allowed:
                continue
            if tsv_p.stat().st_size <= 0:
                continue
            zf.write(tsv_p, arcname=tsv_p.name)
            written += 1
    os.replace(tmp_zip, zip_out)
    return zip_out, written


# ---------------------------------------------------------------------------
# Zero-leakage Pure Freestyle ch19 AUROC audit gate
# ---------------------------------------------------------------------------
def load_holdout_exclusions(holdout_manifest_path: Path) -> set[str]:
    """Load all locked hold-out filenames and stems to guarantee zero leakage."""
    if not holdout_manifest_path.exists():
        raise FileNotFoundError(
            f"Locked hold-out manifest not found (refusing unguarded audit): {holdout_manifest_path}"
        )
    excluded: set[str] = set()
    for line in holdout_manifest_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        parts = line.split("\t")
        if len(parts) >= 2:
            vid_id = parts[0].strip()
            fname = parts[1].strip()
            excluded.add(vid_id)
            excluded.add(fname)
            excluded.add(Path(fname).stem)
    return excluded


def is_ijrc_video(gt_jumps: int, duration_s: float, notes: str) -> bool:
    """Match extract_poses.py:661 IJRC speed-sprint classification rule."""
    n = notes.lower()
    return bool(
        "ijrc" in n
        or "speed" in n
        or "sprint" in n
        or (duration_s > 0.0 and (gt_jumps / duration_s) >= 4.0)
    )


def compute_binary_auroc(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
) -> float:
    """Exact rank-based Mann-Whitney AUROC with tie averaging (pure NumPy)."""
    pos = np.asarray(pos_scores, dtype=np.float64)
    neg = np.asarray(neg_scores, dtype=np.float64)
    n_pos = pos.size
    n_neg = neg.size
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    scores = np.concatenate([pos, neg])
    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]

    # Assign 1-based average ranks for ties
    n_total = scores.size
    ranks = np.empty(n_total, dtype=np.float64)
    i = 0
    while i < n_total:
        j = i + 1
        while j < n_total and sorted_scores[j] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j

    pos_rank_sum = float(np.sum(ranks[:n_pos]))
    u_stat = pos_rank_sum - (n_pos * (n_pos + 1)) / 2.0
    return float(u_stat / (n_pos * n_neg))


def parse_tsv_ch19_series(tsv_path: Path) -> tuple[np.ndarray, int, int]:
    """Return (ch19_values, total_frames, missing_opt_frames) from a pose TSV."""
    ch19_vals: list[float] = []
    total_frames = 0
    missing_opt = 0
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw or raw.startswith("#") or raw.startswith("ts_ms"):
                continue
            parts = raw.split("\t")
            if len(parts) < 2:
                continue
            total_frames += 1
            opt_val: Optional[float] = None
            for tok in parts[1:]:
                if tok.startswith("OPT:"):
                    vals = tok[4:].split(",")
                    if vals and vals[0]:
                        try:
                            opt_val = float(vals[0])
                        except ValueError:
                            opt_val = None
                    break
            if opt_val is None or not math.isfinite(opt_val):
                missing_opt += 1
                ch19_vals.append(0.0)
            else:
                ch19_vals.append(
                    float(np.clip(opt_val / CH19_SCALE_DIVISOR, 0.0, CH19_CLIP_MAX))
                )
    return np.asarray(ch19_vals, dtype=np.float32), total_frames, missing_opt


def filter_pure_freestyle_training_records(
    records: Iterable[tuple[str, int, float, str]],
    holdout_exclusions: set[str],
) -> tuple[list[tuple[str, int]], int, int]:
    """
    Filter (filename, gt_jumps, duration_s, notes) to Pure Freestyle training videos only.
    Returns (kept[(filename, gt_jumps)], excluded_ijrc_count, excluded_holdout_count).
    """
    kept: list[tuple[str, int]] = []
    excluded_ijrc = 0
    excluded_holdout = 0
    for fname, gt_jumps, dur_s, notes in records:
        stem = Path(fname).stem
        if fname in holdout_exclusions or stem in holdout_exclusions:
            excluded_holdout += 1
            continue
        if is_ijrc_video(gt_jumps, dur_s, notes):
            excluded_ijrc += 1
            continue
        kept.append((fname, gt_jumps))
    return kept, excluded_ijrc, excluded_holdout


def run_audit_auroc(
    dataset_dir: Path,
    poses_dir: Path,
    holdout_manifest_path: Path,
) -> dict[str, object]:
    """Run zero-leakage ch19 AUROC audit across Pure Freestyle training videos only."""
    holdout_exclusions = load_holdout_exclusions(holdout_manifest_path)

    gt_records: dict[str, tuple[str, int, float, str]] = {}
    for csv_name in ("ground_truth_all_videos.csv", "ground_truth_new51_pseudo.csv"):
        csv_path = dataset_dir / csv_name
        if not csv_path.exists():
            continue
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.reader(f)
            next(reader, None)
            for row in reader:
                if len(row) >= 7:
                    fname = row[2].strip()
                    dur_s = float(row[3].strip()) if row[3].strip() else 0.0
                    gt = int(row[4].strip())
                    notes = row[6].strip()
                    gt_records[fname] = (fname, gt, dur_s, notes)

    kept, excluded_ijrc, excluded_holdout = filter_pure_freestyle_training_records(
        gt_records.values(), holdout_exclusions
    )

    pos_p95: list[float] = []
    neg_p95: list[float] = []
    pos_med: list[float] = []
    neg_med: list[float] = []
    total_frames = 0
    missing_opt_frames = 0
    missing_tsv = 0
    evaluated_names: set[str] = set()

    for fname, gt_jumps in sorted(kept):
        stem = Path(fname).stem
        # Hard zero-leakage assertion before any file open
        if fname in holdout_exclusions or stem in holdout_exclusions:
            raise RuntimeError(f"Zero-leakage violation: attempted to read hold-out file {fname}")
        tsv_path = poses_dir / f"{stem}.tsv"
        if not tsv_path.exists():
            missing_tsv += 1
            continue
        ch19_vals, n_frames, n_missing = parse_tsv_ch19_series(tsv_path)
        if n_frames == 0:
            continue
        evaluated_names.add(fname)
        total_frames += n_frames
        missing_opt_frames += n_missing
        vid_p95 = float(np.percentile(ch19_vals, 95))
        vid_med = float(np.median(ch19_vals))
        if gt_jumps > 0:
            pos_p95.append(vid_p95)
            pos_med.append(vid_med)
        else:
            neg_p95.append(vid_p95)
            neg_med.append(vid_med)

    auroc_p95 = compute_binary_auroc(pos_p95, neg_p95)
    auroc_med = compute_binary_auroc(pos_med, neg_med)
    missing_opt_rate = (missing_opt_frames / total_frames) if total_frames > 0 else 1.0
    verdict = (
        f"PASS (AUROC >= {AUROC_GATE_THRESHOLD:.2f})"
        if (math.isfinite(auroc_p95) and auroc_p95 >= AUROC_GATE_THRESHOLD)
        else f"BLOCKED (AUROC < {AUROC_GATE_THRESHOLD:.2f})"
    )

    pos_med_summary = float(np.median(pos_med)) if pos_med else 0.0
    pos_p95_summary = float(np.median(pos_p95)) if pos_p95 else 0.0
    neg_med_summary = float(np.median(neg_med)) if neg_med else 0.0
    neg_p95_summary = float(np.median(neg_p95)) if neg_p95 else 0.0

    report = {
        "evaluated_videos": len(evaluated_names),
        "pos_videos": len(pos_p95),
        "neg_videos": len(neg_p95),
        "excluded_ijrc": excluded_ijrc,
        "excluded_holdout": excluded_holdout,
        "holdout_manifest_entries": len(
            [
                line
                for line in holdout_manifest_path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        ),
        "holdout_leaks": 0,
        "missing_tsv": missing_tsv,
        "total_frames": total_frames,
        "missing_opt_frames": missing_opt_frames,
        "missing_opt_rate": missing_opt_rate,
        "pos_class_median": pos_med_summary,
        "pos_class_p95": pos_p95_summary,
        "neg_class_median": neg_med_summary,
        "neg_class_p95": neg_p95_summary,
        "auroc_p95": auroc_p95,
        "auroc_median": auroc_med,
        "verdict": verdict,
    }

    print("=== Jumpvex ch19 Zero-Leakage AUROC Audit (Pure Freestyle Train Only) ===")
    print(
        f"Videos evaluated : {report['evaluated_videos']} "
        f"(pos={report['pos_videos']}, neg={report['neg_videos']}, missing_tsv={missing_tsv})"
    )
    print(
        f"Exclusions       : is_ijrc==1 ({excluded_ijrc}), "
        f"holdout_manifest_locked ({report['holdout_manifest_entries']} entries, "
        f"overlap_blocked={excluded_holdout}, leaks=0)"
    )
    print(
        f"Missing OPT rate : {missing_opt_frames}/{total_frames} "
        f"({missing_opt_rate * 100.0:.2f}%)"
    )
    print(
        f"Positive class   : median={pos_med_summary:.4f}, p95={pos_p95_summary:.4f} (ch19 scaled)"
    )
    print(
        f"Negative class   : median={neg_med_summary:.4f}, p95={neg_p95_summary:.4f} (ch19 scaled)"
    )
    print(f"AUROC (video p95): {auroc_p95:.4f}")
    print(f"AUROC (video med): {auroc_med:.4f}")
    print(f"Gate verdict     : {verdict}")
    return report


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Backfill Radon ch19 opticalSubFootRopeEnergy into pose TSVs (1:1 Rust/Android parity)."
    )
    ap.add_argument(
        "--mp4-dir",
        default="",
        help="Root directory containing dataset MP4 videos (required unless --audit-auroc is set).",
    )
    ap.add_argument(
        "--poses-dir",
        default="training/dataset/poses",
        help="Directory containing pose TSVs.",
    )
    ap.add_argument(
        "--dataset-dir",
        default="training/dataset",
        help="Root dataset directory containing ground_truth CSVs and manifest_holdout20.tsv.",
    )
    ap.add_argument(
        "--holdout-manifest",
        default="training/dataset/manifest_holdout20.tsv",
        help="Locked hold-out manifest path excluded from audit and guarded during backfill.",
    )
    ap.add_argument(
        "--audit-auroc",
        action="store_true",
        help="Compute zero-leakage Pure Freestyle ch19 AUROC gate report without modifying TSVs.",
    )
    ap.add_argument(
        "--checkpoint-dir",
        default="",
        help=(
            "Persistent directory (e.g. Google Drive folder) to atomically save each "
            "processed TSV and progress ledger immediately after every video."
        ),
    )
    ap.add_argument(
        "--resume",
        action="store_true",
        help=(
            "Skip videos already completed in --checkpoint-dir and sync them into "
            "--poses-dir so interrupted Colab/mobile sessions resume with zero lost work."
        ),
    )
    ap.add_argument(
        "--zip-out",
        default="",
        help="Optional output .zip path to bundle all completed TSVs atomically at the end.",
    )
    ap.add_argument(
        "--dry-run",
        action="store_true",
        help="Report matched files without modifying TSVs.",
    )
    args = ap.parse_args()

    dataset_dir = Path(args.dataset_dir)
    poses_dir = Path(args.poses_dir)
    holdout_manifest = Path(args.holdout_manifest)

    if args.audit_auroc:
        run_audit_auroc(dataset_dir, poses_dir, holdout_manifest)
        return 0

    if not args.mp4_dir:
        ap.error("--mp4-dir is required unless --audit-auroc is specified.")

    checkpoint_dir = Path(args.checkpoint_dir) if args.checkpoint_dir else None
    if checkpoint_dir is not None and not args.dry_run:
        checkpoint_dir.mkdir(parents=True, exist_ok=True)
    completed_ledger: dict[str, dict[str, object]] = (
        load_checkpoint_ledger(checkpoint_dir)
        if (checkpoint_dir is not None and args.resume)
        else {}
    )

    holdout_exclusions = (
        load_holdout_exclusions(holdout_manifest) if holdout_manifest.exists() else set()
    )
    mp4_index = find_mp4_index(Path(args.mp4_dir))
    tsvs = sorted(poses_dir.glob("*.tsv"))
    train_tsvs: list[Path] = []
    skipped_holdout = 0
    for tsv_p in tsvs:
        stem = tsv_p.stem
        if stem in holdout_exclusions or f"{stem}.mp4" in holdout_exclusions:
            skipped_holdout += 1
            continue
        train_tsvs.append(tsv_p)

    matched = 0
    resumed = 0
    processed_now = 0
    missing: list[str] = []
    total_train = len(train_tsvs)

    for idx, tsv_p in enumerate(train_tsvs, start=1):
        stem = tsv_p.stem
        mp4_p = mp4_index.get(stem)
        if mp4_p is None:
            missing.append(stem)
            continue
        matched += 1
        if args.dry_run:
            continue

        if args.resume and is_video_checkpointed(stem, completed_ledger, checkpoint_dir):
            if checkpoint_dir is not None:
                ckpt_tsv = checkpoint_dir / f"{stem}.tsv"
                if ckpt_tsv.resolve() != tsv_p.resolve():
                    shutil.copy2(ckpt_tsv, tsv_p)
            resumed += 1
            print(f"[RESUME-SKIP {idx}/{total_train}] {stem}: already checkpointed", flush=True)
            continue

        rows = parse_pose_landmarks(tsv_p)
        opt_series = extract_optical_series(mp4_p, rows)
        update_tsv_opt(tsv_p, opt_series, rows)
        mean_sub = float(np.mean([x[0] for x in opt_series])) if opt_series else 0.0
        p95_sub = float(np.percentile([x[0] for x in opt_series], 95)) if opt_series else 0.0

        if checkpoint_dir is not None:
            ckpt_tsv = checkpoint_dir / f"{stem}.tsv"
            if ckpt_tsv.resolve() != tsv_p.resolve():
                update_tsv_opt(tsv_p, opt_series, rows, out_path=ckpt_tsv)
            completed_ledger[stem] = {
                "frames": len(rows),
                "mean_subfoot": round(mean_sub, 4),
                "p95_subfoot": round(p95_sub, 4),
            }
            save_checkpoint_ledger_atomic(checkpoint_dir, completed_ledger)

        processed_now += 1
        print(
            f"[OK {idx}/{total_train}] {stem}: {len(rows)} frames | "
            f"mean_subfoot={mean_sub:.2f} | p95_subfoot={p95_sub:.2f}",
            flush=True,
        )

    if args.zip_out and not args.dry_run:
        zip_src = checkpoint_dir if checkpoint_dir is not None else poses_dir
        zip_stems = list(completed_ledger.keys()) if checkpoint_dir is not None else None
        zip_path, n_zipped = package_checkpoint_zip(zip_src, Path(args.zip_out), stems=zip_stems)
        print(f"[ZIP] Packed {n_zipped} TSVs -> {zip_path}", flush=True)

    print(
        f"Summary: matched={matched}/{total_train} train TSVs, "
        f"processed_now={processed_now}, resumed={resumed}, "
        f"skipped_holdout={skipped_holdout}, missing={len(missing)}",
        flush=True,
    )
    if missing:
        print("Missing MP4s:", ", ".join(missing[:10]), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
