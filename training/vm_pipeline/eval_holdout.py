#!/usr/bin/env python3
"""[AI-04] Strict Hold-Out Test Set leak guard, parity verifier, and Release Gate evaluator."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any

TRAINING_MANIFESTS = (
    "manifest_all.tsv",
    "manifest_v18.tsv",
    "manifest64.tsv",
    "manifest_new51.tsv",
)
TRAINING_GROUPS_CSV = "verified_groups.csv"
TRAINING_GT_CSV = "ground_truth_all_videos.csv"
HOLDOUT_MANIFEST = "manifest_holdout20.tsv"
HOLDOUT_GT_CSV = "ground_truth_holdout20.csv"

# Keep these values identical to StandardSkipDecoder. 100 ms is the physical
# lower bound, equivalent to the 600 SPM upper cadence limit.
DECODER_MIN_REFRACTORY_MS = 100
DECODER_MAX_CAPTURE_GAP_MS = 40
SESSION_SPLIT_MAX_GAP_MS = 1000


def studio_session_ranges(timestamps, features=None) -> list[tuple[int, int]]:
    """Canonical offline Studio session policy shared by OOF write, calibrate_ai08, and eval_holdout."""
    return split_session_ranges(timestamps, max_gap_ms=SESSION_SPLIT_MAX_GAP_MS, features=features)


def aggregate_jump_scores(logits, is_ijrc: bool):
    """Canonical multi-head probability aggregation shared by calibrate_ai08 and eval_holdout."""
    import numpy as np

    probs = 1.0 / (1.0 + np.exp(-np.clip(np.asarray(logits, dtype=np.float64), -16.0, 16.0)))
    if is_ijrc:
        return np.maximum(probs[:, 1], probs[:, 2]) * (0.30 + 0.70 * probs[:, 3])
    return probs[:, 0] * (0.35 + 0.65 * probs[:, 3])


def _read_manifest_rows(path: Path) -> list[list[str]]:
    rows: list[list[str]] = []
    with path.open("r", encoding="utf-8", newline="") as handle:
        for line in handle:
            stripped = line.strip()
            if not stripped:
                continue
            rows.append(stripped.split("\t"))
    return rows


def verify_zero_leakage(dataset_dir: Path) -> list[str]:
    """Ensure zero hold-out videos appear in any training manifest or training GT CSV."""
    holdout_path = dataset_dir / HOLDOUT_MANIFEST
    if not holdout_path.exists():
        raise FileNotFoundError(f"Missing hold-out manifest: {holdout_path}")

    holdout_keys: set[str] = set()
    for cols in _read_manifest_rows(holdout_path):
        if len(cols) >= 2:
            holdout_keys.add(cols[0].strip())
            holdout_keys.add(cols[1].strip())

    leaks: set[str] = set()
    for name in TRAINING_MANIFESTS:
        mpath = dataset_dir / name
        if not mpath.exists():
            continue
        for cols in _read_manifest_rows(mpath):
            for col in cols[:2]:
                val = col.strip()
                if val in holdout_keys:
                    leaks.add(f"{name}:{val}")

    for csv_name in (TRAINING_GT_CSV, TRAINING_GROUPS_CSV):
        csv_path = dataset_dir / csv_name
        if not csv_path.exists():
            continue
        with csv_path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for row in reader:
                fname = (row.get("filename") or "").strip()
                if fname in holdout_keys:
                    leaks.add(f"{csv_name}:{fname}")

    return sorted(leaks)


def load_holdout_entries(dataset_dir: Path) -> list[dict[str, Any]]:
    """Load and validate 1-to-1 parity between manifest_holdout20.tsv and ground_truth_holdout20.csv."""
    manifest_path = dataset_dir / HOLDOUT_MANIFEST
    gt_path = dataset_dir / HOLDOUT_GT_CSV
    if not manifest_path.exists():
        raise FileNotFoundError(f"Missing hold-out manifest: {manifest_path}")
    if not gt_path.exists():
        raise FileNotFoundError(f"Missing hold-out ground truth: {gt_path}")

    gt_by_filename: dict[str, dict[str, Any]] = {}
    with gt_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            fname = (row.get("filename") or "").strip()
            if not fname:
                continue
            gt_by_filename[fname] = {
                "gt_jumps": int(row["ground_truth_jumps"]),
                "notes": (row.get("notes") or "").strip(),
            }

    entries: list[dict[str, Any]] = []
    seen_filenames: set[str] = set()
    for cols in _read_manifest_rows(manifest_path):
        if len(cols) < 7:
            raise ValueError(f"Malformed manifest row (expected 7 cols): {cols}")
        stem, filename, w, h, pose_rel, wav_rel, dur_s = [c.strip() for c in cols[:7]]
        if filename not in gt_by_filename:
            raise ValueError(f"Hold-out manifest video missing from {HOLDOUT_GT_CSV}: {filename}")
        seen_filenames.add(filename)
        gt_info = gt_by_filename[filename]
        entries.append(
            {
                "stem": stem,
                "filename": filename,
                "width": int(w),
                "height": int(h),
                "pose_rel": pose_rel,
                "wav_rel": wav_rel,
                "duration_s": float(dur_s),
                "gt_jumps": gt_info["gt_jumps"],
                "notes": gt_info["notes"],
            }
        )

    extra_gt = sorted(set(gt_by_filename.keys()) - seen_filenames)
    if extra_gt:
        raise ValueError(f"Extra videos in {HOLDOUT_GT_CSV} missing from {HOLDOUT_MANIFEST}: {extra_gt}")

    return entries


def evaluate_release_gate(
    results: list[dict[str, Any]],
    min_strict_acc: float = 85.0,
    max_neg_fp: int = 12,
    max_single_neg_fp: int = 5,
) -> dict[str, Any]:
    """Compute hold-out Strict/Volume accuracy & Anti-Ghost-Jump ceiling."""
    total_gt = sum(int(r["gt_jumps"]) for r in results)
    total_pred = sum(int(r["pred_jumps"]) for r in results)
    total_abs_err = sum(abs(int(r["pred_jumps"]) - int(r["gt_jumps"])) for r in results)

    if total_gt <= 0:
        strict_acc = 100.0 if total_abs_err == 0 else 0.0
        vol_acc = 100.0 if total_pred == 0 else 0.0
    else:
        strict_acc = max(0.0, 100.0 * (1.0 - total_abs_err / total_gt))
        vol_acc = max(0.0, 100.0 * (1.0 - abs(total_pred - total_gt) / total_gt))

    neg_preds = [int(r["pred_jumps"]) for r in results if int(r["gt_jumps"]) == 0]
    max_negative_fp = max(neg_preds) if neg_preds else 0
    total_negative_fp = sum(neg_preds)

    passed = (
        (strict_acc >= min_strict_acc)
        and (total_negative_fp <= max_neg_fp)
        and (max_negative_fp <= max_single_neg_fp)
    )
    return {
        "passed": passed,
        "videos": len(results),
        "total_gt": total_gt,
        "total_pred": total_pred,
        "total_abs_err": total_abs_err,
        "vol_acc": round(vol_acc, 4),
        "strict_acc": round(strict_acc, 4),
        "max_negative_fp": max_negative_fp,
        "total_negative_fp": total_negative_fp,
        "min_strict_acc": min_strict_acc,
        "max_neg_fp_allowed": max_neg_fp,
        "max_single_neg_fp_allowed": max_single_neg_fp,
    }


def _bidirectional_prominence(series: list[float]) -> float:
    """Return bidirectional bounce prominence around an interior extremum (0.0 for monotonic drift)."""
    n = len(series)
    if n < 3:
        return 0.0
    min_idx = min(range(n), key=lambda i: series[i])
    max_idx = max(range(n), key=lambda i: series[i])
    prom_min = 0.0
    if 0 < min_idx < n - 1:
        left_hi = max(series[:min_idx])
        right_hi = max(series[min_idx + 1 :])
        prom_min = min(left_hi - series[min_idx], right_hi - series[min_idx])
    prom_max = 0.0
    if 0 < max_idx < n - 1:
        left_lo = min(series[:max_idx])
        right_lo = min(series[max_idx + 1 :])
        prom_max = min(series[max_idx] - left_lo, series[max_idx] - right_lo)
    return max(0.0, prom_min, prom_max)


def _split_on_inactive_runs(
    seg_start: int,
    seg_end: int,
    inactive_flags: list[bool],
    min_run: int,
) -> list[tuple[int, int]]:
    """Split [seg_start, seg_end) by removing contiguous inactive runs of length >= min_run."""
    if min_run <= 0:
        raise ValueError("min_run must be positive")
    n = seg_end - seg_start
    if n == 0:
        return []
    out: list[tuple[int, int]] = []
    cur_start = seg_start
    idx = 0
    while idx < n:
        if not inactive_flags[idx]:
            idx += 1
            continue
        run_start = idx
        while idx < n and inactive_flags[idx]:
            idx += 1
        if (idx - run_start) >= min_run:
            if seg_start + run_start > cur_start:
                out.append((cur_start, seg_start + run_start))
            cur_start = seg_start + idx
    if seg_end > cur_start:
        out.append((cur_start, seg_end))
    return out


def _frame_kinematic_delta(row_a: Any, row_b: Any) -> float:
    max_d = 0.0
    for ch in (0, 2, 3):
        va = float(row_a[ch])
        vb = float(row_b[ch])
        if not (math.isfinite(va) and math.isfinite(vb)):
            return 0.0
        d = abs(va - vb)
        if d > max_d:
            max_d = d
    return max_d


def split_session_ranges(
    timestamps: Any,
    max_gap_ms: int = DECODER_MAX_CAPTURE_GAP_MS,
    features: Any = None,
    min_pose_conf: float = 0.30,
    min_low_conf_frames: int = 15,
    min_activity_delta: float = 0.008,
    min_idle_frames: int = 30,
) -> list[tuple[int, int]]:
    """Split a sequence into half-open sessions at capture gaps, pose-confidence dropouts, and sustained idle."""
    if max_gap_ms <= 0:
        raise ValueError("max_gap_ms must be positive")
    if len(timestamps) == 0:
        return []
    if features is not None and len(features) != len(timestamps):
        raise ValueError(f"features length ({len(features)}) must match timestamps length ({len(timestamps)})")

    ts_ranges: list[tuple[int, int]] = []
    start = 0
    for idx in range(1, len(timestamps)):
        delta = int(timestamps[idx]) - int(timestamps[idx - 1])
        if delta <= 0 or delta > max_gap_ms:
            ts_ranges.append((start, idx))
            start = idx
    ts_ranges.append((start, len(timestamps)))

    if features is None:
        return ts_ranges

    sessions: list[tuple[int, int]] = []
    for seg_start, seg_end in ts_ranges:
        low_conf = [
            (not math.isfinite(float(features[i][15]))) or (float(features[i][15]) < min_pose_conf)
            for i in range(seg_start, seg_end)
        ]
        conf_ranges = _split_on_inactive_runs(seg_start, seg_end, low_conf, min_low_conf_frames)
        for cs, ce in conf_ranges:
            seg_len = ce - cs
            if seg_len < min_idle_frames:
                sessions.append((cs, ce))
                continue
            idle_flags: list[bool] = []
            for local_i in range(seg_len):
                gi = cs + local_i
                row = features[gi]
                has_audio = (
                    math.isfinite(float(row[16]))
                    and math.isfinite(float(row[17]))
                    and float(row[16]) >= 0.60
                    and float(row[17]) >= 1.50
                )
                if has_audio:
                    idle_flags.append(False)
                    continue
                if local_i == 0:
                    d_min = _frame_kinematic_delta(row, features[gi + 1])
                elif local_i == seg_len - 1:
                    d_min = _frame_kinematic_delta(features[gi - 1], row)
                else:
                    d_min = min(
                        _frame_kinematic_delta(features[gi - 1], row),
                        _frame_kinematic_delta(row, features[gi + 1]),
                    )
                idle_flags.append(d_min < min_activity_delta)
            sessions.extend(_split_on_inactive_runs(cs, ce, idle_flags, min_idle_frames))
    return sessions


def passes_kinematic_jump_gate(
    win: Any,
    min_kinematic_lift: float = 0.020,
    min_hip_lift: float = 0.012,
    min_distal_conf: float = 0.40,
    is_ijrc: bool = False,
) -> bool:
    """[AI-02]/[CAM-02] Distal confidence + bidirectional hip/ankle bounce prominence gate."""
    n = len(win)
    if n < 3:
        return False
    distal_conf = sum(float(row[15]) for row in win) / float(n)
    if distal_conf < min_distal_conf:
        return False
    if not is_ijrc:
        hip_prom = _bidirectional_prominence([float(row[0]) for row in win])
        if hip_prom < min_hip_lift:
            return False
    l_ank_prom = _bidirectional_prominence([float(row[2]) for row in win])
    r_ank_prom = _bidirectional_prominence([float(row[3]) for row in win])
    return max(l_ank_prom, r_ank_prom) >= min_kinematic_lift


def passes_peak_consensus_gate(
    win: Any,
    model_score: float,
    min_model_score: float = 0.54,
    min_kinematic_lift: float = 0.020,
    min_hip_lift: float = 0.012,
    min_distal_conf: float = 0.40,
    is_ijrc: bool = False,
    min_wrist_activity: float = 0.0,
) -> bool:
    """Require model confidence plus bilateral (standard) or alternating-ankle (IJRC) kinematics/audio."""
    if not math.isfinite(model_score) or not math.isfinite(min_wrist_activity) or any(
        not math.isfinite(float(row[channel]))
        for row in win for channel in (0, 2, 3, 15, 16, 17)
    ):
        return False
    if min_wrist_activity > 0.0 and any(
        not math.isfinite(float(row[channel]))
        for row in win for channel in (10, 11)
    ):
        return False
    if model_score < min_model_score or not passes_kinematic_jump_gate(
        win,
        min_kinematic_lift=min_kinematic_lift,
        min_hip_lift=min_hip_lift,
        min_distal_conf=min_distal_conf,
        is_ijrc=is_ijrc,
    ):
        return False

    if is_ijrc:
        return True

    left_prom = _bidirectional_prominence([float(row[2]) for row in win])
    right_prom = _bidirectional_prominence([float(row[3]) for row in win])
    bilateral_support = min(left_prom, right_prom) >= min_kinematic_lift * 0.55
    if not bilateral_support:
        return False

    if min_wrist_activity > 0.0:
        wrist_span_prom = _bidirectional_prominence([float(row[10]) for row in win])
        wrist_cross_prom = _bidirectional_prominence([float(row[11]) for row in win])
        if max(wrist_span_prom, wrist_cross_prom) < min_wrist_activity:
            return False

    return True


def standard_peak_candidates(scores, threshold):
    """Return Android-compatible 3-point peaks; invalid samples fail closed."""
    import numpy as np
    if not math.isfinite(float(threshold)) or len(scores) < 3:
        return np.asarray([], dtype=np.int64)
    values = np.asarray(scores)
    core = scores[1:-1]
    finite = np.isfinite(values[1:-1]) & np.isfinite(values[:-2]) & np.isfinite(values[2:])
    return 1 + np.flatnonzero(
        finite & (core >= threshold) & (core >= values[:-2]) & (core > values[2:])
    )


def elapsed_refractory_peaks(peaks, timestamps, min_refractory_ms: int = DECODER_MIN_REFRACTORY_MS):
    """Filter candidate indices by elapsed time, matching Android's decoder."""
    if min_refractory_ms <= 0:
        raise ValueError("min_refractory_ms must be positive")
    accepted = []
    last_ts = None
    for raw_index in peaks:
        index = int(raw_index)
        if index < 0 or index >= len(timestamps):
            continue
        timestamp = int(timestamps[index])
        if last_ts is not None and timestamp - last_ts < min_refractory_ms:
            continue
        accepted.append(index)
        last_ts = timestamp
    return accepted


def select_decoder_peak_indices(scores, timestamps, threshold: float):
    """Select the same finite, elapsed-time peaks as StandardSkipDecoder."""
    if len(scores) != len(timestamps):
        raise ValueError("scores and timestamps must have equal length")
    if len(scores) < 3 or not math.isfinite(float(threshold)):
        return []
    accepted = []
    last_ts = None
    for index in range(1, len(scores) - 1):
        timestamp = int(timestamps[index])
        prev_ts = int(timestamps[index - 1])
        if timestamp <= prev_ts or timestamp - prev_ts > DECODER_MAX_CAPTURE_GAP_MS:
            last_ts = None
        prev_val = float(scores[index - 1])
        cur_val = float(scores[index])
        next_val = float(scores[index + 1])
        if (
            math.isfinite(prev_val)
            and math.isfinite(cur_val)
            and math.isfinite(next_val)
            and cur_val >= float(threshold)
            and cur_val >= prev_val
            and cur_val > next_val
        ):
            if last_ts is None or timestamp - last_ts >= DECODER_MIN_REFRACTORY_MS:
                accepted.append(index)
                last_ts = timestamp
    return accepted


def decode_session_peaks(
    scores,
    features,
    timestamps,
    session_start: int,
    session_end: int,
    *,
    is_ijrc: bool,
    threshold: float,
    min_kinematic_lift: float = 0.020,
    min_hip_lift: float = 0.012,
    min_distal_conf: float = 0.40,
    min_wrist_activity: float = 0.0,
    session_consensus: bool = True,
    candidate_peaks=None,
    consensus_fn=None,
) -> tuple[list[int], int]:
    """Shared session decoder: physical consensus gate first, then 100 ms refractory floor."""
    dist = 3 if is_ijrc else 5
    if candidate_peaks is None:
        if session_consensus and not is_ijrc:
            candidate_peaks = standard_peak_candidates(scores, threshold)
        else:
            from scipy.signal import find_peaks
            candidate_peaks = find_peaks(scores, height=threshold, distance=dist)[0]
    raw_count = len(candidate_peaks)
    gate_args = dict(min_kinematic_lift=min_kinematic_lift,
                     min_hip_lift=min_hip_lift, min_distal_conf=min_distal_conf,
                     is_ijrc=is_ijrc)
    enabled = min_kinematic_lift > 0 or min_hip_lift > 0 or min_distal_conf > 0
    gate_fn = consensus_fn if consensus_fn is not None else passes_peak_consensus_gate
    gated = []
    for local_peak in candidate_peaks:
        p = int(local_peak)
        global_peak = session_start + p
        lo = max(session_start, global_peak - 7)
        hi = min(session_end, global_peak + 8)
        window = features[lo:hi]
        if session_consensus:
            ok = gate_fn(window, float(scores[p]), min_model_score=threshold,
                         min_wrist_activity=min_wrist_activity, **gate_args)
        else:
            ok = (not enabled) or passes_kinematic_jump_gate(window, **gate_args)
        if ok:
            gated.append(global_peak)
    return elapsed_refractory_peaks(gated, timestamps), raw_count


STUDIO_ONNX_CHUNK_FRAMES = 900
STUDIO_ONNX_OVERLAP_FRAMES = 60


def run_studio_onnx_chunked(
    sess,
    in_name: str,
    x_seq,
    *,
    chunk_frames: int = STUDIO_ONNX_CHUNK_FRAMES,
    overlap_frames: int = STUDIO_ONNX_OVERLAP_FRAMES,
):
    """[SSOT-03] Mirror Android `StudioOnnxTemporalCore.kt` 900-frame triangular overlap-add
    and frame-length-weighted `clip_gate_prob` aggregation bit-for-bit.
    """
    import numpy as np

    x_arr = np.asarray(x_seq, dtype=np.float32)
    n = int(x_arr.shape[0])
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32), None
    if n <= chunk_frames or overlap_frames <= 0 or chunk_frames <= 2 * overlap_frames:
        outs = sess.run(None, {in_name: x_arr[None, :, :]})
        logits = np.asarray(outs[0][0], dtype=np.float32)
        gate_prob = float(np.clip(np.asarray(outs[1]).reshape(-1)[0], 0.0, 1.0)) if len(outs) > 1 else None
        return logits, gate_prob

    step = chunk_frames - 2 * overlap_frames
    accum = None
    weights = np.zeros(n, dtype=np.float64)
    gate_w_sum = 0.0
    gate_w_tot = 0
    start = 0
    while start < n:
        end = min(n, start + chunk_frames)
        length = end - start
        outs = sess.run(None, {in_name: x_arr[start:end][None, :, :]})
        chunk_logits = np.asarray(outs[0][0], dtype=np.float32)
        if accum is None:
            accum = np.zeros((n, int(chunk_logits.shape[1])), dtype=np.float64)
        idx = np.arange(length, dtype=np.float64)
        w_left = np.where((start > 0) & (idx < overlap_frames), (idx + 1.0) / float(overlap_frames + 1), 1.0)
        w_right = np.where((end < n) & (idx >= length - overlap_frames), (float(length) - idx) / float(overlap_frames + 1), 1.0)
        w = np.minimum(w_left, w_right)
        accum[start:end] += chunk_logits.astype(np.float64) * w[:, None]
        weights[start:end] += w
        if len(outs) > 1:
            gp = float(np.clip(np.asarray(outs[1]).reshape(-1)[0], 0.0, 1.0))
            if math.isfinite(gp):
                gate_w_sum += gp * float(length)
                gate_w_tot += length
        if end >= n:
            break
        start += step

    safe_w = np.where(weights > 0.0, weights, 1.0)
    merged = (accum / safe_w[:, None]).astype(np.float32)
    gate_prob = float(gate_w_sum / float(gate_w_tot)) if gate_w_tot > 0 else None
    return merged, gate_prob


def decode_offline_rust_ssot(
    logits,
    timestamps,
    *,
    threshold: float = 0.65,
    active_weight: float = 0.65,
    min_refractory_ms: int = DECODER_MIN_REFRACTORY_MS,
    min_distal_conf: float = 0.0,
    distal_conf=None,
    offline_split_gap_ms: int = 1500,
    rust_module=None,
) -> list[int]:
    """[SSOT-04] Pure Freestyle zero-heuristic Rust SSoT decoder (`py_decode_offline_viterbi_dp`).

    Matches Android `ModeDecoder.kt` -> Rust `dsp.rs:decode_offline_viterbi_dp` with zero legacy
    kinematic flags (`flags=0`, `min_kinematic_lift=0.0`, `min_hip_lift=0.0`).
    """
    import numpy as np

    mod = rust_module
    if mod is None:
        import jumpvex_core as mod  # type: ignore

    arr = np.asarray(logits, dtype=np.float32)
    n = int(arr.shape[0])
    if n < 3:
        return []
    probs = 1.0 / (1.0 + np.exp(-np.clip(arr, -30.0, 30.0)))
    p_jump = probs[:, 0].astype(np.float32, copy=False)
    p_active = probs[:, 3].astype(np.float32, copy=False) if probs.shape[1] > 3 else np.ones(n, dtype=np.float32)
    p_trip = probs[:, 4].astype(np.float32, copy=False) if probs.shape[1] > 4 else np.zeros(n, dtype=np.float32)
    ts_i64 = np.asarray(timestamps[:n], dtype=np.int64)
    zeros_f32 = np.zeros(n, dtype=np.float32)
    dc_f32 = (
        np.asarray(distal_conf[:n], dtype=np.float32)
        if distal_conf is not None
        else np.ones(n, dtype=np.float32)
    )
    zeros_u8 = np.zeros(n, dtype=np.uint8)
    kept = mod.py_decode_offline_viterbi_dp(
        ts_i64,
        p_jump,
        p_active,
        p_trip,
        zeros_f32,
        dc_f32,
        zeros_u8,
        float(threshold),
        float(active_weight),
        int(min_refractory_ms),
        0.0,
        0.0,
        float(min_distal_conf),
        0.72,
        int(offline_split_gap_ms),
    )
    return [int(x) for x in kept]


def evaluate_mini_var_rust_ssot(
    pose_prob: float,
    handle_prob: float | None = None,
    audio_whip_prob: float | None = None,
    *,
    global_gate_prob: float | None = None,
    rust_module=None,
    **kwargs,
):
    """[SSOT-05] Delegate Mini-VAR gate evaluation directly to Rust `py_evaluate_mini_var_gate`."""
    mod = rust_module
    if mod is None:
        import jumpvex_core as mod  # type: ignore
    return mod.py_evaluate_mini_var_gate(
        pose_prob=float(pose_prob),
        handle_prob=handle_prob,
        audio_whip_prob=audio_whip_prob,
        global_gate_prob=global_gate_prob,
        **kwargs,
    )


def run_onnx_holdout_inference(
    features_bin: Path,
    studio_onnx: Path,
    entries: list[dict[str, Any]],
    thresh: float = 0.54,
    min_kinematic_lift: float = 0.020,
    min_hip_lift: float = 0.012,
    min_distal_conf: float = 0.40,
    min_wrist_activity: float = 0.0,
    verbose: bool = False,
    session_consensus: bool = False,
    use_rust_ssot: bool = False,
    active_weight: float = 0.65,
) -> list[dict[str, Any]]:
    """Run Studio ONNX inference with [AI-02]/[CAM-02] distal confidence & bilateral hip-lift gate."""
    import numpy as np
    import onnxruntime as ort
    from scipy.signal import find_peaks
    from train_v18 import load_features_v18

    records = load_features_v18(features_bin)
    rec_by_name = {r["name"]: r for r in records}
    sess = ort.InferenceSession(str(studio_onnx), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    scored: list[dict[str, Any]] = []
    for entry in entries:
        fname = entry["filename"]
        rec = rec_by_name.get(fname)
        if rec is None:
            raise KeyError(f"Hold-out video missing from {features_bin}: {fname}")
        x_raw = np.asarray(rec["feats"], dtype=np.float32)
        timestamps = rec["ts"]
        if int(rec.get("is_ijrc", 0)) == 1:
            dist = 3
        else:
            dist = 5

        gated_peaks: list[int] = []
        raw_peak_count = 0
        sessions = (
            studio_session_ranges(timestamps, features=x_raw)
            if session_consensus
            else [(0, len(x_raw))]
        )
        for session_start, session_end in sessions:
            session_x = x_raw[session_start:session_end]
            if len(session_x) < 3:
                continue
            logits, _gate_prob = run_studio_onnx_chunked(sess, in_name, session_x)
            if use_rust_ssot:
                local_ts = timestamps[session_start:session_end]
                local_dc = x_raw[session_start:session_end, 15] if x_raw.shape[1] > 15 else None
                rel_peaks = decode_offline_rust_ssot(
                    logits,
                    local_ts,
                    threshold=thresh,
                    active_weight=active_weight,
                    min_distal_conf=min_distal_conf,
                    distal_conf=local_dc,
                )
                session_accepted = [session_start + p for p in rel_peaks]
                session_raw = len(session_accepted)
            else:
                score = aggregate_jump_scores(logits, is_ijrc=(dist == 3))
                session_accepted, session_raw = decode_session_peaks(
                    score, x_raw, timestamps, session_start, session_end,
                    is_ijrc=(dist == 3),
                    threshold=thresh,
                    min_kinematic_lift=min_kinematic_lift,
                    min_hip_lift=min_hip_lift,
                    min_distal_conf=min_distal_conf,
                    min_wrist_activity=min_wrist_activity,
                    session_consensus=session_consensus,
                )
            raw_peak_count += session_raw
            gated_peaks.extend(session_accepted)

        pred_jumps = len(gated_peaks)

        scored.append(
            {
                "filename": fname,
                "gt_jumps": int(entry["gt_jumps"]),
                "pred_jumps": pred_jumps,
                "raw_peaks": int(raw_peak_count),
            }
        )

    if verbose:
        by_err = sorted(scored, key=lambda r: abs(r["pred_jumps"] - r["gt_jumps"]), reverse=True)
        print("[AI-04] Top-5 hold-out errors (filename | gt -> pred [raw]):")
        for row in by_err[:5]:
            diff = row["pred_jumps"] - row["gt_jumps"]
            print(
                f"  - {row['filename']}: gt={row['gt_jumps']} pred={row['pred_jumps']} "
                f"(diff={diff:+d}, raw={row['raw_peaks']})"
            )
    return scored


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="[AI-04] Strict Hold-Out Gate verifier")
    parser.add_argument("--session-consensus", action="store_true",
                        help="Experimental AI-08 session splitting and consensus decoder")
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "dataset",
        help="Path to training/dataset directory",
    )
    parser.add_argument(
        "--predictions-json",
        type=Path,
        default=None,
        help="Optional JSON file mapping filename -> pred_jumps to score against Release Gate",
    )
    parser.add_argument(
        "--features-bin",
        type=Path,
        default=None,
        help="Optional extracted hold-out .jvxbin file for end-to-end ONNX Release Gate evaluation",
    )
    parser.add_argument(
        "--studio-onnx",
        type=Path,
        default=None,
        help="Path to studio_temporal_v18.onnx for end-to-end Release Gate evaluation",
    )
    parser.add_argument(
        "--thresh",
        type=float,
        default=0.54,
        help="Peak detection threshold for Studio ONNX inference (default: 0.54)",
    )
    parser.add_argument(
        "--min-kinematic-lift",
        type=float,
        default=0.020,
        help="[AI-02] Minimum torso-normalized ankle bidirectional bounce prominence per peak (default: 0.020)",
    )
    parser.add_argument(
        "--min-hip-lift",
        type=float,
        default=0.012,
        help="[AI-02] Minimum torso-normalized hip bidirectional bounce prominence per peak (default: 0.012)",
    )
    parser.add_argument(
        "--min-distal-conf",
        type=float,
        default=0.40,
        help="[AI-02]/[CAM-02] Minimum meanDistalConf around peak (default: 0.40)",
    )
    parser.add_argument(
        "--min-wrist-activity",
        type=float,
        default=0.0,
        help="[AI-08] Minimum wrist span/cross bidirectional prominence when audio support is absent (default: 0.0)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print top-5 per-video error forensics",
    )
    parser.add_argument(
        "--rust-ssot",
        action="store_true",
        help="[SSOT-04] Use bit-exact Rust py_decode_offline_viterbi_dp (Pure Freestyle zero-heuristics)",
    )
    parser.add_argument(
        "--check-only",
        action="store_true",
        help="Only verify zero data leakage and manifest/GT parity",
    )
    args = parser.parse_args(argv)

    leaks = verify_zero_leakage(args.dataset_dir)
    if leaks:
        print(f"HOLD-OUT LEAKAGE DETECTED ({len(leaks)}): {leaks}", file=sys.stderr)
        return 1

    entries = load_holdout_entries(args.dataset_dir)
    neg_count = sum(1 for e in entries if e["gt_jumps"] == 0)
    print(f"[AI-04] HOLD-OUT INTEGRITY PASS: {len(entries)} videos ({neg_count} negative), 0 leaks.")

    if args.check_only:
        return 0

    if args.features_bin is not None and args.studio_onnx is not None:
        scored = run_onnx_holdout_inference(
            features_bin=args.features_bin,
            studio_onnx=args.studio_onnx,
            entries=entries,
            thresh=args.thresh,
            min_kinematic_lift=args.min_kinematic_lift,
            min_hip_lift=args.min_hip_lift,
            min_distal_conf=args.min_distal_conf,
            min_wrist_activity=args.min_wrist_activity,
            verbose=args.verbose,
            session_consensus=args.session_consensus,
            use_rust_ssot=args.rust_ssot,
        )
        summary = evaluate_release_gate(scored)
        print(json.dumps(summary, indent=2))
        return 0 if summary["passed"] else 2

    if args.predictions_json is None:
        return 0

    preds = json.loads(args.predictions_json.read_text(encoding="utf-8"))
    scored = [
        {
            "filename": e["filename"],
            "gt_jumps": e["gt_jumps"],
            "pred_jumps": int(preds[e["filename"]]),
        }
        for e in entries
    ]
    summary = evaluate_release_gate(scored)
    print(json.dumps(summary, indent=2))
    return 0 if summary["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
