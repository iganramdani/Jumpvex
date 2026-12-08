#!/usr/bin/env python3
"""[AI-08] Grouped K-Fold CV splits, reviewed negative-interval target masking, and mined hard-negative weighting."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def _base_video_name(name: str) -> str:
    return name[:-6] if name.endswith("#mlkit") else name


def _safe_timestamps_ms(timestamps_ms: Any) -> np.ndarray:
    """Convert timestamps without warnings; non-finite values never match intervals."""
    raw = np.asarray(timestamps_ms)
    if raw.ndim != 1:
        raw = raw.reshape(-1)
    if np.issubdtype(raw.dtype, np.integer):
        return raw.astype(np.int64, copy=False)
    values = np.asarray(raw, dtype=np.float64)
    finite = np.isfinite(values)
    safe = np.zeros(len(values), dtype=np.int64)
    if np.any(finite):
        bounds = np.iinfo(np.int64)
        safe[finite] = np.clip(values[finite], bounds.min, bounds.max).astype(np.int64)
    return safe


def load_verified_groups_map(path: Path) -> dict[str, str]:
    """Load verified_groups.csv mapping both base filename and '#mlkit' alias to source group."""
    if not path.is_file():
        return {}
    groups: dict[str, str] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            fname = (row.get("filename") or "").strip()
            grp = (row.get("athlete_group") or row.get("source_group") or "").strip()
            if not fname or not grp:
                continue
            base = _base_video_name(fname)
            if base in groups and groups[base] != grp:
                raise ValueError(f"Conflicting source groups for {base}")
            groups[base] = grp
            groups[f"{base}#mlkit"] = grp
    return groups


def load_negative_intervals_map(path: Path) -> dict[str, list[tuple[int, int]]]:
    """Load half-open [start_ms, end_ms) reviewed negative intervals keyed by base filename."""
    if not path.is_file():
        return {}
    neg_by_video: dict[str, list[tuple[int, int]]] = {}
    with path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            label = (row.get("label") or "").strip().lower()
            if label != "negative":
                continue
            fname = _base_video_name((row.get("filename") or "").strip())
            if not fname:
                continue
            start_ms = int(float(row["start_ms"]))
            end_ms = int(float(row["end_ms"]))
            if end_ms > start_ms:
                neg_by_video.setdefault(fname, []).append((start_ms, end_ms))
    return neg_by_video


def load_mined_negative_peaks_map(path: Path) -> dict[str, list[int]]:
    """Load mined hard-negative peak timestamps (ms) from mined_negatives_ai08.json keyed by base filename."""
    if not path.is_file():
        return {}
    payload = json.loads(path.read_text(encoding="utf-8"))
    peaks_by_video: dict[str, list[int]] = {}
    for cand in payload.get("candidates", []):
        fname = _base_video_name(str(cand.get("filename") or "").strip())
        if not fname:
            continue
        ts_ms = cand.get("timestamp_ms")
        if ts_ms is not None:
            peaks_by_video.setdefault(fname, []).append(int(round(float(ts_ms))))
    return peaks_by_video


def build_grouped_kfold_splits(
    records: list[dict[str, Any]],
    verified_groups: dict[str, str],
    n_splits: int = 5,
) -> list[tuple[list[int], list[int]]]:
    """Build deterministic leak-free grouped K-fold (train_indices, val_indices) splits."""
    if n_splits < 2:
        raise ValueError(f"n_splits must be >= 2, got {n_splits}")

    group_to_indices: dict[str, list[int]] = {}
    for idx, rec in enumerate(records):
        name = str(rec["name"])
        base = _base_video_name(name)
        if (name in verified_groups and base in verified_groups
                and verified_groups[name] != verified_groups[base]):
            raise ValueError(f"Conflicting source groups for {base}")
        grp = verified_groups.get(name) or verified_groups.get(_base_video_name(name))
        if not grp:
            raise ValueError(f"Record missing verified group: {name}")
        group_to_indices.setdefault(grp, []).append(idx)

    if len(group_to_indices) < n_splits:
        raise ValueError(
            f"Cannot build {n_splits} folds from only {len(group_to_indices)} unique groups"
        )

    # Greedy size-balanced assignment of sorted groups to folds (deterministic)
    sorted_groups = sorted(
        group_to_indices.items(),
        key=lambda kv: (-len(kv[1]), kv[0]),
    )
    fold_val: list[list[int]] = [[] for _ in range(n_splits)]
    for _, idxs in sorted_groups:
        target_fold = min(range(n_splits), key=lambda f: (len(fold_val[f]), f))
        fold_val[target_fold].extend(idxs)

    all_indices = set(range(len(records)))
    folds: list[tuple[list[int], list[int]]] = []
    for val_idxs in fold_val:
        val_sorted = sorted(val_idxs)
        train_sorted = sorted(all_indices - set(val_sorted))
        folds.append((train_sorted, val_sorted))
    return folds


def mask_negative_interval_targets(
    video_name: str,
    timestamps_ms: Any,
    targets: np.ndarray,
    negative_intervals_by_video: dict[str, list[tuple[int, int]]],
) -> np.ndarray:
    """Zero jump/step/active channels [0:4] for frames inside reviewed half-open [start_ms, end_ms) negative intervals."""
    out = np.array(targets, dtype=np.float32, copy=True)
    intervals = negative_intervals_by_video.get(_base_video_name(video_name))
    if not intervals or len(timestamps_ms) == 0:
        return out
    ts = _safe_timestamps_ms(timestamps_ms)
    for start_ms, end_ms in intervals:
        mask = (ts >= start_ms) & (ts < end_ms)
        if np.any(mask):
            out[mask, 0:4] = 0.0
    return out


def compute_mined_negative_window_boost(
    video_name: str,
    timestamps_ms: Any,
    start_idx: int,
    end_idx: int,
    mined_peaks_by_video: dict[str, list[int]],
    boost_factor: float = 2.0,
) -> float:
    """Return boost_factor (>1.0) if [start_idx, end_idx) overlaps any mined hard-negative peak timestamp."""
    if boost_factor <= 1.0 or end_idx <= start_idx:
        return 1.0
    peaks = mined_peaks_by_video.get(_base_video_name(video_name))
    if not peaks or len(timestamps_ms) == 0:
        return 1.0
    lo_ts = int(timestamps_ms[start_idx])
    hi_ts = int(timestamps_ms[end_idx - 1])
    for peak_ms in peaks:
        if lo_ts <= peak_ms <= hi_ts:
            return float(boost_factor)
    return 1.0


def build_negative_frame_weights(
    video_name: str,
    timestamps_ms: Any,
    negative_intervals_by_video: dict[str, list[tuple[int, int]]],
    mined_peaks_by_video: dict[str, list[int]],
    neg_interval_weight: float = 1.0,
    mined_peak_weight: float = 1.0,
    peak_radius_ms: int = 200,
) -> np.ndarray:
    """Build per-frame loss weights emphasizing reviewed negative intervals and mined hard-negative peaks."""
    ts = _safe_timestamps_ms(timestamps_ms)
    weights = np.ones(len(ts), dtype=np.float32)
    if len(ts) == 0:
        return weights
    base = _base_video_name(video_name)
    for start_ms, end_ms in negative_intervals_by_video.get(base, ()):
        mask = (ts >= start_ms) & (ts < end_ms)
        if np.any(mask):
            weights[mask] = np.maximum(weights[mask], np.float32(neg_interval_weight))
    for peak_ms in mined_peaks_by_video.get(base, ()):
        mask = np.abs(ts - int(peak_ms)) <= int(peak_radius_ms)
        if np.any(mask):
            weights[mask] = np.maximum(weights[mask], np.float32(mined_peak_weight))
    return weights


def build_reviewed_negative_mask(
    video_name: str,
    timestamps_ms: Any,
    negative_intervals_by_video: dict[str, list[tuple[int, int]]],
) -> np.ndarray:
    """Return float32 mask (1.0 inside reviewed half-open [start_ms, end_ms) negative intervals, 0.0 elsewhere)."""
    ts = _safe_timestamps_ms(timestamps_ms)
    mask_out = np.zeros(len(ts), dtype=np.float32)
    if len(ts) == 0:
        return mask_out
    base = _base_video_name(video_name)
    for start_ms, end_ms in negative_intervals_by_video.get(base, ()):
        in_iv = (ts >= start_ms) & (ts < end_ms)
        if np.any(in_iv):
            mask_out[in_iv] = 1.0
    return mask_out
