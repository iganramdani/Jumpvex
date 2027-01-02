#!/usr/bin/env python3
"""Per-video channel X-Ray diagnostics for OOF Studio logits (pure NumPy, zero torch)."""

from __future__ import annotations

import argparse
import csv
import json
from bisect import bisect_left, insort
from pathlib import Path
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    clean = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=16.0, neginf=-16.0)
    return 1.0 / (1.0 + np.exp(-np.clip(clean, -16.0, 16.0)))


def _is_ijrc_map(manifest_path: Path | None) -> dict[str, bool]:
    if manifest_path is None or not manifest_path.exists():
        return {}
    lines = [ln for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return {}
    out: dict[str, bool] = {}
    header_cols = [c.strip().lower() for c in lines[0].split("\t")]
    if "is_ijrc" in header_cols:
        ijrc_idx = header_cols.index("is_ijrc")
        name_idx = (
            header_cols.index("file_name")
            if "file_name" in header_cols
            else (header_cols.index("filename") if "filename" in header_cols else (1 if len(header_cols) > 1 else 0))
        )
        for line in lines[1:]:
            cols = line.strip().split("\t")
            if len(cols) > max(name_idx, ijrc_idx):
                fname = cols[name_idx].strip()
                if fname:
                    out[fname] = cols[ijrc_idx].strip().lower() in ("1", "true", "yes")
        return out

    # Headerless 7-column manifest_all.tsv: cols[0]=stem, cols[1]=filename, cols[4]=pose_path (NOT is_ijrc).
    for line in lines:
        cols = line.strip().split("\t")
        if len(cols) < 2:
            continue
        stem = cols[0].strip()
        fname = cols[1].strip()
        if not fname:
            continue
        stem_l = stem.lower()
        fname_l = fname.lower()
        out[fname] = stem_l.startswith("ijrc") or fname_l.startswith("ijrc") or "_ijrc" in fname_l
    return out


def _load_neg_intervals(intervals_path: Path | None) -> dict[str, list[tuple[int, int]]]:
    if intervals_path is None or not intervals_path.exists():
        return {}
    out: dict[str, list[tuple[int, int]]] = {}
    with intervals_path.open("r", encoding="utf-8", newline="") as fh:
        for row in csv.DictReader(fh):
            if (row.get("label") or "").strip().lower() != "negative":
                continue
            fn = (row.get("filename") or "").strip().removesuffix("#mlkit")
            try:
                s_ms = int(float(row["start_ms"]))
                e_ms = int(float(row["end_ms"]))
            except (KeyError, TypeError, ValueError):
                continue
            if fn and e_ms > s_ms:
                out.setdefault(fn, []).append((s_ms, e_ms))
    return out


def _load_oof_diag_map(oof_diag_paths: list[Path] | None) -> dict[str, dict[str, Any]]:
    merged: dict[str, dict[str, Any]] = {}
    for p in oof_diag_paths or []:
        if not p.exists():
            continue
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            continue
        vids = (loaded or {}).get("videos") if isinstance(loaded, dict) else None
        if isinstance(vids, dict):
            merged.update(vids)
    return merged


def _pearson_corr(a: np.ndarray, b: np.ndarray) -> float | None:
    arr_a = np.asarray(a, dtype=np.float64).ravel()
    arr_b = np.asarray(b, dtype=np.float64).ravel()
    if arr_a.size != arr_b.size or arr_a.size < 8:
        return None
    finite = np.isfinite(arr_a) & np.isfinite(arr_b)
    if int(np.sum(finite)) < 8:
        return None
    af = arr_a[finite]
    bf = arr_b[finite]
    da = af - float(np.mean(af))
    db = bf - float(np.mean(bf))
    std_a = float(np.sqrt(np.mean(da * da)))
    std_b = float(np.sqrt(np.mean(db * db)))
    if not (np.isfinite(std_a) and np.isfinite(std_b)) or std_a < 1e-12 or std_b < 1e-12:
        return None
    r = float(np.mean(da * db) / (std_a * std_b))
    if not np.isfinite(r):
        return None
    return round(max(-1.0, min(1.0, r)), 4)


def _quantiles_p50_p95_max(vals: np.ndarray, *, include_mean: bool = False) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        out = {"p50": 0.0, "p95": 0.0, "max": 0.0}
        if include_mean:
            out["mean"] = 0.0
        return out
    out = {
        "p50": round(float(np.percentile(finite, 50)), 4),
        "p95": round(float(np.percentile(finite, 95)), 4),
        "max": round(float(np.max(finite)), 4),
    }
    if include_mean:
        out["mean"] = round(float(np.mean(finite)), 4)
    return out


def _safe_median(values: list[Any]) -> float | None:
    finite = [float(v) for v in values if isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(float(v))]
    if not finite:
        return None
    return round(float(np.median(finite)), 4)


def summarize_slice_logits(
    logits: np.ndarray,
    mask: np.ndarray | None = None,
    *,
    is_ijrc: bool = False,
) -> dict[str, Any]:
    """Summarize p50/p95/max quantiles for a masked slice (e.g. pause_in_pos) without crashing on empty/NaN."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 4:
        return {"n_frames": 0}
    if mask is not None:
        m = np.asarray(mask, dtype=bool).ravel()
        if m.size != arr.shape[0] or not bool(np.any(m)):
            return {"n_frames": 0}
        arr = arr[m]
    probs = _sigmoid(arr)
    p0 = probs[:, 0]
    p12 = np.maximum(probs[:, 1], probs[:, 2])
    p3 = probs[:, 3]
    agg = p12 * (0.30 + 0.70 * p3) if is_ijrc else p0 * (0.35 + 0.65 * p3)
    corr = _pearson_corr(p0, p3)
    return {
        "n_frames": int(arr.shape[0]),
        "p0": _quantiles_p50_p95_max(p0),
        "p12": _quantiles_p50_p95_max(p12),
        "p3": _quantiles_p50_p95_max(p3, include_mean=True),
        "agg": _quantiles_p50_p95_max(agg),
        "corr_p0_p3": corr,
        "p0_p3_pearson": corr,
    }


def _pause_mask_from_intervals(
    n_frames: int,
    intervals_ms: list[tuple[int, int]],
    *,
    fps: float = 30.0,
) -> np.ndarray:
    mask = np.zeros(max(0, int(n_frames)), dtype=bool)
    if n_frames <= 0 or not intervals_ms or fps <= 0.0:
        return mask
    frame_ms = np.arange(n_frames, dtype=np.float64) * (1000.0 / float(fps))
    for s_ms, e_ms in intervals_ms:
        mask |= (frame_ms >= float(s_ms)) & (frame_ms < float(e_ms))
    return mask


def _assert_zero_holdout_leakage(oof_names: set[str], holdout_manifest: Path | None) -> None:
    if holdout_manifest is None or not holdout_manifest.exists():
        return
    reserved = {
        line.split("\t")[1].strip()
        for line in holdout_manifest.read_text(encoding="utf-8").splitlines()
        if len(line.split("\t")) >= 2
    }
    overlap = sorted({n.removesuffix("#mlkit") for n in oof_names} & reserved)
    if overlap:
        raise ValueError(f"Zero-leakage violation: holdout20 videos present in OOF set: {overlap[:5]}")


def summarize_video_logits(
    logits: np.ndarray,
    *,
    is_ijrc: bool,
    threshold: float = 0.45,
) -> dict[str, Any]:
    """Compute per-channel probability summary and aggregate jump score diagnostics."""
    arr = np.asarray(logits, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[0] == 0 or arr.shape[1] < 4:
        return {
            "frames": 0,
            "p0_p50": 0.0,
            "p0_p95": 0.0,
            "p0_max": 0.0,
            "p12_p50": 0.0,
            "p12_p95": 0.0,
            "p12_max": 0.0,
            "p3_p50": 0.0,
            "p3_mean": 0.0,
            "p3_p95": 0.0,
            "p3_at_peak_p50": None,
            "p3_at_valley_p50": None,
            "p3_notch_delta": None,
            "corr_p0_p3": None,
            "p0_p3_pearson": None,
            "agg_p95": 0.0,
            "agg_max": 0.0,
            "frames_ge_thresh": 0,
            "diagnosis": "empty",
        }
    probs = _sigmoid(arr)
    p0 = probs[:, 0]
    p12 = np.maximum(probs[:, 1], probs[:, 2])
    p3 = probs[:, 3]
    agg = p12 * (0.30 + 0.70 * p3) if is_ijrc else p0 * (0.35 + 0.65 * p3)

    p0_p50, p0_p95 = float(np.percentile(p0, 50)), float(np.percentile(p0, 95))
    p12_p50, p12_p95 = float(np.percentile(p12, 50)), float(np.percentile(p12, 95))
    p3_p50, p3_mean = float(np.percentile(p3, 50)), float(np.mean(p3))
    agg_p95 = float(np.percentile(agg, 95))
    n_ge = int(np.sum(agg >= float(threshold)))
    pk_m, vl_m = p0 >= 0.50, p0 < 0.15
    p3_at_peak = round(float(np.median(p3[pk_m])), 4) if bool(np.any(pk_m)) else None
    p3_at_valley = round(float(np.median(p3[vl_m])), 4) if bool(np.any(vl_m)) else None
    p3_notch_delta = (
        round(p3_at_peak - p3_at_valley, 4)
        if (p3_at_peak is not None and p3_at_valley is not None)
        else None
    )
    corr_p0_p3 = _pearson_corr(p0, p3)

    primary_p95 = p12_p95 if is_ijrc else p0_p95
    if primary_p95 >= float(threshold) and agg_p95 < float(threshold):
        diagnosis = "p3_suppressed"
    elif (corr_p0_p3 is not None and corr_p0_p3 < -0.25) or (
        p3_notch_delta is not None and p3_notch_delta < -0.15
    ):
        diagnosis = "p3_peak_notch"
    elif is_ijrc and p0_p95 >= float(threshold) and p12_p95 < float(threshold):
        diagnosis = "p12_starved_p0_ok"
    elif primary_p95 < float(threshold):
        diagnosis = "low_peak_prob"
    else:
        diagnosis = "above_thresh_gate_or_count"

    return {
        "frames": int(arr.shape[0]),
        "p0_p50": round(p0_p50, 3),
        "p0_p95": round(p0_p95, 3),
        "p0_max": round(float(np.max(p0)), 3),
        "p12_p50": round(p12_p50, 3),
        "p12_p95": round(p12_p95, 3),
        "p12_max": round(float(np.max(p12)), 3),
        "p3_p50": round(p3_p50, 3),
        "p3_mean": round(p3_mean, 3),
        "p3_p95": round(float(np.percentile(p3, 95)), 3),
        "p3_at_peak_p50": p3_at_peak,
        "p3_at_valley_p50": p3_at_valley,
        "p3_notch_delta": p3_notch_delta,
        "corr_p0_p3": corr_p0_p3,
        "p0_p3_pearson": corr_p0_p3,
        "agg_p95": round(agg_p95, 3),
        "agg_max": round(float(np.max(agg)), 3),
        "frames_ge_thresh": n_ge,
        "diagnosis": diagnosis,
    }


def _attribute_dead_positive(
    diag_entry: dict[str, Any] | None,
    stats: dict[str, Any],
    threshold: float,
) -> str:
    if diag_entry and "pos_active" in (diag_entry.get("slices") or {}):
        sl = diag_entry["slices"]["pos_active"]
        raw95 = float((sl.get("p0_raw") or {}).get("p95", 0.0))
        pv95 = float((sl.get("p0_post_veto") or {}).get("p95", 0.0))
        fin95 = float((sl.get("p0") or {}).get("p95", 0.0))
        agg95 = float((sl.get("agg") or {}).get("p95", 0.0))
        if raw95 < 0.20:
            return "backbone_dead"
        if raw95 >= threshold and pv95 < 0.30:
            return "veto_killed"
        if pv95 >= threshold and fin95 < 0.30:
            return "gate_killed"
        if fin95 >= threshold and agg95 < threshold:
            return "p3_killed"
        return "decoder_killed"
    if float(stats.get("p0_p95", 0.0)) < 0.20 and float(stats.get("p3_mean", 0.0)) < 0.20:
        return "backbone_dead"
    if float(stats.get("p0_p95", 0.0)) >= threshold and float(stats.get("agg_p95", 0.0)) < threshold:
        return "p3_killed"
    return "decoder_or_veto_unknown"


def build_xray_report(
    oof_scores_path: Path,
    summary_json_path: Path,
    manifest_path: Path | None = None,
    top_k_errors: int = 10,
    top_k_negatives: int = 8,
    intervals_path: Path | None = None,
    oof_diag_paths: list[Path] | None = None,
    holdout_manifest_path: Path | None = None,
) -> dict[str, Any]:
    """Cross-reference calibrate_ai08 summary top errors/negatives with raw OOF logits and Flight Recorder v2 diag."""
    summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
    ub = summary.get("unconstrained_best") or summary.get("best") or {}
    params = ub.get("parameters") or {}
    threshold = float(params.get("threshold", params.get("thresh", 0.45)))
    ijrc_lookup = _is_ijrc_map(manifest_path)
    neg_intervals = _load_neg_intervals(intervals_path)
    diag_map = _load_oof_diag_map(oof_diag_paths)
    error_rows: list[dict[str, Any]] = []
    neg_rows: list[dict[str, Any]] = []
    dead_positives: list[dict[str, Any]] = []
    alerts: list[dict[str, Any]] = []

    with np.load(oof_scores_path, allow_pickle=False) as oof:
        _assert_zero_holdout_leakage(set(oof.files), holdout_manifest_path)
        for item in (ub.get("top_error_videos") or [])[:top_k_errors]:
            fn = str(item.get("filename", ""))
            is_ijrc = bool(item.get("is_ijrc", ijrc_lookup.get(fn, False)))
            stats = (
                summarize_video_logits(oof[fn], is_ijrc=is_ijrc, threshold=threshold)
                if fn in oof.files
                else {"diagnosis": "missing_oof"}
            )
            gt_val = int(item.get("gt", 0))
            pred_val = int(item.get("pred", 0))
            d_entry = diag_map.get(fn)
            row: dict[str, Any] = {
                "filename": fn,
                "gt": gt_val,
                "pred": pred_val,
                "abs_err": int(item.get("abs_err", abs(pred_val - gt_val))),
                "is_ijrc": is_ijrc,
                **stats,
            }
            if d_entry:
                row["slices"] = d_entry.get("slices", {})
            if gt_val >= 20 and pred_val == 0:
                cause = _attribute_dead_positive(d_entry, stats, threshold)
                row["dead_positive_cause"] = cause
                dead_positives.append({
                    "filename": fn,
                    "gt": gt_val,
                    "pred": 0,
                    "attribution": cause,
                    "p0_p95": stats.get("p0_p95", 0.0),
                    "p3_mean": stats.get("p3_mean", 0.0),
                })
            error_rows.append(row)

        seen_neg: set[str] = set()
        for item in ub.get("top_offending_intervals") or []:
            fn = str(item.get("filename", ""))
            if not fn or fn in seen_neg:
                continue
            seen_neg.add(fn)
            if len(neg_rows) >= top_k_negatives:
                break
            is_ijrc = bool(ijrc_lookup.get(fn, False))
            stats = (
                summarize_video_logits(oof[fn], is_ijrc=is_ijrc, threshold=threshold)
                if fn in oof.files
                else {"diagnosis": "missing_oof"}
            )
            d_entry = diag_map.get(fn)
            base_fn = fn.removesuffix("#mlkit")
            has_diag_pause = bool(d_entry and "pause_in_pos" in (d_entry.get("slices") or {}))
            pause_slice: dict[str, Any] | None = None
            if has_diag_pause:
                pause_slice = d_entry["slices"]["pause_in_pos"]
            elif base_fn in neg_intervals and fn in oof.files:
                raw_logits = oof[fn]
                pmask = _pause_mask_from_intervals(raw_logits.shape[0], neg_intervals[base_fn])
                ps = summarize_slice_logits(raw_logits, pmask, is_ijrc=is_ijrc)
                if ps.get("n_frames", 0) > 0:
                    ps["source"] = "intervals_approx_30fps"
                    pause_slice = ps
            neg_rows.append({
                "filename": fn,
                "fp": int(item.get("false_peaks", item.get("fp", item.get("peaks", item.get("count", 0))))),
                "is_ijrc": is_ijrc,
                "has_reviewed_neg_intervals": base_fn in neg_intervals,
                "video_class": (d_entry or {}).get(
                    "video_class",
                    "pause_in_pos" if pause_slice is not None else "unknown",
                ),
                **({"pause_slice": pause_slice} if pause_slice is not None else {}),
                **stats,
            })

        corrs = [
            r["corr_p0_p3"]
            for r in error_rows
            if r.get("gt", 0) > 0 and r.get("corr_p0_p3") is not None
        ]
        if corrs and float(np.median(corrs)) < -0.25:
            mc = round(float(np.median(corrs)), 4)
            alerts.append({
                "code": "PEAK_NOTCH_P3_ANTICOUPLED",
                "severity": "CRITICAL",
                "scope": "xray_oof",
                "metric": "median_corr_p0_p3",
                "value": mc,
                "threshold": -0.25,
                "detail": f"Median corr(p0, p3)={mc:+.4f} across {len(corrs)} positive error videos",
            })
        if dead_positives:
            alerts.append({
                "code": "DEAD_POSITIVE_COLLAPSE",
                "severity": "CRITICAL",
                "scope": "xray_oof",
                "metric": "dead_pos_gt20",
                "value": float(len(dead_positives)),
                "threshold": 0.0,
                "detail": ", ".join(
                    f"{d['filename']}(GT={d['gt']}:{d['attribution']})" for d in dead_positives[:5]
                ),
            })

        slice_quantiles: dict[str, Any] = {}
        for skey in ("pos_active", "neg_video", "pause_in_pos"):
            ents = [
                v["slices"][skey]
                for v in diag_map.values()
                if isinstance(v, dict)
                and skey in (v.get("slices") or {})
                and isinstance(v["slices"][skey], dict)
                and v["slices"][skey].get("n_frames", 0) > 0
            ]
            if ents:
                slice_quantiles[skey] = {
                    "videos": len(ents),
                    "p0_p50_med": _safe_median([(e.get("p0") or {}).get("p50") for e in ents]),
                    "p0_p95_med": _safe_median([(e.get("p0") or {}).get("p95") for e in ents]),
                    "p0_max_med": _safe_median([(e.get("p0") or {}).get("max") for e in ents]),
                    "p12_p95_med": _safe_median([(e.get("p12") or {}).get("p95") for e in ents]),
                    "p3_mean_med": _safe_median([(e.get("p3") or {}).get("mean") for e in ents]),
                    "agg_p95_med": _safe_median([(e.get("agg") or {}).get("p95") for e in ents]),
                    "shuf_p95_med": _safe_median([(e.get("shuffle_prob") or {}).get("p95") for e in ents]),
                    "gate_p50_med": _safe_median([(e.get("gate_prob") or {}).get("p50") for e in ents]),
                }

    return {
        "schema_version": "fr_v2.0",
        "threshold": threshold,
        "top_error_xray": error_rows,
        "top_negative_xray": neg_rows,
        "dead_positives": dead_positives,
        "slice_quantiles": slice_quantiles,
        "alerts": alerts,
    }


def format_xray_table(report: dict[str, Any]) -> str:
    """Format a compact human-readable X-Ray table for Kaggle stdout logs."""
    thr = report.get("threshold", 0.45)
    lines = [f"=== X-RAY PER-CHANNEL OOF DIAGNOSTICS (threshold={thr:.2f}) ==="]
    lines.append("-- TOP ERROR VIDEOS --")
    lines.append(
        f"{'filename':34s} {'gt':>4s} {'pred':>4s} {'ij':>2s} | "
        f"{'p0_95':>5s} {'p12_95':>6s} {'p3_mu':>5s} {'ag_95':>5s} {'n>=th':>5s} | diagnosis"
    )
    for r in report.get("top_error_xray", []):
        lines.append(
            f"{r['filename'][:34]:34s} {r['gt']:4d} {r['pred']:4d} {int(r['is_ijrc']):2d} | "
            f"{r.get('p0_p95', 0.0):5.2f} {r.get('p12_p95', 0.0):6.2f} "
            f"{r.get('p3_mean', 0.0):5.2f} {r.get('agg_p95', 0.0):5.2f} "
            f"{r.get('frames_ge_thresh', 0):5d} | {r.get('diagnosis', '?')}"
        )
    lines.append("-- TOP OFFENDING NEGATIVES --")
    lines.append(
        f"{'filename':34s} {'fp':>4s} {'ij':>2s} | "
        f"{'p0_95':>5s} {'p12_95':>6s} {'p3_mu':>5s} {'ag_95':>5s} {'n>=th':>5s} | diagnosis"
    )
    for r in report.get("top_negative_xray", []):
        lines.append(
            f"{r['filename'][:34]:34s} {r['fp']:4d} {int(r['is_ijrc']):2d} | "
            f"{r.get('p0_p95', 0.0):5.2f} {r.get('p12_p95', 0.0):6.2f} "
            f"{r.get('p3_mean', 0.0):5.2f} {r.get('agg_p95', 0.0):5.2f} "
            f"{r.get('frames_ge_thresh', 0):5d} | {r.get('diagnosis', '?')}"
        )
    alerts = report.get("alerts") or []
    if alerts:
        lines.append("-- FORENSICS V2 ALERTS --")
        for a in alerts:
            lines.append(f"[{a.get('severity', '?')}] {a.get('code', '?')}: {a.get('detail', '')}")
    return "\n".join(lines)



DEFAULT_XRAY_THRESHOLDS: tuple[float, ...] = (0.45, 0.55, 0.65, 0.75, 0.80, 0.85)


def paired_bootstrap_compare(
    gt_counts: np.ndarray,
    err_base: np.ndarray,
    err_new: np.ndarray,
    fp_base: np.ndarray,
    fp_new: np.ndarray,
    *,
    n_bootstrap: int = 2000,
    n_perm: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Paired non-parametric bootstrap 95% CI + sign-flip permutation test on per-video deltas.

    Guards against small-N Winner's Curse and single-video seed luck when comparing a candidate
    against the reigning champion on identical OOF videos.
    """
    gt = np.asarray(gt_counts, dtype=np.float64).ravel()
    eb = np.asarray(err_base, dtype=np.float64).ravel()
    en = np.asarray(err_new, dtype=np.float64).ravel()
    fb = np.asarray(fp_base, dtype=np.float64).ravel()
    fn = np.asarray(fp_new, dtype=np.float64).ravel()
    n = int(gt.size)
    if n == 0 or not (eb.size == en.size == fb.size == fn.size == n):
        return {"videos": 0, "stat_verdict": "INSUFFICIENT_DATA"}

    def _strict_pct(g_arr: np.ndarray, e_arr: np.ndarray) -> float:
        s_gt = float(np.sum(g_arr))
        if s_gt <= 0.0:
            return 0.0
        return max(0.0, 100.0 * (1.0 - float(np.sum(e_arr)) / s_gt))

    obs_base_strict = _strict_pct(gt, eb)
    obs_new_strict = _strict_pct(gt, en)
    obs_d_strict = obs_new_strict - obs_base_strict
    obs_d_fp = int(np.sum(fn) - np.sum(fb))

    # Per-video paired error reduction: positive means new model has lower error than baseline.
    per_vid_err_gain = eb - en
    wins = int(np.sum(per_vid_err_gain > 0))
    losses = int(np.sum(per_vid_err_gain < 0))
    ties = n - wins - losses

    rng = np.random.default_rng(int(seed))
    boot_d_strict = np.empty(int(n_bootstrap), dtype=np.float64)
    boot_d_fp = np.empty(int(n_bootstrap), dtype=np.float64)
    for b in range(int(n_bootstrap)):
        idx = rng.integers(0, n, size=n)
        g_b = gt[idx]
        s_gt = float(np.sum(g_b))
        if s_gt > 0.0:
            sb = max(0.0, 100.0 * (1.0 - float(np.sum(eb[idx])) / s_gt))
            sn = max(0.0, 100.0 * (1.0 - float(np.sum(en[idx])) / s_gt))
            boot_d_strict[b] = sn - sb
        else:
            boot_d_strict[b] = 0.0
        boot_d_fp[b] = float(np.sum(fn[idx]) - np.sum(fb[idx]))

    ci_lo, ci_hi = np.percentile(boot_d_strict, [2.5, 97.5])
    fp_ci_lo, fp_ci_hi = np.percentile(boot_d_fp, [2.5, 97.5])
    prob_win = float(np.mean(boot_d_strict > 0.0))

    # Two-sided paired sign-flip permutation test on per-video error reduction.
    obs_mean_gain = float(np.mean(per_vid_err_gain))
    if np.all(per_vid_err_gain == 0.0):
        perm_p = 1.0
    else:
        signs = rng.choice(np.array([-1.0, 1.0]), size=(int(n_perm), n))
        perm_means = np.mean(signs * per_vid_err_gain[None, :], axis=1)
        perm_p = float((1 + int(np.sum(np.abs(perm_means) >= abs(obs_mean_gain)))) / (1 + int(n_perm)))

    if ci_lo > 0.0 and perm_p < 0.05:
        verdict = "SIGNIFICANT_WIN"
    elif ci_hi < 0.0 and perm_p < 0.05:
        verdict = "SIGNIFICANT_REGRESSION"
    elif obs_d_strict > 0.25 and prob_win >= 0.70:
        verdict = "DIRECTIONAL_WIN"
    elif obs_d_strict < -0.25 and prob_win <= 0.30:
        verdict = "DIRECTIONAL_REGRESSION"
    else:
        verdict = "NOISE_TIE"

    return {
        "videos": n,
        "base_strict_acc": round(obs_base_strict, 2),
        "new_strict_acc": round(obs_new_strict, 2),
        "delta_strict_pp": round(obs_d_strict, 2),
        "delta_strict_ci95": [round(float(ci_lo), 2), round(float(ci_hi), 2)],
        "prob_strict_win": round(prob_win, 4),
        "perm_p_value": round(perm_p, 4),
        "delta_fp": obs_d_fp,
        "delta_fp_ci95": [round(float(fp_ci_lo), 1), round(float(fp_ci_hi), 1)],
        "video_wtl": {"wins": wins, "ties": ties, "losses": losses},
        "stat_verdict": verdict,
    }


def _eval_per_video_metrics(
    prepared: list[Any],
    candidate: Any,
    neg_intervals: dict[str, list[tuple[int, int]]],
    cal_mod: Any,
    *,
    use_rust_ssot: bool = False,
    rust_module: Any = None,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for rec in prepared:
        peaks = (
            cal_mod.accepted_peaks(rec, candidate, use_rust_ssot=True, rust_module=rust_module)
            if use_rust_ssot
            else cal_mod.accepted_peaks(rec, candidate)
        )
        pred = len(peaks)
        gt = int(rec.gt_jumps)
        err = abs(pred - gt)
        base = str(rec.name).removesuffix("#mlkit")
        windows = neg_intervals.get(base, [])
        neg_fp = 0
        for pk in peaks:
            ts_ms = int(rec.timestamps[pk])
            if any(s <= ts_ms < e for s, e in windows):
                neg_fp += 1
        sess_scores = [np.asarray(sc, dtype=np.float64) for _, _, sc in (rec.sessions or []) if len(sc) > 0]
        if sess_scores:
            all_sc = np.concatenate(sess_scores)
            agg_p95 = float(np.percentile(all_sc, 95))
            agg_max = float(np.max(all_sc))
        else:
            agg_p95 = 0.0
            agg_max = 0.0
        rows.append(
            {
                "filename": base,
                "gt": gt,
                "pred": pred,
                "abs_err": err,
                "signed_err": pred - gt,
                "neg_fp": neg_fp,
                "has_neg_intervals": bool(windows),
                "agg_p95": round(agg_p95, 4),
                "agg_max": round(agg_max, 4),
            }
        )
    return rows



def _load_neg_category_metadata(dataset_dir: Path | None = None) -> dict[str, str]:
    """Load filename -> combined group/notes metadata from dataset CSVs (dynamic, zero hardcoded IDs)."""
    ds = dataset_dir if dataset_dir is not None else (Path(__file__).resolve().parent.parent / "dataset")
    if not ds.is_dir():
        return {}
    meta: dict[str, list[str]] = {}
    vg = ds / "verified_groups.csv"
    if vg.is_file():
        try:
            with vg.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    fn = (row.get("filename") or "").strip().removesuffix("#mlkit")
                    grp = (row.get("athlete_group") or "").strip()
                    if fn and grp:
                        meta.setdefault(fn, []).append(grp)
        except OSError:
            pass
    for csv_name in ("ground_truth_all_videos.csv", "ground_truth_new51_pseudo.csv"):
        fp = ds / csv_name
        if not fp.is_file():
            continue
        try:
            with fp.open("r", encoding="utf-8", newline="") as fh:
                for row in csv.DictReader(fh):
                    fn = (row.get("filename") or row.get("file_name") or "").strip().removesuffix("#mlkit")
                    notes = (row.get("notes") or "").strip()
                    if fn and notes:
                        meta.setdefault(fn, []).append(notes)
        except OSError:
            pass
    return {k: " ".join(v) for k, v in meta.items()}


def _classify_neg_video_category(
    filename: str,
    is_pause_in_pos: bool = False,
    *,
    meta_map: dict[str, str] | None = None,
) -> str:
    """Group negative FP videos into readable motion categories from dataset metadata (with clean filename fallback)."""
    if is_pause_in_pos:
        return "pause_in_pos"
    base = filename.removesuffix("#mlkit")
    meta_txt = (meta_map or {}).get(base, "")
    combined = f"{meta_txt} {base}".lower()
    if any(k in combined for k in ("boxing", "shadowbox", "ladder footwork", "almaskhan", "farxod")):
        return "boxing_or_footwork"
    if any(k in combined for k in ("warmup", "warm-up", "jumping jack", "high knee", "squat", "burpee", "cardio", "aerobic", "hiit")):
        return "cardio_or_warmup"
    if any(k in combined for k in ("shuffle", "suffle")):
        return "shuffle_dance"
    if any(k in combined for k in ("house-step", "dance", "rhythm-training", "magda-wronka", "footwork", "step")):
        return "dance_or_footwork"
    if "_0jump" in base.lower() and not any(k in base.lower() for k in ("one_shot", "oneshot")):
        return "shuffle_or_ig_0jump"
    if any(k in base.lower() for k in ("saveinta", "batch_process")):
        return "social_hard_neg"
    return "zero_jump_other"


def _compute_channel_logit_diagnostics(
    vid_rows: list[dict[str, Any]],
    raw_oof_logits: dict[str, np.ndarray] | None,
    base_oof_logits: dict[str, np.ndarray] | None = None,
) -> dict[str, Any] | None:
    """Compute separate p0 (jump) and p3 (veto/shuffle) quantile summaries and baseline deltas."""
    if not raw_oof_logits:
        return None

    def _stats_for_subset(fns: list[str], logits_map: dict[str, np.ndarray]) -> dict[str, Any]:
        p0_p95s: list[float] = []
        p0_p50s: list[float] = []
        p3_p50s: list[float] = []
        p3_p95s: list[float] = []
        for fn in fns:
            arr = logits_map.get(fn)
            if arr is None:
                continue
            a = np.asarray(arr, dtype=np.float64)
            if a.ndim != 2 or a.shape[0] == 0 or a.shape[1] < 4:
                continue
            probs = _sigmoid(a)
            p0_p50s.append(float(np.percentile(probs[:, 0], 50)))
            p0_p95s.append(float(np.percentile(probs[:, 0], 95)))
            p3_p50s.append(float(np.percentile(probs[:, 3], 50)))
            p3_p95s.append(float(np.percentile(probs[:, 3], 95)))
        return {
            "videos": len(p0_p95s),
            "p0_p50_med": _safe_median(p0_p50s),
            "p0_p95_med": _safe_median(p0_p95s),
            "p3_p50_med": _safe_median(p3_p50s),
            "p3_p95_med": _safe_median(p3_p95s),
        }

    pos_fns = [r["filename"] for r in vid_rows if r["gt"] > 0]
    neg_fns = [r["filename"] for r in vid_rows if r["gt"] == 0]
    dead_fns = [r["filename"] for r in vid_rows if r["gt"] >= 20 and r["pred"] == 0]

    new_pos = _stats_for_subset(pos_fns, raw_oof_logits)
    new_neg = _stats_for_subset(neg_fns, raw_oof_logits)
    new_dead = _stats_for_subset(dead_fns, raw_oof_logits)
    out: dict[str, Any] = {
        "positive_all": new_pos,
        "zero_jump_neg_all": new_neg,
        "dead_positives": new_dead,
    }
    if base_oof_logits:
        base_pos = _stats_for_subset(pos_fns, base_oof_logits)
        base_neg = _stats_for_subset(neg_fns, base_oof_logits)

        def _delta(new_d: dict[str, Any], base_d: dict[str, Any]) -> dict[str, float | None]:
            res: dict[str, float | None] = {}
            for k in ("p0_p50_med", "p0_p95_med", "p3_p50_med", "p3_p95_med"):
                nv, bv = new_d.get(k), base_d.get(k)
                res[f"delta_{k}"] = round(float(nv) - float(bv), 4) if (nv is not None and bv is not None) else None
            return res

        out["delta_vs_baseline"] = {
            "positive_all": _delta(new_pos, base_pos),
            "zero_jump_neg_all": _delta(new_neg, base_neg),
        }
    return out


def compute_post_train_xray_v2(
    prepared: list[Any],
    neg_intervals: dict[str, list[tuple[int, int]]],
    cal_mod: Any,
    *,
    baseline_prepared: list[Any] | None = None,
    baseline_label: str = "champion",
    raw_oof_logits: dict[str, np.ndarray] | None = None,
    base_oof_logits: dict[str, np.ndarray] | None = None,
    dataset_dir: Path | None = None,
    thresholds: tuple[float, ...] = DEFAULT_XRAY_THRESHOLDS,
    focus_threshold: float = 0.75,
    n_bootstrap: int = 2000,
    seed: int = 42,
    min_kinematic_lift: float = 0.0,
    min_hip_lift: float = 0.0,
) -> dict[str, Any]:
    """Mandatory Big-Tech Post-Train X-Ray v2 (multi-threshold sweep, domain slices, margin, paired bootstrap)."""
    idx = list(range(len(prepared)))
    has_base = baseline_prepared is not None and len(baseline_prepared) == len(prepared)
    neg_meta_map = _load_neg_category_metadata(dataset_dir)

    sweep_rows: list[dict[str, Any]] = []
    for thr in thresholds:
        cand = cal_mod.Candidate(float(thr), float(min_kinematic_lift), float(min_hip_lift), 0.30, 0.0)
        res = cal_mod.score_records(prepared, idx, cand, neg_intervals)
        row: dict[str, Any] = {
            "threshold": round(float(thr), 2),
            "strict_acc": round(float(res["strict_acc"]), 2),
            "vol_acc": round(float(res["vol_acc"]), 2),
            "negative_fp": int(res["negative_fp"]),
        }
        if has_base:
            bres = cal_mod.score_records(baseline_prepared, idx, cand, neg_intervals)
            row["base_strict_acc"] = round(float(bres["strict_acc"]), 2)
            row["base_vol_acc"] = round(float(bres["vol_acc"]), 2)
            row["base_negative_fp"] = int(bres["negative_fp"])
            row["delta_strict_pp"] = round(row["strict_acc"] - row["base_strict_acc"], 2)
            row["delta_fp"] = row["negative_fp"] - row["base_negative_fp"]
        sweep_rows.append(row)

    focus_cand = cal_mod.Candidate(float(focus_threshold), float(min_kinematic_lift), float(min_hip_lift), 0.30, 0.0)
    vid_rows = _eval_per_video_metrics(prepared, focus_cand, neg_intervals, cal_mod)

    pos_rows = [r for r in vid_rows if r["gt"] > 0]
    pos_high = [r for r in pos_rows if r["gt"] >= 40]
    pos_short = [r for r in pos_rows if 0 < r["gt"] < 40]
    neg_rows = [r for r in vid_rows if r["gt"] == 0]
    pause_rows = [r for r in pos_rows if r["has_neg_intervals"]]

    def _slice_acc(rows_in: list[dict[str, Any]]) -> dict[str, Any]:
        s_gt = sum(r["gt"] for r in rows_in)
        s_pr = sum(r["pred"] for r in rows_in)
        s_err = sum(r["abs_err"] for r in rows_in)
        strict, vol = cal_mod.count_accuracies(s_gt, s_pr, s_err)
        return {
            "videos": len(rows_in),
            "total_gt": s_gt,
            "total_pred": s_pr,
            "strict_acc": round(float(strict), 2),
            "vol_acc": round(float(vol), 2),
        }

    dead_positives = [
        {"filename": r["filename"], "gt": r["gt"], "agg_p95": r["agg_p95"]}
        for r in pos_rows
        if r["gt"] >= 20 and r["pred"] == 0
    ]
    zero_fp_negs = sum(1 for r in neg_rows if r["neg_fp"] == 0 and r["pred"] == 0)
    pos_agg95_med = _safe_median([r["agg_p95"] for r in pos_rows]) or 0.0
    neg_aggmax_med = _safe_median([r["agg_max"] for r in neg_rows]) or 0.0

    slices: dict[str, Any] = {
        "positive_all": {**_slice_acc(pos_rows), "dead_positives_gt20": len(dead_positives)},
        "positive_high_vol_ge40": _slice_acc(pos_high),
        "positive_short_burst_lt40": _slice_acc(pos_short),
        "zero_jump_neg_all": {
            "videos": len(neg_rows),
            "total_fp": sum(r["neg_fp"] for r in neg_rows),
            "total_pred_peaks": sum(r["pred"] for r in neg_rows),
            "zero_fp_videos": zero_fp_negs,
            "zero_fp_rate_pct": round(100.0 * zero_fp_negs / max(1, len(neg_rows)), 1),
            "worst_single_fp": max((r["neg_fp"] for r in neg_rows), default=0),
        },
        "pause_in_pos": {
            "videos": len(pause_rows),
            "total_pause_fp": sum(r["neg_fp"] for r in pause_rows),
        },
    }

    margin_diag = {
        "pos_agg_p95_median": pos_agg95_med,
        "neg_agg_max_median": neg_aggmax_med,
        "pos_neg_margin": round(pos_agg95_med - neg_aggmax_med, 4),
    }

    paired_stats: dict[str, Any] | None = None
    top_offenders_delta: list[dict[str, Any]] = []
    if has_base:
        base_rows = _eval_per_video_metrics(baseline_prepared, focus_cand, neg_intervals, cal_mod)
        paired_stats = paired_bootstrap_compare(
            np.array([r["gt"] for r in vid_rows], dtype=np.float64),
            np.array([r["abs_err"] for r in base_rows], dtype=np.float64),
            np.array([r["abs_err"] for r in vid_rows], dtype=np.float64),
            np.array([r["neg_fp"] for r in base_rows], dtype=np.float64),
            np.array([r["neg_fp"] for r in vid_rows], dtype=np.float64),
            n_bootstrap=n_bootstrap,
            seed=seed,
        )
        b_map = {r["filename"]: r for r in base_rows}
        n_map = {r["filename"]: r for r in vid_rows}
        all_fns = sorted(
            [fn for fn in (set(b_map) | set(n_map)) if b_map[fn]["neg_fp"] > 0 or n_map[fn]["neg_fp"] > 0],
            key=lambda fn: -(b_map[fn]["neg_fp"] + n_map[fn]["neg_fp"]),
        )[:12]
        for fn in all_fns:
            bf, nf = b_map[fn]["neg_fp"], n_map[fn]["neg_fp"]
            cat = _classify_neg_video_category(fn, is_pause_in_pos=(n_map[fn]["gt"] > 0), meta_map=neg_meta_map)
            top_offenders_delta.append({"filename": fn, "category": cat, "base_fp": bf, "new_fp": nf, "delta_fp": nf - bf})

        # Systematic score shift diagnostics (Pos vs Neg separately)
        pos_fns = [r["filename"] for r in pos_rows if r["filename"] in b_map]
        neg_fns = [r["filename"] for r in neg_rows if r["filename"] in b_map]
        score_shift_vs_baseline = {
            "pos_mean_d_agg_p95": round(float(np.mean([n_map[f]["agg_p95"] - b_map[f]["agg_p95"] for f in pos_fns])), 4) if pos_fns else 0.0,
            "pos_mean_d_agg_max": round(float(np.mean([n_map[f]["agg_max"] - b_map[f]["agg_max"] for f in pos_fns])), 4) if pos_fns else 0.0,
            "neg_mean_d_agg_p95": round(float(np.mean([n_map[f]["agg_p95"] - b_map[f]["agg_p95"] for f in neg_fns])), 4) if neg_fns else 0.0,
            "neg_mean_d_agg_max": round(float(np.mean([n_map[f]["agg_max"] - b_map[f]["agg_max"] for f in neg_fns])), 4) if neg_fns else 0.0,
        }

        # Negative FP breakdown by motion category
        cat_agg: dict[str, dict[str, int]] = {}
        for fn in set(b_map) | set(n_map):
            bf = b_map[fn]["neg_fp"] if fn in b_map else 0
            nf = n_map[fn]["neg_fp"] if fn in n_map else 0
            if bf == 0 and nf == 0:
                continue
            is_pip = (n_map[fn]["gt"] if fn in n_map else b_map[fn]["gt"]) > 0
            cat = _classify_neg_video_category(fn, is_pause_in_pos=is_pip, meta_map=neg_meta_map)
            entry = cat_agg.setdefault(cat, {"videos": 0, "base_fp": 0, "new_fp": 0, "delta_fp": 0})
            entry["videos"] += 1
            entry["base_fp"] += bf
            entry["new_fp"] += nf
            entry["delta_fp"] += (nf - bf)
        neg_category_breakdown = dict(sorted(cat_agg.items(), key=lambda kv: -abs(kv[1]["delta_fp"])))

        # Top positive regressions & wins vs baseline
        pos_deltas = [
            {
                "filename": f,
                "gt": n_map[f]["gt"],
                "base_pred": b_map[f]["pred"],
                "new_pred": n_map[f]["pred"],
                "delta_abs_err": int(n_map[f]["abs_err"] - b_map[f]["abs_err"]),
            }
            for f in pos_fns
            if n_map[f]["abs_err"] != b_map[f]["abs_err"]
        ]
        top_pos_regressions = sorted([d for d in pos_deltas if d["delta_abs_err"] > 0], key=lambda x: -x["delta_abs_err"])[:5]
        top_pos_wins = sorted([d for d in pos_deltas if d["delta_abs_err"] < 0], key=lambda x: x["delta_abs_err"])[:5]
    else:
        score_shift_vs_baseline = None
        neg_category_breakdown = {}
        top_pos_regressions = []
        top_pos_wins = []

    channel_logit_diag = _compute_channel_logit_diagnostics(vid_rows, raw_oof_logits, base_oof_logits)
    top_pos_errors = sorted(pos_rows, key=lambda r: -r["abs_err"])[:8]
    top_neg_offenders = sorted([r for r in vid_rows if r["neg_fp"] > 0], key=lambda r: -r["neg_fp"])[:10]

    return {
        "schema_version": "xray_v2.0",
        "videos_scored": len(vid_rows),
        "focus_threshold": round(float(focus_threshold), 2),
        "decoder_min_kinematic_lift": round(float(min_kinematic_lift), 4),
        "decoder_min_hip_lift": round(float(min_hip_lift), 4),
        "baseline_label": baseline_label if has_base else None,
        "threshold_sweep": sweep_rows,
        "domain_slices": slices,
        "confidence_margin": margin_diag,
        "dead_positives": dead_positives,
        "top_pos_errors": [
            {"filename": r["filename"], "gt": r["gt"], "pred": r["pred"], "signed_err": r["signed_err"]}
            for r in top_pos_errors
        ],
        "top_neg_offenders": [
            {"filename": r["filename"], "neg_fp": r["neg_fp"], "gt": r["gt"], "agg_max": r["agg_max"]}
            for r in top_neg_offenders
        ],
        "paired_bootstrap_at_focus": paired_stats,
        "top_offenders_delta_at_focus": top_offenders_delta,
        "score_shift_vs_baseline": score_shift_vs_baseline,
        "channel_logit_diagnostics": channel_logit_diag,
        "neg_category_breakdown": neg_category_breakdown,
        "top_pos_regressions_at_focus": top_pos_regressions,
        "top_pos_wins_at_focus": top_pos_wins,
    }


def format_post_train_xray_v2(report: dict[str, Any]) -> str:
    """Format compact Post-Train X-Ray v2 report for Colab/Kaggle stdout and run.log."""
    n_vids = report.get("videos_scored", 0)
    f_thr = report.get("focus_threshold", 0.75)
    base_lbl = report.get("baseline_label")
    d_kin = report.get("decoder_min_kinematic_lift", 0.0)
    d_hip = report.get("decoder_min_hip_lift", 0.0)
    lines = [f"=== MANDATORY POST-TRAIN X-RAY v2 ({n_vids} vids | focus@{f_thr:.2f} | kin={d_kin:.3f} hip={d_hip:.3f}) ==="]
    if base_lbl:
        lines.append(f"thr  | {base_lbl[:8]:8s} Strict/FP | New Strict/Vol/FP     | dStrict   dFP")
        for r in report.get("threshold_sweep", []):
            lines.append(
                f"{r['threshold']:.2f} | {r['base_strict_acc']:6.2f}% / {r['base_negative_fp']:3d}FP"
                f" | {r['strict_acc']:5.2f}/{r['vol_acc']:5.2f}/{r['negative_fp']:3d}FP"
                f" | {r['delta_strict_pp']:+6.2f}pp {r['delta_fp']:+4d}"
            )
    else:
        lines.append("thr  | StrictAcc | VolAcc  | NegFP")
        for r in report.get("threshold_sweep", []):
            lines.append(f"{r['threshold']:.2f} | {r['strict_acc']:8.2f}% | {r['vol_acc']:6.2f}% | {r['negative_fp']:5d}")

    sl = report.get("domain_slices", {})
    pa = sl.get("positive_all", {})
    ph = sl.get("positive_high_vol_ge40", {})
    ps = sl.get("positive_short_burst_lt40", {})
    zn = sl.get("zero_jump_neg_all", {})
    pp = sl.get("pause_in_pos", {})
    mg = report.get("confidence_margin", {})
    lines.append(
        f"-- SLICES @{f_thr:.2f}: PosAll={pa.get('strict_acc', 0):.2f}% (n={pa.get('videos', 0)}, dead={pa.get('dead_positives_gt20', 0)}) | "
        f"HighVol>=40={ph.get('strict_acc', 0):.2f}% (n={ph.get('videos', 0)}) | "
        f"Short<40={ps.get('strict_acc', 0):.2f}% (n={ps.get('videos', 0)})"
    )
    lines.append(
        f"-- NEGATIVES @{f_thr:.2f}: ZeroJumpNeg={zn.get('total_fp', 0)}FP (0-FP={zn.get('zero_fp_videos', 0)}/{zn.get('videos', 0)}={zn.get('zero_fp_rate_pct', 0):.1f}%, max={zn.get('worst_single_fp', 0)}) | "
        f"PauseInPos={pp.get('total_pause_fp', 0)}FP | Margin(PosP95-NegMax)={mg.get('pos_neg_margin', 0):+.4f}"
    )

    pb = report.get("paired_bootstrap_at_focus")
    if pb:
        ci = pb.get("delta_strict_ci95", [0.0, 0.0])
        wtl = pb.get("video_wtl", {})
        lines.append(
            f"-- PAIRED BOOTSTRAP @{f_thr:.2f} vs {base_lbl}: dStrict={pb['delta_strict_pp']:+.2f}pp "
            f"95%CI=[{ci[0]:+.2f}, {ci[1]:+.2f}] P(win)={pb['prob_strict_win']:.3f} p={pb['perm_p_value']:.4f} "
            f"dFP={pb['delta_fp']:+d} W/T/L={wtl.get('wins', 0)}/{wtl.get('ties', 0)}/{wtl.get('losses', 0)} "
            f"=> [{pb['stat_verdict']}]"
        )
    shift = report.get("score_shift_vs_baseline")
    if shift:
        lines.append(
            f"-- SCORE SHIFT @{f_thr:.2f} vs {base_lbl}: "
            f"Pos d(aggP95)={shift['pos_mean_d_agg_p95']:+.4f} d(aggMax)={shift['pos_mean_d_agg_max']:+.4f} | "
            f"Neg d(aggP95)={shift['neg_mean_d_agg_p95']:+.4f} d(aggMax)={shift['neg_mean_d_agg_max']:+.4f}"
        )
    ch_diag = report.get("channel_logit_diagnostics")
    if ch_diag:
        cp = ch_diag.get("positive_all") or {}
        cn = ch_diag.get("zero_jump_neg_all") or {}
        dvb = ch_diag.get("delta_vs_baseline") or {}
        if dvb:
            dp = dvb.get("positive_all") or {}
            dn = dvb.get("zero_jump_neg_all") or {}
            lines.append(
                f"-- CHANNEL P0/P3 SHIFT vs {base_lbl}: "
                f"Pos d(p0_p95)={dp.get('delta_p0_p95_med') or 0.0:+.4f} d(p3_p50)={dp.get('delta_p3_p50_med') or 0.0:+.4f} | "
                f"Neg d(p0_p95)={dn.get('delta_p0_p95_med') or 0.0:+.4f} d(p3_p50)={dn.get('delta_p3_p50_med') or 0.0:+.4f}"
            )
        else:
            lines.append(
                f"-- CHANNEL P0/P3 MEDIANS: "
                f"Pos p0_p95={cp.get('p0_p95_med') or 0.0:.4f} p3_p50={cp.get('p3_p50_med') or 0.0:.4f} | "
                f"Neg p0_p95={cn.get('p0_p95_med') or 0.0:.4f} p3_p50={cn.get('p3_p50_med') or 0.0:.4f}"
            )
    cat_bk = report.get("neg_category_breakdown") or {}
    if cat_bk:
        parts = [f"{k}:{v['base_fp']}->{v['new_fp']}({v['delta_fp']:+d})" for k, v in cat_bk.items()]
        lines.append(f"-- NEG FP BY CATEGORY @{f_thr:.2f}: " + " | ".join(parts))
    deltas = report.get("top_offenders_delta_at_focus") or []
    if deltas:
        lines.append(f"-- TOP OFFENDERS @{f_thr:.2f} ({base_lbl} -> New):")
        for d in deltas[:8]:
            cat_tag = f"[{d['category']}]" if d.get("category") else ""
            lines.append(f"  {d['filename'][:34]:34s} {cat_tag:21s}: {d['base_fp']:2d} -> {d['new_fp']:2d} ({d['delta_fp']:+d})")
    pos_reg = report.get("top_pos_regressions_at_focus") or []
    if pos_reg:
        lines.append(f"-- TOP POS REGRESSIONS @{f_thr:.2f} ({base_lbl} -> New):")
        for p in pos_reg[:5]:
            lines.append(
                f"  {p['filename'][:38]:38s}: GT={p['gt']:3d} | {p['base_pred']:3d} -> {p['new_pred']:3d} (dErr={p['delta_abs_err']:+d})"
            )
    return "\n".join(lines)


DEFAULT_TEMP_GRID: tuple[float, ...] = (0.25, 0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.70, 0.80, 1.00)


def fit_cv_temperature_scaling(
    fold_records: dict[int, list[dict[str, Any]]],
    oof_logits: dict[str, np.ndarray],
    neg_intervals: dict[str, list[tuple[int, int]]],
    cal_mod: Any,
    *,
    baseline_prepared: list[Any] | None = None,
    thresholds: tuple[float, ...] = (0.65, 0.75),
    temp_grid: tuple[float, ...] = DEFAULT_TEMP_GRID,
    min_kinematic_lift: float = 0.0,
    min_hip_lift: float = 0.0,
    fp_cap_per_fold: int = 8,
    fp_penalty: float = 0.15,
    n_bootstrap: int = 2000,
    seed: int = 42,
) -> dict[str, Any]:
    """Zero-leakage K-fold CV post-hoc temperature scaling (logits / T) on OOF predictions.

    For each fold k, selects T_k strictly on the remaining K-1 folds and applies T_k only to fold k.
    Also computes the global temperature across all folds for ONNX export baking (0.0 ms runtime cost).
    """
    fold_ids = sorted(int(k) for k in fold_records if fold_records[k])
    if len(fold_ids) < 2:
        raise ValueError(f"fit_cv_temperature_scaling requires >= 2 non-empty folds (got {len(fold_ids)})")

    all_recs: list[dict[str, Any]] = []
    fold_slices: dict[int, list[int]] = {}
    for fi in fold_ids:
        start = len(all_recs)
        all_recs.extend(fold_records[fi])
        fold_slices[fi] = list(range(start, len(all_recs)))

    all_idx = list(range(len(all_recs)))
    has_base = baseline_prepared is not None and len(baseline_prepared) == len(all_recs)
    out: dict[str, Any] = {
        "schema_version": "cv_temp_scaling_v1.0",
        "folds": fold_ids,
        "videos_scored": len(all_recs),
        "decoder_min_kinematic_lift": round(float(min_kinematic_lift), 4),
        "decoder_min_hip_lift": round(float(min_hip_lift), 4),
        "results": {},
    }

    for thr in thresholds:
        cand = cal_mod.Candidate(float(thr), float(min_kinematic_lift), float(min_hip_lift), 0.30, 0.0)
        per_temp_train: dict[int, list[tuple[float, int, float, float]]] = {fi: [] for fi in fold_ids}
        global_scores: list[tuple[float, int, float, float]] = []
        grid_rows: list[dict[str, Any]] = []
        global_fp_cap = int(fp_cap_per_fold) * len(fold_ids)
        train_fp_cap = int(fp_cap_per_fold) * (len(fold_ids) - 1)

        for temp in temp_grid:
            t_val = float(temp)
            if not np.isfinite(t_val) or t_val <= 0.0:
                raise ValueError(f"Temperature must be positive finite (got {temp})")
            inv_t = np.float32(1.0 / t_val)
            scaled_map = {k: (np.asarray(v, dtype=np.float32) * inv_t).astype(np.float32, copy=False) for k, v in oof_logits.items()}
            prep_t = cal_mod.prepare_records(all_recs, None, oof_logits=scaled_map)

            r_all = cal_mod.score_records(prep_t, all_idx, cand, neg_intervals)
            obj_all = float(r_all["strict_acc"]) - float(fp_penalty) * max(0, int(r_all["negative_fp"]) - global_fp_cap)
            global_scores.append((obj_all, -int(r_all["negative_fp"]), t_val, float(r_all["strict_acc"])))
            grid_rows.append({
                "T": round(t_val, 3),
                "all_strict": round(float(r_all["strict_acc"]), 2),
                "all_vol": round(float(r_all["vol_acc"]), 2),
                "all_fp": int(r_all["negative_fp"]),
            })

            for val_fi in fold_ids:
                tr_idx = [i for fj in fold_ids if fj != val_fi for i in fold_slices[fj]]
                r_tr = cal_mod.score_records(prep_t, tr_idx, cand, neg_intervals)
                obj_tr = float(r_tr["strict_acc"]) - float(fp_penalty) * max(0, int(r_tr["negative_fp"]) - train_fp_cap)
                per_temp_train[val_fi].append((obj_tr, -int(r_tr["negative_fp"]), t_val, float(r_tr["strict_acc"])))

        fold_selected_t: dict[str, float] = {}
        cv_map: dict[str, np.ndarray] = {}
        for val_fi in fold_ids:
            best_t = max(per_temp_train[val_fi], key=lambda x: (x[0], x[1], x[2]))[2]
            fold_selected_t[f"fold_{val_fi}"] = round(float(best_t), 3)
            inv_best = np.float32(1.0 / float(best_t))
            for rec in fold_records[val_fi]:
                fn = str(rec["name"])
                if fn in oof_logits:
                    cv_map[fn] = (np.asarray(oof_logits[fn], dtype=np.float32) * inv_best).astype(np.float32)

        prep_cv = cal_mod.prepare_records(all_recs, None, oof_logits=cv_map)
        cv_res = cal_mod.score_records(prep_cv, all_idx, cand, neg_intervals)
        pb_stats: dict[str, Any] | None = None
        if has_base:
            c_rows = _eval_per_video_metrics(prep_cv, cand, neg_intervals, cal_mod)
            b_rows = _eval_per_video_metrics(baseline_prepared, cand, neg_intervals, cal_mod)
            pb_stats = paired_bootstrap_compare(
                np.array([r["gt"] for r in c_rows], dtype=np.float64),
                np.array([r["abs_err"] for r in b_rows], dtype=np.float64),
                np.array([r["abs_err"] for r in c_rows], dtype=np.float64),
                np.array([r["neg_fp"] for r in b_rows], dtype=np.float64),
                np.array([r["neg_fp"] for r in c_rows], dtype=np.float64),
                n_bootstrap=n_bootstrap,
                seed=seed,
            )

        best_global_t = max(global_scores, key=lambda x: (x[0], x[1], x[2]))[2]
        median_fold_t = float(np.median(list(fold_selected_t.values())))
        out["results"][f"thr_{thr:.2f}"] = {
            "threshold": round(float(thr), 2),
            "fold_selected_temperatures": fold_selected_t,
            "recommended_global_temperature": round(float(best_global_t), 3),
            "median_fold_temperature": round(median_fold_t, 3),
            "cv_strict": round(float(cv_res["strict_acc"]), 2),
            "cv_vol": round(float(cv_res["vol_acc"]), 2),
            "cv_fp": int(cv_res["negative_fp"]),
            "paired_bootstrap_vs_baseline": pb_stats,
            "grid": grid_rows,
        }

    return out

# --- Offline hysteresis / semi-Markov bout decoder (default OFF; zero training) ---
#
# Frame-unit contract: decode_hysteresis_bout_peaks() is agnostic to the caller's
# frame rate; its defaults (min_peak_dist=3, max_gap_frames=10) follow the brief's
# 10 FPS reference (gap 10 = 1.0 s). Prepared OOF session scores, however, run at
# the native feature rate (~30 FPS, 33 ms timestamps in features_v18.jvxbin), so
# the nested-CV sweep grid below expresses max_gap_frames in native session frames
# (15/30/45 ~= 0.5/1.0/1.5 s) and keeps min_peak_dist=3 native frames (= 100 ms,
# matching the Android decoder refractory floor). Applying gap=10 directly to
# 30 FPS scores would close a bout after 0.33 s, below the median jump interval.

HYSTERESIS_THR_ENTER_GRID: tuple[float, ...] = (0.65, 0.75, 0.85)
HYSTERESIS_THR_STAY_GRID: tuple[float, ...] = (0.40, 0.50, 0.60)
HYSTERESIS_MAX_GAP_GRID: tuple[int, ...] = (15, 30, 45)
HYSTERESIS_MIN_BOUT_GRID: tuple[int, ...] = (1, 2, 3)


def _validate_hysteresis_params(
    thr_enter: float,
    thr_stay: float,
    min_peak_dist: int,
    max_gap_frames: int,
    min_bout_jumps: int,
) -> tuple[float, float, int, int, int]:
    for name, val in (("thr_enter", thr_enter), ("thr_stay", thr_stay)):
        if isinstance(val, bool) or not np.isfinite(float(val)) or not 0.0 <= float(val) <= 1.0:
            raise ValueError(f"{name} must be a finite probability in [0, 1] (got {val!r})")
    if float(thr_stay) > float(thr_enter):
        raise ValueError(f"thr_stay ({thr_stay}) must be <= thr_enter ({thr_enter})")
    normalized: list[int] = []
    for name, val, lo in (
        ("min_peak_dist", min_peak_dist, 1),
        ("max_gap_frames", max_gap_frames, 0),
        ("min_bout_jumps", min_bout_jumps, 1),
    ):
        try:
            ivalue = int(val)  # type: ignore[arg-type]
        except (TypeError, ValueError, OverflowError):
            raise ValueError(f"{name} must be an integer >= {lo} (got {val!r})") from None
        if isinstance(val, bool) or ivalue != val or ivalue < lo:
            raise ValueError(f"{name} must be an integer >= {lo} (got {val!r})")
        normalized.append(ivalue)
    return float(thr_enter), float(thr_stay), normalized[0], normalized[1], normalized[2]


def decode_hysteresis_bout_peaks(
    probs: np.ndarray,
    thr_enter: float = 0.75,
    thr_stay: float = 0.50,
    min_peak_dist: int = 3,
    max_gap_frames: int = 10,
    min_bout_jumps: int = 3,
    *,
    features: np.ndarray | None = None,
    min_kinematic_lift: float = 0.0,
    min_hip_lift: float = 0.0,
    is_ijrc: bool = False,
) -> np.ndarray:
    """Deterministic dual-threshold hysteresis bout decoder over frame probabilities.

    A bout opens only on a local-maximum peak >= ``thr_enter``. While the bout is
    active, weaker rhythmic peaks >= ``thr_stay`` are rescued as long as each new
    peak lands within ``max_gap_frames`` of the previous accepted peak (a gap of
    exactly ``max_gap_frames`` still counts as inside the bout). A longer gap
    closes the bout, so a later weak peak (< ``thr_enter``) cannot re-trigger it.
    Completed bouts with fewer than ``min_bout_jumps`` peaks are discarded, which
    removes isolated false-positive blips on hard-negative videos.

    Peak candidates use the existing Android-parity local-maximum rule (interior
    frame, ``p[i] >= p[i-1]`` and ``p[i] > p[i+1]``, so a plateau yields its last
    frame and a constant all-ones signal yields no peaks), followed by
    strongest-first ``min_peak_dist`` suppression. Non-finite samples fail closed:
    a candidate whose 3-frame neighbourhood contains NaN/Inf is rejected, and
    finite values are clipped to [0, 1].

    Optional kinematic gating (``min_kinematic_lift`` / ``min_hip_lift``, both
    default 0.0 for Android parity) requires the session ``features`` array
    ([T, >=4], channels 0=hip, 2/3=ankles) and reuses the shared
    ``eval_holdout.passes_kinematic_jump_gate`` prominence rule over a +/-7 frame
    window, with the distal-confidence term disabled so only the requested lifts
    apply. Requesting a lift without features raises instead of silently
    ignoring the gate. Returns sorted int64 peak frame indices.
    """
    thr_enter, thr_stay, min_peak_dist, max_gap_frames, min_bout_jumps = _validate_hysteresis_params(
        thr_enter, thr_stay, min_peak_dist, max_gap_frames, min_bout_jumps
    )
    for name, val in (("min_kinematic_lift", min_kinematic_lift), ("min_hip_lift", min_hip_lift)):
        if isinstance(val, bool) or not np.isfinite(float(val)) or float(val) < 0.0:
            raise ValueError(f"{name} must be finite and >= 0 (got {val!r})")
    arr = np.asarray(probs, dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"probs must be 1-D [T] (got shape {arr.shape})")
    n_frames = int(arr.shape[0])
    empty = np.empty(0, dtype=np.int64)
    if n_frames < 3:
        return empty

    finite = np.isfinite(arr)
    clean = np.clip(np.where(finite, arr, 0.0), 0.0, 1.0)
    core = clean[1:-1]
    cand_mask = (
        (core >= thr_stay)
        & (core >= clean[:-2])
        & (core > clean[2:])
        & finite[1:-1]
        & finite[:-2]
        & finite[2:]
    )
    candidates = 1 + np.flatnonzero(cand_mask)
    if candidates.size == 0:
        return empty

    if float(min_kinematic_lift) > 0.0 or float(min_hip_lift) > 0.0:
        if features is None:
            raise ValueError("features are required when min_kinematic_lift/min_hip_lift > 0")
        feats = np.asarray(features, dtype=np.float64)
        if feats.ndim != 2 or feats.shape[0] != n_frames or feats.shape[1] < 4:
            raise ValueError(f"features must have shape [T, >=4] matching probs (got {feats.shape}, T={n_frames})")
        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
        # Lazy import: the default probs-only path stays pure NumPy, and the
        # prominence formula keeps a single source of truth in eval_holdout.
        from eval_holdout import passes_kinematic_jump_gate

        candidates = np.array(
            [
                int(idx)
                for idx in candidates
                if passes_kinematic_jump_gate(
                    feats[max(0, int(idx) - 7) : min(n_frames, int(idx) + 8)],
                    min_kinematic_lift=float(min_kinematic_lift),
                    min_hip_lift=float(min_hip_lift),
                    min_distal_conf=0.0,
                    is_ijrc=bool(is_ijrc),
                )
            ],
            dtype=np.int64,
        )
        if candidates.size == 0:
            return empty

    if min_peak_dist > 1 and candidates.size > 1:
        # Strongest-first suppression (scipy find_peaks distance semantics): a
        # weak peak just before a strong enter peak must not block the bout.
        order = candidates[np.argsort(-clean[candidates], kind="stable")]
        kept: list[int] = []
        for raw_idx in order:
            idx = int(raw_idx)
            pos = bisect_left(kept, idx)
            if pos > 0 and idx - kept[pos - 1] < min_peak_dist:
                continue
            if pos < len(kept) and kept[pos] - idx < min_peak_dist:
                continue
            insort(kept, idx)
        candidates = np.array(kept, dtype=np.int64)

    accepted: list[int] = []
    bout: list[int] = []
    last_peak = -1

    def _close_bout() -> None:
        if len(bout) >= min_bout_jumps:
            accepted.extend(bout)

    for raw_idx in candidates:
        idx = int(raw_idx)
        if bout and idx - last_peak > max_gap_frames:
            _close_bout()
            bout = []
        if not bout:
            if clean[idx] >= thr_enter:
                bout = [idx]
                last_peak = idx
        else:
            bout.append(idx)
            last_peak = idx
    _close_bout()
    return np.array(accepted, dtype=np.int64)


def default_hysteresis_param_grid() -> list[dict[str, Any]]:
    """Compact (thr_enter, thr_stay, max_gap_frames, min_bout_jumps) sweep grid (81 combos)."""
    return [
        {
            "thr_enter": float(thr_enter),
            "thr_stay": float(thr_stay),
            "max_gap_frames": int(max_gap),
            "min_bout_jumps": int(min_bout),
        }
        for thr_enter in HYSTERESIS_THR_ENTER_GRID
        for thr_stay in HYSTERESIS_THR_STAY_GRID
        if thr_stay <= thr_enter
        for max_gap in HYSTERESIS_MAX_GAP_GRID
        for min_bout in HYSTERESIS_MIN_BOUT_GRID
    ]


def _hysteresis_peaks_for_record(
    rec: Any,
    params: dict[str, Any],
    *,
    min_peak_dist: int,
    min_kinematic_lift: float,
    min_hip_lift: float,
) -> list[int]:
    """Decode every session of a prepared record; bouts never cross session splits."""
    peaks: list[int] = []
    use_lift_gate = float(min_kinematic_lift) > 0.0 or float(min_hip_lift) > 0.0
    for start, end, scores in rec.sessions:
        local = decode_hysteresis_bout_peaks(
            np.asarray(scores, dtype=np.float64),
            thr_enter=float(params["thr_enter"]),
            thr_stay=float(params["thr_stay"]),
            min_peak_dist=int(min_peak_dist),
            max_gap_frames=int(params["max_gap_frames"]),
            min_bout_jumps=int(params["min_bout_jumps"]),
            features=(np.asarray(rec.features)[int(start) : int(end)] if use_lift_gate else None),
            min_kinematic_lift=float(min_kinematic_lift),
            min_hip_lift=float(min_hip_lift),
            is_ijrc=bool(getattr(rec, "is_ijrc", False)),
        )
        peaks.extend(int(start) + int(idx) for idx in local)
    return peaks


def _peak_list_metrics(
    prepared: list[Any],
    indices: list[int],
    peaks_by_index: dict[int, list[int]],
    neg_intervals: dict[str, list[tuple[int, int]]],
) -> dict[str, Any]:
    """Aggregate count metrics; Total FP = peaks inside reviewed negative intervals."""
    total_gt = total_pred = total_abs_err = total_fp = max_single_neg_fp = 0
    for idx in indices:
        rec = prepared[idx]
        peaks = peaks_by_index[idx]
        gt = int(rec.gt_jumps)
        total_gt += gt
        total_pred += len(peaks)
        total_abs_err += abs(len(peaks) - gt)
        windows = neg_intervals.get(str(rec.name).removesuffix("#mlkit"), [])
        timestamps = rec.timestamps
        fp = 0
        for pk in peaks:
            if 0 <= int(pk) < len(timestamps):
                ts_ms = int(timestamps[int(pk)])
                if any(s <= ts_ms < e for s, e in windows):
                    fp += 1
        total_fp += fp
        max_single_neg_fp = max(max_single_neg_fp, fp)
    if total_gt > 0:
        strict = max(0.0, 100.0 * (1.0 - total_abs_err / total_gt))
        vol = max(0.0, 100.0 * (1.0 - abs(total_pred - total_gt) / total_gt))
    else:
        strict = 100.0 if total_abs_err == 0 else 0.0
        vol = 100.0 if total_pred == 0 else 0.0
    return {
        "videos": len(indices),
        "total_gt": total_gt,
        "total_pred": total_pred,
        "total_abs_err": total_abs_err,
        "strict_acc": strict,
        "vol_acc": vol,
        "total_fp": total_fp,
        "max_single_neg_fp": max_single_neg_fp,
    }


def _rounded_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        **metrics,
        "strict_acc": round(float(metrics["strict_acc"]), 2),
        "vol_acc": round(float(metrics["vol_acc"]), 2),
    }


def run_hysteresis_nested_cv(
    prepared: list[Any],
    fold_indices: list[list[int]],
    neg_intervals: dict[str, list[tuple[int, int]]],
    cal_mod: Any,
    *,
    param_grid: list[dict[str, Any]] | None = None,
    standard_threshold: float = 0.75,
    min_peak_dist: int = 3,
    min_kinematic_lift: float = 0.0,
    min_hip_lift: float = 0.0,
) -> dict[str, Any]:
    """Leak-free nested-CV hysteresis sweep over prepared OOF records.

    ``fold_indices`` must partition ``prepared`` exactly once (held-out folds).
    For each fold, hysteresis parameters are selected strictly on the remaining
    folds (max StrictAcc, then min Total FP, then min Max Single Neg FP, then
    closest to the 0.75/0.50/30/3 defaults) and evaluated only on the held-out
    fold; held-out predictions are then aggregated over all videos. The standard
    baseline is the existing fixed-threshold session-consensus decoder
    (``cal_mod.accepted_peaks`` with ``Candidate(standard_threshold, kin, hip,
    0.30, 0.0)``, matching the X-Ray v2 focus decoder), so it is never fitted on
    any fold. Note the asymmetry: hysteresis here is probs-only (plus optional
    lift gates), while the standard decoder also applies its distal/bilateral
    consensus gate.
    """
    if len(fold_indices) < 2:
        raise ValueError(f"nested CV requires >= 2 folds (got {len(fold_indices)})")
    flat = [int(idx) for fold in fold_indices for idx in fold]
    if sorted(flat) != list(range(len(prepared))) or any(len(fold) == 0 for fold in fold_indices):
        raise ValueError("fold_indices must partition prepared exactly once into non-empty folds")
    grid = list(param_grid) if param_grid is not None else default_hysteresis_param_grid()
    if not grid:
        raise ValueError("param_grid must not be empty")
    for params in grid:
        _validate_hysteresis_params(
            float(params["thr_enter"]),
            float(params["thr_stay"]),
            int(min_peak_dist),
            int(params["max_gap_frames"]),
            int(params["min_bout_jumps"]),
        )
    if not np.isfinite(float(standard_threshold)) or not 0.0 <= float(standard_threshold) <= 1.0:
        raise ValueError(f"standard_threshold must be in [0, 1] (got {standard_threshold!r})")

    standard_cand = cal_mod.Candidate(
        float(standard_threshold), float(min_kinematic_lift), float(min_hip_lift), 0.30, 0.0
    )
    standard_peaks = {idx: [int(pk) for pk in cal_mod.accepted_peaks(prepared[idx], standard_cand)]
                      for idx in range(len(prepared))}
    hysteresis_peaks = [
        {
            idx: _hysteresis_peaks_for_record(
                prepared[idx],
                params,
                min_peak_dist=int(min_peak_dist),
                min_kinematic_lift=float(min_kinematic_lift),
                min_hip_lift=float(min_hip_lift),
            )
            for idx in range(len(prepared))
        }
        for params in grid
    ]

    def _selection_key(params: dict[str, Any], metrics: dict[str, Any]) -> tuple[Any, ...]:
        closeness = (
            abs(float(params["thr_enter"]) - 0.75)
            + abs(float(params["thr_stay"]) - 0.50)
            + abs(int(params["max_gap_frames"]) - 30) / 30.0
            + abs(int(params["min_bout_jumps"]) - 3) / 3.0
        )
        return (
            float(metrics["strict_acc"]),
            -int(metrics["total_fp"]),
            -int(metrics["max_single_neg_fp"]),
            -closeness,
            float(params["thr_enter"]),
            float(params["thr_stay"]),
            -int(params["max_gap_frames"]),
            int(params["min_bout_jumps"]),
        )

    all_idx = list(range(len(prepared)))
    held_hysteresis_peaks: dict[int, list[int]] = {}
    per_fold: list[dict[str, Any]] = []
    for fold_id, held_idx in enumerate(fold_indices):
        held_set = {int(idx) for idx in held_idx}
        train_idx = [idx for idx in all_idx if idx not in held_set]
        best_params: dict[str, Any] | None = None
        best_train_metrics: dict[str, Any] | None = None
        best_key: tuple[Any, ...] | None = None
        best_grid_pos = -1
        for grid_pos, params in enumerate(grid):
            train_metrics = _peak_list_metrics(prepared, train_idx, hysteresis_peaks[grid_pos], neg_intervals)
            key = _selection_key(params, train_metrics)
            if best_key is None or key > best_key:
                best_key, best_params, best_train_metrics, best_grid_pos = key, params, train_metrics, grid_pos
        assert best_params is not None and best_train_metrics is not None
        for idx in held_idx:
            held_hysteresis_peaks[int(idx)] = hysteresis_peaks[best_grid_pos][int(idx)]
        per_fold.append(
            {
                "fold": fold_id,
                "held_out_videos": len(held_idx),
                "selected_params": dict(best_params),
                "train_metrics": _rounded_metrics(best_train_metrics),
                "held_out_hysteresis": _rounded_metrics(
                    _peak_list_metrics(prepared, [int(i) for i in held_idx], hysteresis_peaks[best_grid_pos], neg_intervals)
                ),
                "held_out_standard": _rounded_metrics(
                    _peak_list_metrics(prepared, [int(i) for i in held_idx], standard_peaks, neg_intervals)
                ),
            }
        )

    standard_metrics = _rounded_metrics(_peak_list_metrics(prepared, all_idx, standard_peaks, neg_intervals))
    hysteresis_metrics = _rounded_metrics(_peak_list_metrics(prepared, all_idx, held_hysteresis_peaks, neg_intervals))
    return {
        "schema_version": "hysteresis_nested_cv_v1.0",
        "videos_scored": len(prepared),
        "folds": len(fold_indices),
        "grid_size": len(grid),
        "min_peak_dist": int(min_peak_dist),
        "decoder_min_kinematic_lift": round(float(min_kinematic_lift), 4),
        "decoder_min_hip_lift": round(float(min_hip_lift), 4),
        "standard": {"threshold": round(float(standard_threshold), 2), **standard_metrics},
        "hysteresis_nested_cv": hysteresis_metrics,
        "delta": {
            "strict_acc_pp": round(hysteresis_metrics["strict_acc"] - standard_metrics["strict_acc"], 2),
            "vol_acc_pp": round(hysteresis_metrics["vol_acc"] - standard_metrics["vol_acc"], 2),
            "total_fp": int(hysteresis_metrics["total_fp"]) - int(standard_metrics["total_fp"]),
            "max_single_neg_fp": int(hysteresis_metrics["max_single_neg_fp"])
            - int(standard_metrics["max_single_neg_fp"]),
        },
        "per_fold": per_fold,
    }


def format_hysteresis_sweep_table(report: dict[str, Any]) -> str:
    """Format the standard vs nested-CV hysteresis comparison table."""
    std = report.get("standard", {})
    hys = report.get("hysteresis_nested_cv", {})
    delta = report.get("delta", {})
    lines = [
        f"=== HYSTERESIS NESTED-CV SWEEP ({report.get('folds', 0)} folds, "
        f"{report.get('videos_scored', 0)} vids, grid={report.get('grid_size', 0)}, "
        f"kin={report.get('decoder_min_kinematic_lift', 0.0):.3f} "
        f"hip={report.get('decoder_min_hip_lift', 0.0):.3f}) ===",
        f"{'decoder':28s} | {'StrictAcc':>9s} | {'VolAcc':>7s} | {'Total FP':>8s} | Max Single Neg FP",
        f"{'Standard fixed@' + format(std.get('threshold', 0.75), '.2f'):28s} | "
        f"{std.get('strict_acc', 0.0):8.2f}% | {std.get('vol_acc', 0.0):6.2f}% | "
        f"{std.get('total_fp', 0):8d} | {std.get('max_single_neg_fp', 0)}",
        f"{'Nested-CV hysteresis':28s} | "
        f"{hys.get('strict_acc', 0.0):8.2f}% | {hys.get('vol_acc', 0.0):6.2f}% | "
        f"{hys.get('total_fp', 0):8d} | {hys.get('max_single_neg_fp', 0)}",
        f"{'delta (hyst - standard)':28s} | {delta.get('strict_acc_pp', 0.0):+8.2f}pp | "
        f"{delta.get('vol_acc_pp', 0.0):+6.2f}pp | {delta.get('total_fp', 0):+8d} | "
        f"{delta.get('max_single_neg_fp', 0):+d}",
        "-- SELECTED PARAMS PER HELD-OUT FOLD (fit on remaining folds only) --",
    ]
    for fold in report.get("per_fold", []):
        params = fold.get("selected_params", {})
        held = fold.get("held_out_hysteresis", {})
        lines.append(
            f"fold {fold.get('fold', '?')}: thr_enter={params.get('thr_enter', 0.0):.2f} "
            f"thr_stay={params.get('thr_stay', 0.0):.2f} max_gap_frames={params.get('max_gap_frames', 0)} "
            f"min_bout_jumps={params.get('min_bout_jumps', 0)} | held-out "
            f"{held.get('strict_acc', 0.0):.2f}%/{held.get('total_fp', 0)}FP "
            f"(n={fold.get('held_out_videos', 0)})"
        )
    lines.append(
        "note: hysteresis is probs-only (plus optional lift gates); standard keeps its "
        "session-consensus gate (distal=0.30). max_gap_frames are native session frames (~30 FPS)."
    )
    return "\n".join(lines)


def _run_hysteresis_sweep_cli(args: argparse.Namespace) -> dict[str, Any]:
    """Load OOF fold .npz files + feature cache and run the nested-CV sweep (lazy imports)."""
    # Lazy imports keep the default X-Ray path pure NumPy and torch-free; the
    # sweep needs the canonical prepared-record builder and grouped fold splits.
    import ai08_calibration
    import calibrate_ai08 as cal
    import train_v18

    oof_logits: dict[str, np.ndarray] = {}
    fold_of_name: dict[str, int] | None = None
    if args.oof_fold_dir is not None:
        fold_of_name = {}
        fold_files: list[tuple[int, Path]] = []
        for path in sorted(args.oof_fold_dir.glob("oof_fold_*.npz")):
            suffix = path.stem.removeprefix("oof_fold_")
            if not suffix.isdigit():
                raise ValueError(f"Cannot parse fold index from {path.name}")
            fold_files.append((int(suffix), path))
        if len(fold_files) < 2:
            raise ValueError(f"--oof-fold-dir needs >= 2 oof_fold_*.npz files (found {len(fold_files)})")
        if len({fold_id for fold_id, _ in fold_files}) != len(fold_files):
            raise ValueError("Duplicate fold index in --oof-fold-dir")
        for fold_id, path in sorted(fold_files):
            with np.load(path, allow_pickle=False) as npz:
                for name in npz.files:
                    if name in oof_logits:
                        raise ValueError(f"Video {name} appears in multiple OOF fold files")
                    oof_logits[name] = np.asarray(npz[name], dtype=np.float32)
                    fold_of_name[name] = fold_id
    else:
        with np.load(args.oof_scores, allow_pickle=False) as npz:
            oof_logits = {name: np.asarray(npz[name], dtype=np.float32) for name in npz.files}
    if not oof_logits:
        raise ValueError("No OOF logits loaded")
    _assert_zero_holdout_leakage(set(oof_logits), args.holdout_manifest)

    records = [
        rec
        for rec in train_v18.load_features_v18(args.features)
        if not str(rec["name"]).endswith("#mlkit") and str(rec["name"]) in oof_logits
    ]
    record_names = [str(rec["name"]) for rec in records]
    if len(record_names) != len(set(record_names)):
        raise ValueError("Duplicate video names in feature cache")
    missing = sorted(set(oof_logits) - set(record_names))
    if missing:
        raise ValueError(f"OOF videos missing from feature cache: {missing[:5]}")

    prepared = cal.prepare_records(records, session=None, oof_logits=oof_logits)
    if fold_of_name is not None:
        fold_ids = sorted(set(fold_of_name.values()))
        fold_indices = [
            [idx for idx, rec in enumerate(records) if fold_of_name[str(rec["name"])] == fold_id]
            for fold_id in fold_ids
        ]
    else:
        groups = ai08_calibration.load_verified_groups_map(args.groups)
        if not groups:
            raise ValueError(f"Missing verified groups: {args.groups}")
        fold_indices = [
            val_idx
            for _train_idx, val_idx in ai08_calibration.build_grouped_kfold_splits(records, groups, n_splits=5)
        ]
    return run_hysteresis_nested_cv(
        prepared,
        fold_indices,
        _load_neg_intervals(args.intervals),
        cal,
        standard_threshold=float(args.standard_threshold),
        min_kinematic_lift=float(args.min_kinematic_lift),
        min_hip_lift=float(args.min_hip_lift),
    )


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-scores", type=Path, default=None,
                        help="Merged OOF .npz (required unless --oof-fold-dir is used with --hysteresis-sweep)")
    parser.add_argument("--summary-json", type=Path, default=None,
                        help="calibrate_ai08 summary JSON (required unless --hysteresis-sweep)")
    parser.add_argument("--manifest", type=Path, default=Path("training/dataset/manifest_all.tsv"))
    parser.add_argument("--intervals", type=Path, default=Path("training/dataset/intervals.csv"))
    parser.add_argument("--oof-diag", type=Path, nargs="*", default=None)
    parser.add_argument("--holdout-manifest", type=Path, default=Path("training/dataset/manifest_holdout20.tsv"))
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--hysteresis-sweep", action="store_true", default=False,
                        help="Run the offline hysteresis nested-CV sweep instead of the X-Ray report (default OFF)")
    parser.add_argument("--oof-fold-dir", type=Path, default=None,
                        help="Directory of oof_fold_*.npz files; fold membership defines the nested-CV folds")
    parser.add_argument("--features", type=Path, default=Path("training/dataset/features_v18.jvxbin"),
                        help="Feature cache for --hysteresis-sweep prepared records")
    parser.add_argument("--groups", type=Path, default=Path("training/dataset/verified_groups.csv"),
                        help="Verified groups CSV for grouped folds when --oof-scores is used")
    parser.add_argument("--standard-threshold", type=float, default=0.75,
                        help="Fixed standard-decoder threshold for the sweep comparison")
    parser.add_argument("--min-kinematic-lift", type=float, default=0.0,
                        help="Optional ankle-lift gate for both decoders in the sweep (default 0.0)")
    parser.add_argument("--min-hip-lift", type=float, default=0.0,
                        help="Optional hip-lift gate for both decoders in the sweep (default 0.0)")
    parser.add_argument("--rust-ssot", action="store_true", default=False,
                        help="Use zero-heuristic Rust py_decode_offline_viterbi_dp SSoT when decoding OOF")
    return parser


def main(argv: list[str] | None = None) -> None:
    parser = _build_parser()
    args = parser.parse_args(argv)

    if args.hysteresis_sweep:
        if (args.oof_fold_dir is None) == (args.oof_scores is None):
            parser.error("--hysteresis-sweep requires exactly one of --oof-fold-dir or --oof-scores")
        report = _run_hysteresis_sweep_cli(args)
        print(format_hysteresis_sweep_table(report), flush=True)
        if args.output is not None:
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        return

    if args.oof_scores is None or args.summary_json is None:
        parser.error("--oof-scores and --summary-json are required unless --hysteresis-sweep is used")
    report = build_xray_report(
        args.oof_scores,
        args.summary_json,
        args.manifest,
        intervals_path=args.intervals,
        oof_diag_paths=args.oof_diag,
        holdout_manifest_path=args.holdout_manifest,
    )
    print(format_xray_table(report), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
