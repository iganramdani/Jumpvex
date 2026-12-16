#!/usr/bin/env python3
"""Per-video channel X-Ray diagnostics for OOF Studio logits (pure NumPy, zero torch)."""

from __future__ import annotations

import argparse
import csv
import json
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-scores", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("training/dataset/manifest_all.tsv"))
    parser.add_argument("--intervals", type=Path, default=Path("training/dataset/intervals.csv"))
    parser.add_argument("--oof-diag", type=Path, nargs="*", default=None)
    parser.add_argument("--holdout-manifest", type=Path, default=Path("training/dataset/manifest_holdout20.tsv"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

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
