#!/usr/bin/env python3
"""Per-video channel X-Ray diagnostics for OOF Studio logits (pure NumPy, zero torch)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(np.asarray(x, dtype=np.float64), -16.0, 16.0)))


def _is_ijrc_map(manifest_path: Path | None) -> dict[str, bool]:
    if manifest_path is None or not manifest_path.exists():
        return {}
    out: dict[str, bool] = {}
    for line in manifest_path.read_text(encoding="utf-8").splitlines():
        cols = line.strip().split("\t")
        if len(cols) >= 5:
            out[cols[1].strip()] = cols[4].strip() == "1"
    return out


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
            "p0_p95": 0.0,
            "p0_max": 0.0,
            "p12_p95": 0.0,
            "p12_max": 0.0,
            "p3_mean": 0.0,
            "p3_p95": 0.0,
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

    p0_p95 = float(np.percentile(p0, 95))
    p12_p95 = float(np.percentile(p12, 95))
    p3_mean = float(np.mean(p3))
    agg_p95 = float(np.percentile(agg, 95))
    n_ge = int(np.sum(agg >= float(threshold)))

    primary_p95 = p12_p95 if is_ijrc else p0_p95
    if primary_p95 >= float(threshold) and agg_p95 < float(threshold):
        diagnosis = "p3_suppressed"
    elif is_ijrc and p0_p95 >= float(threshold) and p12_p95 < float(threshold):
        diagnosis = "p12_starved_p0_ok"
    elif primary_p95 < float(threshold):
        diagnosis = "low_peak_prob"
    else:
        diagnosis = "above_thresh_gate_or_count"

    return {
        "frames": int(arr.shape[0]),
        "p0_p95": round(p0_p95, 3),
        "p0_max": round(float(np.max(p0)), 3),
        "p12_p95": round(p12_p95, 3),
        "p12_max": round(float(np.max(p12)), 3),
        "p3_mean": round(p3_mean, 3),
        "p3_p95": round(float(np.percentile(p3, 95)), 3),
        "agg_p95": round(agg_p95, 3),
        "agg_max": round(float(np.max(agg)), 3),
        "frames_ge_thresh": n_ge,
        "diagnosis": diagnosis,
    }


def build_xray_report(
    oof_scores_path: Path,
    summary_json_path: Path,
    manifest_path: Path | None = None,
    top_k_errors: int = 10,
    top_k_negatives: int = 8,
) -> dict[str, Any]:
    """Cross-reference calibrate_ai08 summary top errors/negatives with raw OOF logits."""
    summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
    ub = summary.get("unconstrained_best") or summary.get("best") or {}
    params = ub.get("parameters") or {}
    threshold = float(params.get("threshold", 0.45))
    ijrc_lookup = _is_ijrc_map(manifest_path)

    error_rows: list[dict[str, Any]] = []
    neg_rows: list[dict[str, Any]] = []

    with np.load(oof_scores_path, allow_pickle=False) as oof:
        for item in (ub.get("top_error_videos") or [])[:top_k_errors]:
            fn = str(item.get("filename", ""))
            is_ijrc = bool(item.get("is_ijrc", ijrc_lookup.get(fn, False)))
            stats = (
                summarize_video_logits(oof[fn], is_ijrc=is_ijrc, threshold=threshold)
                if fn in oof.files
                else {"diagnosis": "missing_oof"}
            )
            error_rows.append({
                "filename": fn,
                "gt": int(item.get("gt", 0)),
                "pred": int(item.get("pred", 0)),
                "abs_err": int(item.get("abs_err", abs(int(item.get("pred", 0)) - int(item.get("gt", 0))))),
                "is_ijrc": is_ijrc,
                **stats,
            })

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
            neg_rows.append({
                "filename": fn,
                "fp": int(item.get("false_peaks", item.get("fp", item.get("peaks", item.get("count", 0))))),
                "is_ijrc": is_ijrc,
                **stats,
            })

    return {
        "threshold": threshold,
        "top_error_xray": error_rows,
        "top_negative_xray": neg_rows,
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
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--oof-scores", type=Path, required=True)
    parser.add_argument("--summary-json", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, default=Path("training/dataset/manifest_all.tsv"))
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    report = build_xray_report(args.oof_scores, args.summary_json, args.manifest)
    print(format_xray_table(report), flush=True)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
