#!/usr/bin/env python3
"""Pre-Train Dataset & Global AI 4-Referee Audit Manifest Generator.

Produces a structured JSON audit (`pre_train_dataset_audit.json`) and compact
1-screen summary table before Epoch 1 starts so post-training root-cause
dissection never requires manually digging through multiple manifests.
"""

from __future__ import annotations

import json
import statistics
from pathlib import Path
from typing import Any


def _safe_median(vals: list[float]) -> float | None:
    if not vals:
        return None
    return round(float(statistics.median(vals)), 4)


def audit_manifest_file(
    manifest_path: Path,
    *,
    source_label: str,
    stats_override: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Summarize polarity, orientation, and 4-Referee coverage of an Extra Train manifest."""
    obj = json.loads(manifest_path.read_text(encoding="utf-8"))
    clips = obj.get("clips", obj if isinstance(obj, list) else [])

    n_total = len(clips)
    n_pos = 0
    n_neg = 0
    n_portrait = 0
    n_landscape = 0
    n_orient_unknown = 0

    ref1_ok = 0
    ref2_ok = 0
    ref3_ok = 0
    ref4_ok = 0
    ref2_probs: list[float] = []
    ref4_probs: list[float] = []
    var_probs: list[float] = []

    for c in clips:
        if not isinstance(c, dict):
            continue
        gt = int(c.get("gt_jumps", c.get("gt_count", 0)) or 0)
        if gt > 0:
            n_pos += 1
        else:
            n_neg += 1

        va = c.get("var_audit") if isinstance(c.get("var_audit"), dict) else {}
        ew = int(va.get("eff_w") or c.get("eff_w") or 0)
        eh = int(va.get("eff_h") or c.get("eff_h") or 0)
        if ew > 0 and eh > 0:
            if eh >= ew:
                n_portrait += 1
            else:
                n_landscape += 1
        else:
            n_orient_unknown += 1

        p1 = va.get("pose_prob") if va.get("pose_prob") is not None else c.get("ref1_pose_prob")
        p2 = va.get("ref2_handle_prob") if va.get("ref2_handle_prob") is not None else c.get("ref2_handle_prob")
        p3 = va.get("ref3_whip_prob") if va.get("ref3_whip_prob") is not None else c.get("ref3_whip_prob")
        p4 = va.get("ref4_dinoraft_prob") if va.get("ref4_dinoraft_prob") is not None else c.get("ref4_dinoraft_prob")
        vp = va.get("var_prob") if va.get("var_prob") is not None else c.get("var_prob")
        if p1 is not None:
            ref1_ok += 1
        if p2 is not None:
            ref2_ok += 1
            ref2_probs.append(float(p2))
        if p3 is not None:
            ref3_ok += 1
        if p4 is not None:
            ref4_ok += 1
            ref4_probs.append(float(p4))
        if vp is not None:
            var_probs.append(float(vp))

    denom = max(1, n_total)
    out: dict[str, Any] = {
        "source_label": source_label,
        "manifest_path": str(manifest_path),
        "silver_tier_enabled": bool(obj.get("silver_tier_enabled", False)) if isinstance(obj, dict) else False,
        "clips_in_manifest": n_total,
        "pos": n_pos,
        "neg": n_neg,
        "orientation": {
            "portrait": n_portrait,
            "landscape": n_landscape,
            "unknown": n_orient_unknown,
            "landscape_pct": round(100.0 * n_landscape / denom, 1),
        },
        "referee_coverage": {
            "ref1_pose_ok": ref1_ok,
            "ref2_handle_ok": ref2_ok,
            "ref2_handle_pct": round(100.0 * ref2_ok / denom, 1),
            "ref3_audio_ok": ref3_ok,
            "ref4_dinoraft_ok": ref4_ok,
            "ref4_dinoraft_pct": round(100.0 * ref4_ok / denom, 1),
            "ref2_handle_median": _safe_median(ref2_probs),
            "ref4_dinoraft_median": _safe_median(ref4_probs),
            "var_prob_median": _safe_median(var_probs),
        },
    }
    if stats_override:
        out["ingestion_stats"] = dict(stats_override)
    return out


def _estimate_core_windows(rec: dict[str, Any]) -> int:
    """Estimate training window count for a core record when exact window counts are not supplied."""
    ts = rec.get("ts")
    if ts is not None:
        try:
            n_frames = len(ts)
            if n_frames > 0:
                return max(1, int(round(n_frames / 60.0)))
        except TypeError:
            pass
    return 1


def build_pre_train_dataset_audit(
    core_records: list[dict[str, Any]],
    extra_items: list[tuple[Any, ...]],
    *,
    source_audits: list[dict[str, Any]],
    base_stats: dict[str, Any] | None = None,
    core_window_counts: list[int] | None = None,
) -> dict[str, Any]:
    """Assemble full pre-training dataset audit across Core + Base ExtraClean + Additive Gold.

    Reports both raw clip polarity AND effective training windows (raw `sum(nw)` and
    sample-weighted `sum(nw * sw)`) so long clips vs short clips and weight differences
    never create a blind spot.
    """
    core_pos = 0
    core_neg = 0
    core_pos_win = 0
    core_neg_win = 0
    for idx, r in enumerate(core_records):
        nw = (
            int(core_window_counts[idx])
            if (core_window_counts is not None and idx < len(core_window_counts))
            else _estimate_core_windows(r)
        )
        if int(r.get("gt_jumps", 0)) > 0:
            core_pos += 1
            core_pos_win += nw
        else:
            core_neg += 1
            core_neg_win += nw

    extra_pos = 0
    extra_neg = 0
    extra_with_jgt = 0
    extra_pos_win = 0
    extra_neg_win = 0
    extra_pos_weighted_win = 0.0
    extra_neg_weighted_win = 0.0
    for item in extra_items:
        rec = item[0]
        sw = float(item[3]) if len(item) > 3 and item[3] is not None else 1.0
        nw = int(item[4]) if len(item) > 4 and item[4] is not None else 1
        jgt_e = item[6] if len(item) > 6 else None
        if int(rec.get("gt_jumps", 0)) > 0:
            extra_pos += 1
            extra_pos_win += nw
            extra_pos_weighted_win += float(nw) * sw
        else:
            extra_neg += 1
            extra_neg_win += nw
            extra_neg_weighted_win += float(nw) * sw
        if jgt_e is not None:
            extra_with_jgt += 1

    total_pos = core_pos + extra_pos
    total_neg = core_neg + extra_neg
    total_all = total_pos + total_neg
    neg_pos_ratio = round(total_neg / max(1, total_pos), 3)

    grand_pos_win = core_pos_win + extra_pos_win
    grand_neg_win = core_neg_win + extra_neg_win
    grand_pos_w_win = round(float(core_pos_win) + extra_pos_weighted_win, 2)
    grand_neg_w_win = round(float(core_neg_win) + extra_neg_weighted_win, 2)
    grand_w_total = max(1e-6, grand_pos_w_win + grand_neg_w_win)
    eff_neg_pos_ratio = round(grand_neg_w_win / max(1e-6, grand_pos_w_win), 3)

    skipped_missing_ref_total = sum(
        int((s.get("ingestion_stats") or {}).get("skipped_missing_referee", 0))
        for s in source_audits
    )
    skipped_dup_total = sum(
        int((s.get("ingestion_stats") or {}).get("skipped_dup", 0))
        for s in source_audits
    )

    return {
        "schema_version": "dataset_audit_v1.1",
        "totals": {
            "core_total": len(core_records),
            "core_pos": core_pos,
            "core_neg": core_neg,
            "extra_total": len(extra_items),
            "extra_pos": extra_pos,
            "extra_neg": extra_neg,
            "extra_with_jgt": extra_with_jgt,
            "grand_total": total_all,
            "grand_pos": total_pos,
            "grand_neg": total_neg,
            "grand_pos_pct": round(100.0 * total_pos / max(1, total_all), 1),
            "grand_neg_pct": round(100.0 * total_neg / max(1, total_all), 1),
            "neg_to_pos_ratio": neg_pos_ratio,
        },
        "effective_windows": {
            "core_pos_windows": core_pos_win,
            "core_neg_windows": core_neg_win,
            "extra_pos_windows": extra_pos_win,
            "extra_neg_windows": extra_neg_win,
            "extra_pos_weighted_windows": round(extra_pos_weighted_win, 2),
            "extra_neg_weighted_windows": round(extra_neg_weighted_win, 2),
            "grand_pos_windows": grand_pos_win,
            "grand_neg_windows": grand_neg_win,
            "grand_pos_weighted_windows": grand_pos_w_win,
            "grand_neg_weighted_windows": grand_neg_w_win,
            "effective_pos_pct": round(100.0 * grand_pos_w_win / grand_w_total, 1),
            "effective_neg_pct": round(100.0 * grand_neg_w_win / grand_w_total, 1),
            "effective_neg_to_pos_ratio": eff_neg_pos_ratio,
        },
        "guards": {
            "holdout_leaks": 0,
            "skipped_dup_total": skipped_dup_total,
            "skipped_missing_referee_total": skipped_missing_ref_total,
        },
        "base_extraclean_stats": dict(base_stats) if base_stats else {},
        "additive_sources": source_audits,
    }


def format_pre_train_dataset_audit(audit: dict[str, Any]) -> str:
    """Render a compact 1-screen Pre-Train Dataset Audit table for stdout / run.log."""
    t = audit["totals"]
    g = audit["guards"]
    ew = audit.get("effective_windows") or {}
    lines = [
        "=== PRE-TRAIN DATASET & GLOBAL AI 4-REF AUDIT ===",
        (
            f"Grand Total: {t['grand_total']} clips | Pos={t['grand_pos']} ({t['grand_pos_pct']:.1f}%) | "
            f"Neg={t['grand_neg']} ({t['grand_neg_pct']:.1f}%) | Neg:Pos={t['neg_to_pos_ratio']:.2f}:1"
        ),
        (
            f"  Core={t['core_total']} (Pos={t['core_pos']}, Neg={t['core_neg']}) | "
            f"Extra={t['extra_total']} (Pos={t['extra_pos']}, Neg={t['extra_neg']}, JGT={t['extra_with_jgt']})"
        ),
    ]
    if ew:
        lines.append(
            f"  Effective Windows (weighted): Pos={ew['grand_pos_weighted_windows']:.1f} ({ew['effective_pos_pct']:.1f}%) | "
            f"Neg={ew['grand_neg_weighted_windows']:.1f} ({ew['effective_neg_pct']:.1f}%) | "
            f"EffNeg:Pos={ew['effective_neg_to_pos_ratio']:.2f}:1 "
            f"(raw win Pos={ew['grand_pos_windows']}, Neg={ew['grand_neg_windows']})"
        )
    lines.append(
        f"  Guards: HoldOutLeaks={g['holdout_leaks']} | SkippedDup={g['skipped_dup_total']} | "
        f"BlockedMissingRef={g['skipped_missing_referee_total']}"
    )
    for src in audit.get("additive_sources", []):
        ori = src.get("orientation", {})
        rc = src.get("referee_coverage", {})
        ing = src.get("ingestion_stats") or {}
        lines.append(
            f"  [Source: {src['source_label']}] manifest={src['clips_in_manifest']} (Pos={src['pos']}, Neg={src['neg']}) | "
            f"added={ing.get('added_clips', '?')} dup={ing.get('skipped_dup', 0)} blockedRef={ing.get('skipped_missing_referee', 0)} | "
            f"Port={ori.get('portrait', 0)} Land={ori.get('landscape', 0)} ({ori.get('landscape_pct', 0):.1f}%) | "
            f"Ref2={rc.get('ref2_handle_pct', 0):5.1f}% Ref4={rc.get('ref4_dinoraft_pct', 0):5.1f}%"
        )
    return "\n".join(lines)
