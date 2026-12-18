#!/usr/bin/env python3
"""Gate 0 Data-Centric Forensic Filter for Extra Train 3618 Arsenal.

Audits `extra_train_3618_manifest.json` + `extra_train_3618_targets.npz` (and optional
4-Referee Cloud VAR verdict overrides) to quarantine label-poisoned or noisy clips
WITHOUT rebuilding the 203 MB `extra_train_3618_jvf8_24ch.jvxbin` binary.

Quarantine rules:
  1. CONTRA_ACTIVE_FLIPPED_POS_TO_NEG:
     Any `tier_3c_pure_hard_neg` clip originating from `jgt_v13_rescued_neg` or a known
     positive jump-rope source prefix (`ds8_kag_ucf101_pos`, `ds8_kag_ucf50_pos`,
     `yt_`, `k400_`, `k700_`, `js_`, `jumprope`, `jump_rope`, `skipping`) is quarantined
     unless explicitly certified `GOLD_HARD_NEGATIVE` by the 4-Referee Cloud VAR panel.
  2. SILVER_HIGH_DISAGREEMENT_CV:
     `tier_3b_silver_teacher` clips whose teacher ensemble `cv > max_silver_cv` (default 0.25).
  3. SILVER_TARGET_GT_MISMATCH:
     Positive clips where `targets.npz` integrated rate (`sum(rate)/30.0`) disagrees with
     `gt_count` outside `[0.55, 1.65]` or yields `< 0.5` estimated jumps.
  4. DEAD_ACTIVE_MASK:
     Positive clips with `est_jumps >= 3.0` but `mean(amask) < 0.05`.
  5. ZERO_LEAKAGE_GUARD:
     Any stem overlapping `manifest_all.tsv` (core 170) or `manifest_holdout20.tsv` (holdout 26).
"""

from __future__ import annotations

import argparse
import collections
import csv
import json
import pathlib
from typing import Any

import numpy as np

DEFAULT_QUARANTINE_OUT = (
    pathlib.Path(__file__).resolve().parents[1]
    / "dataset"
    / "extra_train_3618_gate0_quarantine.json"
)
DEFAULT_CORE_MANIFEST = (
    pathlib.Path(__file__).resolve().parents[1] / "dataset" / "manifest_all.tsv"
)
DEFAULT_HOLDOUT_MANIFEST = (
    pathlib.Path(__file__).resolve().parents[1] / "dataset" / "manifest_holdout20.tsv"
)

POSITIVE_ORIGIN_PREFIXES = (
    "ds8_kag_ucf101_pos",
    "ds8_kag_ucf50_pos",
    "yt_",
    "k400_",
    "k700_",
    "k700p2_",
    "js_",
)
POSITIVE_ORIGIN_TOKENS = ("jumprope", "jump_rope", "skipping")


def _load_tsv_stems(path: pathlib.Path | None) -> set[str]:
    if path is None or not path.is_file():
        return set()
    stems: set[str] = set()
    with path.open("r", encoding="utf-8", newline="") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            raw = row.get("video") or row.get("filename") or row.get("stem") or ""
            if raw:
                stems.add(pathlib.Path(raw).stem)
    return stems


def _is_positive_origin_stem(stem: str) -> bool:
    low = stem.lower()
    if any(low.startswith(p) for p in POSITIVE_ORIGIN_PREFIXES):
        return True
    return any(tok in low for tok in POSITIVE_ORIGIN_TOKENS)


def load_4ref_gold_verdicts(path: pathlib.Path | None) -> dict[str, str]:
    """Load optional 4-Referee Cloud VAR verdicts keyed by stem."""
    if path is None or not path.is_file():
        return {}
    raw = json.loads(path.read_text(encoding="utf-8"))
    rows = raw if isinstance(raw, list) else raw.get("clips") or raw.get("predictions") or []
    out: dict[str, str] = {}
    for row in rows:
        if isinstance(row, dict) and "stem" in row and "verdict" in row:
            out[str(row["stem"])] = str(row["verdict"])
    return out


def audit_extra_train_manifest(
    manifest: dict[str, Any],
    targets_npz: Any | None = None,
    core_stems: set[str] | None = None,
    holdout_stems: set[str] | None = None,
    var4_verdicts: dict[str, str] | None = None,
    max_silver_cv: float = 0.25,
    min_rate_gt_ratio: float = 0.55,
    max_rate_gt_ratio: float = 1.65,
    min_pos_amask_mean: float = 0.05,
) -> dict[str, Any]:
    """Run deterministic Gate 0 audit and return quarantine + clean summary dict."""
    clips = manifest.get("clips", [])
    core_set = core_stems or set()
    holdout_set = holdout_stems or set()
    var4_map = var4_verdicts or {}
    npz_keys = set(targets_npz.files) if targets_npz is not None else set()

    quarantined: dict[str, dict[str, Any]] = {}
    reason_counts: collections.Counter[str] = collections.Counter()
    bucket_counts = {"CONTRA_ACTIVE": 0, "BORDERLINE": 0, "CLEAN": 0}
    clean_tier_counts: collections.Counter[str] = collections.Counter()

    for clip in clips:
        stem = str(clip["stem"])
        tier = str(clip["tier"])
        src = str(clip.get("source") or clip.get("source_dataset") or "")
        reasons: list[str] = []
        bucket = "CLEAN"

        # Rule 5: Zero-leakage guard against core 170 and holdout 26
        if stem in holdout_set:
            reasons.append("ZERO_LEAKAGE_HOLDOUT26_OVERLAP")
            bucket = "CONTRA_ACTIVE"
        elif stem in core_set:
            reasons.append("ZERO_LEAKAGE_CORE170_OVERLAP")
            bucket = "CONTRA_ACTIVE"

        if tier == "tier_3c_pure_hard_neg":
            # Rule 1: Pose-only flipped positive-origin clips -> CONTRA_ACTIVE unless 4-Ref VAR certifies GOLD_HARD_NEGATIVE
            is_flipped = src == "jgt_v13_rescued_neg" or _is_positive_origin_stem(stem)
            if is_flipped and var4_map.get(stem) != "GOLD_HARD_NEGATIVE":
                reasons.append("CONTRA_ACTIVE_FLIPPED_POS_TO_NEG")
                bucket = "CONTRA_ACTIVE"
        else:
            # Rule 2: High teacher ensemble disagreement on silver clips
            cv_val = clip.get("cv")
            if tier == "tier_3b_silver_teacher" and cv_val is not None and float(cv_val) > max_silver_cv:
                reasons.append("SILVER_HIGH_DISAGREEMENT_CV")
                if bucket == "CLEAN":
                    bucket = "BORDERLINE"

            # Rules 3 & 4: Target rate vs gt_count consistency + active mask health
            rate_key = f"{stem}__rate"
            amask_key = f"{stem}__amask"
            if targets_npz is not None and rate_key in npz_keys:
                rate = np.asarray(targets_npz[rate_key], dtype=np.float32)
                if not np.all(np.isfinite(rate)):
                    reasons.append("NON_FINITE_TARGET_RATE")
                    bucket = "CONTRA_ACTIVE"
                else:
                    est_jumps = float(rate.sum()) / 30.0
                    gt_c = float(clip.get("gt_count", clip.get("gt_jumps", 0.0)))
                    if est_jumps < 0.5:
                        reasons.append("POS_ZERO_EST_JUMPS")
                        bucket = "CONTRA_ACTIVE"
                    elif gt_c > 0.0:
                        ratio = est_jumps / gt_c
                        if ratio < min_rate_gt_ratio or ratio > max_rate_gt_ratio:
                            reasons.append("SILVER_TARGET_GT_MISMATCH")
                            if bucket == "CLEAN":
                                bucket = "BORDERLINE"
                    if amask_key in npz_keys:
                        amask = np.asarray(targets_npz[amask_key], dtype=np.float32)
                        if est_jumps >= 3.0 and float(amask.mean()) < min_pos_amask_mean:
                            reasons.append("DEAD_ACTIVE_MASK")
                            if bucket == "CLEAN":
                                bucket = "BORDERLINE"

        if reasons:
            bucket_counts[bucket] += 1
            for r in reasons:
                reason_counts[r] += 1
            quarantined[stem] = {
                "tier": tier,
                "source": src,
                "bucket": bucket,
                "reasons": reasons,
            }
        else:
            bucket_counts["CLEAN"] += 1
            clean_tier_counts[tier] += 1

    clean_pos = int(clean_tier_counts["tier_3a_gold_human"] + clean_tier_counts["tier_3b_silver_teacher"])
    clean_neg = int(clean_tier_counts["tier_3c_pure_hard_neg"])
    return {
        "schema_version": "jumpvex_extra_train_3618_gate0_quarantine_v1",
        "source_manifest_schema": manifest.get("schema_version", "unknown"),
        "policy": {
            "max_silver_cv": max_silver_cv,
            "min_rate_gt_ratio": min_rate_gt_ratio,
            "max_rate_gt_ratio": max_rate_gt_ratio,
            "min_pos_amask_mean": min_pos_amask_mean,
            "require_4ref_var_for_flipped_neg": True,
        },
        "summary": {
            "total_input_clips": len(clips),
            "quarantined_total": len(quarantined),
            "clean_total": clean_pos + clean_neg,
            "clean_pos": clean_pos,
            "clean_neg": clean_neg,
            "bucket_counts": bucket_counts,
            "clean_tier_counts": dict(sorted(clean_tier_counts.items())),
            "reason_counts": dict(sorted(reason_counts.items())),
        },
        "quarantined_stems": sorted(quarantined.keys()),
        "quarantined_details": dict(sorted(quarantined.items())),
    }


def load_gate0_quarantine_stems(path: pathlib.Path | None = None) -> set[str]:
    """Load quarantined stem set for O(1) filtering inside training loaders."""
    qpath = path or DEFAULT_QUARANTINE_OUT
    if not qpath.is_file():
        return set()
    data = json.loads(qpath.read_text(encoding="utf-8"))
    return set(str(s) for s in data.get("quarantined_stems", []))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--manifest", type=pathlib.Path, required=True)
    ap.add_argument("--targets-npz", type=pathlib.Path, default=None)
    ap.add_argument("--var4-verdicts", type=pathlib.Path, default=None)
    ap.add_argument("--core-manifest", type=pathlib.Path, default=DEFAULT_CORE_MANIFEST)
    ap.add_argument("--holdout-manifest", type=pathlib.Path, default=DEFAULT_HOLDOUT_MANIFEST)
    ap.add_argument("--max-silver-cv", type=float, default=0.25)
    ap.add_argument("--out", type=pathlib.Path, default=DEFAULT_QUARANTINE_OUT)
    args = ap.parse_args()

    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    npz = np.load(args.targets_npz, allow_pickle=True) if args.targets_npz and args.targets_npz.is_file() else None
    try:
        report = audit_extra_train_manifest(
            manifest=manifest,
            targets_npz=npz,
            core_stems=_load_tsv_stems(args.core_manifest),
            holdout_stems=_load_tsv_stems(args.holdout_manifest),
            var4_verdicts=load_4ref_gold_verdicts(args.var4_verdicts),
            max_silver_cv=args.max_silver_cv,
        )
    finally:
        if npz is not None:
            npz.close()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(json.dumps(report["summary"], indent=2))
    print(f"Wrote Gate 0 quarantine registry -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
