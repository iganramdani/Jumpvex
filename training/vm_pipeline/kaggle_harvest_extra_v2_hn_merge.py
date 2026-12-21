#!/usr/bin/env python3
"""
Merge 5 Kaggle CPU Shard Outputs (`shard_0..4_jvf8_24ch.jvxbin`) into one unified
Full 4-Referee AI-Global-VAR-verified 24-ch JVF8 Hard Negative v2 bundle:
  - `extra_train_v2_hn_jvf8_24ch.jvxbin`
  - `extra_train_v2_hn_manifest.json`
  - `extra_train_v2_hn_targets.npz`
  - `extra_train_v2_hn_quarantine.json`
  - `harvest_summary.json`
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_harvest_extra_v2_hn as hv2  # noqa: E402
import train_v20 as tv  # noqa: E402

AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_hard_neg_binary_gate"


def merge_shard_directories(
    search_root: Path,
    out_dir: Path,
    dataset_dir: Path | None = None,
    require_mandatory_referees: bool = True,
) -> dict[str, Any]:
    """Merge all discovered `shard_*_jvf8_24ch.jvxbin` + quarantine logs with 0-dup & 0-leak guards."""
    forbidden = hv2.load_forbidden_stems(dataset_dir) if dataset_dir and dataset_dir.is_dir() else set()
    seen_stems: set[str] = set()
    records: list[dict[str, Any]] = []
    manifest_clips: list[dict[str, Any]] = []
    quarantined_all: list[dict[str, Any]] = []
    source_stats: dict[str, int] = {}
    skipped_missing_referee = 0

    bin_files = sorted(search_root.rglob("shard_*_jvf8_24ch.jvxbin"))
    if not bin_files:
        raise FileNotFoundError(f"No shard_*_jvf8_24ch.jvxbin found under {search_root}")

    for qf in sorted(search_root.rglob("shard_*_quarantine.json")):
        try:
            qdata = json.loads(qf.read_text(encoding="utf-8"))
            quarantined_all.extend(qdata.get("clips", []))
        except Exception:
            pass

    for bf in bin_files:
        man_path = bf.with_name(bf.name.replace("_jvf8_24ch.jvxbin", "_manifest.json"))
        clip_meta_by_stem: dict[str, dict[str, Any]] = {}
        if man_path.is_file():
            m = json.loads(man_path.read_text(encoding="utf-8"))
            for c in m.get("clips", []):
                clip_meta_by_stem[str(c["stem"])] = c

        loaded = tv.load_features_v18(bf)
        for r in loaded:
            stem = str(r["name"])
            st_low = stem.lower()
            if st_low in seen_stems or st_low in forbidden:
                continue
            meta = clip_meta_by_stem.get(stem, {})
            if require_mandatory_referees:
                va = meta.get("var_audit") if isinstance(meta.get("var_audit"), dict) else {}
                p1 = va.get("pose_prob") if va.get("pose_prob") is not None else meta.get("ref1_pose_prob")
                p2 = va.get("ref2_handle_prob") if va.get("ref2_handle_prob") is not None else meta.get("ref2_handle_prob")
                p4 = va.get("ref4_dinoraft_prob") if va.get("ref4_dinoraft_prob") is not None else meta.get("ref4_dinoraft_prob")
                verdict = va.get("verdict") or meta.get("var_verdict")
                missing = [k for k, v in (("ref1_pose", p1), ("ref2_handle", p2), ("ref4_dinoraft", p4)) if v is None]
                verdict_bad = verdict is not None and str(verdict) not in ("GOLD_HARD_NEGATIVE", "GOLD_POSITIVE")
                if missing or verdict_bad:
                    skipped_missing_referee += 1
                    reason = (
                        f"MERGE_MISSING_MANDATORY_REFEREE({','.join(missing)})"
                        if missing
                        else f"MERGE_NON_GOLD_VERDICT({verdict})"
                    )
                    quarantined_all.append({"stem": stem, "name": stem, "reason": reason, "source_bin": bf.name})
                    continue
            seen_stems.add(st_low)
            records.append(r)
            src_ds = str(meta.get("source_dataset", "harvest_v2_hn"))
            source_stats[src_ds] = source_stats.get(src_ds, 0) + 1
            dur_s = float(meta.get("dur_s", 0.0))
            if dur_s <= 0.0 and len(r["ts"]) >= 2:
                dur_s = round(float((r["ts"][-1] - r["ts"][0]) / 1000.0), 2)
            manifest_clips.append(
                {
                    "stem": stem,
                    "tier": "tier_3c_pure_hard_neg",
                    "sample_weight": 0.85,
                    "source_dataset": src_ds,
                    "yt_id": "",
                    "gt_jumps": 0,
                    "gt_count": 0.0,
                    "ss_known": True,
                    "n_frames": int(len(r["ts"])),
                    "dur_s": dur_s,
                    "ai_global_var_verified": bool(meta.get("ai_global_var_verified", False)),
                    "var_prob": meta.get("var_prob"),
                    "var_verdict": meta.get("var_verdict"),
                    "var_reason": meta.get("var_reason"),
                    "ropeless_veto": meta.get("ropeless_veto"),
                    "active_referees": meta.get("active_referees"),
                    "ref1_pose_prob": meta.get("ref1_pose_prob"),
                    "ref2_handle_prob": meta.get("ref2_handle_prob"),
                    "ref2_scale_conf": meta.get("ref2_scale_conf"),
                    "ref3_whip_prob": meta.get("ref3_whip_prob"),
                    "ref3_audio_conf": meta.get("ref3_audio_conf"),
                    "ref4_dinoraft_prob": meta.get("ref4_dinoraft_prob"),
                }
            )

    summary = hv2.pack_harvest_artifacts(out_dir, records, manifest_clips, source_stats)
    summary["require_mandatory_referees"] = bool(require_mandatory_referees)
    summary["skipped_missing_referee"] = skipped_missing_referee
    summary["quarantined_total"] = len(quarantined_all)
    summary["ai_global_var_sop"] = AI_GLOBAL_VAR_SOP
    summary["silver_tier_enabled"] = False
    hv2._atomic_write_json(
        out_dir / "extra_train_v2_hn_quarantine.json",
        {
            "ai_global_var_sop": AI_GLOBAL_VAR_SOP,
            "quarantined_total": len(quarantined_all),
            "clips": quarantined_all,
        },
    )
    hv2._atomic_write_json(out_dir / "harvest_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Merge 5 Kaggle CPU Hard Negative v2 shards (Full 4-Referee VAR)")
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--dataset-dir", type=Path, default=SCRIPT_DIR.parent / "dataset")
    args = parser.parse_args(argv)

    t0 = time.time()
    summary = merge_shard_directories(args.input_root, args.out_dir, args.dataset_dir)
    print(f"[{time.time() - t0:5.1f}s] MERGE V2 HN COMPLETE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
