#!/usr/bin/env python3
"""
Unified 1-Master Extra Train Append-Merger (`extra_train_master.jvxbin`).

Eliminates fragmented v1/v2/v3 extra-train archives by merging ALL verified 100% SOP AI Global VAR
inputs (any prior `extra_train_master.jvxbin` + `extra_train_v2_hn_jvf8_24ch.jvxbin` +
`pos_shard_*_jvf8_24ch.jvxbin` + `shard_*_jvf8_24ch.jvxbin`) into one canonical master arsenal:
  - extra_train_master.jvxbin
  - extra_train_master_targets.npz
  - extra_train_master_manifest.json
  - extra_train_master_quarantine.json

Enforces:
  - 0% Silver tier (strictly GOLD_POSITIVE + GOLD_HARD_NEGATIVE only)
  - 0 duplicate clip names (idempotent append-merge)
  - 0 leakage against core170 (`manifest_all.tsv`) and locked `holdout26` (`manifest_holdout20.tsv`)
"""

from __future__ import annotations

import argparse
import json
import struct
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_harvest_extra_v2_hn as base_h  # noqa: E402
import extract_poses as ep  # noqa: E402



def read_jvf8_24ch(path: Path) -> list[dict[str, Any]]:
    """Read JVF8 v2 24-ch binary archive into record dicts."""
    recs: list[dict[str, Any]] = []
    with open(path, "rb") as f:
        magic = f.read(4)
        if magic != b"JVF8":
            raise ValueError(f"Bad magic in {path}: {magic!r}")
        ver, nch, nrec = struct.unpack("<HHI", f.read(8))
        if ver >= 2:
            _ = f.read(8)
        for _ in range(nrec):
            nlen = struct.unpack("<H", f.read(2))[0]
            name = f.read(nlen).decode("utf-8")
            if ver >= 2:
                tlen, gt_j, is_ijrc, has3d = struct.unpack("<IIIB", f.read(13))
            else:
                tlen, gt_j, is_ijrc = struct.unpack("<III", f.read(12))
                has3d = 1
            ts = np.frombuffer(f.read(tlen * 8), dtype="<i8").copy()
            feats = np.frombuffer(f.read(tlen * nch * 4), dtype="<f4").reshape(tlen, nch).copy()
            recs.append(
                {
                    "name": name,
                    "ts": ts,
                    "feats": feats,
                    "gt_jumps": int(gt_j),
                    "is_ijrc": int(is_ijrc),
                    "has_3d": int(has3d),
                }
            )
    return recs


def _find_matching_npz(jvxbin_path: Path) -> Path | None:
    stem = jvxbin_path.name
    candidates: list[Path] = []
    if stem.endswith("_jvf8_24ch.jvxbin"):
        candidates.append(jvxbin_path.with_name(stem[: -len("_jvf8_24ch.jvxbin")] + "_targets.npz"))
    if stem.endswith(".jvxbin"):
        candidates.append(jvxbin_path.with_name(stem[: -len(".jvxbin")] + "_targets.npz"))
    for c in candidates:
        if c != jvxbin_path and c.is_file():
            return c
    return None


def _find_matching_manifest(jvxbin_path: Path) -> Path | None:
    stem = jvxbin_path.name
    candidates: list[Path] = []
    if stem.endswith("_jvf8_24ch.jvxbin"):
        candidates.append(jvxbin_path.with_name(stem[: -len("_jvf8_24ch.jvxbin")] + "_manifest.json"))
    if stem.endswith(".jvxbin"):
        candidates.append(jvxbin_path.with_name(stem[: -len(".jvxbin")] + "_manifest.json"))
    for c in candidates:
        if c != jvxbin_path and c.is_file():
            return c
    return None


def discover_master_input_bins(input_root: Path) -> list[Path]:
    """Discover all prior master, HN merge, HN shard, and Gold Positive shard .jvxbin files."""
    if not input_root.is_dir():
        return []
    patterns = (
        "extra_train_master.jvxbin",
        "extra_train_v2_hn_jvf8_24ch.jvxbin",
        "pos_shard_*_jvf8_24ch.jvxbin",
        "shard_*_jvf8_24ch.jvxbin",
    )
    found: list[Path] = []
    seen: set[Path] = set()
    for pat in patterns:
        for p in sorted(input_root.rglob(pat)):
            rp = p.resolve()
            if rp not in seen and p.is_file():
                seen.add(rp)
                found.append(p)
    return found


def _check_mandatory_referees_meta(meta: dict[str, Any]) -> tuple[bool, str]:
    """Fail-closed check requiring Ref1 (Pose) + Ref2 (Wrist Handle) + Ref4 (DINO+RAFT)."""
    if not isinstance(meta, dict) or not meta:
        return False, "MERGE_MISSING_VAR_AUDIT"
    va = meta.get("var_audit")
    if isinstance(va, dict):
        p1 = va.get("pose_prob")
        p2 = va.get("ref2_handle_prob")
        p4 = va.get("ref4_dinoraft_prob")
        verdict = va.get("verdict") or va.get("var_verdict")
    else:
        p1 = meta.get("ref1_pose_prob")
        p2 = meta.get("ref2_handle_prob")
        p4 = meta.get("ref4_dinoraft_prob")
        verdict = meta.get("var_verdict") or meta.get("verdict")
    missing = []
    if p1 is None:
        missing.append("ref1_pose")
    if p2 is None:
        missing.append("ref2_handle")
    if p4 is None:
        missing.append("ref4_dinoraft")
    if missing:
        return False, f"MERGE_MISSING_MANDATORY_REFEREE({','.join(missing)})"
    if verdict is not None and str(verdict) not in ("GOLD_POSITIVE", "GOLD_HARD_NEGATIVE"):
        return False, f"MERGE_NON_GOLD_VERDICT({verdict})"
    return True, "OK"


def merge_into_extra_train_master(
    input_root: Path,
    out_dir: Path,
    forbidden_stems: set[str] | None = None,
    require_mandatory_referees: bool = True,
) -> dict[str, Any]:
    """Append-merge all discovered 100% SOP VAR bins & quarantine logs into extra_train_master.jvxbin."""
    out_dir.mkdir(parents=True, exist_ok=True)
    forbidden = {s.lower() for s in (forbidden_stems or set())}

    # Collect all quarantine records first so previously quarantined stems are never re-admitted
    quarantined_clips: list[dict[str, Any]] = []
    quarantined_names: set[str] = set()
    for q_pat in ("*quarantine*.json",):
        for qp in sorted(input_root.rglob(q_pat)):
            if not qp.is_file():
                continue
            try:
                qobj = json.loads(qp.read_text(encoding="utf-8"))
                rows = qobj.get("clips", qobj.get("quarantined", [])) if isinstance(qobj, dict) else []
                for row in rows:
                    if isinstance(row, dict):
                        qn = str(row.get("name", "")).strip()
                        if qn and qn not in quarantined_names:
                            quarantined_names.add(qn)
                            quarantined_clips.append(row)
            except Exception:
                continue

    bins = discover_master_input_bins(input_root)
    merged_records: list[dict[str, Any]] = []
    merged_targets: dict[str, np.ndarray] = {}
    clip_meta_rows: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    source_counts: dict[str, int] = {}
    pos_clips = 0
    neg_clips = 0
    skipped_dup = 0
    skipped_leak = 0
    skipped_quarantined = 0
    skipped_missing_referee = 0

    for bp in bins:
        recs = read_jvf8_24ch(bp)
        npz_path = _find_matching_npz(bp)
        npz_obj = np.load(npz_path, allow_pickle=False) if npz_path is not None else None

        mf_path = _find_matching_manifest(bp)
        mf_by_name: dict[str, dict[str, Any]] = {}
        if mf_path is not None:
            try:
                mf_raw = json.loads(mf_path.read_text(encoding="utf-8"))
                for c in mf_raw.get("clips", []):
                    if isinstance(c, dict):
                        cname = c.get("name") or c.get("stem")
                        if cname:
                            mf_by_name[str(cname)] = c
            except Exception:
                pass

        for rec in recs:
            name = str(rec["name"])
            stem_low = Path(name).stem.lower()
            if name in seen_names:
                skipped_dup += 1
                continue
            if stem_low in forbidden or name.lower() in forbidden:
                skipped_leak += 1
                continue
            if name in quarantined_names:
                skipped_quarantined += 1
                continue

            meta = mf_by_name.get(name, {})
            if require_mandatory_referees:
                ok_ref, ref_reason = _check_mandatory_referees_meta(meta)
                if not ok_ref:
                    skipped_missing_referee += 1
                    quarantined_names.add(name)
                    quarantined_clips.append({"name": name, "reason": ref_reason, "source_bin": bp.name})
                    continue

            seen_names.add(name)
            gt_j = int(rec["gt_jumps"])
            t_len = int(len(rec["ts"]))
            if npz_obj is not None and name in npz_obj.files:
                tgt = np.asarray(npz_obj[name], dtype=np.float32)
                if len(tgt) != t_len:
                    tgt = np.zeros(t_len, dtype=np.float32)
            else:
                tgt = np.zeros(t_len, dtype=np.float32)

            merged_records.append(rec)
            merged_targets[name] = tgt

            if gt_j > 0:
                pos_clips += 1
                tier = "GOLD_POSITIVE"
            else:
                neg_clips += 1
                tier = "GOLD_HARD_NEGATIVE"

            src_tag = str(meta.get("source_tag") or meta.get("source_dataset") or name.split("__", 1)[0])
            source_counts[src_tag] = source_counts.get(src_tag, 0) + 1
            clip_meta_rows.append(
                {
                    "name": name,
                    "tier": tier,
                    "source_tag": src_tag,
                    "gt_jumps": gt_j,
                    "n_frames": t_len,
                    "var_audit": meta.get("var_audit"),
                }
            )

        if npz_obj is not None:
            npz_obj.close()

    bin_out = out_dir / "extra_train_master.jvxbin"
    npz_out = out_dir / "extra_train_master_targets.npz"
    mf_out = out_dir / "extra_train_master_manifest.json"
    q_out = out_dir / "extra_train_master_quarantine.json"

    tmp_bin = out_dir / ".extra_train_master.jvxbin.tmp"
    ep.write_features_v18_jvxbin(tmp_bin, merged_records)
    tmp_bin.replace(bin_out)

    np.savez_compressed(npz_out, **merged_targets)

    q_out.write_text(
        json.dumps(
            {
                "schema_version": "jumpvex_extra_train_master_quarantine_v1",
                "quarantined_total": len(quarantined_clips),
                "clips": quarantined_clips,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    manifest = {
        "schema_version": "jumpvex_extra_train_master_jvf8_v1",
        "ai_global_var_sop": "100pct_mp4_var_binary_gold_only_zero_silver",
        "silver_tier_enabled": False,
        "input_bins_merged": [str(p.name) for p in bins],
        "total_clips": len(merged_records),
        "gold_positive_clips": pos_clips,
        "gold_hard_negative_clips": neg_clips,
        "total_frames": int(sum(len(r["ts"]) for r in merged_records)),
        "quarantined_total": len(quarantined_clips),
        "require_mandatory_referees": bool(require_mandatory_referees),
        "skipped_missing_referee": skipped_missing_referee,
        "skipped_dup": skipped_dup,
        "skipped_leak": skipped_leak,
        "skipped_quarantined": skipped_quarantined,
        "jvxbin_bytes": bin_out.stat().st_size,
        "targets_npz_bytes": npz_out.stat().st_size,
        "num_channels": int(ep.NUM_CHANNELS),
        "channel_schema_sha256_prefix": ep.CHANNEL_SCHEMA_SHA256_PREFIX.hex(),
        "source_audit": source_counts,
        "clips": clip_meta_rows,
    }
    mf_out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified 1-Master Extra Train Append-Merger")
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    args = parser.parse_args(argv)

    t0 = time.time()
    forbidden = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)
    manifest = merge_into_extra_train_master(args.input_root, args.out_dir, forbidden_stems=forbidden)
    summary = {k: v for k, v in manifest.items() if k != "clips"}
    print(f"[{time.time()-t0:5.1f}s] EXTRA TRAIN MASTER MERGE COMPLETE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
