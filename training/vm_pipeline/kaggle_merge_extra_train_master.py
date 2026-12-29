#!/usr/bin/env python3
"""
Unified 1-Master Extra Train Append-Merger (`extra_train_master.jvxbin`).

Eliminates fragmented v1/v2/v3 extra-train archives by merging ALL verified 100% SOP AI Global VAR
inputs (any prior `extra_train_master.jvxbin` + `*_jvf8_24ch.jvxbin` masters/shards) into one
canonical clean master arsenal:
  - extra_train_master.jvxbin
  - extra_train_master_targets.npz
  - extra_train_master_manifest.json
  - extra_train_master_quarantine.json

Enforces:
  - 0% Silver tier & 0% legacy 3618 / Gate 0 un-audited clips
  - Mandatory 4-Referee VAR coverage: Ref1 (Pose) + Ref2 (Wrist Handle) + Ref4 (DINOv2+RAFT)
  - Explicit 0-jump rope-in-hand HN vaccine allowlist (`GOLD_HN_ROPE_IN_HAND_ZERO_JUMP_VERIFIED`)
    only when `gt_jumps == 0` and all 3 mandatory referees are non-None
  - 0 duplicate clip names or YouTube IDs (idempotent append-merge)
  - 0 leakage against core170 (`manifest_all.tsv`) and locked `holdout26` (`manifest_holdout20.tsv`)
"""

from __future__ import annotations

import argparse
import json
import os
import re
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

import extract_poses as ep  # noqa: E402

ROPE_IN_HAND_ZERO_JUMP_GATE = "GOLD_HN_ROPE_IN_HAND_ZERO_JUMP_VERIFIED"
LEGACY_SKIP_TOKENS = ("3618", "extratrain_3618", "legacy_gate0")


def _norm_stem(s: str) -> str:
    s = Path(str(s)).name
    for ext in (".mp4", ".mkv", ".webm", ".mov", ".tsv", ".wav"):
        if s.lower().endswith(ext):
            s = s[: -len(ext)]
    return s.removesuffix("#mlkit").strip().lower()


def _extract_ytid(s: str) -> str:
    m = re.search(r"(?:^|_)([a-z0-9_-]{11})(?:_\d{6})?$", _norm_stem(s))
    return m.group(1) if m else ""


def load_forbidden_stems(
    dataset_dir: Path,
    existing_extra_manifest: Path | None = None,
) -> set[str]:
    """Collect all Core 170, Hold-Out 26, and optional extra-manifest stems to guarantee 0 leaks/dups."""
    forbidden: set[str] = set()
    for fname in ("manifest_all.tsv", "manifest_holdout20.tsv", "manifest64.tsv"):
        p = dataset_dir / fname
        if not p.is_file():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split("\t")
            for tok in parts[:2]:
                tok = tok.strip()
                if tok:
                    forbidden.add(Path(tok).stem.lower())
    if existing_extra_manifest and existing_extra_manifest.is_file():
        try:
            data = json.loads(existing_extra_manifest.read_text(encoding="utf-8"))
            for clip in data.get("clips", []):
                st = str(clip.get("stem", "")).strip()
                if st:
                    forbidden.add(st.lower())
        except Exception:
            pass
    return forbidden


def _atomic_write_json(dst: Path, obj: dict[str, Any]) -> None:
    tmp = dst.with_name(f".{dst.name}.tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, dst)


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
    sibling_manifests = sorted(
        p for p in jvxbin_path.parent.glob("*manifest*.json")
        if p.is_file() and not p.name.startswith(".")
    )
    if len(sibling_manifests) == 1:
        return sibling_manifests[0]
    return None


def _is_legacy_excluded_path(path: Path) -> bool:
    low = str(path).lower()
    return any(tok in low for tok in LEGACY_SKIP_TOKENS)


def discover_master_input_bins(
    input_root: Path | list[Path],
    *,
    exclude_dir: Path | None = None,
    skip_legacy_3618: bool = True,
) -> list[Path]:
    """Discover all prior master, HN merge, HN shard, and Gold Positive shard .jvxbin files."""
    roots = [input_root] if isinstance(input_root, Path) else list(input_root)
    patterns = (
        "extra_train_master.jvxbin",
        "extra_train_v2_hn_jvf8_24ch.jvxbin",
        "pos_shard_*_jvf8_24ch.jvxbin",
        "shard_*_jvf8_24ch.jvxbin",
        "*_jvf8_24ch.jvxbin",
    )
    excluded_resolved = exclude_dir.resolve() if exclude_dir is not None else None
    found: list[Path] = []
    seen: set[Path] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for pat in patterns:
            for p in sorted(root.rglob(pat)):
                if p.name.startswith(".") or not p.is_file():
                    continue
                rp = p.resolve()
                if excluded_resolved is not None and (
                    rp == excluded_resolved or excluded_resolved in rp.parents
                ):
                    continue
                if skip_legacy_3618 and _is_legacy_excluded_path(rp):
                    continue
                if rp not in seen:
                    seen.add(rp)
                    found.append(p)
    return found


def _normalize_var_audit(meta: dict[str, Any]) -> dict[str, Any] | None:
    """Return a canonical `var_audit` dict from either nested or flat manifest schemas."""
    if not isinstance(meta, dict) or not meta:
        return None
    va = meta.get("var_audit")
    if isinstance(va, dict) and va:
        return dict(va)
    if meta.get("ref1_pose_prob") is not None or meta.get("ref2_handle_prob") is not None or meta.get("ref4_dinoraft_prob") is not None:
        return {
            "pose_prob": meta.get("ref1_pose_prob"),
            "ref2_handle_prob": meta.get("ref2_handle_prob"),
            "ref3_whip_prob": meta.get("ref3_whip_prob"),
            "ref4_dinoraft_prob": meta.get("ref4_dinoraft_prob"),
            "var_prob": meta.get("var_prob"),
            "verdict": meta.get("var_verdict") or meta.get("verdict"),
            "gate_reason": meta.get("gate_reason"),
            "eff_w": meta.get("eff_w"),
            "eff_h": meta.get("eff_h"),
        }
    return None


def _check_mandatory_referees_meta(meta: dict[str, Any], gt_jumps: int | None = None) -> tuple[bool, str]:
    """Fail-closed check requiring Ref1 (Pose) + Ref2 (Wrist Handle) + Ref4 (DINO+RAFT)."""
    va = _normalize_var_audit(meta)
    if va is None:
        return False, "MERGE_MISSING_VAR_AUDIT"
    p1 = va.get("pose_prob")
    p2 = va.get("ref2_handle_prob")
    p4 = va.get("ref4_dinoraft_prob")
    verdict = va.get("verdict") or va.get("var_verdict")
    gate_reason = va.get("gate_reason")

    missing = []
    if p1 is None:
        missing.append("ref1_pose")
    if p2 is None:
        missing.append("ref2_handle")
    if p4 is None:
        missing.append("ref4_dinoraft")
    if missing:
        return False, f"MERGE_MISSING_MANDATORY_REFEREE({','.join(missing)})"

    effective_gt = gt_jumps if gt_jumps is not None else meta.get("gt_jumps")
    rope_in_hand_zero_ok = (
        effective_gt is not None
        and int(effective_gt) == 0
        and str(gate_reason or "") == ROPE_IN_HAND_ZERO_JUMP_GATE
    )
    if (
        verdict is not None
        and str(verdict) not in ("GOLD_POSITIVE", "GOLD_HARD_NEGATIVE")
        and not rope_in_hand_zero_ok
    ):
        return False, f"MERGE_NON_GOLD_VERDICT({verdict})"
    return True, "OK"


def merge_into_extra_train_master(
    input_root: Path | list[Path],
    out_dir: Path,
    forbidden_stems: set[str] | None = None,
    require_mandatory_referees: bool = True,
    skip_legacy_3618: bool = True,
) -> dict[str, Any]:
    """Append-merge all discovered 100% SOP VAR bins & quarantine logs into extra_train_master.jvxbin."""
    out_dir.mkdir(parents=True, exist_ok=True)
    forbidden = {_norm_stem(s) for s in (forbidden_stems or set())}
    forbidden_ytids = {yt for s in forbidden if (yt := _extract_ytid(s))}
    roots = [input_root] if isinstance(input_root, Path) else list(input_root)
    out_resolved = out_dir.resolve()

    quarantined_clips: list[dict[str, Any]] = []
    quarantined_names: set[str] = set()
    for root in roots:
        if not root.is_dir():
            continue
        for qp in sorted(root.rglob("*quarantine*.json")):
            if not qp.is_file() or qp.name.startswith("."):
                continue
            rp = qp.resolve()
            if rp == out_resolved or out_resolved in rp.parents:
                continue
            if skip_legacy_3618 and _is_legacy_excluded_path(rp):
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

    bins = discover_master_input_bins(
        roots,
        exclude_dir=out_dir,
        skip_legacy_3618=skip_legacy_3618,
    )
    merged_records: list[dict[str, Any]] = []
    merged_targets: dict[str, np.ndarray] = {}
    clip_meta_rows: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    seen_stems: set[str] = set()
    seen_ytids: set[str] = set()
    source_counts: dict[str, int] = {}
    pos_clips = 0
    neg_clips = 0
    skipped_dup = 0
    skipped_leak = 0
    skipped_quarantined = 0
    skipped_missing_referee = 0
    skipped_silver = 0

    for bp in bins:
        recs = read_jvf8_24ch(bp)
        npz_path = _find_matching_npz(bp)
        npz_obj = np.load(npz_path, allow_pickle=False) if npz_path is not None else None

        mf_path = _find_matching_manifest(bp)
        mf_by_name: dict[str, dict[str, Any]] = {}
        mf_by_norm: dict[str, dict[str, Any]] = {}
        if mf_path is not None:
            try:
                mf_raw = json.loads(mf_path.read_text(encoding="utf-8"))
                if bool(mf_raw.get("silver_tier_enabled", False)):
                    if npz_obj is not None:
                        npz_obj.close()
                    skipped_silver += len(recs)
                    continue
                for c in mf_raw.get("clips", []):
                    if isinstance(c, dict):
                        cname = c.get("name") or c.get("stem")
                        if cname:
                            mf_by_name[str(cname)] = c
                            mf_by_norm[_norm_stem(str(cname))] = c
            except Exception:
                pass

        for rec in recs:
            name = str(rec["name"])
            stem_norm = _norm_stem(name)
            yt = _extract_ytid(stem_norm)
            if name in seen_names or stem_norm in seen_stems or (yt and yt in seen_ytids):
                skipped_dup += 1
                continue
            if stem_norm in forbidden or name.lower() in forbidden or (yt and yt in forbidden_ytids):
                skipped_leak += 1
                continue
            if name in quarantined_names:
                skipped_quarantined += 1
                continue

            meta = mf_by_name.get(name) or mf_by_norm.get(stem_norm) or {}
            tier_raw = str(meta.get("tier") or "")
            if "silver" in tier_raw.lower():
                skipped_silver += 1
                continue

            gt_j = int(rec["gt_jumps"])
            if require_mandatory_referees:
                ok_ref, ref_reason = _check_mandatory_referees_meta(meta, gt_jumps=gt_j)
                if not ok_ref:
                    skipped_missing_referee += 1
                    quarantined_names.add(name)
                    quarantined_clips.append({"name": name, "reason": ref_reason, "source_bin": bp.name})
                    continue

            seen_names.add(name)
            seen_stems.add(stem_norm)
            if yt:
                seen_ytids.add(yt)

            t_len = int(len(rec["ts"]))
            if npz_obj is not None and name in npz_obj.files:
                tgt = np.asarray(npz_obj[name], dtype=np.float32)
                if len(tgt) != t_len:
                    tgt = np.zeros(t_len, dtype=np.float32)
            else:
                tgt = np.zeros(t_len, dtype=np.float32)

            merged_records.append(rec)
            merged_targets[name] = tgt
            if npz_obj is not None:
                for suffix in ("__amask", "__ss"):
                    aux_key = f"{name}{suffix}"
                    if aux_key in npz_obj.files:
                        aux_arr = np.asarray(npz_obj[aux_key], dtype=np.float32)
                        if len(aux_arr) == t_len:
                            merged_targets[aux_key] = aux_arr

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
                    "var_audit": _normalize_var_audit(meta),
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

    tmp_npz = out_dir / ".extra_train_master_targets.tmp.npz"
    np.savez_compressed(tmp_npz, **merged_targets)
    tmp_npz.replace(npz_out)

    _atomic_write_json(
        q_out,
        {
            "schema_version": "jumpvex_extra_train_master_quarantine_v1",
            "quarantined_total": len(quarantined_clips),
            "clips": quarantined_clips,
        },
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
        "skip_legacy_3618": bool(skip_legacy_3618),
        "skipped_missing_referee": skipped_missing_referee,
        "skipped_silver": skipped_silver,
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
    _atomic_write_json(mf_out, manifest)
    return manifest


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Unified 1-Master Clean 4-Ref Extra Train Merger")
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument(
        "--input-dirs",
        type=Path,
        nargs="+",
        default=None,
        help="Optional explicit list of input directories (overrides --input-root).",
    )
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument(
        "--fail-if-empty",
        action="store_true",
        help="Exit non-zero if zero clean clips pass the 4-Ref VAR gate.",
    )
    args = parser.parse_args(argv)

    t0 = time.time()
    forbidden = load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)
    roots: Path | list[Path] = args.input_dirs if args.input_dirs else args.input_root
    manifest = merge_into_extra_train_master(roots, args.out_dir, forbidden_stems=forbidden)
    summary = {k: v for k, v in manifest.items() if k != "clips"}
    print(f"[{time.time()-t0:5.1f}s] EXTRA TRAIN MASTER MERGE COMPLETE: {json.dumps(summary)}", flush=True)
    if args.fail_if_empty and int(manifest.get("total_clips", 0)) == 0:
        print("ERROR: Zero clean 4-Ref clips survived merge (--fail-if-empty).", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
