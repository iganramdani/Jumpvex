#!/usr/bin/env python3
"""
GitHub Actions 20-Job CPU Swarm (80 vCPU) OpenVidHD (CC BY 4.0) Batch-A Hard Negative Harvester
(100% Zero-API-Key, Commercial-Safe CC BY 4.0, Full 4-Referee AI Global VAR v2 SOP, 0% Silver).

Targets Jumpvex Batch-A Hard Negative archetypes (ropeless shadow boxing, punching bag, boxing
footwork, jumping jacks, high knees / cardio bounce, kickboxing) using HuggingFace
`nkp37/OpenVid-1M` (`OpenVidHD` unsplit parts 1..14, `CC BY 4.0`).

Modes:
  1. `--build-index-only --index-out <path>`
     Downloads `OpenVidHD/OpenVidHD.json` (~15 MB) and `data/train/OpenVidHD.csv` (~300 MB) once
     via `curl`, filters single-person Batch-A ropeless boxing/cardio candidates inside unsplit
     `OpenVidHD_part_1.zip..OpenVidHD_part_14.zip` (prioritizing `camera motion == static`,
     strictly excluding any jump rope or multi-person ring/match clips), and writes a balanced
     JSON index for the 20 swarm workers.
  2. `--shard-id <0..19> --num-shards 20 --index-path <path> --ref4-dir <dir> --out-dir <dir>`
     Extracts ONLY this shard's assigned MP4 clips directly from remote 48 GB HuggingFace ZIP64
     archives via HTTP Range (`CurlRangeFile`, reading only the Central Directory + target MP4
     bytes), runs Full 4-Referee AI Global VAR v2 live (Ref1 Pose + Ref2 Eyes+TC2 + Ref3 Ears +
     Ref4 DINOv2+RAFT), applies `kaggle_harvest_extra_v2_hn_shard.evaluate_hard_negative_binary_gate`
     (0% Silver, quarantining any real rope), deletes raw MP4/WAV/TSV per clip, and writes JVF8
     outputs 100% compatible with `kaggle_merge_extra_train_master.py`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
HF_BASE = "https://huggingface.co/datasets/nkp37/OpenVid-1M/resolve/main"
OPENVID_JSON_URL = f"{HF_BASE}/OpenVidHD/OpenVidHD.json"
OPENVID_CSV_URL = f"{HF_BASE}/data/train/OpenVidHD.csv"
UNSPLIT_PARTS: frozenset[int] = frozenset(range(1, 15))
AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_openvid_boxing_hn_binary_gate"

# Ordered Batch-A archetype matchers (most specific first)
ARCHETYPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("openvid_hn_shadow_boxing", re.compile(r"\b(shadow\s*box\w*|boxing\s+footwork|boxing\s+stance|throwing\s+punches|practicing\s+punches)\b", re.IGNORECASE)),
    ("openvid_hn_punching_bag", re.compile(r"\b(punching\s+bag|heavy\s+bag|speed\s+bag|boxing\s+bag)\b", re.IGNORECASE)),
    ("openvid_hn_jumping_jacks", re.compile(r"\b(jumping\s+jacks?|star\s+jumps?|high\s+knees?|burpees?|squat\s+jumps?)\b", re.IGNORECASE)),
    ("openvid_hn_boxing_train", re.compile(r"\b(boxing\s+(training|workout|exercise|gloves|drill)|boxer\s+(training|warming|practicing|punching))\b", re.IGNORECASE)),
    ("openvid_hn_kickboxing", re.compile(r"\b(kickbox\w*|muay\s+thai|martial\s+arts?\s+(training|practice|kicks?)|taekwondo|karate\s+(training|practice))\b", re.IGNORECASE)),
    ("openvid_hn_cardio_bounce", re.compile(r"\b(aerobics?|cardio\s+workout|hiit\s+workout|jogging\s+in\s+place|running\s+in\s+place|footwork\s+drill|agility\s+drill)\b", re.IGNORECASE)),
]

# Strict exclusion: any jump rope, multi-person ring bout, crowd, or non-live-action media
EXCLUDE_CAPTION_RE = re.compile(
    r"\b("
    r"jump\s*rope|skipping\s*rope|rope\s*skip\w*|jumping\s+rope|skipping|"
    r"cartoon|animated|animation|anime|3d\s+render|video\s+game|cgi|illustration|"
    r"boxing\s+ring|in\s+a\s+ring|boxing\s+match|referee|spectators|crowd|audience|"
    r"two\s+men|two\s+women|two\s+boxers|two\s+fighters|sparring\s+partner|fighting\s+each\s+other|"
    r"group\s+of|several\s+people|multiple\s+people|class\s+of|"
    r"close[\s-]up\s+of\s+(his|her|a)\s+face|sitting|lying\s+down|sleeping"
    r")\b",
    re.IGNORECASE,
)

SINGLE_PERSON_HINT_RE = re.compile(
    r"\b(a\s+man|a\s+woman|a\s+person|a\s+boxer|an\s+athlete|a\s+young\s+man|a\s+young\s+woman|a\s+fitness)\b",
    re.IGNORECASE,
)


def classify_batch_a_caption(caption: str) -> str | None:
    """Return Batch-A archetype tag if caption is a clean ropeless HN candidate, else None."""
    text = str(caption or "").strip()
    if not text:
        return None
    if EXCLUDE_CAPTION_RE.search(text):
        return None
    for tag, pat in ARCHETYPE_PATTERNS:
        if pat.search(text):
            return tag
    return None


def make_openvid_hn_clip_stem(source_tag: str, video_filename: str) -> str:
    """Deterministic ASCII clip stem for OpenVidHD Batch-A Hard Negative clips."""
    raw_key = f"openvid_boxing_hn/{source_tag}/{video_filename}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
    clean_tag = re.sub(r"[^A-Za-z0-9_]+", "_", str(source_tag)).strip("_")[:24] or "openvid_hn"
    clean_vid = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(str(video_filename)).stem).strip("_")[:14] or "clip"
    return f"hn_{clean_tag}_{clean_vid}_{digest}"


def parse_openvid_part_map(json_payload: Any, allowed_parts: frozenset[int] = UNSPLIT_PARTS) -> dict[str, int]:
    """Map `video_filename -> part_num` for unsplit `OpenVidHD_part_<N>.zip` archives."""
    mapping: dict[str, int] = {}
    if not isinstance(json_payload, list):
        return mapping
    for entry in json_payload:
        if not isinstance(entry, dict):
            continue
        for key, files in entry.items():
            m = re.fullmatch(r"part(\d+)", str(key).strip().lower())
            if not m:
                continue
            part_num = int(m.group(1))
            if part_num not in allowed_parts or not isinstance(files, list):
                continue
            for fname in files:
                bn = Path(str(fname).strip()).name
                if bn.endswith(".mp4"):
                    mapping[bn] = part_num
    return mapping


def build_openvid_batch_a_index(
    json_path: Path,
    csv_path: Path,
    max_total_clips: int = 300,
    min_seconds: float = 4.0,
    min_fps: float = 20.0,
) -> list[dict[str, Any]]:
    """Filter OpenVidHD.csv + OpenVidHD.json into a balanced, static-camera-prioritized Batch-A index."""
    part_map = parse_openvid_part_map(json.loads(json_path.read_text(encoding="utf-8")))
    if not part_map:
        return []

    buckets: dict[str, list[tuple[tuple[int, int, float], dict[str, Any]]]] = {
        tag: [] for tag, _ in ARCHETYPE_PATTERNS
    }
    seen_videos: set[str] = set()

    with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            vid = Path(str(row.get("video") or "").strip()).name
            if not vid or vid in seen_videos:
                continue
            part_num = part_map.get(vid)
            if part_num is None:
                continue
            try:
                sec = float(row.get("seconds") or 0.0)
                fps = float(row.get("fps") or 0.0)
            except ValueError:
                continue
            if sec < min_seconds or fps < min_fps:
                continue

            caption = str(row.get("caption") or "").strip()
            tag = classify_batch_a_caption(caption)
            if tag is None:
                continue

            seen_videos.add(vid)
            cam = str(row.get("camera motion") or "").strip().lower()
            is_static = 1 if ("static" in cam or "fixed" in cam) else 0
            is_single = 1 if SINGLE_PERSON_HINT_RE.search(caption) else 0
            try:
                motion_score = float(row.get("motion score") or 0.0)
            except ValueError:
                motion_score = 0.0

            spec = {
                "video": vid,
                "part_num": int(part_num),
                "zip_url": f"{HF_BASE}/OpenVidHD/OpenVidHD_part_{part_num}.zip",
                "source_tag": tag,
                "seconds": round(sec, 2),
                "fps": round(fps, 2),
                "camera_motion": cam,
                "caption_preview": caption[:160],
            }
            # Sort key: static camera first, single-person hint second, higher motion score third
            buckets[tag].append(((is_static, is_single, motion_score), spec))

    for tag in buckets:
        buckets[tag].sort(key=lambda item: item[0], reverse=True)

    # Round-robin across archetypes so no single class floods the budget
    selected: list[dict[str, Any]] = []
    cursors = {tag: 0 for tag in buckets}
    active_tags = [tag for tag, _ in ARCHETYPE_PATTERNS if buckets[tag]]
    while len(selected) < max_total_clips and active_tags:
        next_active: list[str] = []
        for tag in active_tags:
            idx = cursors[tag]
            if idx < len(buckets[tag]):
                selected.append(buckets[tag][idx][1])
                cursors[tag] = idx + 1
                if len(selected) >= max_total_clips:
                    break
                if cursors[tag] < len(buckets[tag]):
                    next_active.append(tag)
        active_tags = next_active

    return selected


def curl_download_file(url: str, dst: Path, timeout_s: int = 300) -> None:
    """Download a public file cleanly using `curl -sSL --retry 3`."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        ["curl", "-fsSL", "--retry", "3", "--retry-delay", "2", "-A", UA, "-o", str(dst), url],
        timeout=timeout_s,
    )


class CurlRangeFile(io.RawIOBase):
    """Seekable HTTP Range file-like object backed by `curl` for zero-dependency remote ZIP64 reading."""

    def __init__(self, url: str, timeout_s: int = 60):
        self.url = url
        self.timeout_s = timeout_s
        self.pos = 0
        out = subprocess.check_output(
            ["curl", "-fsSLI", "--retry", "3", "-A", UA, url],
            text=True,
            timeout=timeout_s,
        )
        size = None
        for line in out.splitlines():
            if line.lower().startswith("content-length:"):
                size = int(line.split(":", 1)[1].strip())
        if not size or size <= 0:
            raise RuntimeError(f"Could not determine Content-Length for {url}")
        self.size = size

    def seekable(self) -> bool:
        return True

    def readable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            self.pos = offset
        elif whence == io.SEEK_CUR:
            self.pos += offset
        elif whence == io.SEEK_END:
            self.pos = self.size + offset
        else:
            raise ValueError(f"Unsupported whence={whence}")
        if self.pos < 0:
            self.pos = 0
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        end = self.size - 1 if (n is None or n < 0) else min(self.size - 1, self.pos + n - 1)
        data = subprocess.check_output(
            ["curl", "-fsSL", "--retry", "3", "--retry-delay", "1", "-A", UA, "-r", f"{self.pos}-{end}", self.url],
            timeout=self.timeout_s,
        )
        self.pos += len(data)
        return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GHA 20-Job 4-Ref VAR v2 OpenVidHD Batch-A HN Harvester")
    parser.add_argument("--build-index-only", action="store_true")
    parser.add_argument("--index-out", type=Path, default=Path("/tmp/openvid_boxing_hn_index.json"))
    parser.add_argument("--index-path", type=Path, default=Path("/tmp/openvid_boxing_hn_index.json"))
    parser.add_argument("--max-total-clips", type=int, default=300)
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--ref4-dir", type=Path, default=Path("/tmp/ref4_weights"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/swarm_out"))
    parser.add_argument("--max-duration-s", type=float, default=20.0)
    parser.add_argument("--min-frames", type=int, default=60)
    parser.add_argument("--min-valid-ratio", type=float, default=0.65)
    parser.add_argument("--raft-updates", type=int, default=6)
    args = parser.parse_args(argv)

    t0 = time.time()
    if args.build_index_only:
        assert shutil.which("curl"), "Missing curl binary on PATH"
        meta_dir = Path("/tmp/openvid_meta")
        meta_dir.mkdir(parents=True, exist_ok=True)
        json_path = meta_dir / "OpenVidHD.json"
        csv_path = meta_dir / "OpenVidHD.csv"
        print(f"[{time.time() - t0:5.1f}s] Downloading OpenVidHD.json + OpenVidHD.csv (CC BY 4.0)...", flush=True)
        curl_download_file(OPENVID_JSON_URL, json_path, timeout_s=120)
        curl_download_file(OPENVID_CSV_URL, csv_path, timeout_s=300)
        rows = build_openvid_batch_a_index(
            json_path=json_path,
            csv_path=csv_path,
            max_total_clips=args.max_total_clips,
        )
        if not rows:
            print("FATAL: OpenVidHD Batch-A index returned 0 matching candidate videos.", flush=True)
            return 1
        args.index_out.parent.mkdir(parents=True, exist_ok=True)
        args.index_out.write_text(json.dumps({"total": len(rows), "videos": rows}, indent=2), encoding="utf-8")
        by_tag: dict[str, int] = {}
        for r in rows:
            t = str(r["source_tag"])
            by_tag[t] = by_tag.get(t, 0) + 1
        print(
            f"[{time.time() - t0:5.1f}s] Built OpenVidHD Batch-A HN index: {len(rows)} unique clips | by_tag={by_tag}",
            flush=True,
        )
        return 0

    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import colab_harvest_extra_v2_hn as base_h
    import extract_poses as ep
    import jgt_v13_var_4referee_panel as var4_mod
    import kaggle_harvest_extra_v2_hn_shard as hn_shard
    import kaggle_harvest_gold_pos_var_shard as pos_shard

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(f"/tmp/jvx_gha_openvid_hn_s{args.shard_id}")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    payload = json.loads(args.index_path.read_text(encoding="utf-8"))
    all_rows = list(payload.get("videos") or [])
    shard_rows = hn_shard.select_shard_items(all_rows, args.shard_id, args.num_shards)
    print(
        f"[{time.time() - t0:5.1f}s] OpenVidHD Batch-A HN Shard {args.shard_id}/{args.num_shards}: "
        f"{len(shard_rows)} of {len(all_rows)} clips",
        flush=True,
    )
    if all_rows and not shard_rows:
        return 0

    ref2_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee2_v2.onnx"
    ref3_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee3.onnx"
    assert ref2_onnx.is_file(), f"Missing Ref2 ONNX: {ref2_onnx}"
    assert ref3_onnx.is_file(), f"Missing Ref3 ONNX: {ref3_onnx}"
    assert shutil.which("ffmpeg"), "Missing ffmpeg binary on PATH"
    assert shutil.which("curl"), "Missing curl binary on PATH"

    mp_model = base_h.ensure_pose_model(tmp_root / "pose_landmarker_heavy.task")
    ref4_ckpts = pos_shard.load_ref4_ensemble(args.ref4_dir, tmp_root)
    assert ref4_ckpts, f"Missing Ref4 5-Fold checkpoints under {args.ref4_dir}"
    raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval()
    dino_model = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14", verbose=False, trust_repo=True, skip_validation=True
    ).eval()

    forbidden_stems = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)

    # Group by part_num so each remote ZIP64 Central Directory is read at most once per shard
    rows_by_part: dict[int, list[dict[str, Any]]] = {}
    for r in shard_rows:
        rows_by_part.setdefault(int(r["part_num"]), []).append(r)

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    clip_meta_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats_by_tag: dict[str, dict[str, int]] = {}
    total_err = 0
    processed = 0

    for part_num in sorted(rows_by_part.keys()):
        part_rows = rows_by_part[part_num]
        zip_url = str(part_rows[0]["zip_url"])
        try:
            rf = CurlRangeFile(zip_url, timeout_s=60)
            zf = zipfile.ZipFile(rf, "r")
            # Build basename -> archive member path lookup once per part
            member_by_base = {Path(nm).name: nm for nm in zf.namelist() if nm.endswith(".mp4")}
        except Exception as exc:
            msg = f"part{part_num}_open: {type(exc).__name__}: {str(exc)[:140]}"
            if len(sample_errors) < 5:
                sample_errors.append(msg)
            print(f"[{time.time() - t0:6.1f}s] ERR: {msg}", flush=True)
            for row in part_rows:
                st = stats_by_tag.setdefault(str(row["source_tag"]), {"gold_hn": 0, "quarantined": 0, "bad": 0, "err": 0})
                st["err"] += 1
                total_err += 1
                processed += 1
            continue

        try:
            for row in part_rows:
                processed += 1
                tag = str(row["source_tag"])
                vid = str(row["video"])
                st = stats_by_tag.setdefault(tag, {"gold_hn": 0, "quarantined": 0, "bad": 0, "err": 0})

                name = make_openvid_hn_clip_stem(tag, vid)
                if name.lower() in forbidden_stems:
                    continue

                member = member_by_base.get(vid)
                if not member:
                    st["bad"] += 1
                    continue

                clip_tmp = tmp_root / f"c_{processed:04d}"
                clip_tmp.mkdir(parents=True, exist_ok=True)
                local_mp4 = clip_tmp / f"{name}.mp4"
                try:
                    raw_bytes = zf.read(member)
                    if len(raw_bytes) <= 8192:
                        st["bad"] += 1
                        continue
                    local_mp4.write_bytes(raw_bytes)
                    del raw_bytes

                    tsv_path = clip_tmp / f"{name}.tsv"
                    wav_path = clip_tmp / f"{name}.wav"
                    base_h.extract_wav_16k(local_mp4, wav_path, max_duration_s=args.max_duration_s)
                    eff_w, eff_h, n_valid, valid_ratio = base_h.extract_pose_tsv_from_video(
                        local_mp4, tsv_path, mp_model, max_duration_s=args.max_duration_s, target_fps=30.0
                    )
                    if n_valid < args.min_frames or valid_ratio < args.min_valid_ratio:
                        st["bad"] += 1
                        continue

                    ts, feats = ep.extract_20ch_from_pose_tsv(
                        tsv_path, wav_path, eff_w=eff_w, eff_h=eff_h, has_world_3d=False
                    )
                    if len(ts) < args.min_frames or feats.shape[1] != ep.NUM_CHANNELS:
                        st["bad"] += 1
                        continue
                    if not np.all(np.isfinite(feats)):
                        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

                    phys = pos_shard.estimate_physics_jumps_and_targets(ts, feats)
                    var23 = hn_shard.run_ai_global_var_on_mp4(local_mp4, clip_tmp, ref2_onnx, ref3_onnx)
                    dinoraft_prob = pos_shard.run_ref4_dinoraft_on_mp4(
                        local_mp4, tsv_path, eff_w, eff_h, raft_model, dino_model, ref4_ckpts, raft_updates=args.raft_updates
                    )
                    var_dec = var4_mod.evaluate_clip_4ref(
                        pose_prob=phys["pose_prob"],
                        handle_prob=var23["ref2_handle_prob"],
                        handle_topk_prob=var23.get("ref2_topk_prob"),
                        scale_confidence=var23["ref2_scale_conf"],
                        whip_prob=var23["ref3_whip_prob"],
                        audio_confidence=var23["ref3_audio_conf"],
                        dinoraft_prob=dinoraft_prob,
                        require_mandatory_referees=True,
                    )

                    passed, gate_reason = hn_shard.evaluate_hard_negative_binary_gate(
                        var_dec, var23, dinoraft_prob, ref4_rope_max=0.50
                    )
                    audit = {
                        "openvid_video": vid,
                        "part_num": int(part_num),
                        "camera_motion": row.get("camera_motion", ""),
                        "eff_w": int(eff_w),
                        "eff_h": int(eff_h),
                        "valid_ratio": round(float(valid_ratio), 4),
                        "var_prob": var_dec.var_prob,
                        "verdict": var_dec.verdict,
                        "var_reason": var_dec.reason,
                        "gate_reason": gate_reason,
                        "active_referees": var_dec.active_referees,
                        "pose_prob": phys["pose_prob"],
                        "phys_est_jumps": phys["est_jumps"],
                        "ref2_handle_prob": var23["ref2_handle_prob"],
                        "ref2_topk_prob": var23.get("ref2_topk_prob"),
                        "ref3_whip_prob": var23["ref3_whip_prob"],
                        "ref4_dinoraft_prob": round(float(dinoraft_prob), 5) if dinoraft_prob is not None else None,
                    }

                    if not passed:
                        st["quarantined"] += 1
                        quarantine_rows.append(
                            {"name": name, "source_tag": tag, "openvid_video": vid, "reason": gate_reason, **audit}
                        )
                        continue

                    records.append(
                        {
                            "name": name,
                            "ts": ts.astype(np.int64),
                            "feats": feats.astype(np.float32),
                            "gt_jumps": 0,
                            "is_ijrc": 0,
                            "has_3d": 0,
                        }
                    )
                    targets_map[name] = np.zeros(len(ts), dtype=np.float32)
                    clip_meta_rows.append(
                        {
                            "name": name,
                            "tier": "GOLD_HARD_NEGATIVE",
                            "source_tag": tag,
                            "gt_jumps": 0,
                            "n_frames": int(len(ts)),
                            "var_audit": audit,
                        }
                    )
                    st["gold_hn"] += 1
                except Exception as exc:
                    st["err"] += 1
                    total_err += 1
                    if len(sample_errors) < 5:
                        msg = f"{vid}: {type(exc).__name__}: {str(exc)[:140]}"
                        sample_errors.append(msg)
                        print(f"[{time.time() - t0:6.1f}s] ERR: {msg}", flush=True)
                finally:
                    shutil.rmtree(clip_tmp, ignore_errors=True)
                    if processed % 5 == 0:
                        gc.collect()

                if processed % 5 == 0 or processed == len(shard_rows):
                    print(
                        f"[{time.time() - t0:6.1f}s] Shard {args.shard_id} progress {processed}/{len(shard_rows)} | stats={stats_by_tag}",
                        flush=True,
                    )
        finally:
            zf.close()

    bin_path = args.out_dir / f"shard_{args.shard_id}_jvf8_24ch.jvxbin"
    npz_path = args.out_dir / f"shard_{args.shard_id}_targets.npz"
    mf_path = args.out_dir / f"shard_{args.shard_id}_manifest.json"
    q_path = args.out_dir / f"shard_{args.shard_id}_quarantine.json"

    ep.write_features_v18_jvxbin(bin_path, records)
    np.savez_compressed(npz_path, **targets_map)
    q_path.write_text(
        json.dumps(
            {
                "shard": args.shard_id,
                "ai_global_var_sop": AI_GLOBAL_VAR_SOP,
                "quarantined_total": len(quarantine_rows),
                "clips": quarantine_rows,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    manifest_obj = {
        "shard": args.shard_id,
        "num_shards": args.num_shards,
        "ai_global_var_sop": AI_GLOBAL_VAR_SOP,
        "silver_tier_enabled": False,
        "total_clips": len(records),
        "quarantined_clips": len(quarantine_rows),
        "jvxbin_bytes": bin_path.stat().st_size if bin_path.is_file() else 0,
        "elapsed_s": round(time.time() - t0, 1),
        "stats_by_tag": stats_by_tag,
        "sample_errors": sample_errors,
        "clips": clip_meta_rows,
    }
    mf_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    summary_log = {k: v for k, v in manifest_obj.items() if k != "clips"}
    print(f"[{time.time() - t0:6.1f}s] GHA OPENVID BOXING HN SHARD {args.shard_id} DONE: {json.dumps(summary_log)}", flush=True)

    if total_err >= len(shard_rows) and len(shard_rows) > 0:
        print(f"FATAL: All {len(shard_rows)} clips failed in shard {args.shard_id}.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
