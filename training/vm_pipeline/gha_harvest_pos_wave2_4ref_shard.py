#!/usr/bin/env python3
"""
GitHub Actions 10-Job CPU Swarm Full 4-Referee VAR v2 Positive Wave 2 Harvester
(100% Full 4-Referee AI Global VAR v2 SOP, 0% Silver Tier, 0% K600/Core Overlap).

Direct-download real-human positive jump-rope sources (all verified HTTP 200, < 600 MB total):
  1. `cocomaro_pos`: my-friend-cocomaro/rope_trampoline_jump_dataset (label 0, MP4 + stereo MP3 audio)
  2. `anet_pos`: Alexyhzou/anet per-file ActivityNet v1.3 `Rope skipping` clips (trimmed to annotated segment)
  3. `countix_qa_pos`: kekeYeah/Countix-QA `skipping rope` (count >= 3), selectively fetched via HTTP Range + ZIP64/zlib
  4. `wikimedia_pos`: Wikimedia Commons `Category:Jump_ropes` (CC0 / CC-BY / Public Domain)

All candidates are deduplicated deterministically against:
  - Local Jumpvex manifests (`manifest_all.tsv`, `manifest_holdout20.tsv`, `manifest64.tsv`)
  - Kinetics-600 `train.csv` + `val.csv` `skipping rope` YouTube IDs (already harvested in Wave 1/Multi-Pos)
  - Cross-source YouTube ID priority: `cocomaro_pos` > `anet_pos` > `countix_qa_pos` > `wikimedia_pos`.

Outputs are 100% compatible with `kaggle_merge_extra_train_master.py`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.request
import zlib
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_pos_wave2_v2_binary_gate"
USER_AGENT = (
    "Mozilla/5.0 (compatible; JumpvexHarvester/2.0; +https://github.com/iganramdani/Jumpvex)"
)

K600_ANNOTATION_URLS: tuple[str, ...] = (
    "https://s3.amazonaws.com/kinetics/600/annotations/train.csv",
    "https://s3.amazonaws.com/kinetics/600/annotations/val.csv",
)

COCOMARO_RAW_BASE = (
    "https://raw.githubusercontent.com/my-friend-cocomaro/rope_trampoline_jump_dataset/main"
)
COCOMARO_SPLITS: tuple[tuple[str, str], ...] = (
    ("train", f"{COCOMARO_RAW_BASE}/rope_trampoline_jump_dataset_train_video.txt"),
    ("val", f"{COCOMARO_RAW_BASE}/rope_trampoline_jump_dataset_val_video.txt"),
)

ANET_V13_JSON_URL = (
    "https://raw.githubusercontent.com/activitynet/ActivityNet/master/"
    "Evaluation/data/activity_net.v1-3.min.json"
)
ANET_HF_API_URL = "https://huggingface.co/api/datasets/Alexyhzou/anet"
ANET_HF_RESOLVE_BASE = "https://huggingface.co/datasets/Alexyhzou/anet/resolve/main"

COUNTIX_HF_RESOLVE_BASE = "https://huggingface.co/datasets/kekeYeah/Countix-QA/resolve/main"
COUNTIX_SPLITS: tuple[tuple[str, str, str], ...] = (
    ("train", f"{COUNTIX_HF_RESOLVE_BASE}/cut_countix_train.csv", f"{COUNTIX_HF_RESOLVE_BASE}/cut_countix_train.zip"),
    ("val", f"{COUNTIX_HF_RESOLVE_BASE}/cut_countix_val.csv", f"{COUNTIX_HF_RESOLVE_BASE}/cut_coutix_val.zip"),
)

WIKIMEDIA_JUMP_ROPE_CLIPS: tuple[tuple[str, str], ...] = (
    (
        "Bits_Pieces_BP114_Boxers_training.ogv",
        "https://upload.wikimedia.org/wikipedia/commons/3/35/"
        "Bits_%26_Pieces_-_BP114_-_Boxers%27_training_-_EYE_FLM7632_-_OB_105690.ogv",
    ),
    (
        "Juego_BRINCA_SOGA.webm",
        "https://upload.wikimedia.org/wikipedia/commons/a/aa/Juego_BRINCA_SOGA.webm",
    ),
    (
        "Kidplayingjumprope_tokyoarea_fall2018.ogv",
        "https://upload.wikimedia.org/wikipedia/commons/4/43/"
        "Kidplayingjumprope-tokyoarea-fall2018.ogv",
    ),
    (
        "Skipping_Man_Play_and_Africa.webm",
        "https://upload.wikimedia.org/wikipedia/commons/c/cb/"
        "Skipping_Man_-_Play_and_Africa.webm",
    ),
)


def http_get_bytes(
    url: str,
    byte_range: tuple[int, int] | None = None,
    timeout: int = 60,
    retries: int = 3,
) -> bytes:
    """Fetch bytes (optionally with HTTP Range) using curl for resilient redirect/TLS handling."""
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        cmd = ["curl", "-fsSL", "-A", USER_AGENT, "--max-time", str(timeout)]
        if byte_range is not None:
            start, end = byte_range
            cmd.extend(["-r", f"{int(start)}-{int(end)}"])
        cmd.append(url)
        try:
            proc = subprocess.run(cmd, capture_output=True, check=True)
            return proc.stdout
        except Exception as exc:
            last_err = exc
            if attempt < retries:
                time.sleep(min(6, attempt * 2))
    raise RuntimeError(f"HTTP fetch failed after {retries} attempts for {url}: {last_err}")


def http_head_content_length(url: str, timeout: int = 30) -> int:
    """Resolve final redirected Content-Length via curl HEAD."""
    cmd = ["curl", "-fsSIL", "-A", USER_AGENT, "--max-time", str(timeout), url]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lengths = re.findall(r"(?im)^content-length:\s*(\d+)\s*$", proc.stdout)
    if not lengths:
        raise RuntimeError(f"Missing Content-Length header for {url}")
    return int(lengths[-1])


def download_file_to_path(url: str, dest: Path, timeout: int = 120, retries: int = 3) -> Path:
    """Download a remote URL directly to a local file path with retries."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            subprocess.run(
                ["curl", "-fsSL", "-A", USER_AGENT, "--max-time", str(timeout), "-o", str(dest), url],
                capture_output=True,
                check=True,
            )
            if dest.is_file() and dest.stat().st_size > 0:
                return dest
            raise RuntimeError("Empty downloaded file")
        except Exception as exc:
            last_err = exc
            dest.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(min(8, attempt * 2))
    raise RuntimeError(f"Download failed for {url}: {last_err}")


def parse_zip_central_directory_entries(
    cd_bytes: bytes,
) -> dict[str, dict[str, int]]:
    """
    Parse ZIP (including ZIP64 extra field 0x0001) Central Directory records into
    `{member_name: {compress_method, comp_size, uncomp_size, local_header_offset}}`.
    """
    entries: dict[str, dict[str, int]] = {}
    pos = 0
    total = len(cd_bytes)
    while pos + 46 <= total:
        if cd_bytes[pos : pos + 4] != b"PK\x01\x02":
            break
        (
            _ver_made,
            _ver_need,
            _flags,
            method,
            _mtime,
            _mdate,
            _crc,
            comp_size,
            uncomp_size,
            fname_len,
            extra_len,
            comment_len,
            _disk_start,
            _int_attr,
            _ext_attr,
            local_offset,
        ) = struct.unpack_from("<HHHHHHIIIHHHHHII", cd_bytes, pos + 4)
        name_start = pos + 46
        name_end = name_start + fname_len
        extra_end = name_end + extra_len
        if extra_end + comment_len > total:
            break
        fname = cd_bytes[name_start:name_end].decode("utf-8", errors="replace")
        extra = cd_bytes[name_end:extra_end]

        if comp_size == 0xFFFFFFFF or uncomp_size == 0xFFFFFFFF or local_offset == 0xFFFFFFFF:
            epos = 0
            while epos + 4 <= len(extra):
                hdr_id, data_sz = struct.unpack_from("<HH", extra, epos)
                epos += 4
                if hdr_id == 0x0001 and epos + data_sz <= len(extra):
                    zpos = epos
                    if uncomp_size == 0xFFFFFFFF and zpos + 8 <= epos + data_sz:
                        uncomp_size = struct.unpack_from("<Q", extra, zpos)[0]
                        zpos += 8
                    if comp_size == 0xFFFFFFFF and zpos + 8 <= epos + data_sz:
                        comp_size = struct.unpack_from("<Q", extra, zpos)[0]
                        zpos += 8
                    if local_offset == 0xFFFFFFFF and zpos + 8 <= epos + data_sz:
                        local_offset = struct.unpack_from("<Q", extra, zpos)[0]
                        zpos += 8
                    break
                epos += data_sz

        entries[fname] = {
            "compress_method": int(method),
            "comp_size": int(comp_size),
            "uncomp_size": int(uncomp_size),
            "local_header_offset": int(local_offset),
        }
        pos = extra_end + comment_len
    return entries


def locate_zip_central_directory(tail_bytes: bytes, total_size: int) -> tuple[int, int]:
    """Locate (cd_offset, cd_size) from the trailing tail of a ZIP32 or ZIP64 archive."""
    eocd_pos = tail_bytes.rfind(b"PK\x05\x06")
    if eocd_pos < 0 or eocd_pos + 22 > len(tail_bytes):
        raise RuntimeError("ZIP End of Central Directory signature not found")
    cd_size, cd_offset = struct.unpack_from("<II", tail_bytes, eocd_pos + 12)
    if cd_size != 0xFFFFFFFF and cd_offset != 0xFFFFFFFF:
        return int(cd_offset), int(cd_size)

    # ZIP64 EOCD Locator sits 20 bytes before EOCD (`PK\x06\x07`)
    loc_pos = eocd_pos - 20
    if loc_pos < 0 or tail_bytes[loc_pos : loc_pos + 4] != b"PK\x06\x07":
        raise RuntimeError("ZIP64 EOCD Locator signature not found")
    z64_eocd_offset = struct.unpack_from("<Q", tail_bytes, loc_pos + 8)[0]
    tail_start_in_file = total_size - len(tail_bytes)
    rel_z64 = int(z64_eocd_offset) - tail_start_in_file
    if rel_z64 < 0 or rel_z64 + 56 > len(tail_bytes):
        raise RuntimeError(f"ZIP64 EOCD offset {z64_eocd_offset} outside fetched tail")
    if tail_bytes[rel_z64 : rel_z64 + 4] != b"PK\x06\x06":
        raise RuntimeError("ZIP64 EOCD signature mismatch")
    cd_size_64, cd_offset_64 = struct.unpack_from("<QQ", tail_bytes, rel_z64 + 40)
    return int(cd_offset_64), int(cd_size_64)


def fetch_remote_zip_index(zip_url: str) -> dict[str, dict[str, int]]:
    """Fetch only the Central Directory of a remote ZIP/ZIP64 file via HTTP Range."""
    total_size = http_head_content_length(zip_url)
    tail_len = min(total_size, 65536 + 128)
    tail = http_get_bytes(zip_url, byte_range=(total_size - tail_len, total_size - 1))
    cd_offset, cd_size = locate_zip_central_directory(tail, total_size)
    cd_bytes = http_get_bytes(zip_url, byte_range=(cd_offset, cd_offset + cd_size - 1))
    return parse_zip_central_directory_entries(cd_bytes)


def extract_remote_zip_member(
    zip_url: str,
    entry: dict[str, int],
    dest_path: Path,
) -> Path:
    """Selectively fetch and inflate a single member from a remote ZIP via HTTP Range."""
    offset = int(entry["local_header_offset"])
    comp_size = int(entry["comp_size"])
    method = int(entry["compress_method"])
    # Local header is 30 bytes + fname + extra; fetch a safe slack window so 1 Range call suffices.
    hdr_probe = http_get_bytes(zip_url, byte_range=(offset, offset + 256 + comp_size))
    if len(hdr_probe) < 30 or hdr_probe[:4] != b"PK\x03\x04":
        raise RuntimeError(f"Invalid ZIP local file header at offset {offset}")
    fname_len, extra_len = struct.unpack_from("<HH", hdr_probe, 26)
    data_start = 30 + fname_len + extra_len
    data_end = data_start + comp_size
    if data_end > len(hdr_probe):
        # Extra field larger than 226 bytes: fetch exact compressed slice directly.
        comp_bytes = http_get_bytes(
            zip_url, byte_range=(offset + data_start, offset + data_start + comp_size - 1)
        )
    else:
        comp_bytes = hdr_probe[data_start:data_end]

    if method == 0:
        raw = comp_bytes
    elif method == 8:
        raw = zlib.decompress(comp_bytes, -zlib.MAX_WBITS)
    else:
        raise RuntimeError(f"Unsupported ZIP compression method: {method}")

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    dest_path.write_bytes(raw)
    return dest_path


def extract_canonical_yt_id(source_tag: str, orig_name: str) -> str | None:
    """Extract canonical 11-char YouTube ID for cross-source & K600 deduplication."""
    if source_tag == "wikimedia_pos":
        return None
    stem = Path(orig_name).stem
    if stem.startswith("v_") and len(stem) >= 13:
        stem = stem[2:]
    stem = re.split(r"_cut\d*$", stem)[0]
    m = re.match(r"^([A-Za-z0-9_-]{11})(?:$|_)", stem)
    return m.group(1) if m else None


def make_wave2_clip_stem(source_tag: str, orig_name: str) -> str:
    """Deterministic ASCII clip stem for Wave 2 positive clips."""
    digest = hashlib.sha1(f"{source_tag}/{orig_name}".encode("utf-8")).hexdigest()[:10]
    yt_id = extract_canonical_yt_id(source_tag, orig_name)
    if yt_id:
        return f"pos_{source_tag}_{yt_id}_{digest}"
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(orig_name).stem).strip("_")[:24] or "clip"
    return f"pos_{source_tag}_{clean}_{digest}"


def load_k600_skipping_rope_ids() -> set[str]:
    """Load all Kinetics-600 train+val `skipping rope` YouTube IDs to guarantee 0% overlap."""
    ids: set[str] = set()
    for url in K600_ANNOTATION_URLS:
        txt = http_get_bytes(url, timeout=60).decode("utf-8", errors="replace")
        for row in csv.DictReader(io.StringIO(txt)):
            if (row.get("label") or "").strip().lower() == "skipping rope":
                yt = (row.get("youtube_id") or "").strip()
                if yt:
                    ids.add(yt)
    return ids


def select_best_anet_segment(annotations: list[dict[str, Any]]) -> tuple[float, float] | None:
    """Return the longest valid `(start_s, end_s)` segment labeled `Rope skipping`."""
    best: tuple[float, float] | None = None
    best_dur = -1.0
    for ann in annotations:
        if (ann.get("label") or "").strip().lower() != "rope skipping":
            continue
        seg = ann.get("segment")
        if not isinstance(seg, list) or len(seg) != 2:
            continue
        try:
            s0, s1 = float(seg[0]), float(seg[1])
        except Exception:
            continue
        if math.isfinite(s0) and math.isfinite(s1) and s1 > s0:
            dur = s1 - s0
            if dur > best_dur:
                best_dur = dur
                best = (max(0.0, s0), s1)
    return best


def build_wave2_task_catalog(
    k600_ids: set[str],
    forbidden_stems: set[str],
    min_countix_jumps: int = 3,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Discover and deduplicate all Wave 2 positive candidates deterministically across all 4 sources.
    Priority order for cross-source YouTube ID dedup:
      1. `cocomaro_pos` (audio preserved)
      2. `anet_pos` (long-form with annotated segment)
      3. `countix_qa_pos` (silent fallback, count >= min_countix_jumps)
      4. `wikimedia_pos` (clean CC/PD, non-YouTube)
    """
    seen_yt: set[str] = {yt.lower() for yt in k600_ids}
    seen_yt.update(s.lower() for s in forbidden_stems)
    tasks: list[dict[str, Any]] = []
    counts: dict[str, int] = {
        "cocomaro_pos": 0,
        "anet_pos": 0,
        "countix_qa_pos": 0,
        "wikimedia_pos": 0,
        "skipped_k600_or_dup": 0,
    }

    # 1. my-friend-cocomaro/rope_trampoline_jump_dataset (label 0 = jump rope)
    for split, txt_url in COCOMARO_SPLITS:
        txt = http_get_bytes(txt_url, timeout=45).decode("utf-8", errors="replace")
        for line in txt.splitlines():
            parts = line.strip().split()
            if len(parts) < 2 or parts[-1] != "0":
                continue
            fname = parts[0]
            yt = extract_canonical_yt_id("cocomaro_pos", fname)
            if yt and yt.lower() in seen_yt:
                counts["skipped_k600_or_dup"] += 1
                continue
            if yt:
                seen_yt.add(yt.lower())
            tasks.append(
                {
                    "source_tag": "cocomaro_pos",
                    "orig_name": f"{split}_{fname}",
                    "download_mode": "http",
                    "url": f"{COCOMARO_RAW_BASE}/{split}/{fname}",
                    "segment": None,
                }
            )
            counts["cocomaro_pos"] += 1

    # 2. Alexyhzou/anet per-file ActivityNet v1.3 `Rope skipping`
    anet_meta = json.loads(http_get_bytes(ANET_V13_JSON_URL, timeout=60).decode("utf-8"))
    hf_info = json.loads(http_get_bytes(ANET_HF_API_URL, timeout=60).decode("utf-8"))
    anet_files: dict[str, str] = {}
    for s in hf_info.get("siblings", []):
        rf = str(s.get("rfilename", ""))
        if rf.startswith("v_"):
            vid = re.sub(r"\.(mp4|mkv|webm)$", "", rf[2:])
            anet_files[vid] = rf

    for vid in sorted(anet_files.keys()):
        info = anet_meta.get("database", {}).get(vid)
        if not info:
            continue
        seg = select_best_anet_segment(info.get("annotations", []))
        if seg is None:
            continue
        if vid.lower() in seen_yt:
            counts["skipped_k600_or_dup"] += 1
            continue
        seen_yt.add(vid.lower())
        rfilename = anet_files[vid]
        tasks.append(
            {
                "source_tag": "anet_pos",
                "orig_name": rfilename,
                "download_mode": "http",
                "url": f"{ANET_HF_RESOLVE_BASE}/{rfilename}",
                "segment": [round(seg[0], 2), round(seg[1], 2)],
            }
        )
        counts["anet_pos"] += 1

    # 3. kekeYeah/Countix-QA (`skipping rope`, `count >= min_countix_jumps`, selective Range+zlib)
    for split, csv_url, zip_url in COUNTIX_SPLITS:
        csv_txt = http_get_bytes(csv_url, timeout=45).decode("utf-8", errors="replace")
        # Group by YouTube ID and keep the highest-count clip per net-new YT ID
        best_by_yt: dict[str, tuple[int, str]] = {}
        for row in csv.DictReader(io.StringIO(csv_txt)):
            if (row.get("class_name") or "").strip().lower() != "skipping rope":
                continue
            try:
                cnt = int(float(row.get("count", 0) or 0))
            except Exception:
                cnt = 0
            if cnt < min_countix_jumps:
                continue
            vname = (row.get("Video_Name") or "").strip()
            if not vname:
                continue
            yt = extract_canonical_yt_id("countix_qa_pos", vname)
            if not yt:
                continue
            prev = best_by_yt.get(yt)
            if prev is None or cnt > prev[0]:
                best_by_yt[yt] = (cnt, vname)

        for yt in sorted(best_by_yt.keys()):
            if yt.lower() in seen_yt:
                counts["skipped_k600_or_dup"] += 1
                continue
            seen_yt.add(yt.lower())
            cnt, vname = best_by_yt[yt]
            tasks.append(
                {
                    "source_tag": "countix_qa_pos",
                    "orig_name": f"{split}_{vname}",
                    "download_mode": "remote_zip",
                    "zip_url": zip_url,
                    "member_name": vname,
                    "countix_count": cnt,
                    "segment": None,
                }
            )
            counts["countix_qa_pos"] += 1

    # 4. Wikimedia Commons clean CC/PD videos
    for orig_name, url in WIKIMEDIA_JUMP_ROPE_CLIPS:
        tasks.append(
            {
                "source_tag": "wikimedia_pos",
                "orig_name": orig_name,
                "download_mode": "http",
                "url": url,
                "segment": None,
            }
        )
        counts["wikimedia_pos"] += 1

    tasks.sort(key=lambda t: (str(t["source_tag"]), str(t["orig_name"])))
    return tasks, counts


def normalize_video_to_mp4(
    src_path: Path,
    dst_mp4: Path,
    segment: list[float] | None,
    max_duration_s: float,
) -> Path:
    """
    Normalize non-MP4 containers (.mkv/.webm/.ogv) or trim ActivityNet long-form videos
    to their annotated `[start_s, end_s]` segment capped at `max_duration_s`.
    """
    needs_trim = segment is not None and len(segment) == 2 and segment[1] > segment[0]
    needs_transcode = src_path.suffix.lower() != ".mp4"
    if not needs_trim and not needs_transcode:
        return src_path

    cmd = ["ffmpeg", "-y", "-hide_banner", "-loglevel", "error"]
    if needs_trim:
        start_s = max(0.0, float(segment[0]))
        seg_dur = min(max_duration_s, max(1.5, float(segment[1]) - start_s))
        cmd.extend(["-ss", f"{start_s:.2f}", "-i", str(src_path), "-t", f"{seg_dur:.2f}"])
    else:
        cmd.extend(["-i", str(src_path), "-t", f"{max_duration_s:.2f}"])

    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-preset",
            "veryfast",
            "-crf",
            "22",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "96k",
            "-movflags",
            "+faststart",
            str(dst_mp4),
        ]
    )
    subprocess.run(cmd, capture_output=True, check=True)
    if not dst_mp4.is_file() or dst_mp4.stat().st_size == 0:
        raise RuntimeError(f"ffmpeg produced empty MP4 for {src_path.name}")
    return dst_mp4


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GHA 10-Job CPU Swarm Positive Wave 2 Full 4-Referee VAR v2 Harvester"
    )
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=10)
    parser.add_argument("--ref4-dir", type=Path, default=Path("/tmp/ref4_weights"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/swarm_out"))
    parser.add_argument("--max-duration-s", type=float, default=60.0)
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--min-valid-ratio", type=float, default=0.50)
    parser.add_argument("--raft-updates", type=int, default=6)
    parser.add_argument("--catalog-only", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    import colab_harvest_extra_v2_hn as base_h

    forbidden_stems = base_h.load_forbidden_stems(
        REPO_ROOT / "training/dataset", existing_extra_manifest=None
    )
    k600_ids = load_k600_skipping_rope_ids()
    all_tasks, cat_counts = build_wave2_task_catalog(k600_ids, forbidden_stems)
    print(
        f"[{time.time() - t0:5.1f}s] Wave 2 Catalog built: total={len(all_tasks)} | counts={cat_counts}",
        flush=True,
    )
    if args.catalog_only:
        return 0

    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import extract_poses as ep
    import gha_harvest_multipos_4ref_shard as multipos_mod
    import jgt_v13_var_4referee_panel as var4_mod
    import kaggle_harvest_extra_v2_hn_shard as hn_shard
    import kaggle_harvest_gold_pos_var_shard as pos_shard

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(f"/tmp/jvx_gha_pos_w2_s{args.shard_id}")
    tmp_root.mkdir(parents=True, exist_ok=True)

    ref2_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee2_v2.onnx"
    ref3_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee3.onnx"
    assert ref2_onnx.is_file(), f"Missing Ref2 ONNX: {ref2_onnx}"
    assert ref3_onnx.is_file(), f"Missing Ref3 ONNX: {ref3_onnx}"
    assert shutil.which("ffmpeg"), "Missing ffmpeg binary on PATH"

    shard_tasks = hn_shard.select_shard_items(all_tasks, args.shard_id, args.num_shards)
    print(
        f"[{time.time() - t0:5.1f}s] Wave 2 Shard {args.shard_id}/{args.num_shards}: "
        f"{len(shard_tasks)}/{len(all_tasks)} assigned clips",
        flush=True,
    )

    mp_model = base_h.ensure_pose_model(tmp_root / "pose_landmarker_heavy.task")
    ref4_ckpts = pos_shard.load_ref4_ensemble(args.ref4_dir, tmp_root)
    assert ref4_ckpts, f"Missing Ref4 5-Fold checkpoints under {args.ref4_dir}"
    raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval()
    dino_model = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14", verbose=False, trust_repo=True, skip_validation=True
    ).eval()

    # Lazy-cached remote ZIP64 central directories for Countix-QA
    remote_zip_indices: dict[str, dict[str, dict[str, int]]] = {}

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    quarantine_rows: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats_by_tag: dict[str, dict[str, int]] = {}
    total_err = 0

    for idx, task in enumerate(shard_tasks, start=1):
        tag = str(task["source_tag"])
        orig_name = str(task["orig_name"])
        st = stats_by_tag.setdefault(tag, {"gold_pos": 0, "quarantined": 0, "bad": 0, "err": 0})
        name = make_wave2_clip_stem(tag, orig_name)

        clip_tmp = tmp_root / f"c_{idx:04d}"
        clip_tmp.mkdir(parents=True, exist_ok=True)
        try:
            ext = Path(orig_name).suffix.lower() or ".mp4"
            raw_path = clip_tmp / f"raw{ext}"
            if task["download_mode"] == "http":
                download_file_to_path(str(task["url"]), raw_path)
            elif task["download_mode"] == "remote_zip":
                zip_url = str(task["zip_url"])
                if zip_url not in remote_zip_indices:
                    remote_zip_indices[zip_url] = fetch_remote_zip_index(zip_url)
                zidx = remote_zip_indices[zip_url]
                member = str(task["member_name"])
                entry = zidx.get(member)
                if entry is None:
                    # Match by basename if stored inside a subfolder
                    for k, v in zidx.items():
                        if Path(k).name == member:
                            entry = v
                            break
                if entry is None:
                    raise FileNotFoundError(f"ZIP member not found: {member}")
                extract_remote_zip_member(zip_url, entry, raw_path)
            else:
                raise ValueError(f"Unknown download_mode: {task['download_mode']}")

            local_mp4 = normalize_video_to_mp4(
                raw_path, clip_tmp / "norm.mp4", task.get("segment"), args.max_duration_s
            )

            tsv_path = clip_tmp / f"{local_mp4.stem}.tsv"
            wav_path = clip_tmp / f"{local_mp4.stem}.wav"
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

            dur_s = float((ts[-1] - ts[0]) / 1000.0) if len(ts) >= 2 else 0.0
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

            passed, gate_reason = multipos_mod.evaluate_multipos_binary_gate(
                var_dec, dinoraft_prob, phys, gt_jump_count=0
            )
            audit = {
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
                    {"name": name, "source_tag": tag, "orig_file": orig_name, "reason": gate_reason, **audit}
                )
                continue

            records.append(
                {
                    "name": name,
                    "source_tag": tag,
                    "tier": "GOLD_POSITIVE",
                    "orig_file": orig_name,
                    "ts": ts.astype(np.int64),
                    "feats": feats.astype(np.float32),
                    "gt_jumps": int(phys["est_jumps"]),
                    "is_ijrc": 0,
                    "has_3d": 0,
                    "dur_s": round(dur_s, 2),
                    "var_audit": audit,
                }
            )
            targets_map[name] = phys["target_probs"]
            st["gold_pos"] += 1
        except Exception as exc:
            st["err"] += 1
            total_err += 1
            if len(sample_errors) < 5:
                msg = f"{orig_name}: {type(exc).__name__}: {str(exc)[:140]}"
                sample_errors.append(msg)
                print(f"[{time.time() - t0:6.1f}s] ERR: {msg}", flush=True)
        finally:
            shutil.rmtree(clip_tmp, ignore_errors=True)
            if idx % 5 == 0:
                gc.collect()

        if idx % 3 == 0 or idx == len(shard_tasks):
            print(
                f"[{time.time() - t0:6.1f}s] Wave 2 Shard {args.shard_id} progress "
                f"{idx}/{len(shard_tasks)} | stats={stats_by_tag}",
                flush=True,
            )

    bin_path = args.out_dir / f"pos_shard_{args.shard_id}_jvf8_24ch.jvxbin"
    npz_path = args.out_dir / f"pos_shard_{args.shard_id}_targets.npz"
    mf_path = args.out_dir / f"pos_shard_{args.shard_id}_manifest.json"
    q_path = args.out_dir / f"pos_shard_{args.shard_id}_quarantine.json"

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

    summary = {
        "shard": args.shard_id,
        "num_shards": args.num_shards,
        "ai_global_var_sop": AI_GLOBAL_VAR_SOP,
        "silver_tier_enabled": False,
        "total_clips": len(records),
        "quarantined_clips": len(quarantine_rows),
        "jvxbin_bytes": bin_path.stat().st_size if bin_path.is_file() else 0,
        "elapsed_s": round(time.time() - t0, 1),
        "catalog_counts": cat_counts,
        "stats_by_tag": stats_by_tag,
        "sample_errors": sample_errors,
    }
    mf_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{time.time() - t0:6.1f}s] GHA POS WAVE 2 SHARD {args.shard_id} DONE: {json.dumps(summary)}", flush=True)

    if total_err >= len(shard_tasks) and len(shard_tasks) > 0:
        print(f"FATAL: All {len(shard_tasks)} clips failed in shard {args.shard_id}.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
