#!/usr/bin/env python3
"""
GitHub Actions 20-Job CPU Swarm: Wave 3 Positive Jump Rope Harvester
(Kinetics-700-2020 `skipping rope` + UCF-101 `JumpRope` + `linoyts/wan_skipping_rope`)
with 4-Layer Anti-Duplicate / Anti-Leak + Full 4-Referee Cloud VAR Panel v2 (0% Silver).

Two modes:
  1. `--build-index-only --out-dir <dir>`
     Runs once in `prep-index-and-ref4`:
       - Loads anti-duplicate YouTube ID blacklist from:
           * Kinetics-600 `train.csv` + `val.csv` (`skipping rope`)
           * Countix-QA `cut_countix_train.csv` + `cut_countix_val.csv` (`skipping rope`)
           * Local Jumpvex manifests (`manifest_all.tsv`, `manifest_holdout20.tsv`, `manifest64.tsv`)
       - Builds deterministic `wave3_pos_index.json` across:
           * `k700_skipping_pos`: Kinetics-700-2020 `train`/`val` `skipping rope` minus K600/Countix/leak
           * `ucf101_jumprope_pos`: `quchenyuan/UCF101-ZIP` `UCF-101/JumpRope/*.avi` via HTTP Range
           * `wan_skipping_pos`: `linoyts/wan_skipping_rope` (`Apache-2.0`) `*.mp4`
  2. `--shard-id <0..19> --num-shards 20 --index-json <file> --ref4-dir <dir> --out-dir <dir>`
     Extracts only this shard's clips, applies Layer-3 SHA-256 content dedup, runs full
     4-Referee Cloud VAR v2 (`evaluate_gold_positive_binary_gate`, 0% Silver), and emits
     24-ch JVF8 + targets `.npz` + manifest + quarantine compatible with
     `kaggle_merge_extra_train_master.py`.
"""
from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_pos_wave3_k700_ucf_wan_binary_gate"

K600_ANNOTATION_URLS: tuple[str, ...] = (
    "https://s3.amazonaws.com/kinetics/600/annotations/train.csv",
    "https://s3.amazonaws.com/kinetics/600/annotations/val.csv",
)
COUNTIX_CSV_URLS: tuple[str, ...] = (
    "https://huggingface.co/datasets/kekeYeah/Countix-QA/resolve/main/cut_countix_train.csv",
    "https://huggingface.co/datasets/kekeYeah/Countix-QA/resolve/main/cut_countix_val.csv",
)
K700_ANNOTATION_URLS: tuple[tuple[str, str, str], ...] = (
    (
        "train",
        "https://s3.amazonaws.com/kinetics/700_2020/annotations/train.csv",
        "https://s3.amazonaws.com/kinetics/700_2020/train/k700_train_549.tar.gz",
    ),
    (
        "val",
        "https://s3.amazonaws.com/kinetics/700_2020/annotations/val.csv",
        "https://s3.amazonaws.com/kinetics/700_2020/val/k700_val_549.tar.gz",
    ),
)
UCF101_ZIP_URL = "https://huggingface.co/datasets/quchenyuan/UCF101-ZIP/resolve/main/UCF-101.zip"
WAN_HF_API_URL = "https://huggingface.co/api/datasets/linoyts/wan_skipping_rope"
WAN_HF_RESOLVE_BASE = "https://huggingface.co/datasets/linoyts/wan_skipping_rope/resolve/main"

YT_ID_RE = re.compile(r"^([A-Za-z0-9_-]{11})(?:$|_)")


def extract_youtube_id(filename: str) -> str | None:
    """Extract canonical 11-char YouTube ID from a Kinetics/Countix/ActivityNet filename."""
    stem = Path(str(filename)).stem
    if stem.startswith("v_") and len(stem) >= 13:
        stem = stem[2:]
    stem = re.split(r"_cut\d*$", stem)[0]
    m = YT_ID_RE.match(stem)
    return m.group(1) if m else None


def make_wave3_clip_stem(source_tag: str, unique_key: str) -> str:
    """Deterministic ASCII clip stem for Wave 3 positive clips."""
    digest = hashlib.sha1(f"pos_wave3/{source_tag}/{unique_key}".encode("utf-8")).hexdigest()[:10]
    yt_id = extract_youtube_id(unique_key) if source_tag == "k700_skipping_pos" else None
    if yt_id:
        return f"pos_{source_tag}_{yt_id}_{digest}"
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(unique_key).stem).strip("_")[:24] or "clip"
    return f"pos_{source_tag}_{clean}_{digest}"


def compute_file_sha256(path: Path) -> str:
    """Compute hex SHA-256 digest of a file for Layer-3 content deduplication."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def curl_get_bytes(url: str, timeout: int = 60, max_retries: int = 5) -> bytes:
    """Fetch URL bytes via curl with 429 exponential backoff."""
    last_err: Exception | None = None
    for attempt in range(max_retries):
        p = subprocess.run(
            ["curl", "-fsSL", "-A", UA, "--max-time", str(timeout), url],
            capture_output=True,
            timeout=timeout + 15,
        )
        if p.returncode == 0:
            return p.stdout
        stderr_txt = p.stderr.decode("utf-8", errors="replace").strip()
        last_err = RuntimeError(f"curl rc={p.returncode} url={url} err={stderr_txt[:160]}")
        wait_s = min(30.0, (2.0 ** attempt) * (2.5 if "429" in stderr_txt else 1.2))
        time.sleep(wait_s)
    raise last_err if last_err is not None else RuntimeError(f"curl failed: {url}")


def curl_download_file(url: str, dest: Path, timeout: int = 240, max_retries: int = 5) -> Path:
    """Download URL to a local file with 429 exponential backoff."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(max_retries):
        p = subprocess.run(
            ["curl", "-fsSL", "-A", UA, "--max-time", str(timeout), "-o", str(dest), url],
            capture_output=True,
            timeout=timeout + 20,
        )
        if p.returncode == 0 and dest.is_file() and dest.stat().st_size > 0:
            return dest
        stderr_txt = p.stderr.decode("utf-8", errors="replace").strip()
        last_err = RuntimeError(f"curl dl rc={p.returncode} url={url} err={stderr_txt[:160]}")
        wait_s = min(30.0, (2.0 ** attempt) * (2.5 if "429" in stderr_txt else 1.5))
        time.sleep(wait_s)
    raise last_err if last_err is not None else RuntimeError(f"curl dl failed: {url}")


class CurlRangeFile(io.RawIOBase):
    """Seekable HTTP Range file backed by curl with 429 exponential backoff."""

    def __init__(self, url: str, timeout: int = 45, max_retries: int = 5) -> None:
        self.url = url
        self.timeout = timeout
        self.max_retries = max_retries
        self.pos = 0
        self.size = self._probe_size()
        self._cache_start = 0
        self._cache_buf = b""

    def _probe_size(self) -> int:
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            p = subprocess.run(
                ["curl", "-fsSLI", "-A", UA, "--max-time", str(self.timeout), self.url],
                capture_output=True,
                text=True,
                timeout=self.timeout + 10,
            )
            if p.returncode == 0:
                sizes = [
                    int(line.split(":", 1)[1].strip())
                    for line in p.stdout.splitlines()
                    if line.lower().startswith("content-length:")
                ]
                if sizes:
                    return sizes[-1]
                raise RuntimeError(f"No Content-Length header for {self.url}")
            last_err = RuntimeError(f"HEAD rc={p.returncode} err={p.stderr.strip()[:140]}")
            wait_s = min(30.0, (2.0 ** attempt) * (2.5 if "429" in p.stderr else 1.2))
            time.sleep(wait_s)
        raise last_err if last_err is not None else RuntimeError(f"HEAD failed: {self.url}")

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        if whence == io.SEEK_SET:
            new_pos = offset
        elif whence == io.SEEK_CUR:
            new_pos = self.pos + offset
        elif whence == io.SEEK_END:
            new_pos = self.size + offset
        else:
            raise ValueError(f"Invalid whence: {whence}")
        self.pos = max(0, min(self.size, new_pos))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if self.pos >= self.size:
            return b""
        if n is None or n < 0:
            n = self.size - self.pos
        end = min(self.size, self.pos + n)
        if end <= self.pos:
            return b""
        cache_end = self._cache_start + len(self._cache_buf)
        if self.pos >= self._cache_start and end <= cache_end:
            rel0 = self.pos - self._cache_start
            data = self._cache_buf[rel0 : rel0 + (end - self.pos)]
            self.pos = end
            return data
        fetch_end = min(self.size, max(end, self.pos + 262144)) - 1
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            p = subprocess.run(
                [
                    "curl",
                    "-fsSL",
                    "-A",
                    UA,
                    "--max-time",
                    str(self.timeout),
                    "-r",
                    f"{self.pos}-{fetch_end}",
                    self.url,
                ],
                capture_output=True,
                timeout=self.timeout + 15,
            )
            if p.returncode == 0:
                self._cache_start = self.pos
                self._cache_buf = p.stdout
                data = self._cache_buf[: end - self.pos]
                self.pos += len(data)
                return data
            stderr_txt = p.stderr.decode("utf-8", errors="replace").strip()
            last_err = RuntimeError(f"Range rc={p.returncode} err={stderr_txt[:140]}")
            wait_s = min(30.0, (2.0 ** attempt) * (2.5 if "429" in stderr_txt else 1.2))
            time.sleep(wait_s)
        raise last_err if last_err is not None else RuntimeError(f"Range failed: {self.url}")


def load_local_forbidden_stems_and_yt_ids() -> tuple[set[str], set[str]]:
    """Load all local Jumpvex manifest stems (core170 + holdout26 + manifest64) and any YT IDs inside."""
    stems: set[str] = set()
    yt_ids: set[str] = set()
    candidates = [
        REPO_ROOT / "training" / "dataset" / "manifest_all.tsv",
        REPO_ROOT / "training" / "dataset" / "manifest_holdout20.tsv",
        REPO_ROOT / "training" / "dataset" / "manifest64.tsv",
        REPO_ROOT / "training" / "data" / "manifest_all.tsv",
        REPO_ROOT / "training" / "data" / "manifest_holdout20.tsv",
        REPO_ROOT / "training" / "data" / "manifest64.tsv",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        with path.open("r", encoding="utf-8", errors="replace") as f:
            for line in f:
                raw = line.strip()
                if not raw or raw.startswith("#"):
                    continue
                first = raw.split("\t")[0].strip()
                if first.lower() in {"name", "video", "clip", "video_name", "path"}:
                    continue
                stem = Path(first).stem
                if stem:
                    stems.add(stem)
                    stems.add(stem.lower())
                    yt = extract_youtube_id(stem)
                    if yt:
                        yt_ids.add(yt)
    return stems, yt_ids


def parse_kinetics_skipping_rows(csv_text: str) -> list[dict[str, str]]:
    """Parse Kinetics annotation CSV and return rows with label == 'skipping rope'."""
    out: list[dict[str, str]] = []
    for row in csv.DictReader(io.StringIO(csv_text)):
        if (row.get("label") or "").strip().lower() != "skipping rope":
            continue
        yt = (row.get("youtube_id") or "").strip()
        if not yt:
            continue
        out.append(
            {
                "youtube_id": yt,
                "time_start": str(row.get("time_start") or "").strip(),
                "time_end": str(row.get("time_end") or "").strip(),
            }
        )
    return out


def parse_countix_skipping_yt_ids(csv_text: str) -> set[str]:
    """Parse Countix-QA CSV and extract YouTube IDs for skipping rope rows."""
    ids: set[str] = set()
    for row in csv.DictReader(io.StringIO(csv_text)):
        cls_name = (row.get("class") or row.get("label") or "").strip().lower()
        if "skipping" not in cls_name and "jump" not in cls_name:
            continue
        for k in ("video_id", "youtube_id", "video", "filename"):
            val = (row.get(k) or "").strip()
            if val:
                yt = extract_youtube_id(val) or (val if len(val) == 11 else None)
                if yt:
                    ids.add(yt)
                    break
    return ids


def filter_and_dedup_wave3_tasks(
    k700_rows_by_split: list[tuple[str, str, list[dict[str, str]]]],
    ucf101_members: list[str],
    wan_files: list[str],
    forbidden_yt_ids: set[str],
    forbidden_stems: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """
    Deterministic multi-layer anti-duplicate & anti-leak filter for Wave 3 positives:
      - Layer 1: Reject any K700 YouTube ID present in K600, Countix-QA, or local manifests.
      - Layer 2: Intra-K700 dedup (at most 1 clip per unique YouTube ID; train before val).
      - Layer 3: Stem dedup against local manifests + intra-batch canonical stems.
    """
    seen_yt: set[str] = set(forbidden_yt_ids)
    seen_stems: set[str] = set(forbidden_stems)
    tasks: list[dict[str, Any]] = []
    stats: dict[str, int] = {
        "k700_raw": 0,
        "k700_skipped_dup_or_leak": 0,
        "k700_kept": 0,
        "ucf101_raw": len(ucf101_members),
        "ucf101_skipped_dup_or_leak": 0,
        "ucf101_kept": 0,
        "wan_raw": len(wan_files),
        "wan_skipped_dup_or_leak": 0,
        "wan_kept": 0,
    }

    # 1. Kinetics-700-2020 (train prioritized over val)
    for split, tarball_url, rows in k700_rows_by_split:
        for row in sorted(rows, key=lambda r: (r["youtube_id"], r.get("time_start", ""))):
            stats["k700_raw"] += 1
            yt = row["youtube_id"]
            if yt in seen_yt:
                stats["k700_skipped_dup_or_leak"] += 1
                continue
            stem = make_wave3_clip_stem("k700_skipping_pos", f"{yt}_{row.get('time_start', '0')}")
            if stem in seen_stems or stem.lower() in seen_stems:
                stats["k700_skipped_dup_or_leak"] += 1
                continue
            seen_yt.add(yt)
            seen_stems.add(stem)
            seen_stems.add(stem.lower())
            stats["k700_kept"] += 1
            tasks.append(
                {
                    "source_tag": "k700_skipping_pos",
                    "split": split,
                    "tarball_url": tarball_url,
                    "youtube_id": yt,
                    "time_start": row.get("time_start", ""),
                    "time_end": row.get("time_end", ""),
                    "clip_stem": stem,
                }
            )

    # 2. UCF-101 JumpRope
    for member in sorted(ucf101_members):
        base_stem = Path(member).stem
        stem = make_wave3_clip_stem("ucf101_jumprope_pos", member)
        if base_stem in seen_stems or base_stem.lower() in seen_stems or stem in seen_stems:
            stats["ucf101_skipped_dup_or_leak"] += 1
            continue
        seen_stems.add(base_stem)
        seen_stems.add(base_stem.lower())
        seen_stems.add(stem)
        stats["ucf101_kept"] += 1
        tasks.append(
            {
                "source_tag": "ucf101_jumprope_pos",
                "zip_url": UCF101_ZIP_URL,
                "zip_member": member,
                "clip_stem": stem,
            }
        )

    # 3. linoyts/wan_skipping_rope (Apache-2.0)
    for rfilename in sorted(wan_files):
        stem = make_wave3_clip_stem("wan_skipping_pos", rfilename)
        if stem in seen_stems or stem.lower() in seen_stems:
            stats["wan_skipped_dup_or_leak"] += 1
            continue
        seen_stems.add(stem)
        seen_stems.add(stem.lower())
        stats["wan_kept"] += 1
        tasks.append(
            {
                "source_tag": "wan_skipping_pos",
                "url": f"{WAN_HF_RESOLVE_BASE}/{urllib.parse.quote(rfilename, safe='/')}",
                "rfilename": rfilename,
                "clip_stem": stem,
            }
        )

    return tasks, stats


def build_wave3_index_file(out_dir: Path) -> Path:
    """Build and write `wave3_pos_index.json` with full cross-dataset deduplication."""
    t0 = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    forbidden_stems, local_yt_ids = load_local_forbidden_stems_and_yt_ids()

    # Layer 1A: Kinetics-600 skipping rope YT IDs (mandatory)
    k600_ids: set[str] = set()
    for url in K600_ANNOTATION_URLS:
        txt = curl_get_bytes(url, timeout=60).decode("utf-8", errors="replace")
        for r in parse_kinetics_skipping_rows(txt):
            k600_ids.add(r["youtube_id"])

    # Layer 1B: Countix-QA skipping rope YT IDs (best-effort additive dedup)
    countix_ids: set[str] = set()
    for url in COUNTIX_CSV_URLS:
        try:
            txt = curl_get_bytes(url, timeout=45, max_retries=3).decode("utf-8", errors="replace")
            countix_ids.update(parse_countix_skipping_yt_ids(txt))
        except Exception as exc:
            print(f"[{time.time() - t0:5.1f}s] WARN Countix dedup CSV fetch failed ({url}): {exc}", flush=True)

    forbidden_yt_ids = k600_ids | countix_ids | local_yt_ids

    # Source 1: Kinetics-700-2020 train + val
    k700_rows_by_split: list[tuple[str, str, list[dict[str, str]]]] = []
    for split, ann_url, tar_url in K700_ANNOTATION_URLS:
        txt = curl_get_bytes(ann_url, timeout=90).decode("utf-8", errors="replace")
        rows = parse_kinetics_skipping_rows(txt)
        k700_rows_by_split.append((split, tar_url, rows))

    # Source 2: UCF-101 JumpRope via HTTP Range central directory peek
    ucf101_members: list[str] = []
    try:
        with CurlRangeFile(UCF101_ZIP_URL, timeout=45, max_retries=5) as rf:
            with zipfile.ZipFile(rf, "r") as zf:
                ucf101_members = sorted(
                    n for n in zf.namelist()
                    if "jumprope" in n.lower() and n.lower().endswith((".avi", ".mp4"))
                )
    except Exception as exc:
        print(f"[{time.time() - t0:5.1f}s] WARN UCF-101 index peek failed: {exc}", flush=True)

    # Source 3: linoyts/wan_skipping_rope (Apache-2.0)
    wan_files: list[str] = []
    try:
        meta = json.loads(curl_get_bytes(WAN_HF_API_URL, timeout=30, max_retries=4).decode("utf-8"))
        wan_files = sorted(
            str(s.get("rfilename"))
            for s in (meta.get("siblings") or [])
            if str(s.get("rfilename") or "").lower().endswith(".mp4")
        )
    except Exception as exc:
        print(f"[{time.time() - t0:5.1f}s] WARN wan_skipping_rope API failed: {exc}", flush=True)

    tasks, dedup_stats = filter_and_dedup_wave3_tasks(
        k700_rows_by_split=k700_rows_by_split,
        ucf101_members=ucf101_members,
        wan_files=wan_files,
        forbidden_yt_ids=forbidden_yt_ids,
        forbidden_stems=forbidden_stems,
    )

    payload = {
        "schema": "jumpvex_pos_wave3_k700_ucf_wan_index_v1",
        "blacklist_counts": {
            "k600_skipping_yt_ids": len(k600_ids),
            "countix_skipping_yt_ids": len(countix_ids),
            "local_manifest_stems": len(forbidden_stems),
            "local_manifest_yt_ids": len(local_yt_ids),
            "total_forbidden_yt_ids": len(forbidden_yt_ids),
        },
        "dedup_stats": dedup_stats,
        "total_tasks": len(tasks),
        "tasks": tasks,
    }
    idx_path = out_dir / "wave3_pos_index.json"
    idx_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[{time.time() - t0:5.1f}s] Built Wave 3 Pos Index: total_tasks={len(tasks)} | "
        f"dedup_stats={dedup_stats} | blacklist={payload['blacklist_counts']}",
        flush=True,
    )
    return idx_path


def transcode_to_mp4(src_path: Path, dst_mp4: Path, max_duration_s: float = 20.0) -> Path:
    """Transcode AVI/MP4 into clean CFR-compatible H.264 MP4 capped to max_duration_s."""
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-i",
        str(src_path),
        "-t",
        f"{float(max_duration_s):.2f}",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        str(dst_mp4),
    ]
    subprocess.run(cmd, check=True, capture_output=True, timeout=90)
    return dst_mp4


def extract_k700_shard_members(
    tarball_url: str,
    wanted_yt_ids: set[str],
    work_dir: Path,
) -> dict[str, Path]:
    """Download a K700 class tarball and extract ONLY whitelisted YouTube IDs for this shard."""
    if not wanted_yt_ids:
        return {}
    work_dir.mkdir(parents=True, exist_ok=True)
    tar_path = work_dir / Path(urllib.parse.urlparse(tarball_url).path).name
    curl_download_file(tarball_url, tar_path, timeout=240, max_retries=4)
    extracted: dict[str, Path] = {}
    try:
        with tarfile.open(tar_path, "r:gz") as tf:
            for member in tf:
                if not member.isfile():
                    continue
                low = member.name.lower()
                if not low.endswith((".mp4", ".mkv", ".webm", ".avi")):
                    continue
                yt = extract_youtube_id(member.name)
                if not yt or yt not in wanted_yt_ids or yt in extracted:
                    continue
                dst = work_dir / f"k700_{yt}{Path(member.name).suffix or '.mp4'}"
                fobj = tf.extractfile(member)
                if fobj is None:
                    continue
                with fobj, dst.open("wb") as out_f:
                    shutil.copyfileobj(fobj, out_f)
                extracted[yt] = dst
                if len(extracted) >= len(wanted_yt_ids):
                    break
    finally:
        tar_path.unlink(missing_ok=True)
    return extracted


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GHA 20-Shard Wave 3 Pos Harvester (K700 + UCF101 + Wan)")
    parser.add_argument("--build-index-only", action="store_true")
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--index-json", type=Path, default=None)
    parser.add_argument("--ref4-dir", type=Path, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-duration-s", type=float, default=20.0)
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--min-valid-ratio", type=float, default=0.40)
    parser.add_argument("--raft-updates", type=int, default=6)
    args = parser.parse_args(argv)

    if args.build_index_only:
        build_wave3_index_file(args.out_dir)
        return 0

    if args.index_json is None or not args.index_json.is_file():
        raise FileNotFoundError(f"Missing --index-json: {args.index_json}")
    if args.ref4_dir is None or not args.ref4_dir.is_dir():
        raise FileNotFoundError(f"Missing --ref4-dir: {args.ref4_dir}")

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    # Anti-429 staggered startup for HuggingFace Range requests
    stagger_s = (args.shard_id % 6) * 2.5
    if stagger_s > 0:
        time.sleep(stagger_s)

    idx_data = json.loads(args.index_json.read_text(encoding="utf-8"))
    all_tasks: list[dict[str, Any]] = list(idx_data.get("tasks") or [])
    shard_tasks = [t for i, t in enumerate(all_tasks) if i % args.num_shards == args.shard_id]
    print(
        f"[{time.time() - t0:5.1f}s] Shard {args.shard_id}/{args.num_shards}: "
        f"{len(shard_tasks)}/{len(all_tasks)} deduplicated Wave 3 positive candidates",
        flush=True,
    )

    # Heavy CV/ML imports (lazy so --build-index-only stays lightweight)
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import colab_harvest_extra_v2_hn as base_h
    import extract_poses as ep
    import jgt_v13_var_4referee_panel as var4_mod
    import kaggle_harvest_extra_v2_hn_shard as hn_shard
    import kaggle_harvest_gold_pos_var_shard as pos_shard

    ref2_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee2_v2.onnx"
    ref3_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee3.onnx"
    assert ref2_onnx.is_file(), f"Missing Ref2 ONNX: {ref2_onnx}"
    assert ref3_onnx.is_file(), f"Missing Ref3 ONNX: {ref3_onnx}"
    assert shutil.which("ffmpeg"), "Missing ffmpeg binary on PATH"
    assert shutil.which("curl"), "Missing curl binary on PATH"

    work_root = Path(tempfile.mkdtemp(prefix=f"w3pos_s{args.shard_id}_"))
    mp_model = base_h.ensure_pose_model(work_root / "pose_landmarker_heavy.task")
    ref4_ckpts = pos_shard.load_ref4_ensemble(args.ref4_dir, work_root)
    assert ref4_ckpts, f"Missing Ref4 5-Fold checkpoints under {args.ref4_dir}"
    raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval()
    dino_model = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14", verbose=False, trust_repo=True, skip_validation=True
    ).eval()

    forbidden_stems = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    clip_meta_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    seen_sha256: set[str] = set()
    stats_by_tag: dict[str, dict[str, int]] = {}
    sample_errors: list[str] = []

    def _tag_bucket(tag: str) -> dict[str, int]:
        return stats_by_tag.setdefault(
            tag, {"gold_pos": 0, "quarantined": 0, "dup_sha256": 0, "bad": 0, "err": 0}
        )

    try:
        # Stage K700 clips per split (only download tarballs needed by this shard)
        k700_staged: dict[str, Path] = {}
        for split in ("train", "val"):
            split_tasks = [t for t in shard_tasks if t["source_tag"] == "k700_skipping_pos" and t.get("split") == split]
            if not split_tasks:
                continue
            tar_url = split_tasks[0]["tarball_url"]
            wanted_ids = {t["youtube_id"] for t in split_tasks}
            try:
                got = extract_k700_shard_members(tar_url, wanted_ids, work_root / f"k700_{split}")
                k700_staged.update(got)
                print(
                    f"[{time.time() - t0:5.1f}s] Shard {args.shard_id} K700 {split}: "
                    f"extracted {len(got)}/{len(wanted_ids)} clips",
                    flush=True,
                )
            except Exception as exc:
                msg = f"k700_{split}_stage: {type(exc).__name__}: {str(exc)[:140]}"
                sample_errors.append(msg)
                print(f"[{time.time() - t0:5.1f}s] ERR: {msg}", flush=True)

        # Open UCF-101 remote ZIP only if this shard has UCF-101 tasks
        ucf_tasks = [t for t in shard_tasks if t["source_tag"] == "ucf101_jumprope_pos"]
        ucf_zf: zipfile.ZipFile | None = None
        ucf_rf: CurlRangeFile | None = None
        if ucf_tasks:
            try:
                ucf_rf = CurlRangeFile(UCF101_ZIP_URL, timeout=45, max_retries=5)
                ucf_zf = zipfile.ZipFile(ucf_rf, "r")
            except Exception as exc:
                msg = f"ucf101_zip_open: {type(exc).__name__}: {str(exc)[:140]}"
                sample_errors.append(msg)
                print(f"[{time.time() - t0:5.1f}s] ERR: {msg}", flush=True)

        try:
            for idx_t, task in enumerate(shard_tasks, 1):
                tag = str(task["source_tag"])
                name = str(task["clip_stem"])
                st = _tag_bucket(tag)
                if name.lower() in forbidden_stems:
                    continue

                clip_tmp = work_root / f"clip_{idx_t:04d}"
                clip_tmp.mkdir(parents=True, exist_ok=True)
                try:
                    local_mp4: Path | None = None
                    if tag == "k700_skipping_pos":
                        staged_mp4 = k700_staged.get(task["youtube_id"])
                        if staged_mp4 is None or not staged_mp4.is_file():
                            st["err"] += 1
                            continue
                        # Stage with exact `{name}.mp4` stem so Ref2 (wrist handle) and Ref3 (audio) match `{name}.tsv`/`.wav`.
                        local_mp4 = clip_tmp / f"{name}.mp4"
                        try:
                            local_mp4.symlink_to(staged_mp4.resolve())
                        except OSError:
                            shutil.copy2(staged_mp4, local_mp4)
                    elif tag == "ucf101_jumprope_pos":
                        if ucf_zf is None:
                            st["err"] += 1
                            continue
                        raw_avi = clip_tmp / Path(task["zip_member"]).name
                        with ucf_zf.open(task["zip_member"], "r") as src_f, raw_avi.open("wb") as dst_f:
                            shutil.copyfileobj(src_f, dst_f)
                        local_mp4 = transcode_to_mp4(raw_avi, clip_tmp / f"{name}.mp4", max_duration_s=args.max_duration_s)
                    elif tag == "wan_skipping_pos":
                        local_mp4 = curl_download_file(task["url"], clip_tmp / f"{name}.mp4", timeout=90)
                    else:
                        continue

                    if local_mp4.stat().st_size <= 8192:
                        st["bad"] += 1
                        continue

                    # Layer-3 Content SHA-256 Anti-Duplicate
                    sha = compute_file_sha256(local_mp4)
                    if sha in seen_sha256:
                        st["dup_sha256"] += 1
                        continue
                    seen_sha256.add(sha)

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
                    passed, gate_reason = pos_shard.evaluate_gold_positive_binary_gate(
                        var_dec, phys, min_jumps=3, max_cadence_cv=0.40
                    )

                    audit = {
                        "source_tag": tag,
                        "content_sha256": sha[:16],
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
                        quarantine_rows.append({"name": name, "reason": gate_reason, **audit})
                        continue

                    gt_jumps = int(phys["est_jumps"])
                    t_arr = phys["target_probs"].astype(np.float32)
                    st["gold_pos"] += 1
                    records.append(
                        {
                            "name": name,
                            "ts": ts.astype(np.int64),
                            "feats": feats.astype(np.float32),
                            "gt_jumps": gt_jumps,
                            "is_ijrc": 0,
                            "has_3d": 0,
                        }
                    )
                    targets_map[name] = t_arr
                    clip_meta_rows.append(
                        {
                            "name": name,
                            "tier": "GOLD_POSITIVE",
                            "source_tag": tag,
                            "gt_jumps": gt_jumps,
                            "n_frames": int(len(ts)),
                            "var_audit": audit,
                        }
                    )
                except Exception as exc:
                    st["err"] += 1
                    if len(sample_errors) < 8:
                        msg = f"{name}: {type(exc).__name__}: {str(exc)[:140]}"
                        sample_errors.append(msg)
                        print(f"[{time.time() - t0:5.1f}s] ERR: {msg}", flush=True)
                finally:
                    shutil.rmtree(clip_tmp, ignore_errors=True)
                    if idx_t % 5 == 0:
                        gc.collect()
        finally:
            if ucf_zf is not None:
                ucf_zf.close()
            if ucf_rf is not None:
                ucf_rf.close()
    finally:
        shutil.rmtree(work_root, ignore_errors=True)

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
    print(f"[{time.time() - t0:5.1f}s] GHA WAVE3 POS SHARD {args.shard_id} DONE: {json.dumps(summary_log)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
