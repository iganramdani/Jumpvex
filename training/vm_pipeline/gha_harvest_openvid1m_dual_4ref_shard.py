#!/usr/bin/env python3
"""
GitHub Actions 20-Job CPU Swarm (Anti-429 max-parallel=6) OpenVid-1M + OpenVidHD Dual Harvester
(100% Zero-API-Key, Commercial-Safe CC BY 4.0, Full 4-Referee AI Global VAR v2 SOP, 0% Silver).

Scans ALL 184 unsplit ZIP64 archives in `nkp37/OpenVid-1M` (`OpenVid_part*.zip` + `OpenVidHD_part_*.zip`,
~1,000,000+ clips) in ONE unified pass to harvest BOTH:
  - Batch B (`GOLD_POSITIVE`): real jump rope / skipping rope clips verified by 4-Referee VAR v2
    (`evaluate_gold_positive_binary_gate`, physics peak targets, 0% Silver).
  - Batch A2 (`GOLD_HARD_NEGATIVE`): ropeless shadow boxing, punching bag, boxing footwork,
    jumping jacks, high knees, kickboxing, and cardio bounce verified by 4-Referee VAR v2
    (`evaluate_hard_negative_binary_gate`, 0% Silver).

Modes:
  1. `--build-index-only --index-out <path>`
     Queries HuggingFace API for all unsplit `.zip` archives, downloads `data/train/OpenVid-1M.csv`
     and `data/train/OpenVidHD.csv` once via `curl`, filters all Batch-B Positive and Batch-A2
     Hard-Negative video basenames, and writes a compact lookup table (`openvid1m_dual_index.json`).
  2. `--shard-id <0..19> --num-shards 20 --index-path <path> --ref4-dir <dir> --out-dir <dir>`
     Takes ONLY its assigned zip archives (`zip_idx % num_shards == shard_id`, ~9 zips/shard),
     reads each remote ZIP64 Central Directory via HTTP Range (`CurlRangeFile` with HTTP 429
     exponential backoff), intersects archive entries against the dual target lookup table,
     extracts ONLY matching MP4s, runs Full 4-Referee VAR v2 live, deletes raw MP4/WAV/TSV per
     clip, and writes JVF8 outputs 100% compatible with `kaggle_merge_extra_train_master.py`.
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
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

UA = "Mozilla/5.0 (compatible; Google-Agent; +https://developers.google.com/crawling/docs/crawlers-fetchers/google-agent)"
HF_API_URL = "https://huggingface.co/api/datasets/nkp37/OpenVid-1M"
HF_BASE = "https://huggingface.co/datasets/nkp37/OpenVid-1M/resolve/main"
OPENVID_CSVS: tuple[tuple[str, str], ...] = (
    ("openvid1m", f"{HF_BASE}/data/train/OpenVid-1M.csv"),
    ("openvidhd", f"{HF_BASE}/data/train/OpenVidHD.csv"),
)
AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_openvid1m_dual_pos_hn_binary_gate"

# Non-live-action / crowd / non-standing exclusions shared by both Pos and HN
COMMON_EXCLUDE_RE = re.compile(
    r"\b("
    r"cartoon|animated|animation|anime|3d\s+render|video\s+game|cgi|illustration|"
    r"spectators|crowd|audience|close[\s-]up\s+of\s+(his|her|a)\s+face|sitting|lying\s+down|sleeping"
    r")\b",
    re.IGNORECASE,
)

# Batch B (GOLD_POSITIVE): real jump rope / skipping rope
POS_JUMP_ROPE_RE = re.compile(
    r"\b(jump\s*rop\w*|skipping\s*rope|rope\s*skip\w*|jumping\s+rope|jump\s+roping|double\s+under|boxer\s+skip)\b",
    re.IGNORECASE,
)

# Extra exclusions for Batch A2 (GOLD_HARD_NEGATIVE): reject any rope or multi-boxer ring match
HN_EXTRA_EXCLUDE_RE = re.compile(
    r"\b("
    r"jump\s*rop\w*|skipping\s*rope|rope\s*skip\w*|jumping\s+rope|skipping|"
    r"boxing\s+ring|in\s+a\s+ring|boxing\s+match|referee|"
    r"two\s+men|two\s+women|two\s+boxers|two\s+fighters|sparring\s+partner|fighting\s+each\s+other|"
    r"group\s+of|several\s+people|multiple\s+people|class\s+of"
    r")\b",
    re.IGNORECASE,
)

HN_ARCHETYPE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("ov1m_hn_shadow_boxing", re.compile(r"\b(shadow\s*box\w*|boxing\s+footwork|boxing\s+stance|throwing\s+punches|practicing\s+punches)\b", re.IGNORECASE)),
    ("ov1m_hn_jumping_jacks", re.compile(r"\b(jumping\s+jacks?|star\s+jumps?|high\s+knees?|burpees?|squat\s+jumps?)\b", re.IGNORECASE)),
    ("ov1m_hn_punching_bag", re.compile(r"\b(punching\s+bag|heavy\s+bag|speed\s+bag|boxing\s+bag)\b", re.IGNORECASE)),
    ("ov1m_hn_boxing_train", re.compile(r"\b(boxing\s+(training|workout|exercise|gloves|drill)|boxer\s+(training|warming|practicing|punching))\b", re.IGNORECASE)),
    ("ov1m_hn_kickboxing", re.compile(r"\b(kickbox\w*|muay\s+thai|martial\s+arts?\s+(training|practice|kicks?)|taekwondo|karate\s+(training|practice))\b", re.IGNORECASE)),
    ("ov1m_hn_cardio_bounce", re.compile(r"\b(aerobics?|cardio\s+workout|hiit\s+workout|jogging\s+in\s+place|running\s+in\s+place|footwork\s+drill|agility\s+drill|zumba|dance\s+workout)\b", re.IGNORECASE)),
]

SINGLE_PERSON_HINT_RE = re.compile(
    r"\b(a\s+man|a\s+woman|a\s+person|a\s+boxer|an\s+athlete|a\s+young\s+man|a\s+young\s+woman|a\s+fitness)\b",
    re.IGNORECASE,
)


def classify_dual_caption(caption: str) -> tuple[str, str] | None:
    """Return `(mode, source_tag)` where mode is `'pos'` or `'hn'`, else None."""
    text = str(caption or "").strip()
    if not text or COMMON_EXCLUDE_RE.search(text):
        return None
    if POS_JUMP_ROPE_RE.search(text):
        return ("pos", "ov1m_pos_jump_rope")
    if HN_EXTRA_EXCLUDE_RE.search(text):
        return None
    for tag, pat in HN_ARCHETYPE_PATTERNS:
        if pat.search(text):
            return ("hn", tag)
    return None


def make_dual_clip_stem(mode: str, source_tag: str, video_filename: str) -> str:
    """Deterministic ASCII clip stem for OpenVid-1M dual Pos/HN clips."""
    raw_key = f"openvid1m_dual/{mode}/{source_tag}/{video_filename}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
    prefix = "pos" if mode == "pos" else "hn"
    clean_tag = re.sub(r"[^A-Za-z0-9_]+", "_", str(source_tag)).strip("_")[:22] or "ov1m"
    clean_vid = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(str(video_filename)).stem).strip("_")[:14] or "clip"
    return f"{prefix}_{clean_tag}_{clean_vid}_{digest}"


def fetch_unsplit_openvid_zips() -> list[str]:
    """Query HuggingFace API live for all unsplit OpenVid-1M + OpenVidHD `.zip` paths."""
    req = urllib.request.Request(HF_API_URL, headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as resp:
        payload = json.loads(resp.read().decode("utf-8", errors="replace"))
    zips = sorted(
        s["rfilename"]
        for s in payload.get("siblings", [])
        if isinstance(s, dict)
        and str(s.get("rfilename") or "").endswith(".zip")
        and (
            str(s["rfilename"]).startswith("OpenVid_part")
            or str(s["rfilename"]).startswith("OpenVidHD/OpenVidHD_part_")
        )
    )
    return zips


def build_dual_target_map_from_csvs(
    csv_paths: list[Path],
    min_seconds: float = 4.0,
    min_fps: float = 20.0,
) -> dict[str, dict[str, Any]]:
    """Scan OpenVid CSVs into `{basename.mp4: {mode, source_tag, priority, camera_motion}}`."""
    targets: dict[str, dict[str, Any]] = {}
    for csv_path in csv_paths:
        if not csv_path.is_file():
            continue
        with open(csv_path, "r", encoding="utf-8", errors="replace", newline="") as fh:
            reader = csv.DictReader(fh)
            for row in reader:
                vid = Path(str(row.get("video") or "").strip()).name
                if not vid or not vid.endswith(".mp4") or vid in targets:
                    continue
                try:
                    sec = float(row.get("seconds") or 0.0)
                    fps = float(row.get("fps") or 0.0)
                except ValueError:
                    continue
                if sec < min_seconds or fps < min_fps:
                    continue
                caption = str(row.get("caption") or "").strip()
                res = classify_dual_caption(caption)
                if res is None:
                    continue
                mode, tag = res
                cam = str(row.get("camera motion") or "").strip().lower()
                is_static = 1 if ("static" in cam or "fixed" in cam) else 0
                is_single = 1 if SINGLE_PERSON_HINT_RE.search(caption) else 0
                targets[vid] = {
                    "mode": mode,
                    "source_tag": tag,
                    "priority": int(is_static * 2 + is_single),
                    "camera_motion": cam,
                }
    return targets


def curl_download_file(url: str, dst: Path, timeout_s: int = 420) -> None:
    """Download a public file cleanly using `curl -fsSL` with retry."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    subprocess.check_call(
        ["curl", "-fsSL", "--retry", "4", "--retry-delay", "3", "-A", UA, "-o", str(dst), url],
        timeout=timeout_s,
    )


class CurlRangeFile(io.RawIOBase):
    """Seekable HTTP Range file-like object backed by `curl` with HTTP 429 exponential backoff."""

    def __init__(self, url: str, timeout_s: int = 60, max_retries: int = 5):
        self.url = url
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.pos = 0
        out = self._run_curl(["-fsSLI", "-A", UA, url], text=True)
        size = None
        for line in out.splitlines():
            if line.lower().startswith("content-length:"):
                size = int(line.split(":", 1)[1].strip())
        if not size or size <= 0:
            raise RuntimeError(f"Could not determine Content-Length for {url}")
        self.size = size

    def _run_curl(self, args: list[str], text: bool = False) -> Any:
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            try:
                return subprocess.check_output(["curl", *args], text=text, timeout=self.timeout_s, stderr=subprocess.PIPE)
            except subprocess.CalledProcessError as exc:
                last_exc = exc
                err_txt = (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else str(exc.stderr or ""))
                # Exponential backoff on 429 / 5xx / transient network errors
                wait_s = (5.0 if "429" in err_txt else 2.0) * (2 ** attempt)
                if attempt + 1 < self.max_retries:
                    time.sleep(min(wait_s, 45.0))
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
        assert last_exc is not None
        raise last_exc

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
        data = self._run_curl(["-fsSL", "-A", UA, "-r", f"{self.pos}-{end}", self.url], text=False)
        self.pos += len(data)
        return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GHA 20-Job 4-Ref VAR v2 OpenVid-1M Dual Pos+HN Harvester")
    parser.add_argument("--build-index-only", action="store_true")
    parser.add_argument("--index-out", type=Path, default=Path("/tmp/openvid1m_dual_index.json"))
    parser.add_argument("--index-path", type=Path, default=Path("/tmp/openvid1m_dual_index.json"))
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--max-clips-per-shard", type=int, default=120)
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
        zips = fetch_unsplit_openvid_zips()
        assert zips, "No unsplit OpenVid zip archives discovered from HuggingFace API"
        meta_dir = Path("/tmp/openvid1m_meta")
        meta_dir.mkdir(parents=True, exist_ok=True)
        csv_paths: list[Path] = []
        for label, url in OPENVID_CSVS:
            dst = meta_dir / f"{label}.csv"
            print(f"[{time.time() - t0:5.1f}s] Downloading {label}.csv (CC BY 4.0)...", flush=True)
            curl_download_file(url, dst, timeout_s=420)
            csv_paths.append(dst)

        targets = build_dual_target_map_from_csvs(csv_paths)
        if not targets:
            print("FATAL: OpenVid-1M dual index returned 0 matching clips.", flush=True)
            return 1

        by_tag: dict[str, int] = {}
        n_pos = 0
        n_hn = 0
        for spec in targets.values():
            t = str(spec["source_tag"])
            by_tag[t] = by_tag.get(t, 0) + 1
            if spec["mode"] == "pos":
                n_pos += 1
            else:
                n_hn += 1

        args.index_out.parent.mkdir(parents=True, exist_ok=True)
        args.index_out.write_text(
            json.dumps({"zips": zips, "targets": targets}, separators=(",", ":")),
            encoding="utf-8",
        )
        print(
            f"[{time.time() - t0:5.1f}s] Built OpenVid-1M Dual Index: {len(zips)} unsplit zips | "
            f"total_targets={len(targets)} (pos={n_pos}, hn={n_hn}) | by_tag={by_tag}",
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

    # Anti-429 stagger so concurrent runners never burst huggingface.co at the exact same second
    stagger_s = (args.shard_id % 6) * 2.5
    if stagger_s > 0:
        time.sleep(stagger_s)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(f"/tmp/jvx_gha_ov1m_dual_s{args.shard_id}")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    payload = json.loads(args.index_path.read_text(encoding="utf-8"))
    all_zips: list[str] = list(payload.get("zips") or [])
    target_map: dict[str, dict[str, Any]] = dict(payload.get("targets") or {})
    shard_zips = hn_shard.select_shard_items(all_zips, args.shard_id, args.num_shards)
    print(
        f"[{time.time() - t0:5.1f}s] OpenVid-1M Dual Shard {args.shard_id}/{args.num_shards}: "
        f"{len(shard_zips)} of {len(all_zips)} zips | target_pool={len(target_map)}",
        flush=True,
    )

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

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    clip_meta_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats_by_tag: dict[str, dict[str, int]] = {}
    zips_ok = 0
    zips_err = 0
    processed = 0
    seen_vids_shard: set[str] = set()

    for z_idx, rel_zip in enumerate(shard_zips, start=1):
        if processed >= args.max_clips_per_shard:
            break
        zip_url = f"{HF_BASE}/{rel_zip}"
        try:
            rf = CurlRangeFile(zip_url, timeout_s=60, max_retries=5)
            zf = zipfile.ZipFile(rf, "r")
            zips_ok += 1
            matches: list[tuple[int, str, str, dict[str, Any]]] = []
            for nm in zf.namelist():
                if not nm.endswith(".mp4"):
                    continue
                bn = Path(nm).name
                if bn in seen_vids_shard:
                    continue
                spec = target_map.get(bn)
                if spec is not None:
                    # Prioritize Batch-B jump rope + static-camera HN clips
                    pri = (10 if spec["mode"] == "pos" else 0) + int(spec.get("priority", 0))
                    matches.append((pri, bn, nm, spec))
            matches.sort(key=lambda item: item[0], reverse=True)
        except Exception as exc:
            zips_err += 1
            msg = f"{rel_zip}: {type(exc).__name__}: {str(exc)[:140]}"
            if len(sample_errors) < 8:
                sample_errors.append(msg)
            print(f"[{time.time() - t0:6.1f}s] ERR opening {msg}", flush=True)
            continue

        try:
            for _pri, vid, member, spec in matches:
                if processed >= args.max_clips_per_shard:
                    break
                seen_vids_shard.add(vid)
                mode = str(spec["mode"])
                tag = str(spec["source_tag"])
                st = stats_by_tag.setdefault(tag, {"gold_pos": 0, "gold_hn": 0, "quarantined": 0, "bad": 0, "err": 0})
                name = make_dual_clip_stem(mode, tag, vid)
                if name.lower() in forbidden_stems:
                    continue

                processed += 1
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

                    if mode == "pos":
                        passed, gate_reason = pos_shard.evaluate_gold_positive_binary_gate(
                            var_dec, phys, min_jumps=3, max_cadence_cv=0.40
                        )
                    else:
                        passed, gate_reason = hn_shard.evaluate_hard_negative_binary_gate(
                            var_dec, var23, dinoraft_prob, ref4_rope_max=0.50
                        )

                    audit = {
                        "openvid_video": vid,
                        "zip_source": rel_zip,
                        "mode": mode,
                        "camera_motion": spec.get("camera_motion", ""),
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
                        quarantine_rows.append({"name": name, "source_tag": tag, "reason": gate_reason, **audit})
                        continue

                    if mode == "pos":
                        gt_jumps = int(phys["est_jumps"])
                        t_arr = phys["target_probs"].astype(np.float32)
                        tier = "GOLD_POSITIVE"
                        st["gold_pos"] += 1
                    else:
                        gt_jumps = 0
                        t_arr = np.zeros(len(ts), dtype=np.float32)
                        tier = "GOLD_HARD_NEGATIVE"
                        st["gold_hn"] += 1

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
                            "tier": tier,
                            "source_tag": tag,
                            "gt_jumps": gt_jumps,
                            "n_frames": int(len(ts)),
                            "var_audit": audit,
                        }
                    )
                except Exception as exc:
                    st["err"] += 1
                    if len(sample_errors) < 8:
                        msg = f"{vid}: {type(exc).__name__}: {str(exc)[:140]}"
                        sample_errors.append(msg)
                        print(f"[{time.time() - t0:6.1f}s] ERR: {msg}", flush=True)
                finally:
                    shutil.rmtree(clip_tmp, ignore_errors=True)
                    if processed % 5 == 0:
                        gc.collect()

                if processed % 10 == 0:
                    print(
                        f"[{time.time() - t0:6.1f}s] Shard {args.shard_id} zip {z_idx}/{len(shard_zips)} "
                        f"proc={processed} | stats={stats_by_tag}",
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
        "zips_ok": zips_ok,
        "zips_err": zips_err,
        "processed_candidates": processed,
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
    print(f"[{time.time() - t0:6.1f}s] GHA OPENVID1M DUAL SHARD {args.shard_id} DONE: {json.dumps(summary_log)}", flush=True)

    if zips_ok == 0 and len(shard_zips) > 0:
        print(f"FATAL: All {len(shard_zips)} remote zip archives failed in shard {args.shard_id}.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
