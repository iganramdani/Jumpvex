#!/usr/bin/env python3
"""
GitHub Actions 20-Job CPU Swarm (80 vCPU) Multi-Source Positive Harvester
(100% Full 4-Referee AI Global VAR v2 SOP, 0% Silver Tier).

Sources harvested in parallel across 20 shards:
  1. Kinetics-600 `skipping rope` (AWS S3 `train` + `val` tarballs, CC BY 4.0)
  2. RepCount / RepCount-pose `jump_rope` (Google Drive archive staged once via `--stage-repcount-only`)

Modes:
  1. `--stage-repcount-only --repcount-dir <dir>`
     Downloads the RepCount-pose archive ONCE from Google Drive (`gdown`),
     extracts ONLY jump-rope/skipping videos (strictly excluding `jump_jacks` / other actions)
     and their exact per-repetition frame annotations into `repcount_jumprope_index.json`.
  2. `--shard-id <0..19> --num-shards 20 --ref4-dir <dir> --out-dir <dir> [--repcount-dir <dir>]`
     Streams Kinetics-600 `train` + `val` `skipping rope.tar.gz` from AWS S3,
     extracts ONLY this shard's assigned slice (`idx % num_shards == shard_id`),
     combines with this shard's assigned RepCount jump-rope clips,
     runs Full 4-Referee AI Global VAR v2 live (Pose + Eyes w/ +TC2 + Ears + DINOv2+RAFT 5-Fold),
     applies strict Binary Quality Gate (GOLD_POSITIVE IN vs QUARANTINE OUT, 0% Silver),
     deletes raw MP4/WAV/TSV per clip, and writes JVF8 outputs compatible with
     `kaggle_merge_extra_train_master.py`.
"""

from __future__ import annotations

import argparse
import csv
import gc
import hashlib
import json
import math
import os
import re
import shutil
import sys
import tarfile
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

# Heavy CV/ML modules are imported lazily inside main() so --stage-repcount-only runs without PyTorch/CV2.

AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_multipos_v2_binary_gate"

K600_SKIPPING_URLS: tuple[tuple[str, str], ...] = (
    ("k600_train", "https://s3.amazonaws.com/kinetics/600/train/skipping%20rope.tar.gz"),
    ("k600_val", "https://s3.amazonaws.com/kinetics/600/val/skipping%20rope.tar.gz"),
)

REPCOUNT_GDRIVE_FILE_ID = "1k9LLzOsJVh6ACXSX8iKbGNxTY9-L6X_x"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}


def is_repcount_jumprope_action(action_name: str) -> bool:
    """Strictly match jump-rope / skipping classes while rejecting jumping_jacks and other exercises."""
    norm = re.sub(r"[^a-z0-9]+", "_", str(action_name or "").strip().lower()).strip("_")
    if not norm:
        return False
    if "jack" in norm:
        return False
    return norm in {
        "jump_rope",
        "jumprope",
        "jump_ropes",
        "skipping",
        "skipping_rope",
        "skip_rope",
        "rope_skipping",
    } or ("jump" in norm and "rope" in norm) or ("skip" in norm and "rope" in norm)


def parse_repcount_csv_row_frames(row: dict[str, Any]) -> list[float]:
    """
    Parse RepCount CSV annotation row (`L1, L2, ...` start/end frame indices) into
    sorted midpoint frame indices for each repetition.
    """
    raw_frames: list[float] = []
    # RepCount CSVs store alternating start/end frames in columns `L1, L2, ...` or trailing numeric columns.
    indexed_cols: list[tuple[int, Any]] = []
    for k, v in row.items():
        if k is None:
            continue
        ks = str(k).strip()
        m = re.fullmatch(r"[LlRr](\d+)", ks)
        if m:
            indexed_cols.append((int(m.group(1)), v))
    indexed_cols.sort(key=lambda x: x[0])

    for _, val in indexed_cols:
        if val is None:
            continue
        s = str(val).strip()
        if not s:
            continue
        try:
            fv = float(s)
        except Exception:
            continue
        if math.isfinite(fv) and fv >= 0.0:
            raw_frames.append(fv)

    if len(raw_frames) < 2:
        return []
    midpoints: list[float] = []
    for i in range(0, len(raw_frames) - 1, 2):
        lo, hi = raw_frames[i], raw_frames[i + 1]
        if hi >= lo:
            midpoints.append(0.5 * (lo + hi))
    midpoints.sort()
    return midpoints


def extract_youtube_id_from_kinetics_name(filename: str) -> str | None:
    """Extract canonical 11-char YouTube ID from Kinetics clip names like `abc12345678_000010_000020.mp4`."""
    stem = Path(filename).stem
    m = re.match(r"^([A-Za-z0-9_-]{11})_\d{6}_\d{6}$", stem)
    return m.group(1) if m else None


def make_multipos_clip_stem(source_tag: str, rel_name: str) -> str:
    """Deterministic ASCII clip stem for Kinetics-600 and RepCount positive clips."""
    digest = hashlib.sha1(f"{source_tag}/{rel_name}".encode("utf-8")).hexdigest()[:10]
    yt_id = extract_youtube_id_from_kinetics_name(rel_name)
    if yt_id:
        return f"pos_{source_tag}_{yt_id}_{digest}"
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(rel_name).stem).strip("_")[:24] or "clip"
    return f"pos_{source_tag}_{clean}_{digest}"


def extract_shard_videos_from_tar_gz(
    tar_path: Path,
    split_tag: str,
    shard_id: int,
    num_shards: int,
    dest_dir: Path,
) -> list[dict[str, Any]]:
    """
    Deterministically list all video members inside a Kinetics `.tar.gz`,
    select `idx % num_shards == shard_id`, and extract ONLY those clips to `dest_dir`.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[dict[str, Any]] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        members = [
            m
            for m in tf.getmembers()
            if m.isfile() and Path(m.name).suffix.lower() in VIDEO_EXTS and not Path(m.name).name.startswith("._")
        ]
        members.sort(key=lambda m: m.name)
        for idx, m in enumerate(members):
            if idx % num_shards != shard_id:
                continue
            base = Path(m.name).name
            out_p = dest_dir / f"{split_tag}_{idx:04d}_{base}"
            src_f = tf.extractfile(m)
            if src_f is None:
                continue
            with src_f, open(out_p, "wb") as dst:
                shutil.copyfileobj(src_f, dst)
            tasks.append(
                {
                    "source_tag": "k600_skipping_pos",
                    "split": split_tag,
                    "orig_name": base,
                    "video_path": out_p,
                    "rep_mid_frames": [],
                }
            )
    return tasks


def download_url_with_retries(url: str, dst: Path, retries: int = 3, timeout: int = 180) -> Path:
    """Download a public HTTP/S3 file with simple retry backoff."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Jumpvex-GHA-Swarm/2.0"})
            with urllib.request.urlopen(req, timeout=timeout) as resp, open(dst, "wb") as fh:
                shutil.copyfileobj(resp, fh)
            if dst.is_file() and dst.stat().st_size > 10_000:
                return dst
            raise RuntimeError(f"Downloaded file unexpectedly small: {dst}")
        except Exception as exc:
            last_err = exc
            time.sleep(2.0 * attempt)
    raise RuntimeError(f"Failed downloading {url} after {retries} attempts: {last_err}")


def stage_repcount_jumprope_only(
    out_dir: Path,
    gdrive_file_id: str = REPCOUNT_GDRIVE_FILE_ID,
) -> Path:
    """
    Download RepCount-pose archive once from Google Drive and extract ONLY jump_rope videos
    plus their per-repetition frame annotations into `out_dir/repcount_jumprope_index.json`.
    """
    import gdown

    out_dir.mkdir(parents=True, exist_ok=True)
    work_dir = out_dir / "_repcount_dl"
    work_dir.mkdir(parents=True, exist_ok=True)
    archive_path = work_dir / "repcount_pose_archive"

    downloaded = gdown.download(f"https://drive.google.com/uc?id={gdrive_file_id}", str(archive_path), quiet=False)
    if not downloaded or not Path(downloaded).is_file():
        raise RuntimeError(f"gdown failed to download RepCount archive id={gdrive_file_id}")
    arc = Path(downloaded)

    extract_dir = work_dir / "extracted"
    extract_dir.mkdir(parents=True, exist_ok=True)
    if zipfile.is_zipfile(arc):
        with zipfile.ZipFile(arc, "r") as zf:
            zf.extractall(extract_dir)
    elif tarfile.is_tarfile(arc):
        with tarfile.open(arc, "r:*") as tf:
            tf.extractall(extract_dir)
    else:
        raise RuntimeError(f"Unsupported RepCount archive format: {arc}")

    # Collect jump-rope annotations from all CSV files inside the archive
    jr_meta_by_name: dict[str, dict[str, Any]] = {}
    for csv_p in sorted(extract_dir.rglob("*.csv")):
        try:
            with open(csv_p, "r", encoding="utf-8", errors="replace", newline="") as fh:
                reader = csv.DictReader(fh)
                for row in reader:
                    action = (
                        row.get("type")
                        or row.get("action")
                        or row.get("class")
                        or row.get("label")
                        or ""
                    )
                    if not is_repcount_jumprope_action(str(action)):
                        continue
                    vname = (
                        row.get("name")
                        or row.get("video_name")
                        or row.get("filename")
                        or ""
                    )
                    vbase = Path(str(vname).strip()).name
                    if not vbase:
                        continue
                    mid_frames = parse_repcount_csv_row_frames(row)
                    prev = jr_meta_by_name.get(vbase)
                    if prev is None or len(mid_frames) > len(prev.get("rep_mid_frames", [])):
                        jr_meta_by_name[vbase] = {
                            "orig_name": vbase,
                            "action": str(action).strip(),
                            "rep_mid_frames": mid_frames,
                        }
        except Exception:
            continue

    # Match actual video files on disk
    vid_by_name: dict[str, Path] = {}
    for vp in sorted(extract_dir.rglob("*")):
        if vp.is_file() and vp.suffix.lower() in VIDEO_EXTS and not vp.name.startswith("._"):
            vid_by_name[vp.name] = vp
            vid_by_name[vp.stem] = vp

    videos_out = out_dir / "videos"
    videos_out.mkdir(parents=True, exist_ok=True)
    staged_entries: list[dict[str, Any]] = []
    seen_files: set[str] = set()

    for vbase, meta in sorted(jr_meta_by_name.items()):
        src_vp = vid_by_name.get(vbase) or vid_by_name.get(Path(vbase).stem)
        if src_vp is None or src_vp.name in seen_files:
            continue
        seen_files.add(src_vp.name)
        dst_vp = videos_out / src_vp.name
        shutil.copy2(src_vp, dst_vp)
        staged_entries.append(
            {
                "orig_name": src_vp.name,
                "rel_video_path": f"videos/{src_vp.name}",
                "action": meta["action"],
                "rep_mid_frames": meta["rep_mid_frames"],
            }
        )

    index_path = out_dir / "repcount_jumprope_index.json"
    index_path.write_text(
        json.dumps(
            {
                "source": "repcount_pose_gdrive",
                "gdrive_file_id": gdrive_file_id,
                "total_jumprope_videos": len(staged_entries),
                "clips": staged_entries,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    shutil.rmtree(work_dir, ignore_errors=True)
    return index_path


def evaluate_multipos_binary_gate(
    var_dec: Any,
    dinoraft_prob: float | None,
    phys: dict[str, Any],
    gt_jump_count: int = 0,
    min_jumps: int = 3,
) -> tuple[bool, str]:
    """
    Strict Full 4-Referee Binary Quality Gate for Multi-Source Positives (0% Silver Tier):
      - Ref4 DINOv2+RAFT must be present and finite.
      - 4-Referee Panel v2 verdict must be `GOLD_POSITIVE`.
      - Verified jumps (human RepCount timestamps if available, else physics consensus) >= min_jumps.
    """
    if dinoraft_prob is None or not math.isfinite(float(dinoraft_prob)):
        return False, "REF4_DINORAFT_MISSING"
    if var_dec.verdict != "GOLD_POSITIVE":
        return False, f"VAR_{var_dec.verdict}:{var_dec.reason}(p={var_dec.var_prob:.3f})"
    if gt_jump_count >= min_jumps:
        return True, "GOLD_POSITIVE_4REF_REPCOUNT_GT_VERIFIED"
    if (
        int(phys.get("est_jumps", 0)) < min_jumps
        or not bool(phys.get("count_consistent", False))
        or float(phys.get("cadence_cv", 1.0)) > 0.40
    ):
        return (
            False,
            f"PHYSICS_UNVERIFIED(n={phys.get('est_jumps', 0)},hip={phys.get('hip_jumps', 0)},cv={phys.get('cadence_cv', 1.0):.2f})",
        )
    return True, "GOLD_POSITIVE_4REF_K600_VERIFIED"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GHA 20-Job CPU Swarm Multi-Source 4-Referee VAR v2 Positive Harvester")
    parser.add_argument("--stage-repcount-only", action="store_true")
    parser.add_argument("--repcount-dir", type=Path, default=Path("/tmp/repcount_stage"))
    parser.add_argument("--shard-id", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--ref4-dir", type=Path, default=Path("/tmp/ref4_weights"))
    parser.add_argument("--out-dir", type=Path, default=Path("/tmp/swarm_out"))
    parser.add_argument("--max-duration-s", type=float, default=60.0)
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--min-valid-ratio", type=float, default=0.50)
    parser.add_argument("--raft-updates", type=int, default=6)
    parser.add_argument("--skip-k600", action="store_true")
    args = parser.parse_args(argv)

    t0 = time.time()
    if args.stage_repcount_only:
        idx_p = stage_repcount_jumprope_only(args.repcount_dir)
        meta = json.loads(idx_p.read_text(encoding="utf-8"))
        print(
            f"[{time.time() - t0:5.1f}s] Staged RepCount jump-rope only: "
            f"{meta['total_jumprope_videos']} videos -> {idx_p}",
            flush=True,
        )
        return 0

    import cv2
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import colab_harvest_extra_v2_hn as base_h
    import extract_poses as ep
    import gha_harvest_jumpscore_4ref_shard as js_mod
    import jgt_v13_var_4referee_panel as var4_mod
    import kaggle_harvest_extra_v2_hn_shard as hn_shard
    import kaggle_harvest_gold_pos_var_shard as pos_shard

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(f"/tmp/jvx_gha_mpos_s{args.shard_id}")
    tmp_root.mkdir(parents=True, exist_ok=True)

    ref2_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee2_v2.onnx"
    ref3_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee3.onnx"
    assert ref2_onnx.is_file(), f"Missing Ref2 ONNX: {ref2_onnx}"
    assert ref3_onnx.is_file(), f"Missing Ref3 ONNX: {ref3_onnx}"
    assert shutil.which("ffmpeg"), "Missing ffmpeg binary on PATH"

    mp_model = base_h.ensure_pose_model(tmp_root / "pose_landmarker_heavy.task")
    ref4_ckpts = pos_shard.load_ref4_ensemble(args.ref4_dir, tmp_root)
    assert ref4_ckpts, f"Missing Ref4 5-Fold checkpoints under {args.ref4_dir}"
    raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval()
    dino_model = torch.hub.load(
        "facebookresearch/dinov2", "dinov2_vits14", verbose=False, trust_repo=True, skip_validation=True
    ).eval()

    shard_tasks: list[dict[str, Any]] = []

    # Source 1: Kinetics-600 train + val `skipping rope.tar.gz` directly from AWS S3
    if not args.skip_k600:
        k600_stage = tmp_root / "k600_mp4"
        for split_tag, url in K600_SKIPPING_URLS:
            tar_p = tmp_root / f"{split_tag}_skipping_rope.tar.gz"
            try:
                download_url_with_retries(url, tar_p)
                extracted = extract_shard_videos_from_tar_gz(
                    tar_p, split_tag, args.shard_id, args.num_shards, k600_stage
                )
                shard_tasks.extend(extracted)
                print(
                    f"[{time.time() - t0:5.1f}s] Staged {len(extracted)} clips from {split_tag} S3 tarball",
                    flush=True,
                )
            except Exception as exc:
                print(f"[{time.time() - t0:5.1f}s] WARN: Failed {split_tag} ({exc})", flush=True)
            finally:
                tar_p.unlink(missing_ok=True)

    # Source 2: RepCount jump_rope staged artifact (optional, fault-tolerant)
    rc_idx_path = args.repcount_dir / "repcount_jumprope_index.json"
    if rc_idx_path.is_file():
        rc_meta = json.loads(rc_idx_path.read_text(encoding="utf-8"))
        rc_clips = sorted(rc_meta.get("clips", []), key=lambda c: str(c.get("orig_name", "")))
        rc_slice = hn_shard.select_shard_items(rc_clips, args.shard_id, args.num_shards)
        for item in rc_slice:
            vp = args.repcount_dir / str(item["rel_video_path"])
            if vp.is_file():
                shard_tasks.append(
                    {
                        "source_tag": "repcount_jumprope_pos",
                        "split": "repcount",
                        "orig_name": str(item["orig_name"]),
                        "video_path": vp,
                        "rep_mid_frames": list(item.get("rep_mid_frames", [])),
                    }
                )
        print(
            f"[{time.time() - t0:5.1f}s] Staged {len(rc_slice)}/{len(rc_clips)} RepCount jump_rope clips",
            flush=True,
        )

    assert shard_tasks, f"No candidate videos staged for shard {args.shard_id}"

    forbidden_stems = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)
    print(
        f"[{time.time() - t0:6.1f}s] GHA Multi-Pos Shard {args.shard_id}/{args.num_shards} "
        f"(FULL 4-Referee VAR v2 LIVE): {len(shard_tasks)} videos | ref4_folds={len(ref4_ckpts)}",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    quarantine_rows: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats_by_tag: dict[str, dict[str, int]] = {}
    total_err = 0

    for idx, task in enumerate(shard_tasks, start=1):
        tag = str(task["source_tag"])
        orig_name = str(task["orig_name"])
        local_mp4 = Path(task["video_path"])
        rep_mid_frames = list(task.get("rep_mid_frames", []))
        st = stats_by_tag.setdefault(tag, {"gold_pos": 0, "quarantined": 0, "bad": 0, "err": 0})

        name = make_multipos_clip_stem(tag, orig_name)
        yt_id = extract_youtube_id_from_kinetics_name(orig_name)
        if name.lower() in forbidden_stems or (yt_id and yt_id.lower() in forbidden_stems):
            continue

        clip_tmp = tmp_root / f"c_{idx:04d}"
        clip_tmp.mkdir(parents=True, exist_ok=True)
        try:
            # Read native FPS for RepCount frame-to-second conversion
            native_fps = 30.0
            if rep_mid_frames:
                cap = cv2.VideoCapture(str(local_mp4))
                fps_val = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
                cap.release()
                if math.isfinite(fps_val) and 5.0 <= fps_val <= 120.0:
                    native_fps = fps_val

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
            max_t_s = max(0.0, float(ts[-1]) / 1000.0 + 0.15)
            gt_ts = [float(f) / native_fps for f in rep_mid_frames if 0.0 <= float(f) / native_fps <= max_t_s]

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

            passed, gate_reason = evaluate_multipos_binary_gate(
                var_dec, dinoraft_prob, phys, gt_jump_count=len(gt_ts)
            )
            audit = {
                "var_prob": var_dec.var_prob,
                "verdict": var_dec.verdict,
                "var_reason": var_dec.reason,
                "gate_reason": gate_reason,
                "active_referees": var_dec.active_referees,
                "pose_prob": phys["pose_prob"],
                "phys_est_jumps": phys["est_jumps"],
                "gt_jumps_timestamps": len(gt_ts),
                "ref2_handle_prob": var23["ref2_handle_prob"],
                "ref2_topk_prob": var23.get("ref2_topk_prob"),
                "ref3_whip_prob": var23["ref3_whip_prob"],
                "ref4_dinoraft_prob": round(float(dinoraft_prob), 5) if dinoraft_prob is not None else None,
            }

            if not passed:
                st["quarantined"] += 1
                quarantine_rows.append(
                    {
                        "name": name,
                        "source_tag": tag,
                        "orig_file": orig_name,
                        "reason": gate_reason,
                        **audit,
                    }
                )
                continue

            if len(gt_ts) >= 3:
                target_probs = js_mod.build_timestamp_targets(ts, gt_ts, sigma_ms=75.0)
                gt_jumps_val = int(len(gt_ts))
            else:
                target_probs = phys["target_probs"]
                gt_jumps_val = int(phys["est_jumps"])

            records.append(
                {
                    "name": name,
                    "source_tag": tag,
                    "tier": "GOLD_POSITIVE",
                    "orig_file": orig_name,
                    "ts": ts.astype(np.int64),
                    "feats": feats.astype(np.float32),
                    "gt_jumps": gt_jumps_val,
                    "is_ijrc": 0,
                    "has_3d": 0,
                    "dur_s": round(dur_s, 2),
                    "var_audit": audit,
                }
            )
            targets_map[name] = target_probs
            st["gold_pos"] += 1
        except Exception as exc:
            st["err"] += 1
            total_err += 1
            if len(sample_errors) < 5:
                msg = f"{orig_name}: {type(exc).__name__}: {str(exc)[:140]}"
                sample_errors.append(msg)
                print(f"[{time.time() - t0:6.1f}s] ERR: {msg}", flush=True)
        finally:
            if local_mp4.is_file() and str(local_mp4).startswith(str(tmp_root)):
                local_mp4.unlink(missing_ok=True)
            shutil.rmtree(clip_tmp, ignore_errors=True)
            if idx % 5 == 0:
                gc.collect()

        if idx % 5 == 0 or idx == len(shard_tasks):
            print(
                f"[{time.time() - t0:6.1f}s] Shard {args.shard_id} progress {idx}/{len(shard_tasks)} | stats={stats_by_tag}",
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
        "stats_by_tag": stats_by_tag,
        "sample_errors": sample_errors,
    }
    mf_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[{time.time() - t0:6.1f}s] GHA MULTI-POS SHARD {args.shard_id} DONE: {json.dumps(summary)}", flush=True)

    if total_err >= len(shard_tasks) and len(shard_tasks) > 0:
        print(f"FATAL: All {len(shard_tasks)} clips failed in shard {args.shard_id}.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
