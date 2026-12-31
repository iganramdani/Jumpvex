#!/usr/bin/env python3
"""Canonical 4-Referee Cloud VAR Runner & Kaggle Dispatcher for Jumpvex.

Single centralized entrypoint supporting:
  --stage cpu             Stage 1 CPU worker (MediaPipe heavy @ max_side=640 + 1-pass 16kHz WAV
                          + real Ref 1/2/3 neural inference -> stage1_shard{i}.zip + summary JSON).
  --stage gpu             Stage 2 GPU worker (loads stage1_shard*.zip + mp4-root -> async prefetched
                          RAFT-Small + DINOv2-Small FP16 + 5-fold Ref 4 head + 4-Ref VAR Panel v2
                          -> var_results_shard{i}.jsonl + summary JSON).
  --stage all             End-to-end Stage 1 + Stage 2 on a single machine (Colab T4 / local GPU).
  --stage dispatch-kaggle Pure-Python stdlib Kaggle REST API orchestrator (push-cpu, push-gpu,
                          status, poll, download) reading MyDrive/kaggle.json or ~/.kaggle/kaggle.json.

Strict invariants:
  - 100% real 4 AI Referees (fail-fast weight verification, ZERO fallback heuristics).
  - Locked MediaPipe pose_landmarker_heavy.task (--mp-max-side 640).
  - Read-only on raw .mp4 inputs (never modifies or deletes source videos).
  - Faithful failure (exits non-zero if 0 clips processed or 100% failures).
"""

from __future__ import annotations

import argparse
import base64
from collections import deque
import concurrent.futures
import contextlib
import json
import math
import multiprocessing as mp
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import numpy as np


REPO_URL = "https://github.com/iganramdani/Jumpvex.git"
DEFAULT_WEIGHTS_DATASET = "iganramdani/jumpvex-4ref-models-v1"
DEFAULT_MP4_DATASET = "iganramdani/jumpvex-muse-ig-reels"
DEFAULT_REF5_DATASET = "iganramdani/jumpvex-ref5-vjepa21-v1"
DEFAULT_REF6_DATASET = "iganramdani/jumpvex-ref6-qwen38-27b-4bit-v1"
HARD_MAX_DUR_S = 300.0
DEFAULT_MP_MAX_SIDE = 1280
REF2_ONNX_BATCH_SIZE = 32
STAGE2_PREFETCH_DEPTH = 3
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)

EXPECTED_CORE_WEIGHTS = {
    "jgt_v13_full1656_checkpoints.pt": 18078711,
    "jgt_referee2_wrist_handle_v3_fp32.onnx": 20522788,
    "jgt_referee3_audio_whip_fp32.onnx": 254067,
}
EXPECTED_REF4_ZIP = ("jgt_v13_referee4_folds.zip", 2001773)
EXPECTED_REF4_FOLD_BYTES = 442025

LM_SPEC = [
    ("NOSE", 0),
    ("LEFT_SHOULDER", 11),
    ("RIGHT_SHOULDER", 12),
    ("LEFT_ELBOW", 13),
    ("RIGHT_ELBOW", 14),
    ("LEFT_WRIST", 15),
    ("RIGHT_WRIST", 16),
    ("LEFT_HIP", 23),
    ("RIGHT_HIP", 24),
    ("LEFT_KNEE", 25),
    ("RIGHT_KNEE", 26),
    ("LEFT_ANKLE", 27),
    ("RIGHT_ANKLE", 28),
    ("LEFT_HEEL", 29),
    ("RIGHT_HEEL", 30),
    ("LEFT_FOOT_INDEX", 31),
    ("RIGHT_FOOT_INDEX", 32),
]


def ensure_pose_model(model_path: Path) -> Path:
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_suffix(".task.tmp")
    urllib.request.urlretrieve(POSE_MODEL_URL, str(tmp))
    os.replace(tmp, model_path)
    return model_path


def _kebab_slug(title: str) -> str:
    """Exact Kaggle slug == kebab(newTitle) rule."""
    s = re.sub(r"[^a-zA-Z0-9]+", "-", title.strip().lower()).strip("-")
    return re.sub(r"-+", "-", s)


def resolve_input_dir(path_str: str, signature_files: tuple[str, ...] = ()) -> Path:
    """Resolve local or Kaggle /kaggle/input mount path robustly."""
    p = Path(path_str)
    if p.exists():
        return p
    kaggle_in = Path("/kaggle/input")
    if kaggle_in.is_dir():
        target_name = p.name.lower()
        candidates: list[Path] = []
        for root, dirs, files in os.walk(kaggle_in):
            rpath = Path(root)
            rel_depth = len(rpath.relative_to(kaggle_in).parts)
            if rel_depth > 4:
                dirs[:] = []
                continue
            if rpath.name.lower() == target_name:
                candidates.append(rpath)
            if signature_files and any(sf in files for sf in signature_files):
                return rpath
        if candidates:
            return candidates[0]
    raise FileNotFoundError(f"Directory not found: {path_str}")


def verify_referee_weights(weights_dir: Path) -> dict[str, Any]:
    """Fail-fast check that all 4 canonical real AI referee weights exist with exact byte sizes.

    Supports both Drive layout (jgt_v13_referee4_folds.zip) and Kaggle layout
    (unzipped jgt_v13_referee4_folds/fold_0_best.pt..fold_4_best.pt).
    """
    if not weights_dir.is_dir():
        raise FileNotFoundError(f"Weights directory not found: {weights_dir}")

    resolved: dict[str, Any] = {}
    for fname, expected_bytes in EXPECTED_CORE_WEIGHTS.items():
        fpath = weights_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing real AI referee weight: {fpath}")
        actual = fpath.stat().st_size
        if actual != expected_bytes:
            raise ValueError(
                f"Weight size mismatch for {fname}: got {actual} B, expected {expected_bytes} B"
            )
        resolved[fname] = fpath

    zip_name, zip_bytes = EXPECTED_REF4_ZIP
    zip_path = weights_dir / zip_name
    fold_dirs = [weights_dir / "jgt_v13_referee4_folds", weights_dir]

    if zip_path.is_file():
        actual = zip_path.stat().st_size
        if actual != zip_bytes:
            raise ValueError(
                f"Weight size mismatch for {zip_name}: got {actual} B, expected {zip_bytes} B"
            )
        resolved["ref4_source"] = "zip"
        resolved["ref4_path"] = zip_path
        return resolved

    for fdir in fold_dirs:
        if not fdir.is_dir():
            continue
        folds = [fdir / f"fold_{i}_best.pt" for i in range(5)]
        if all(f.is_file() for f in folds):
            for f in folds:
                actual = f.stat().st_size
                if actual != EXPECTED_REF4_FOLD_BYTES:
                    raise ValueError(
                        f"Ref 4 fold size mismatch for {f.name}: got {actual} B, expected {EXPECTED_REF4_FOLD_BYTES} B"
                    )
            resolved["ref4_source"] = "dir"
            resolved["ref4_path"] = fdir
            resolved["ref4_folds"] = folds
            return resolved

    raise FileNotFoundError(
        f"Missing Ref 4 weights in {weights_dir}: expected {zip_name} or jgt_v13_referee4_folds/fold_0..4_best.pt"
    )


def _infer_bucket_and_batch(mp4_path: Path, mp4_root: Path) -> tuple[str, str]:
    rel_parts = [pt.lower() for pt in mp4_path.relative_to(mp4_root).parts[:-1]]
    bucket = "unknown"
    for pt in reversed(rel_parts):
        if pt in ("pos", "positive", "gold_positive"):
            bucket = "pos"
            break
        if pt in ("neg", "negative", "hard_negative", "gold_hard_negative"):
            bucket = "neg"
            break
    batch = "root"
    for pt in rel_parts:
        if pt.startswith("ig_batch") or pt.startswith("batch"):
            batch = pt
            break
    return bucket, batch


def discover_clips(
    mp4_root: Path,
    n_pos: int | None = None,
    n_neg: int | None = None,
    limit: int | None = None,
    shard_idx: int = 0,
    num_shards: int = 1,
    batches: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Deterministically discover .mp4 clips under mp4_root with optional smoke sampling & sharding."""
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid shard spec: shard_idx={shard_idx}, num_shards={num_shards}")

    all_mp4 = sorted(mp4_root.rglob("*.mp4"), key=lambda p: str(p.relative_to(mp4_root)))
    if not all_mp4:
        raise FileNotFoundError(f"No .mp4 files found under {mp4_root}")

    batch_filter = {b.strip().lower() for b in batches} if batches else None
    records: list[dict[str, Any]] = []
    for p in all_mp4:
        bucket, batch = _infer_bucket_and_batch(p, mp4_root)
        if batch_filter is not None and batch.lower() not in batch_filter:
            continue
        records.append(
            {
                "bucket": bucket,
                "batch": batch,
                "stem": p.stem,
                "path": str(p),
                "rel_path": str(p.relative_to(mp4_root)),
            }
        )

    if not records:
        raise FileNotFoundError(f"No .mp4 files matched filters under {mp4_root}")

    if n_pos is not None or n_neg is not None:
        want_pos = max(0, int(n_pos or 0))
        want_neg = max(0, int(n_neg or 0))
        pos_pool = [r for r in records if r["bucket"] == "pos"]
        neg_pool = [r for r in records if r["bucket"] == "neg"]

        def _pick_diverse(pool: list[dict[str, Any]], k: int) -> list[dict[str, Any]]:
            picked: list[dict[str, Any]] = []
            seen_stems: set[str] = set()
            used_creators: set[str] = set()
            for r in pool:
                if len(picked) >= k:
                    break
                creator = r["stem"].split("__")[0].lower()
                if creator not in used_creators:
                    picked.append(r)
                    seen_stems.add(r["stem"])
                    used_creators.add(creator)
            for r in pool:
                if len(picked) >= k:
                    break
                if r["stem"] not in seen_stems:
                    picked.append(r)
                    seen_stems.add(r["stem"])
            return picked

        picked_all = _pick_diverse(pos_pool, want_pos) + _pick_diverse(neg_pool, want_neg)
        if not picked_all and (want_pos + want_neg) > 0:
            picked_all = records[: want_pos + want_neg]
        records = picked_all

    if limit is not None and limit > 0:
        records = records[:limit]

    if num_shards > 1:
        records = [r for i, r in enumerate(records) if (i % num_shards) == shard_idx]

    return records


@contextlib.contextmanager
def _suppress_native_stderr():
    """Redirect native C++ stderr (fd 2) to os.devnull and always restore fd 2 on exit."""
    saved_fd: int | None = None
    devnull_fd: int | None = None
    try:
        try:
            sys.stderr.flush()
        except Exception:
            pass
        try:
            saved_fd = os.dup(2)
            devnull_fd = os.open(os.devnull, os.O_WRONLY)
            os.dup2(devnull_fd, 2)
        except OSError:
            if devnull_fd is not None:
                try:
                    os.close(devnull_fd)
                except OSError:
                    pass
                devnull_fd = None
            if saved_fd is not None:
                try:
                    os.close(saved_fd)
                except OSError:
                    pass
                saved_fd = None
        yield
    finally:
        if saved_fd is not None:
            try:
                os.dup2(saved_fd, 2)
            except OSError:
                pass
            try:
                os.close(saved_fd)
            except OSError:
                pass
        if devnull_fd is not None:
            try:
                os.close(devnull_fd)
            except OSError:
                pass


def extract_pose_tsv_fast(
    video_path: Path,
    tsv_path: Path,
    model_path: Path,
    max_duration_s: float = 0.0,
    target_fps: float = 30.0,
    mp_max_side: int = DEFAULT_MP_MAX_SIDE,
    wrist_collector: Any = None,
    active_pose_ts_out: list[float] | None = None,
) -> tuple[int, int, int, float, float]:
    """Run MediaPipe Pose Landmarker on aspect-preserving frames while emitting full-res 17-landmark TSV.

    When wrist_collector is provided, captures Referee 2 L+R wrist crops directly from native
    un-downscaled frames in the same single pass (zero extra MP4 decode or H.264 seek drift).
    """
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")

    import cv2

    with _suppress_native_stderr():
        import mediapipe as mp_lib
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

    eff_max_dur_s = min(HARD_MAX_DUR_S, float(max_duration_s)) if max_duration_s > 0.0 else HARD_MAX_DUR_S

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0, 0, 0.0, 0.0

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not (5.0 <= src_fps <= 120.0):
        src_fps = 30.0
    eff_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    eff_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    total_frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)

    if wrist_collector is not None and hasattr(wrist_collector, "set_estimated_duration"):
        est_dur_s = float(min(eff_max_dur_s, total_frames / src_fps)) if total_frames > 0 else 0.0
        wrist_collector.set_estimated_duration(est_dur_s)

    step = max(1, int(round(src_fps / target_fps)))
    max_frames = int(round(eff_max_dur_s * src_fps))

    scale = 1.0
    if mp_max_side > 0 and max(eff_w, eff_h) > mp_max_side:
        scale = float(mp_max_side) / float(max(eff_w, eff_h))
    rsz_w = max(64, int(round(eff_w * scale)))
    rsz_h = max(64, int(round(eff_h * scale)))

    base_opts = mp_python.BaseOptions(model_asset_path=str(model_path))
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.45,
        min_pose_presence_confidence=0.45,
        min_tracking_confidence=0.45,
    )

    lines = ["# Jumpvex Harvest v2 17-landmark pose TSV\n"]
    valid_frames = 0
    total_sampled = 0
    frame_idx = 0
    last_ts_ms = -1

    with _suppress_native_stderr():
        landmarker = mp_vision.PoseLandmarker.create_from_options(opts)
    try:
        while frame_idx < max_frames:
            if not cap.grab():
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            ok, frame = cap.retrieve()
            if not ok or frame is None:
                break
            ts_ms = int(round(frame_idx * 1000.0 / src_fps))
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            if scale < 0.999:
                frame_small = cv2.resize(frame, (rsz_w, rsz_h), interpolation=cv2.INTER_LINEAR)
            else:
                frame_small = frame
            rgb = cv2.cvtColor(frame_small, cv2.COLOR_BGR2RGB)
            mp_img = mp_lib.Image(image_format=mp_lib.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_img, ts_ms)
            total_sampled += 1
            if res.pose_landmarks and len(res.pose_landmarks) > 0:
                lms = res.pose_landmarks[0]
                toks = [str(ts_ms)]
                lms_px: dict[str, tuple[float, float, float]] = {}
                for name, idx in LM_SPEC:
                    lm = lms[idx]
                    x_px = float(lm.x) * float(eff_w)
                    y_px = float(lm.y) * float(eff_h)
                    z_px = float(lm.z) * float(eff_w)
                    vis = float(getattr(lm, "visibility", 0.0) or 0.0)
                    toks.append(f"{name}:{x_px:.2f},{y_px:.2f},{vis:.3f},{z_px:.2f}")
                    lms_px[name] = (x_px, y_px, vis)
                lines.append("\t".join(toks) + "\n")
                valid_frames += 1
                ts_s = ts_ms / 1000.0
                if active_pose_ts_out is not None:
                    active_pose_ts_out.append(ts_s)
                if wrist_collector is not None:
                    wrist_collector.update(frame, lms_px, ts_s=ts_s, is_bgr=True)
            frame_idx += 1
    finally:
        with _suppress_native_stderr():
            landmarker.close()

    cap.release()
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    tsv_path.write_text("".join(lines), encoding="utf-8")
    valid_ratio = (valid_frames / total_sampled) if total_sampled > 0 else 0.0
    if frame_idx > 0:
        dur_s = float(frame_idx) / src_fps
    elif total_frames > 0:
        dur_s = float(min(eff_max_dur_s, total_frames / src_fps))
    else:
        dur_s = 0.0
    return eff_w, eff_h, valid_frames, valid_ratio, dur_s


def extract_mono_wav_16k(mp4_path: Path, wav_path: Path, max_duration_s: float = 0.0) -> bool:
    """Single-pass FFmpeg audio extraction (16 kHz mono WAV) reused by Ref 1 and Ref 3."""
    eff_max_dur_s = min(HARD_MAX_DUR_S, float(max_duration_s)) if max_duration_s > 0.0 else HARD_MAX_DUR_S
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-t",
        f"{eff_max_dur_s:.2f}",
        "-i",
        str(mp4_path),
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "wav",
        str(wav_path),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    return res.returncode == 0 and wav_path.is_file() and wav_path.stat().st_size > 100


def _stage1_cpu_worker(job: dict[str, Any]) -> dict[str, Any]:
    """Isolated spawn worker: runs Pose TSV + single-pass Ref2 crops + 1-pass WAV + Ref1 37ch + Ref3 specs."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
    os.environ.setdefault("GLOG_minloglevel", "3")
    os.environ.setdefault("ABSL_MIN_LOG_LEVEL", "3")
    clip = job.get("clip", {})
    clip_tmp = Path(job["clip_tmp"])
    try:
        vm_dir = job["vm_dir"]
        if vm_dir not in sys.path:
            sys.path.insert(0, vm_dir)
        if int(job.get("s1_workers", 1)) >= 2:
            import cv2
            cv2.setNumThreads(1)

        import jgt_referee1_pose as r1_mod
        import jgt_referee2_wrist_handle as r2_mod
        import jgt_referee3_audio_whip as r3_mod

        vpath = Path(clip["path"])
        stem = clip["stem"]
        clip_tmp.mkdir(parents=True, exist_ok=True)
        tsv_path = clip_tmp / f"{stem}.tsv"
        wav_path = clip_tmp / f"{stem}.wav"
        mp_model = Path(job["mp_model"])
        max_dur_s = float(job["max_dur_s"])
        mp_max_side = int(job["mp_max_side"])

        wrist_collector = r2_mod.SinglePassWristCropCollector(stem=stem, filename=vpath.name)
        active_pose_ts_s: list[float] = []

        t0 = time.perf_counter()
        eff_w, eff_h, valid_frames, valid_ratio, dur_s = extract_pose_tsv_fast(
            vpath,
            tsv_path,
            mp_model,
            max_duration_s=max_dur_s,
            target_fps=30.0,
            mp_max_side=mp_max_side,
            wrist_collector=wrist_collector,
            active_pose_ts_out=active_pose_ts_s,
        )
        t_pose = time.perf_counter() - t0

        t1 = time.perf_counter()
        has_wav = extract_mono_wav_16k(vpath, wav_path, max_duration_s=max_dur_s)
        t_wav = time.perf_counter() - t1

        t2 = time.perf_counter()
        feats_37 = r1_mod.extract_clip_features_37ch(
            tsv_path,
            wav_path if has_wav else None,
            dur_s,
        )
        feats_37_path = clip_tmp / f"{stem}_37ch.npy"
        np.save(feats_37_path, feats_37.astype(np.float32))
        t_r1_feat = time.perf_counter() - t2

        t3 = time.perf_counter()
        crop_res = wrist_collector.finalize()
        scale_conf = float(r2_mod.compute_scale_confidence(float(crop_res.wrist_crop_px_median)))
        crops_path = clip_tmp / f"{stem}_r2_crops.npy"
        valid_crops = int(crop_res.crops_rgb.shape[0]) if crop_res.crops_rgb is not None else 0
        if valid_crops > 0:
            np.save(crops_path, crop_res.crops_rgb)
        else:
            crops_path = Path("")
        t_r2_crop = time.perf_counter() - t3

        t4 = time.perf_counter()
        audio_conf = 0.0
        valid_aud = 0
        specs_path = Path("")
        if has_wav:
            aud_res = r3_mod.extract_audio_windows_for_video(
                vpath,
                wavs_dir=clip_tmp,
                active_pose_ts_s=active_pose_ts_s,
            )
            audio_conf = float(aud_res.audio_confidence)
            valid_aud = int(aud_res.valid_count)
            if valid_aud > 0 and aud_res.specs is not None and aud_res.specs.shape[0] > 0:
                specs_path = clip_tmp / f"{stem}_r3_specs.npy"
                np.save(specs_path, np.asarray(aud_res.specs, dtype=np.float32))
        t_r3_feat = time.perf_counter() - t4

        return {
            "status": "ok",
            "idx": job["idx"],
            "clip": clip,
            "clip_tmp": str(clip_tmp),
            "tsv_path": str(tsv_path),
            "wav_path": str(wav_path) if has_wav else "",
            "feats_37_path": str(feats_37_path),
            "crops_path": str(crops_path) if valid_crops > 0 else "",
            "specs_path": str(specs_path) if specs_path != Path("") else "",
            "eff_w": eff_w,
            "eff_h": eff_h,
            "valid_frames": valid_frames,
            "valid_ratio": round(valid_ratio, 4),
            "dur_s": dur_s,
            "scale_conf": scale_conf,
            "audio_conf": audio_conf,
            "t_pose_s": t_pose,
            "t_wav_s": t_wav,
            "t_r1_feat_s": t_r1_feat,
            "t_r2_crop_s": t_r2_crop,
            "t_r3_feat_s": t_r3_feat,
        }
    except Exception as exc:
        return {
            "status": "error",
            "idx": job["idx"],
            "clip": clip,
            "clip_tmp": str(clip_tmp),
            "error": repr(exc),
        }


def _pool_mil_logits(probs: np.ndarray, topk_blend: float, topk_frac: float, topk_min: int = 2) -> tuple[float, float]:
    """Exact logit-space MIL pooling matching WristHandleMILNet and AudioWhipMILNet."""
    p_clip = np.clip(probs.astype(np.float64), 1e-6, 1.0 - 1e-6)
    logits = np.log(p_clip / (1.0 - p_clip))
    k = max(1, min(int(logits.size), max(topk_min, int(math.ceil(topk_frac * logits.size)))))
    topk_logit = float(np.mean(np.sort(logits)[-k:]))
    mean_logit = float(np.mean(logits))
    vid_logit = topk_blend * topk_logit + (1.0 - topk_blend) * mean_logit
    vid_prob = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, vid_logit)))))
    topk_prob = float(1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, topk_logit)))))
    return vid_prob, topk_prob


def infer_ref2_crops_tta(
    sess2: Any,
    crops_rgb: np.ndarray,
    batch_size: int = REF2_ONNX_BATCH_SIZE,
) -> tuple[float | None, float | None]:
    """Run chunked Ref 2 ONNX inference with 2x horizontal-flip TTA (logit-space average)."""
    if crops_rgb is None or crops_rgb.size == 0 or crops_rgb.shape[0] == 0:
        return None, None
    x2 = np.transpose(crops_rgb, (0, 3, 1, 2)).astype(np.float32) / 255.0
    inp_name = sess2.get_inputs()[0].name
    bsz = max(1, int(batch_size))
    n = int(x2.shape[0])
    avg_probs: list[np.ndarray] = []
    for i in range(0, n, bsz):
        chunk = np.ascontiguousarray(x2[i : i + bsz])
        chunk_flip = np.ascontiguousarray(chunk[:, :, :, ::-1])
        p_orig = np.asarray(sess2.run(None, {inp_name: chunk})[0], dtype=np.float64).reshape(-1)
        p_flip = np.asarray(sess2.run(None, {inp_name: chunk_flip})[0], dtype=np.float64).reshape(-1)
        if p_orig.size == 0 or p_flip.size != p_orig.size:
            return None, None
        if not (np.all(np.isfinite(p_orig)) and np.all(np.isfinite(p_flip))):
            return None, None
        p_o = np.clip(p_orig, 1e-6, 1.0 - 1e-6)
        p_f = np.clip(p_flip, 1e-6, 1.0 - 1e-6)
        avg_logit = 0.5 * (np.log(p_o / (1.0 - p_o)) + np.log(p_f / (1.0 - p_f)))
        avg_p = 1.0 / (1.0 + np.exp(-np.clip(avg_logit, -30.0, 30.0)))
        avg_probs.append(avg_p.astype(np.float32))
    if not avg_probs:
        return None, None
    probs2 = np.concatenate(avg_probs, axis=0)
    if probs2.size > 0 and np.all(np.isfinite(probs2)):
        return _pool_mil_logits(probs2, topk_blend=0.85, topk_frac=0.35, topk_min=2)
    return None, None


def load_ref4_head_ensemble(weights: dict[str, Any], work_tmp: Path, device: Any, r4_mod: Any) -> list[dict[str, Any]]:
    """Load all 5 DinoRaftFusionNet fold checkpoints from either zip or unzipped directory."""
    import torch

    if weights["ref4_source"] == "zip":
        unpack_dir = work_tmp / "ref4_folds"
        if unpack_dir.exists():
            shutil.rmtree(unpack_dir)
        unpack_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(weights["ref4_path"], "r") as zf:
            zf.extractall(unpack_dir)
        pt_files = sorted(unpack_dir.glob("fold_*_best.pt"))
    else:
        pt_files = list(weights["ref4_folds"])

    if len(pt_files) != 5:
        raise RuntimeError(f"Expected 5 Ref 4 fold checkpoints, found {len(pt_files)}")

    ckpts: list[dict[str, Any]] = []
    for pf in pt_files:
        raw = torch.load(pf, map_location="cpu", weights_only=False)
        model = r4_mod.DinoRaftFusionNet()
        model.load_state_dict(raw["state_dict"], strict=True)
        model.to(device)
        model.eval()
        ckpts.append(
            {
                "model": model,
                "temperature": float(raw.get("temperature", 1.0)),
                "raft_mu": np.asarray(raw["raft_mu"], dtype=np.float32),
                "raft_sd": np.asarray(raw["raft_sd"], dtype=np.float32),
                "stat_mu": np.asarray(raw["stat_mu"], dtype=np.float32),
                "stat_sd": np.asarray(raw["stat_sd"], dtype=np.float32),
            }
        )
    return ckpts


def _score_ref4_window_scaled_logits(
    dino_win: np.ndarray,
    raft_win: np.ndarray,
    ref4_ckpts: list[dict[str, Any]],
    device: Any,
    r4_mod: Any,
) -> list[float]:
    """Score a single <=51.2s (<=768 RAFT / <=256 DINO) window across all Ref 4 fold checkpoints."""
    import torch

    dino_clean, d_len = r4_mod.sanitize_sequence(dino_win, r4_mod.DINO_DIM, r4_mod.MAX_DINO_FRAMES)
    raft_clean, r_len = r4_mod.sanitize_sequence(raft_win, r4_mod.RAFT_CHANNELS, r4_mod.MAX_RAFT_FRAMES)
    r_stats = r4_mod.extract_raft_physics_stats(raft_clean[: max(1, r_len)])

    dino_t = torch.from_numpy(dino_clean[: max(1, d_len)]).unsqueeze(0).to(device)
    dino_m = torch.ones((1, max(1, d_len)), dtype=torch.bool, device=device)
    raft_m = torch.ones((1, max(1, r_len)), dtype=torch.bool, device=device)

    scaled_logits: list[float] = []
    with torch.no_grad():
        for ck in ref4_ckpts:
            r_norm = (raft_clean[: max(1, r_len)] - ck["raft_mu"]) / np.maximum(ck["raft_sd"], 1e-4)
            s_norm = (r_stats - ck["stat_mu"]) / np.maximum(ck["stat_sd"], 1e-4)
            r_norm = np.clip(np.nan_to_num(r_norm, nan=0.0), -8.0, 8.0).astype(np.float32)
            s_norm = np.clip(np.nan_to_num(s_norm, nan=0.0), -8.0, 8.0).astype(np.float32)
            out = ck["model"](
                dino_t,
                dino_m,
                torch.from_numpy(r_norm).unsqueeze(0).to(device),
                raft_m,
                torch.from_numpy(s_norm).unsqueeze(0).to(device),
            )
            logit = float(out["fused_logit"].item())
            temp = max(0.05, float(ck["temperature"]))
            scaled = logit / temp
            if math.isfinite(scaled):
                scaled_logits.append(scaled)
    return scaled_logits


def score_ref4_from_prefetched(
    prefetched: dict[str, Any],
    raft_model: Any,
    dino_model: Any,
    ref4_ckpts: list[dict[str, Any]],
    device: Any,
    sym_ex: Any,
    r4_mod: Any,
    raft_batch: int = 32,
    dino_batch: int = 64,
) -> tuple[float | None, dict[str, float]]:
    """Run GPU-accelerated RAFT + DINOv2 + 5-fold head on prefetched frames.

    Preserves pure 15 FPS / 5 FPS cadence on long clips (>51.2s) by sliding overlapping
    51.2s windows (stride 25.6s) and combining window logits via 0.7*max + 0.3*mean.
    """
    import torch

    raft_frames = prefetched["raft_frames"]
    raft_times = prefetched["raft_times"]
    dino_frames = prefetched["dino_frames"]
    pose_ts = prefetched["pose_ts"]
    pose_boxes = prefetched["pose_boxes"]

    if not raft_frames or not dino_frames:
        return None, {"t_raft_s": 0.0, "t_dino_s": 0.0, "t_head_s": 0.0}

    t0 = time.perf_counter()
    raft_arr = sym_ex.extract_raft_4ch(
        raft_model,
        raft_frames,
        raft_times,
        pose_ts,
        pose_boxes,
        device=device,
        batch_size=raft_batch,
    )
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_raft = time.perf_counter() - t0

    t1 = time.perf_counter()
    dino_arr = sym_ex.extract_dinov2_fp16(
        dino_model,
        dino_frames,
        device=device,
        batch_size=dino_batch,
    ).astype(np.float32)
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_dino = time.perf_counter() - t1

    t2 = time.perf_counter()
    max_raft = int(r4_mod.MAX_RAFT_FRAMES)
    max_dino = int(r4_mod.MAX_DINO_FRAMES)
    n_raft = int(raft_arr.shape[0])
    n_dino = int(dino_arr.shape[0])

    if n_raft <= max_raft and n_dino <= max_dino:
        scaled_logits = _score_ref4_window_scaled_logits(dino_arr, raft_arr, ref4_ckpts, device, r4_mod)
        fold_probs = [1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, z)))) for z in scaled_logits]
        prob_mean: float | None = float(np.mean(fold_probs)) if fold_probs else None
    else:
        raft_stride = max(1, max_raft // 2)  # 384 frames = 25.6s @ 15 FPS
        dino_stride = max(1, max_dino // 2)  # 128 frames = 25.6s @ 5 FPS
        n_win = max(
            1,
            int(math.ceil(max(0, n_raft - max_raft) / float(raft_stride))) + 1 if n_raft > max_raft else 1,
            int(math.ceil(max(0, n_dino - max_dino) / float(dino_stride))) + 1 if n_dino > max_dino else 1,
        )
        win_logits: list[float] = []
        for wi in range(n_win):
            r0 = min(wi * raft_stride, max(0, n_raft - max_raft))
            r1 = min(n_raft, r0 + max_raft)
            d0 = min(wi * dino_stride, max(0, n_dino - max_dino))
            d1 = min(n_dino, d0 + max_dino)
            w_scaled = _score_ref4_window_scaled_logits(
                dino_arr[d0:d1], raft_arr[r0:r1], ref4_ckpts, device, r4_mod
            )
            if w_scaled:
                win_logits.append(float(np.mean(w_scaled)))
        if win_logits:
            combined_logit = 0.7 * float(max(win_logits)) + 0.3 * float(np.mean(win_logits))
            prob_mean = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, combined_logit))))
        else:
            prob_mean = None

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_head = time.perf_counter() - t2

    return prob_mean, {"t_raft_s": t_raft, "t_dino_s": t_dino, "t_head_s": t_head}


def _build_stage1_manifest_row(rec: dict[str, Any], has_wav: bool) -> dict[str, Any]:
    """Build canonical Stage 1 manifest dictionary for a single completed clip."""
    clip = rec["clip"]
    return {
        "bucket": clip["bucket"],
        "batch": clip["batch"],
        "stem": clip["stem"],
        "rel_path": clip["rel_path"],
        "eff_w": rec["eff_w"],
        "eff_h": rec["eff_h"],
        "valid_frames": rec["valid_frames"],
        "valid_ratio": rec["valid_ratio"],
        "dur_s": round(float(rec["dur_s"]), 3),
        "has_wav": bool(has_wav),
        "pose_prob": round(float(rec["pose_prob"]), 6),
        "pred_count": round(float(rec["pred_count"]), 3),
        "handle_prob": round(float(rec["handle_prob"]), 6) if rec["handle_prob"] is not None else None,
        "handle_topk_prob": (
            round(float(rec["handle_topk_prob"]), 6) if rec["handle_topk_prob"] is not None else None
        ),
        "scale_conf": round(float(rec["scale_conf"]), 5),
        "whip_prob": round(float(rec["whip_prob"]), 6) if rec["whip_prob"] is not None else None,
        "audio_conf": round(float(rec["audio_conf"]), 5),
        "t_pose_s": round(float(rec["t_pose_s"]), 3),
        "t_wav_s": round(float(rec["t_wav_s"]), 3),
        "t_r1_feat_s": round(float(rec["t_r1_feat_s"]), 3),
        "t_r2_crop_s": round(float(rec["t_r2_crop_s"]), 3),
        "t_r3_feat_s": round(float(rec["t_r3_feat_s"]), 3),
        "t_r1_inf_s": round(float(rec["t_r1_inf_s"]), 3),
        "t_r2_inf_s": round(float(rec["t_r2_inf_s"]), 3),
        "t_r3_inf_s": round(float(rec["t_r3_inf_s"]), 3),
    }


def _cleanup_stage1_clip_temp(rec: dict[str, Any], remove_clip_dir: bool) -> None:
    """Remove temporary .npy artifacts immediately, and optionally remove the entire clip_tmp dir."""
    for key in ("feats_37_path", "crops_path", "specs_path"):
        p_str = str(rec.get(key) or "")
        if p_str:
            Path(p_str).unlink(missing_ok=True)
    if remove_clip_dir:
        cdir = str(rec.get("clip_tmp") or "")
        if cdir:
            shutil.rmtree(cdir, ignore_errors=True)


def _execute_stage1(
    clips: list[dict[str, Any]],
    weights: dict[str, Any],
    work_tmp: Path,
    vm_dir: Path,
    device: Any,
    args: argparse.Namespace,
    stream_zip_path: Path | None = None,
    manifest_jsonl_path: Path | None = None,
    cleanup_clip_tmp: bool = False,
    failed_out: list[dict[str, Any]] | None = None,
) -> tuple[list[dict[str, Any]], float, float]:
    """Run Stage 1 (Pose TSV + 1-pass WAV + pipelined Ref 1/2/3 inference + optional streaming zip)."""
    import contextlib
    import onnxruntime as ort
    import jgt_referee1_pose as r1_mod

    t_load0 = time.perf_counter()
    if args.pose_model and Path(args.pose_model).is_file():
        mp_model = Path(args.pose_model)
    else:
        mp_model = ensure_pose_model(work_tmp / "pose_landmarker_heavy.task")

    ref1_ens = r1_mod.load_ref1_ensemble(weights["jgt_v13_full1656_checkpoints.pt"], device=device)

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = max(1, min(2, os.cpu_count() or 2))
    sess2 = ort.InferenceSession(
        str(weights["jgt_referee2_wrist_handle_v3_fp32.onnx"]),
        sess_opts,
        providers=["CPUExecutionProvider"],
    )
    sess3 = ort.InferenceSession(
        str(weights["jgt_referee3_audio_whip_fp32.onnx"]),
        sess_opts,
        providers=["CPUExecutionProvider"],
    )
    t_load = time.perf_counter() - t_load0

    s1_workers = args.s1_workers
    if s1_workers <= 0:
        s1_workers = max(1, min(4, (os.cpu_count() or 2) // 2))

    jobs = [
        {
            "idx": idx,
            "clip": clip,
            "clip_tmp": str(work_tmp / f"clip_{idx:04d}"),
            "mp_model": str(mp_model),
            "max_dur_s": args.max_dur_s,
            "mp_max_side": args.mp_max_side,
            "s1_workers": s1_workers,
            "vm_dir": str(vm_dir),
        }
        for idx, clip in enumerate(clips, 1)
    ]

    t_wall0 = time.perf_counter()
    stage1_records: list[dict[str, Any]] = []
    failed_clips: list[dict[str, Any]] = []
    total_clips = len(jobs)

    with contextlib.ExitStack() as stack:
        zf: zipfile.ZipFile | None = None
        if stream_zip_path is not None:
            stream_zip_path.parent.mkdir(parents=True, exist_ok=True)
            zf = stack.enter_context(
                zipfile.ZipFile(stream_zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6)
            )
        manifest_fh = None
        if manifest_jsonl_path is not None:
            manifest_jsonl_path.parent.mkdir(parents=True, exist_ok=True)
            manifest_fh = stack.enter_context(manifest_jsonl_path.open("w", encoding="utf-8"))

        def _record_failure(done_n: int, idx_val: int, clip_info: dict[str, Any], err_msg: str, ctmp: str) -> None:
            stem_str = str(clip_info.get("stem", "unknown"))
            print(f"[S1 ERR {done_n:03d}/{total_clips}] {stem_str} | {err_msg}", flush=True)
            err_entry = {
                "idx": idx_val,
                "stem": stem_str,
                "rel_path": str(clip_info.get("rel_path", "")),
                "error": err_msg,
            }
            failed_clips.append(err_entry)
            if failed_out is not None:
                failed_out.append(err_entry)
            if cleanup_clip_tmp and ctmp:
                shutil.rmtree(ctmp, ignore_errors=True)

        def _handle_worker_result(done_n: int, rec: dict[str, Any]) -> None:
            if rec.get("status") == "error":
                _record_failure(
                    done_n,
                    int(rec.get("idx", done_n)),
                    rec.get("clip", {}),
                    str(rec.get("error", "unknown_error")),
                    str(rec.get("clip_tmp", "")),
                )
                return

            try:
                t_inf1 = time.perf_counter()
                feats_37 = np.load(rec["feats_37_path"])
                r1_out = r1_mod.predict_ref1_ensemble(ref1_ens, feats_37)
                pose_prob = float(r1_out["pose_prob"])
                pred_count = float(r1_out["pred_count"])
                t_r1_inf = time.perf_counter() - t_inf1

                t_inf2 = time.perf_counter()
                handle_prob: float | None = None
                handle_topk_prob: float | None = None
                if rec["crops_path"]:
                    crops_rgb = np.load(rec["crops_path"])
                    handle_prob, handle_topk_prob = infer_ref2_crops_tta(
                        sess2, crops_rgb, batch_size=REF2_ONNX_BATCH_SIZE
                    )
                t_r2_inf = time.perf_counter() - t_inf2

                t_inf3 = time.perf_counter()
                whip_prob: float | None = None
                if rec["specs_path"]:
                    x3 = np.load(rec["specs_path"])
                    probs3 = np.asarray(
                        sess3.run(None, {sess3.get_inputs()[0].name: x3})[0], dtype=np.float32
                    ).reshape(-1)
                    if probs3.size > 0 and np.all(np.isfinite(probs3)):
                        whip_prob, _ = _pool_mil_logits(probs3, topk_blend=0.80, topk_frac=0.40, topk_min=2)
                t_r3_inf = time.perf_counter() - t_inf3

                rec.update(
                    {
                        "pose_prob": pose_prob,
                        "pred_count": pred_count,
                        "handle_prob": handle_prob,
                        "handle_topk_prob": handle_topk_prob,
                        "whip_prob": whip_prob,
                        "t_r1_inf_s": t_r1_inf,
                        "t_r2_inf_s": t_r2_inf,
                        "t_r3_inf_s": t_r3_inf,
                    }
                )

                stem = str(rec["clip"]["stem"])
                tsv_p = Path(rec["tsv_path"])
                wav_p = Path(rec["wav_path"]) if rec.get("wav_path") else None
                has_wav = bool(wav_p and wav_p.is_file())
                if zf is not None:
                    if tsv_p.is_file():
                        zf.write(tsv_p, arcname=f"poses/{stem}.tsv")
                    if has_wav and wav_p is not None:
                        zf.write(wav_p, arcname=f"wavs/{stem}.wav")

                manifest_row = _build_stage1_manifest_row(rec, has_wav=has_wav)
                rec["_manifest_row"] = manifest_row
                if manifest_fh is not None:
                    manifest_fh.write(json.dumps(manifest_row) + "\n")
                    manifest_fh.flush()

                _cleanup_stage1_clip_temp(rec, remove_clip_dir=cleanup_clip_tmp)
                stage1_records.append(rec)
                print(
                    f"[S1 {done_n:03d}/{total_clips}] {rec['clip']['bucket']:3s} | {stem[:30]:30s} | "
                    f"R1={pose_prob:.3f} (cnt={pred_count:.1f}) R2={handle_prob if handle_prob is not None else -1:.3f} "
                    f"R3={whip_prob if whip_prob is not None else -1:.3f} | "
                    f"dur={rec['dur_s']:.1f}s pose={rec['t_pose_s']:.2f}s wav={rec['t_wav_s']:.2f}s "
                    f"r2crop={rec['t_r2_crop_s']:.2f}s",
                    flush=True,
                )
            except Exception as exc:
                _cleanup_stage1_clip_temp(rec, remove_clip_dir=cleanup_clip_tmp)
                _record_failure(
                    done_n,
                    int(rec.get("idx", done_n)),
                    rec.get("clip", {}),
                    repr(exc),
                    str(rec.get("clip_tmp", "")),
                )

        if s1_workers <= 1:
            for done_n, job in enumerate(jobs, 1):
                res = _stage1_cpu_worker(job)
                _handle_worker_result(done_n, res)
        else:
            ctx = mp.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(max_workers=s1_workers, mp_context=ctx) as pool:
                fut_to_job = {pool.submit(_stage1_cpu_worker, job): job for job in jobs}
                for done_n, fut in enumerate(concurrent.futures.as_completed(fut_to_job), 1):
                    job = fut_to_job[fut]
                    try:
                        res = fut.result()
                    except Exception as exc:
                        res = {
                            "status": "error",
                            "idx": job["idx"],
                            "clip": job.get("clip", {}),
                            "clip_tmp": str(job.get("clip_tmp", "")),
                            "error": repr(exc),
                        }
                    _handle_worker_result(done_n, res)

        stage1_records.sort(key=lambda r: r["idx"])
        if zf is not None:
            manifest_lines = [json.dumps(r.pop("_manifest_row")) for r in stage1_records]
            zf.writestr("stage1_manifest.jsonl", ("\n".join(manifest_lines) + "\n") if manifest_lines else "")
        else:
            for r in stage1_records:
                r.pop("_manifest_row", None)

    t_wall = time.perf_counter() - t_wall0
    print(
        f"[S1 DONE] ok={len(stage1_records)} failed={len(failed_clips)} "
        f"Wall={t_wall:.2f}s ({t_wall / max(1, len(clips)):.2f}s/clip effective)",
        flush=True,
    )
    return stage1_records, t_load, t_wall


def _save_stage1_zip(stage1_records: list[dict[str, Any]], zip_path: Path) -> None:
    """Package Stage 1 manifest + poses/*.tsv + wavs/*.wav into a single compact zip."""
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_lines: list[str] = []
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rec in stage1_records:
            clip = rec["clip"]
            stem = clip["stem"]
            tsv_p = Path(rec["tsv_path"])
            if tsv_p.is_file():
                zf.write(tsv_p, arcname=f"poses/{stem}.tsv")
            wav_p = Path(rec["wav_path"]) if rec.get("wav_path") else None
            has_wav = bool(wav_p and wav_p.is_file())
            if has_wav and wav_p is not None:
                zf.write(wav_p, arcname=f"wavs/{stem}.wav")
            manifest_lines.append(json.dumps(_build_stage1_manifest_row(rec, has_wav=has_wav)))
        zf.writestr("stage1_manifest.jsonl", "\n".join(manifest_lines) + "\n")


def _load_stage1_from_dir(
    stage1_dir: Path,
    mp4_root: Path,
    work_tmp: Path,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> list[dict[str, Any]]:
    """Load Stage 1 records + pose TSVs from stage1_shard*.zip archives and match .mp4 under mp4_root."""
    zips = sorted(stage1_dir.rglob("stage1_shard*.zip"))
    if not zips:
        raise FileNotFoundError(f"No stage1_shard*.zip found under {stage1_dir}")

    mp4_by_rel: dict[str, Path] = {}
    mp4_by_stem: dict[str, Path] = {}
    for p in mp4_root.rglob("*.mp4"):
        mp4_by_rel[str(p.relative_to(mp4_root))] = p
        mp4_by_stem[p.stem] = p

    poses_tmp = work_tmp / "stage1_poses"
    poses_tmp.mkdir(parents=True, exist_ok=True)
    loaded: list[dict[str, Any]] = []
    seen_stems: set[str] = set()

    for zp in zips:
        with zipfile.ZipFile(zp, "r") as zf:
            if "stage1_manifest.jsonl" not in zf.namelist():
                continue
            raw_lines = zf.read("stage1_manifest.jsonl").decode("utf-8").splitlines()
            for line in raw_lines:
                line = line.strip()
                if not line:
                    continue
                item = json.loads(line)
                stem = str(item["stem"])
                if stem in seen_stems:
                    continue
                vpath = mp4_by_rel.get(str(item.get("rel_path", ""))) or mp4_by_stem.get(stem)
                if vpath is None or not vpath.is_file():
                    raise FileNotFoundError(
                        f"Stage 2 cannot resolve .mp4 for stem={stem} (rel_path={item.get('rel_path')}) under {mp4_root}"
                    )
                tsv_member = f"poses/{stem}.tsv"
                tsv_out = poses_tmp / f"{stem}.tsv"
                if tsv_member in zf.namelist():
                    tsv_out.write_bytes(zf.read(tsv_member))
                else:
                    raise FileNotFoundError(f"Missing {tsv_member} inside {zp}")
                seen_stems.add(stem)
                loaded.append(
                    {
                        "clip": {
                            "bucket": item.get("bucket", "unknown"),
                            "batch": item.get("batch", "root"),
                            "stem": stem,
                            "rel_path": item.get("rel_path", str(vpath.relative_to(mp4_root))),
                            "path": str(vpath),
                        },
                        "tsv_path": str(tsv_out),
                        "eff_w": int(item["eff_w"]),
                        "eff_h": int(item["eff_h"]),
                        "dur_s": float(item["dur_s"]),
                        "pose_prob": float(item["pose_prob"]),
                        "pred_count": float(item["pred_count"]),
                        "handle_prob": item["handle_prob"],
                        "handle_topk_prob": item["handle_topk_prob"],
                        "scale_conf": float(item["scale_conf"]),
                        "whip_prob": item["whip_prob"],
                        "audio_conf": float(item["audio_conf"]),
                        "t_pose_s": float(item.get("t_pose_s", 0.0)),
                        "t_wav_s": float(item.get("t_wav_s", 0.0)),
                        "t_r2_crop_s": float(item.get("t_r2_crop_s", 0.0)),
                        "t_r1_inf_s": float(item.get("t_r1_inf_s", 0.0)),
                        "t_r2_inf_s": float(item.get("t_r2_inf_s", 0.0)),
                        "t_r3_inf_s": float(item.get("t_r3_inf_s", 0.0)),
                    }
                )

    loaded.sort(key=lambda r: r["clip"]["rel_path"])
    if num_shards > 1:
        loaded = [r for i, r in enumerate(loaded) if (i % num_shards) == shard_idx]
    return loaded


def _iter_bounded_prefetch(
    pool: concurrent.futures.Executor,
    fn: Any,
    items: list[Any],
    max_in_flight: int = STAGE2_PREFETCH_DEPTH,
):
    """Yield (item, prefetched_result, wait_s) while keeping at most max_in_flight futures queued."""
    depth = max(1, int(max_in_flight))
    pending: deque[tuple[Any, concurrent.futures.Future]] = deque()
    it = iter(items)
    for _ in range(depth):
        try:
            nxt = next(it)
        except StopIteration:
            break
        pending.append((nxt, pool.submit(fn, nxt)))

    while pending:
        item, fut = pending.popleft()
        t_w0 = time.perf_counter()
        result = fut.result()
        t_wait = time.perf_counter() - t_w0
        yield item, result, t_wait
        try:
            nxt = next(it)
        except StopIteration:
            nxt = None
        if nxt is not None:
            pending.append((nxt, pool.submit(fn, nxt)))


def _execute_stage2_single_device(
    stage1_records: list[dict[str, Any]],
    weights: dict[str, Any],
    work_tmp: Path,
    repo_root: Path,
    device: Any,
    raft_batch: int,
    dino_batch: int,
    gpu_tag: str = "GPU0",
) -> tuple[list[dict[str, Any]], float, float]:
    """Run Stage 2 GPU Ref 4 (RAFT + DINOv2 + 5-fold head) + 4-Ref Panel VAR v2 on one device."""
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import extract_jgt_sym108_raft_dino as sym_ex
    import jgt_referee4_dinoraft as r4_mod
    import jgt_v13_var_4referee_panel as var4_mod

    t_load0 = time.perf_counter()
    raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()
    dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device)
    if device.type == "cuda":
        dino_model = dino_model.half()
    dino_model.eval()
    ref4_ckpts = load_ref4_head_ensemble(weights, work_tmp, device, r4_mod)
    var_cfg = var4_mod.load_4ref_config(repo_root / "training" / "configs" / "jgt_v13_var_4referee_config.json")
    t_load = time.perf_counter() - t_load0
    print(f"[S2 {gpu_tag} LOAD] RAFT-Small + DINOv2-Small + 5-fold Ref4 loaded in {t_load:.2f}s", flush=True)

    def _prefetch_one(rec: dict[str, Any]) -> dict[str, Any]:
        t_pf0 = time.perf_counter()
        vpath = Path(rec["clip"]["path"])
        raft_frames, raft_times, dino_frames = sym_ex.decode_sampled_frames(
            vpath,
            raft_fps=15.0,
            raft_size=256,
            dino_fps=5.0,
            dino_size=224,
        )
        pose_ts, pose_boxes = sym_ex.load_pose_boxes(
            Path(rec["tsv_path"]),
            frame_size=(max(1, rec["eff_w"]), max(1, rec["eff_h"])),
        )
        return {
            "raft_frames": raft_frames,
            "raft_times": raft_times,
            "dino_frames": dino_frames,
            "pose_ts": pose_ts,
            "pose_boxes": pose_boxes,
            "t_decode_wall_s": time.perf_counter() - t_pf0,
        }

    results: list[dict[str, Any]] = []
    t_wall0 = time.perf_counter()
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        for idx, (rec, prefetched, t_wait) in enumerate(
            _iter_bounded_prefetch(pool, _prefetch_one, stage1_records, max_in_flight=STAGE2_PREFETCH_DEPTH),
            1,
        ):
            t_decode_bg = float(prefetched["t_decode_wall_s"])
            ref4_prob, r4_t = score_ref4_from_prefetched(
                prefetched,
                raft_model,
                dino_model,
                ref4_ckpts,
                device,
                sym_ex,
                r4_mod,
                raft_batch=raft_batch,
                dino_batch=dino_batch,
            )
            del prefetched

            var_dec = var4_mod.evaluate_clip_4ref(
                pose_prob=rec["pose_prob"],
                handle_prob=rec["handle_prob"],
                scale_confidence=rec["scale_conf"],
                whip_prob=rec["whip_prob"],
                audio_confidence=rec["audio_conf"],
                dinoraft_prob=ref4_prob,
                config=var_cfg,
                handle_topk_prob=rec["handle_topk_prob"],
                require_mandatory_referees=True,
            )

            row = {
                "bucket": rec["clip"]["bucket"],
                "batch": rec["clip"]["batch"],
                "stem": rec["clip"]["stem"],
                "rel_path": rec["clip"]["rel_path"],
                "dur_s": round(float(rec["dur_s"]), 2),
                "ref1_pose_prob": round(float(rec["pose_prob"]), 5),
                "ref1_pred_count": round(float(rec["pred_count"]), 2),
                "ref2_handle_prob": round(float(rec["handle_prob"]), 5) if rec["handle_prob"] is not None else None,
                "ref2_topk_prob": round(float(rec["handle_topk_prob"]), 5) if rec["handle_topk_prob"] is not None else None,
                "ref2_scale_conf": round(float(rec["scale_conf"]), 4),
                "ref3_whip_prob": round(float(rec["whip_prob"]), 5) if rec["whip_prob"] is not None else None,
                "ref3_audio_conf": round(float(rec["audio_conf"]), 4),
                "ref4_dinoraft_prob": round(float(ref4_prob), 5) if ref4_prob is not None else None,
                "final_prob": round(float(var_dec.var_prob), 5),
                "verdict": str(var_dec.verdict),
                "ropeless_veto": bool(var_dec.ropeless_veto),
                "reason": str(var_dec.reason),
                "timing_s": {
                    "pose_worker": round(float(rec.get("t_pose_s", 0.0)), 3),
                    "wav_worker": round(float(rec.get("t_wav_s", 0.0)), 3),
                    "r2_crop_worker": round(float(rec.get("t_r2_crop_s", 0.0)), 3),
                    "r1_inf": round(float(rec.get("t_r1_inf_s", 0.0)), 3),
                    "r2_inf": round(float(rec.get("t_r2_inf_s", 0.0)), 3),
                    "r3_inf": round(float(rec.get("t_r3_inf_s", 0.0)), 3),
                    "ref4_wait_prefetch": round(t_wait, 3),
                    "ref4_decode_bg": round(t_decode_bg, 3),
                    "ref4_raft_gpu": round(r4_t["t_raft_s"], 3),
                    "ref4_dino_gpu": round(r4_t["t_dino_s"], 3),
                    "ref4_head": round(r4_t["t_head_s"], 3),
                },
            }
            results.append(row)
            print(
                f"[S2 {gpu_tag} {idx:03d}/{len(stage1_records)}] {row['bucket']:3s} | {row['stem'][:30]:30s} | "
                f"R1={row['ref1_pose_prob']:.3f} R2={row['ref2_handle_prob'] or 0:.3f} "
                f"R3={row['ref3_whip_prob'] or 0:.3f} R4={row['ref4_dinoraft_prob'] or 0:.3f} "
                f"-> FINAL={row['final_prob']:.3f} [{row['verdict']}] ({row['reason']})",
                flush=True,
            )

    t_wall = time.perf_counter() - t_wall0
    print(f"[S2 {gpu_tag} DONE] Wall={t_wall:.2f}s ({t_wall / max(1, len(stage1_records)):.2f}s/clip)", flush=True)
    return results, t_load, t_wall


def _stage2_gpu_worker(job: dict[str, Any]) -> tuple[list[dict[str, Any]], float, float]:
    """Isolated spawn worker pinned to a single physical CUDA GPU (cuda:0, cuda:1, ...)."""
    import cv2
    import torch

    cv2.setNumThreads(1)
    vm_dir = str(job["vm_dir"])
    if vm_dir not in sys.path:
        sys.path.insert(0, vm_dir)

    gpu_id = int(job["gpu_id"])
    torch.cuda.set_device(gpu_id)
    device = torch.device(f"cuda:{gpu_id}")
    return _execute_stage2_single_device(
        stage1_records=job["records"],
        weights=job["weights"],
        work_tmp=Path(job["work_tmp"]),
        repo_root=Path(job["repo_root"]),
        device=device,
        raft_batch=int(job["raft_batch"]),
        dino_batch=int(job["dino_batch"]),
        gpu_tag=f"GPU{gpu_id}",
    )


def _execute_stage2(
    stage1_records: list[dict[str, Any]],
    weights: dict[str, Any],
    work_tmp: Path,
    repo_root: Path,
    device: Any,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], float, float, int]:
    """Auto-parallelize Stage 2 across all visible CUDA GPUs (e.g. Kaggle T4 x2 -> 0% idle GPU)."""
    import torch

    n_gpus = torch.cuda.device_count() if (device.type == "cuda" and torch.cuda.is_available()) else 0
    if n_gpus <= 1 or len(stage1_records) < 2:
        results, t_load, t_wall = _execute_stage2_single_device(
            stage1_records,
            weights,
            work_tmp,
            repo_root,
            device,
            raft_batch=args.raft_batch,
            dino_batch=args.dino_batch,
            gpu_tag="GPU0" if n_gpus == 1 else "CPU",
        )
        return results, t_load, t_wall, n_gpus

    # Pre-cache RAFT + DINOv2 weights and unpack Ref4 zip ONCE in main process (zero spawn cache race).
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    t_pre0 = time.perf_counter()
    _m_raft = raft_small(weights=Raft_Small_Weights.DEFAULT)
    _m_dino = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False)
    del _m_raft, _m_dino

    worker_weights = dict(weights)
    if worker_weights["ref4_source"] == "zip":
        unpack_dir = work_tmp / "ref4_folds_shared"
        unpack_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(worker_weights["ref4_path"], "r") as zf:
            zf.extractall(unpack_dir)
        worker_weights["ref4_source"] = "dir"
        worker_weights["ref4_path"] = unpack_dir
        worker_weights["ref4_folds"] = sorted(unpack_dir.glob("fold_*_best.pt"))
    t_pre = time.perf_counter() - t_pre0
    print(f"[S2 MULTI-GPU] Pre-cached backbones in {t_pre:.2f}s; launching {n_gpus} parallel GPU workers", flush=True)

    vm_dir = repo_root / "training" / "vm_pipeline"
    jobs: list[dict[str, Any]] = []
    for gid in range(n_gpus):
        sub_recs = [r for i, r in enumerate(stage1_records) if (i % n_gpus) == gid]
        if not sub_recs:
            continue
        wtmp = work_tmp / f"s2_gpu_{gid}"
        wtmp.mkdir(parents=True, exist_ok=True)
        jobs.append(
            {
                "gpu_id": gid,
                "records": sub_recs,
                "weights": worker_weights,
                "work_tmp": str(wtmp),
                "repo_root": str(repo_root),
                "vm_dir": str(vm_dir),
                "raft_batch": args.raft_batch,
                "dino_batch": args.dino_batch,
            }
        )

    t_wall0 = time.perf_counter()
    all_rows: list[dict[str, Any]] = []
    load_times: list[float] = []
    ctx = mp.get_context("spawn")
    with concurrent.futures.ProcessPoolExecutor(max_workers=len(jobs), mp_context=ctx) as pool:
        for res_rows, t_ld, _ in pool.map(_stage2_gpu_worker, jobs):
            all_rows.extend(res_rows)
            load_times.append(t_ld)
    t_wall = time.perf_counter() - t_wall0

    order_map = {r["clip"]["rel_path"]: i for i, r in enumerate(stage1_records)}
    all_rows.sort(key=lambda row: order_map.get(row["rel_path"], 10**9))
    t_load_total = t_pre + (max(load_times) if load_times else 0.0)
    print(
        f"[S2 MULTI-GPU DONE] {n_gpus} GPUs | Wall={t_wall:.2f}s "
        f"({t_wall / max(1, len(all_rows)):.2f}s/clip effective)",
        flush=True,
    )
    return all_rows, t_load_total, t_wall, n_gpus

def _summarize_verdicts(results: list[dict[str, Any]]) -> dict[str, dict[str, int]]:
    matrix: dict[str, dict[str, int]] = {}
    for r in results:
        b = str(r.get("bucket", "unknown"))
        v = str(r.get("verdict", "UNKNOWN"))
        matrix.setdefault(b, {})
        matrix[b][v] = matrix[b].get(v, 0) + 1
    return matrix


def run_local_stage(args: argparse.Namespace) -> int:
    import torch

    repo_root = Path(args.repo_root).resolve()
    vm_dir = repo_root / "training" / "vm_pipeline"
    if str(vm_dir) not in sys.path:
        sys.path.insert(0, str(vm_dir))

    weights_dir = resolve_input_dir(
        args.weights_dir,
        signature_files=("jgt_v13_full1656_checkpoints.pt",),
    )
    weights = verify_referee_weights(weights_dir)
    print(f"[OK] All 4 canonical real AI referee weights verified in {weights_dir} (ref4={weights['ref4_source']})", flush=True)

    mp4_root = resolve_input_dir(args.mp4_root)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    work_tmp = Path(tempfile.mkdtemp(prefix="jumpvex_var_"))

    device = torch.device("cuda" if (args.stage != "cpu" and torch.cuda.is_available()) else "cpu")
    print(
        f"[ENV] stage={args.stage} | device={device} | cpus={os.cpu_count()} | "
        f"shard={args.shard_idx}/{args.num_shards} | mp_max_side={args.mp_max_side}",
        flush=True,
    )
    if device.type == "cuda":
        gcnt = torch.cuda.device_count()
        gnames = ", ".join(f"cuda:{i}={torch.cuda.get_device_name(i)}" for i in range(gcnt))
        print(f"[GPU] count={gcnt} | {gnames}", flush=True)

    try:
        if args.stage == "cpu":
            clips = discover_clips(
                mp4_root,
                n_pos=args.n_pos,
                n_neg=args.n_neg,
                limit=args.limit,
                shard_idx=args.shard_idx,
                num_shards=args.num_shards,
                batches=args.batches,
            )
            if not clips:
                print("[ERR] Zero clips selected for Stage 1 CPU.", flush=True)
                return 1
            print(f"[CLIPS] Stage 1 CPU selected {len(clips)} clips", flush=True)
            zip_path = out_dir / f"stage1_shard{args.shard_idx}.zip"
            manifest_jsonl_path = out_dir / f"stage1_manifest_shard{args.shard_idx}.jsonl"
            failed_clips: list[dict[str, Any]] = []
            s1_records, t_load, t_wall = _execute_stage1(
                clips,
                weights,
                work_tmp,
                vm_dir,
                device,
                args,
                stream_zip_path=zip_path,
                manifest_jsonl_path=manifest_jsonl_path,
                cleanup_clip_tmp=True,
                failed_out=failed_clips,
            )
            summary = {
                "stage": "cpu",
                "shard_idx": args.shard_idx,
                "num_shards": args.num_shards,
                "n_clips": len(s1_records),
                "n_failed": len(failed_clips),
                "failed_clips": failed_clips,
                "mp_max_side": args.mp_max_side,
                "model_load_s": round(t_load, 2),
                "stage1_wall_s": round(t_wall, 2),
                "stage1_sec_per_clip": round(t_wall / max(1, len(s1_records)), 3),
                "zip_path": str(zip_path),
                "zip_bytes": zip_path.stat().st_size if zip_path.is_file() else 0,
                "manifest_jsonl_path": str(manifest_jsonl_path),
            }
            sum_path = out_dir / f"stage1_summary_shard{args.shard_idx}.json"
            sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            if not s1_records:
                print("[ERR] Stage 1 CPU produced 0 successful records.", flush=True)
                return 1
            print("\n=== STAGE 1 CPU SUMMARY ===", flush=True)
            print(json.dumps(summary, indent=2), flush=True)
            return 0

        if args.stage == "gpu":
            stage1_dir = resolve_input_dir(args.stage1_dir)
            s1_records = _load_stage1_from_dir(
                stage1_dir,
                mp4_root,
                work_tmp,
                shard_idx=args.shard_idx,
                num_shards=args.num_shards,
            )
            if not s1_records:
                print("[ERR] Stage 2 GPU loaded 0 clips from stage1_dir.", flush=True)
                return 1
            print(f"[CLIPS] Stage 2 GPU loaded {len(s1_records)} Stage 1 clips", flush=True)
            results, t_s2_load, t_s2_wall, gpus_used = _execute_stage2(s1_records, weights, work_tmp, repo_root, device, args)
            jsonl_path = out_dir / f"var_results_shard{args.shard_idx}.jsonl"
            jsonl_path.write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")
            summary = {
                "stage": "gpu",
                "device": str(device),
                "gpus_used": gpus_used,
                "shard_idx": args.shard_idx,
                "num_shards": args.num_shards,
                "n_clips": len(results),
                "model_load_s": round(t_s2_load, 2),
                "stage2_wall_s": round(t_s2_wall, 2),
                "stage2_sec_per_clip": round(t_s2_wall / max(1, len(results)), 3),
                "verdict_matrix": _summarize_verdicts(results),
            }
            sum_path = out_dir / f"var_summary_shard{args.shard_idx}.json"
            sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            print("\n=== STAGE 2 GPU SUMMARY ===", flush=True)
            print(json.dumps(summary, indent=2), flush=True)
            return 0

        # stage == "all"
        clips = discover_clips(
            mp4_root,
            n_pos=args.n_pos,
            n_neg=args.n_neg,
            limit=args.limit,
            shard_idx=args.shard_idx,
            num_shards=args.num_shards,
            batches=args.batches,
        )
        if not clips:
            print("[ERR] Zero clips selected for end-to-end VAR run.", flush=True)
            return 1
        print(f"[CLIPS] Selected {len(clips)} clips for end-to-end 4-Ref VAR", flush=True)
        s1_zip = (out_dir / f"stage1_shard{args.shard_idx}.zip") if args.save_stage1_zip else None
        s1_mf = (out_dir / f"stage1_manifest_shard{args.shard_idx}.jsonl") if args.save_stage1_zip else None
        failed_clips_all: list[dict[str, Any]] = []
        s1_records, t_s1_load, t_s1_wall = _execute_stage1(
            clips,
            weights,
            work_tmp,
            vm_dir,
            device,
            args,
            stream_zip_path=s1_zip,
            manifest_jsonl_path=s1_mf,
            cleanup_clip_tmp=False,
            failed_out=failed_clips_all,
        )
        if not s1_records:
            print("[ERR] Stage 1 produced 0 successful records for end-to-end VAR run.", flush=True)
            return 1
        results, t_s2_load, t_s2_wall, gpus_used = _execute_stage2(s1_records, weights, work_tmp, repo_root, device, args)
        jsonl_path = out_dir / f"var_results_shard{args.shard_idx}.jsonl"
        jsonl_path.write_text("\n".join(json.dumps(r) for r in results) + "\n", encoding="utf-8")

        def _mean(key: str) -> float:
            vals = [r["timing_s"][key] for r in results]
            return float(statistics.mean(vals)) if vals else 0.0

        n = len(results)
        s1_eff = t_s1_wall / max(1, n)
        s2_eff = t_s2_wall / max(1, n)
        summary = {
            "stage": "all",
            "device": str(device),
            "gpus_used": gpus_used,
            "n_clips": n,
            "mp_max_side": args.mp_max_side,
            "model_load_s": round(t_s1_load + t_s2_load, 2),
            "stage1_wall_s": round(t_s1_wall, 2),
            "stage2_wall_s": round(t_s2_wall, 2),
            "stage1_sec_per_clip": round(s1_eff, 3),
            "stage2_sec_per_clip": round(s2_eff, 3),
            "mean_stage_breakdown_s": {
                k: round(_mean(k), 3)
                for k in (
                    "pose_worker",
                    "wav_worker",
                    "r2_crop_worker",
                    "r1_inf",
                    "r2_inf",
                    "r3_inf",
                    "ref4_wait_prefetch",
                    "ref4_decode_bg",
                    "ref4_raft_gpu",
                    "ref4_dino_gpu",
                    "ref4_head",
                )
            },
            "verdict_matrix": _summarize_verdicts(results),
        }
        sum_path = out_dir / f"var_summary_shard{args.shard_idx}.json"
        sum_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("\n=== 4-REF VAR SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        return 0
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)



def _resample_rate_preserving_integral(rate_30hz: np.ndarray, target_len: int) -> np.ndarray:
    """Linearly resample a 30Hz rate curve to target_len while preserving sum(rate)."""
    arr = np.asarray(rate_30hz, dtype=np.float32).reshape(-1)
    if target_len <= 0:
        return np.zeros((0,), dtype=np.float32)
    if arr.size == 0:
        return np.zeros((target_len,), dtype=np.float32)
    if arr.size == target_len:
        return np.maximum(0.0, np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)).astype(np.float32)
    x_old = np.linspace(0.0, 1.0, num=arr.size, dtype=np.float64)
    x_new = np.linspace(0.0, 1.0, num=target_len, dtype=np.float64)
    interp = np.interp(x_new, x_old, arr.astype(np.float64)).astype(np.float32)
    interp = np.maximum(0.0, np.nan_to_num(interp, nan=0.0, posinf=0.0, neginf=0.0))
    orig_sum = float(np.maximum(0.0, arr).sum())
    new_sum = float(interp.sum())
    if orig_sum > 1e-6 and new_sum > 1e-6:
        interp = (interp * (orig_sum / new_sum)).astype(np.float32)
    return interp


def run_package_jvf8(args: argparse.Namespace) -> int:
    """Package Stage 1 poses/wavs + Stage 2 4-Ref VAR verdicts into canonical 24-ch JVF8 + targets.npz."""
    import torch

    repo_root = Path(args.repo_root).resolve()
    vm_dir = repo_root / "training" / "vm_pipeline"
    if str(vm_dir) not in sys.path:
        sys.path.insert(0, str(vm_dir))
    import kaggle_merge_extra_train_master as master_merger
    import extract_poses as ep
    import jgt_referee1_pose as ref1_mod
    import jgt_v13_var_4referee_panel as panel_mod

    var_cfg = panel_mod.load_4ref_config()

    stage1_dir = Path(args.stage1_dir).resolve()
    var_dir = Path(args.var_results_dir).resolve()
    weights_dir = resolve_input_dir(args.weights_dir, signature_files=("jgt_v13_full1656_checkpoints.pt",))
    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    prefix = str(args.pack_prefix).strip() or "wave1_ig_reels"

    # Load all Stage 2 VAR verdicts
    var_files = sorted(var_dir.rglob("var_results_shard*.jsonl"))
    if not var_files:
        raise FileNotFoundError(f"No var_results_shard*.jsonl found under {var_dir}")
    verdicts_by_stem: dict[str, dict[str, Any]] = {}
    for vf in var_files:
        for line in vf.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            stem = str(row.get("stem", "")).strip()
            if stem:
                verdicts_by_stem[stem] = row
    print(f"[PKG] Loaded {len(verdicts_by_stem)} VAR verdict rows from {len(var_files)} shard files", flush=True)

    # Load forbidden stems (core170 + holdout26)
    forbidden_stems = master_merger.load_forbidden_stems(repo_root / "training" / "dataset", existing_extra_manifest=None)

    # Load canonical Ref1 neural ensemble (fail-fast, zero physics fallback)
    ref1_ckpt = weights_dir / "jgt_v13_full1656_checkpoints.pt"
    if not ref1_ckpt.is_file():
        raise FileNotFoundError(f"Missing real Ref1 checkpoint: {ref1_ckpt}")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ref1_ens = ref1_mod.load_ref1_ensemble(ref1_ckpt, device=device)

    # Index Stage 1 zips
    zips = sorted(stage1_dir.rglob("stage1_shard*.zip"))
    if not zips:
        raise FileNotFoundError(f"No stage1_shard*.zip found under {stage1_dir}")

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    clip_meta_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    stats = {"gold_pos": 0, "gold_hn": 0, "quarantined": 0, "cross_label": 0, "leak": 0, "bad": 0, "rescored_changed": 0}
    work_tmp = Path(tempfile.mkdtemp(prefix="jgt_pkg_jvf8_"))

    try:
        for zp in zips:
            with zipfile.ZipFile(zp, "r") as zf:
                if "stage1_manifest.jsonl" not in zf.namelist():
                    continue
                for line in zf.read("stage1_manifest.jsonl").decode("utf-8").splitlines():
                    if not line.strip():
                        continue
                    s1 = json.loads(line)
                    stem = str(s1.get("stem", "")).strip()
                    if not stem or stem in seen_stems:
                        continue
                    vrow = verdicts_by_stem.get(stem)
                    if vrow is None:
                        continue
                    seen_stems.add(stem)

                    bucket = str(vrow.get("bucket") or s1.get("bucket") or "").lower()
                    raw_verdict = str(vrow.get("verdict") or "")
                    verdict = raw_verdict
                    gate_reason = str(vrow.get("reason") or "")
                    r1_p = vrow.get("ref1_pose_prob")
                    r2_p = vrow.get("ref2_handle_prob")
                    r2_topk = vrow.get("ref2_topk_prob")
                    if r2_topk is None:
                        r2_topk = vrow.get("ref2_handle_topk_prob")
                    r2_sc = vrow.get("ref2_scale_conf")
                    if r2_sc is None:
                        r2_sc = vrow.get("scale_confidence")
                    r3_p = vrow.get("ref3_whip_prob")
                    r3_ac = vrow.get("ref3_audio_conf")
                    if r3_ac is None:
                        r3_ac = vrow.get("audio_confidence")
                    r4_p = vrow.get("ref4_dinoraft_prob")
                    fin_p = vrow.get("final_prob")

                    if stem.lower() in forbidden_stems:
                        stats["leak"] += 1
                        quarantine_rows.append({"name": stem, "bucket": bucket, "verdict": verdict, "reason": "forbidden_core_or_holdout_leak"})
                        continue
                    if r1_p is None or r2_p is None or r4_p is None:
                        stats["quarantined"] += 1
                        quarantine_rows.append({"name": stem, "bucket": bucket, "verdict": verdict, "reason": "missing_mandatory_referee"})
                        continue

                    dec = panel_mod.evaluate_clip_4ref(
                        pose_prob=float(r1_p),
                        handle_prob=float(r2_p),
                        handle_topk_prob=float(r2_topk) if r2_topk is not None else None,
                        scale_confidence=float(r2_sc) if r2_sc is not None else 1.0,
                        whip_prob=float(r3_p) if r3_p is not None else None,
                        audio_confidence=float(r3_ac) if r3_ac is not None else 0.0,
                        dinoraft_prob=float(r4_p),
                        config=var_cfg,
                        require_mandatory_referees=True,
                    )
                    verdict = str(dec.verdict)
                    fin_p = float(dec.var_prob)
                    gate_reason = str(dec.reason)
                    if verdict != raw_verdict:
                        stats["rescored_changed"] += 1

                    is_clean_pos = (bucket == "pos" and verdict == "GOLD_POSITIVE")
                    is_clean_hn = (bucket == "neg" and verdict == "GOLD_HARD_NEGATIVE")
                    if not (is_clean_pos or is_clean_hn):
                        is_x = (bucket == "neg" and verdict == "GOLD_POSITIVE") or (bucket == "pos" and verdict == "GOLD_HARD_NEGATIVE")
                        if is_x:
                            stats["cross_label"] += 1
                            q_reason = f"cross_label_conflict:{bucket}->{verdict}"
                        else:
                            stats["quarantined"] += 1
                            q_reason = f"var_quarantine:{gate_reason or verdict}"
                        quarantine_rows.append({
                            "name": stem,
                            "bucket": bucket,
                            "verdict": verdict,
                            "reason": q_reason,
                            "ref1_pose_prob": r1_p,
                            "ref2_handle_prob": r2_p,
                            "ref3_whip_prob": r3_p,
                            "ref4_dinoraft_prob": r4_p,
                            "final_prob": fin_p,
                        })
                        continue

                    tsv_arc = f"poses/{stem}.tsv"
                    if tsv_arc not in zf.namelist():
                        stats["bad"] += 1
                        continue
                    tsv_path = work_tmp / f"{stem}.tsv"
                    tsv_path.write_bytes(zf.read(tsv_arc))
                    wav_arc = f"wavs/{stem}.wav"
                    wav_path: Path | None = None
                    if wav_arc in zf.namelist():
                        wav_path = work_tmp / f"{stem}.wav"
                        wav_path.write_bytes(zf.read(wav_arc))

                    try:
                        eff_w = int(s1.get("eff_w") or 720)
                        eff_h = int(s1.get("eff_h") or 1280)
                        wav_for_ep = wav_path if wav_path is not None else (work_tmp / f"{stem}_no_audio.wav")
                        ts, feats = ep.extract_20ch_from_pose_tsv(
                            tsv_path, wav_for_ep, eff_w=eff_w, eff_h=eff_h, has_world_3d=False
                        )
                        t_len = int(len(ts))
                        if t_len < 60 or feats.shape[1] != ep.NUM_CHANNELS:
                            stats["bad"] += 1
                            continue

                        if is_clean_pos:
                            n_30 = max(30, int(round(float(s1.get("dur_s") or (t_len / 30.0)) * 30.0)))
                            f37 = ref1_mod.extract_clip_features_37ch(
                                tsv_path,
                                wav_path,
                                float(s1.get("dur_s") or (t_len / 30.0)),
                            )
                            r1_out = ref1_mod.predict_ref1_ensemble(ref1_ens, f37)
                            target_curve = _resample_rate_preserving_integral(r1_out["pred_rate_30hz"], t_len)
                            gt_jumps = max(1, int(round(float(r1_out["pred_count"]))))
                            tier = "GOLD_POSITIVE"
                            stats["gold_pos"] += 1
                        else:
                            target_curve = np.zeros((t_len,), dtype=np.float32)
                            gt_jumps = 0
                            tier = "GOLD_HARD_NEGATIVE"
                            stats["gold_hn"] += 1

                        name = f"muse_ig_wave1__{stem}"
                        records.append({
                            "name": name,
                            "ts": ts.astype(np.int64),
                            "feats": feats.astype(np.float32),
                            "gt_jumps": gt_jumps,
                            "is_ijrc": 0,
                            "has_3d": 0,
                        })
                        targets_map[name] = target_curve.astype(np.float32)
                        clip_meta_rows.append({
                            "name": name,
                            "tier": tier,
                            "source_tag": f"muse_{s1.get('batch', 'wave1')}",
                            "gt_jumps": gt_jumps,
                            "n_frames": t_len,
                            "var_audit": {
                                "pose_prob": float(r1_p),
                                "ref2_handle_prob": float(r2_p),
                                "ref3_whip_prob": float(r3_p) if r3_p is not None else None,
                                "ref4_dinoraft_prob": float(r4_p),
                                "var_prob": float(fin_p) if fin_p is not None else None,
                                "verdict": verdict,
                                "gate_reason": gate_reason,
                                "eff_w": eff_w,
                                "eff_h": eff_h,
                            },
                        })
                    finally:
                        tsv_path.unlink(missing_ok=True)
                        if wav_path is not None:
                            wav_path.unlink(missing_ok=True)

        bin_path = out_dir / (f"{prefix}.jvxbin" if prefix == "extra_train_master" else f"{prefix}_jvf8_24ch.jvxbin")
        npz_path = out_dir / f"{prefix}_targets.npz"
        mf_path = out_dir / f"{prefix}_manifest.json"
        q_path = out_dir / f"{prefix}_quarantine.json"

        tmp_bin = out_dir / f".{bin_path.name}.tmp"
        ep.write_features_v18_jvxbin(tmp_bin, records)
        tmp_bin.replace(bin_path)

        tmp_npz = out_dir / f".{prefix}_targets.tmp.npz"
        np.savez_compressed(tmp_npz, **targets_map)
        tmp_npz.replace(npz_path)

        q_path.write_text(json.dumps({
            "pack_prefix": prefix,
            "quarantined_total": len(quarantine_rows),
            "cross_label_blocked": stats["cross_label"],
            "clips": quarantine_rows,
        }, indent=2) + "\n", encoding="utf-8")

        summary = {
            "pack_prefix": prefix,
            "silver_tier_enabled": False,
            "gold_pos": stats["gold_pos"],
            "gold_hn": stats["gold_hn"],
            "total_gold": len(records),
            "quarantined": stats["quarantined"],
            "cross_label_blocked": stats["cross_label"],
            "leak_blocked": stats["leak"],
            "bad_skipped": stats["bad"],
            "rescored_changed": stats["rescored_changed"],
            "jvxbin_bytes": bin_path.stat().st_size,
            "targets_npz_bytes": npz_path.stat().st_size,
            "clips": clip_meta_rows,
        }
        mf_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(
            f"[PKG DONE] {bin_path.name} ({bin_path.stat().st_size/1e6:.2f} MB) | "
            f"gold_pos={stats['gold_pos']} gold_hn={stats['gold_hn']} total={len(records)} | "
            f"cross_label_blocked={stats['cross_label']} quarantined={stats['quarantined']} leak={stats['leak']}",
            flush=True,
        )
        return 0
    finally:
        shutil.rmtree(work_tmp, ignore_errors=True)


# ---------------------------------------------------------------------------
# Kaggle REST API Dispatcher (Pure-Python stdlib, Colab -> Kaggle direct)
# ---------------------------------------------------------------------------

def _load_kaggle_creds(explicit_path: str | None = None) -> tuple[str, str]:
    candidates = []
    if explicit_path:
        candidates.append(Path(explicit_path))
    candidates.extend(
        [
            Path("/content/drive/MyDrive/kaggle.json"),
            Path.home() / ".kaggle" / "kaggle.json",
        ]
    )
    for cp in candidates:
        if cp.is_file():
            cred = json.loads(cp.read_text(encoding="utf-8"))
            return str(cred["username"]).strip(), str(cred["key"]).strip()
    raise FileNotFoundError(
        "kaggle.json not found (checked --kaggle-json, /content/drive/MyDrive/kaggle.json, ~/.kaggle/kaggle.json)"
    )


def _kaggle_auth_header(username: str, api_key: str) -> dict[str, str]:
    if api_key.startswith("KGAT_"):
        return {"Authorization": f"Bearer {api_key}"}
    tok = base64.b64encode(f"{username}:{api_key}".encode("utf-8")).decode("ascii")
    return {"Authorization": f"Basic {tok}"}


def _kaggle_req_json(url: str, hdr: dict[str, str], body: dict | None = None, method: str = "GET") -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    h = dict(hdr)
    if data is not None:
        h["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=h, method=method)
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            txt = resp.read().decode("utf-8", errors="replace")
            return resp.status, (json.loads(txt) if txt.strip() else {})
    except urllib.error.HTTPError as e:
        txt = e.read().decode("utf-8", errors="replace")
        try:
            obj = json.loads(txt)
        except Exception:
            obj = {"raw": txt}
        return e.code, obj


def _kaggle_download_bytes(url: str, hdr: dict[str, str]) -> bytes:
    req = urllib.request.Request(url, headers=hdr)
    with urllib.request.urlopen(req, timeout=180) as resp:
        return resp.read()


def _build_kaggle_wrapper_script(stage: str, args: argparse.Namespace, shard_idx: int, num_shards: int) -> str:
    mp4_slug = args.mp4_dataset.split("/")[-1]
    if stage == "ref5":
        ref5_slug = args.ref5_dataset.split("/")[-1]
        cmd = [
            "sys.executable",
            "'-u'",
            "'/tmp/Jumpvex/training/vm_pipeline/jgt_var_runner.py'",
            "'--stage'",
            "'ref5'",
            "'--mp4-root'",
            repr(f"/kaggle/input/{mp4_slug}"),
            "'--out-dir'",
            "'/kaggle/working'",
            "'--shard-idx'",
            repr(str(shard_idx)),
            "'--num-shards'",
            repr(str(num_shards)),
            "'--ref5-model'",
            repr(f"/kaggle/input/{ref5_slug}"),
            "'--ref5-batch-size'",
            repr(str(args.ref5_batch_size)),
        ]
        if args.limit is not None:
            cmd.extend(["'--limit'", repr(str(args.limit))])
        cmd_list = ", ".join(cmd)
        return (
            "import subprocess, sys\n"
            f"subprocess.run(['git', 'clone', '--depth', '1', '--branch', {args.git_branch!r}, {REPO_URL!r}, '/tmp/Jumpvex'], check=True)\n"
            f"subprocess.run([{cmd_list}], check=True)\n"
        )

    if stage == "ref6":
        ref6_slug = args.ref6_dataset.split("/")[-1]
        cmd = [
            "sys.executable",
            "'-u'",
            "'/tmp/Jumpvex/training/vm_pipeline/jgt_var_runner.py'",
            "'--stage'",
            "'ref6'",
            "'--mp4-root'",
            repr(f"/kaggle/input/{mp4_slug}"),
            "'--out-dir'",
            "'/kaggle/working'",
            "'--shard-idx'",
            repr(str(shard_idx)),
            "'--num-shards'",
            repr(str(num_shards)),
            "'--ref6-model'",
            repr(f"/kaggle/input/{ref6_slug}"),
            "'--ref6-keyframes'",
            repr(str(args.ref6_keyframes)),
            "'--ref6-max-edge'",
            repr(str(args.ref6_max_edge)),
            "'--ref6-max-memory'",
            repr(str(args.ref6_max_memory)),
            "'--cascade-skip-neg-thresh'",
            repr(str(args.cascade_skip_neg_thresh)),
        ]
        if args.limit is not None:
            cmd.extend(["'--limit'", repr(str(args.limit))])
        cmd_list = ", ".join(cmd)
        return (
            "import subprocess, sys\n"
            "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', '-U', 'bitsandbytes', 'accelerate', 'transformers>=4.51.0'], check=True)\n"
            f"subprocess.run(['git', 'clone', '--depth', '1', '--branch', {args.git_branch!r}, {REPO_URL!r}, '/tmp/Jumpvex'], check=True)\n"
            f"subprocess.run([{cmd_list}], check=True)\n"
        )

    weights_slug = args.weights_dataset.split("/")[-1]
    cmd = [
        "sys.executable",
        "'-u'",
        "'/tmp/Jumpvex/training/vm_pipeline/jgt_var_runner.py'",
        "'--stage'",
        repr(stage),
        "'--repo-root'",
        "'/tmp/Jumpvex'",
        "'--weights-dir'",
        repr(f"/kaggle/input/{weights_slug}"),
        "'--mp4-root'",
        repr(f"/kaggle/input/{mp4_slug}"),
        "'--out-dir'",
        "'/kaggle/working'",
        "'--shard-idx'",
        repr(str(shard_idx)),
        "'--num-shards'",
        repr(str(num_shards)),
        "'--mp-max-side'",
        repr(str(args.mp_max_side)),
        "'--max-dur-s'",
        repr(str(args.max_dur_s)),
    ]
    if stage == "cpu":
        cmd.extend(["'--s1-workers'", repr(str(args.s1_workers))])
        if args.n_pos is not None:
            cmd.extend(["'--n-pos'", repr(str(args.n_pos))])
        if args.n_neg is not None:
            cmd.extend(["'--n-neg'", repr(str(args.n_neg))])
        if args.limit is not None:
            cmd.extend(["'--limit'", repr(str(args.limit))])
        if args.batches:
            cmd.append("'--batches'")
            cmd.extend(repr(b) for b in args.batches)
    else:
        cmd.extend(
            [
                "'--stage1-dir'",
                "'/kaggle/input'",
                "'--raft-batch'",
                repr(str(args.raft_batch)),
                "'--dino-batch'",
                repr(str(args.dino_batch)),
            ]
        )

    cmd_list = ", ".join(cmd)
    install_line = (
        ""
        if stage == "gpu"
        else "subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'onnxruntime', 'mediapipe'], check=True)\n"
    )
    return (
        "import subprocess, sys\n"
        f"{install_line}"
        f"subprocess.run(['git', 'clone', '--depth', '1', '--branch', {args.git_branch!r}, {REPO_URL!r}, '/tmp/Jumpvex'], check=True)\n"
        f"subprocess.run([{cmd_list}], check=True)\n"
    )


def _kernel_titles_and_slugs(prefix: str, stage: str, num_shards: int) -> list[tuple[int, str, str]]:
    out: list[tuple[int, str, str]] = []
    tag = {"cpu": "CPU", "package": "PKG", "gpu": "GPU", "ref5": "REF5", "ref6": "REF6"}.get(stage, stage.upper())
    for s in range(num_shards):
        title = f"{prefix} {tag} S{s}"
        out.append((s, _kebab_slug(title), title))
    return out


def run_dispatch_kaggle(args: argparse.Namespace) -> int:
    username, api_key = _load_kaggle_creds(args.kaggle_json)
    hdr = _kaggle_auth_header(username, api_key)
    action = args.kaggle_action
    prefix = args.kaggle_title_prefix.strip()

    if action == "push-cpu":
        n_shards = args.num_shards
        if n_shards > 5:
            print("[ERR] Kaggle allows max 5 concurrent batch CPU sessions (--num-shards <= 5).", flush=True)
            return 1
        jobs = _kernel_titles_and_slugs(prefix, "cpu", n_shards)
        ok = 0
        for s_idx, slug, title in jobs:
            payload = {
                "slug": f"{username}/{slug}",
                "newTitle": title,
                "text": _build_kaggle_wrapper_script("cpu", args, s_idx, n_shards),
                "language": "python",
                "kernelType": "script",
                "isPrivate": True,
                "enableGpu": False,
                "enableTpu": False,
                "enableInternet": True,
                "datasetDataSources": [args.mp4_dataset, args.weights_dataset],
                "competitionDataSources": [],
                "kernelDataSources": [],
                "modelDataSources": [],
            }
            code, resp = _kaggle_req_json("https://www.kaggle.com/api/v1/kernels/push", hdr, payload, method="POST")
            ver = int(resp.get("versionNumber") or resp.get("version_number") or 0)
            err = resp.get("error") or resp.get("errorNullable") or resp.get("invalidDatasetSources")
            has_err = bool(resp.get("hasError"))
            if code in (200, 201) and not err and not has_err and ver > 0:
                print(f"[OK] CPU S{s_idx} pushed -> {username}/{slug} (v{ver})", flush=True)
                ok += 1
            else:
                print(f"[ERR] CPU S{s_idx} push rejected (HTTP {code}): {resp}", flush=True)
        return 0 if ok == n_shards else 1

    if action == "push-gpu":
        n_gpu = args.num_shards
        if n_gpu > 2:
            print("[ERR] Kaggle allows max 2 concurrent GPU sessions (--num-shards <= 2).", flush=True)
            return 1
        cpu_jobs = _kernel_titles_and_slugs(prefix, "cpu", args.cpu_shards)
        cpu_kernel_refs = [f"{username}/{slug}" for _, slug, _ in cpu_jobs]
        gpu_jobs = _kernel_titles_and_slugs(prefix, "gpu", n_gpu)
        ok = 0
        for s_idx, slug, title in gpu_jobs:
            payload = {
                "slug": f"{username}/{slug}",
                "newTitle": title,
                "text": _build_kaggle_wrapper_script("gpu", args, s_idx, n_gpu),
                "language": "python",
                "kernelType": "script",
                "isPrivate": True,
                "enableGpu": True,
                "machineShape": "Gpu",
                "enableTpu": False,
                "enableInternet": True,
                "datasetDataSources": [args.mp4_dataset, args.weights_dataset],
                "competitionDataSources": [],
                "kernelDataSources": cpu_kernel_refs,
                "modelDataSources": [],
            }
            code, resp = _kaggle_req_json("https://www.kaggle.com/api/v1/kernels/push", hdr, payload, method="POST")
            ver = int(resp.get("versionNumber") or resp.get("version_number") or 0)
            err = resp.get("error") or resp.get("errorNullable") or resp.get("invalidDatasetSources")
            has_err = bool(resp.get("hasError"))
            if code in (200, 201) and not err and not has_err and ver > 0:
                print(f"[OK] GPU T4 S{s_idx} pushed -> {username}/{slug} (v{ver})", flush=True)
                ok += 1
            else:
                print(f"[ERR] GPU T4 S{s_idx} push rejected (HTTP {code}): {resp}", flush=True)
        return 0 if ok == n_gpu else 1

    if action in ("push-ref5", "push-ref6"):
        n_gpu = args.num_shards
        if n_gpu > 2:
            print("[ERR] Kaggle allows max 2 concurrent GPU sessions (--num-shards <= 2).", flush=True)
            return 1
        ref_stage = "ref5" if action == "push-ref5" else "ref6"
        ref_dataset = args.ref5_dataset if ref_stage == "ref5" else args.ref6_dataset
        ref_jobs = _kernel_titles_and_slugs(prefix, ref_stage, n_gpu)
        ok = 0
        for s_idx, slug, title in ref_jobs:
            payload = {
                "slug": f"{username}/{slug}",
                "newTitle": title,
                "text": _build_kaggle_wrapper_script(ref_stage, args, s_idx, n_gpu),
                "language": "python",
                "kernelType": "script",
                "isPrivate": True,
                "enableGpu": True,
                "machineShape": "Gpu",
                "enableTpu": False,
                "enableInternet": True,
                "datasetDataSources": [args.mp4_dataset, ref_dataset],
                "competitionDataSources": [],
                "kernelDataSources": [],
                "modelDataSources": [],
            }
            code, resp = _kaggle_req_json("https://www.kaggle.com/api/v1/kernels/push", hdr, payload, method="POST")
            ver = int(resp.get("versionNumber") or resp.get("version_number") or 0)
            err = resp.get("error") or resp.get("errorNullable") or resp.get("invalidDatasetSources")
            has_err = bool(resp.get("hasError"))
            if code in (200, 201) and not err and not has_err and ver > 0:
                print(f"[OK] {ref_stage.upper()} GPU T4 S{s_idx} pushed -> {username}/{slug} (v{ver})", flush=True)
                ok += 1
            else:
                print(f"[ERR] {ref_stage.upper()} GPU T4 S{s_idx} push rejected (HTTP {code}): {resp}", flush=True)
        return 0 if ok == n_gpu else 1

    if action == "push-package":
        cpu_jobs = _kernel_titles_and_slugs(prefix, "cpu", args.cpu_shards)
        gpu_jobs = _kernel_titles_and_slugs(prefix, "gpu", args.num_shards)
        kernel_refs = [f"{username}/{slug}" for _, slug, _ in cpu_jobs] + [
            f"{username}/{slug}" for _, slug, _ in gpu_jobs
        ]
        _, pkg_slug, pkg_title = _kernel_titles_and_slugs(prefix, "package", 1)[0]
        weights_slug = args.weights_dataset.split("/")[-1]
        wrapper = (
            "import subprocess, sys\n"
            f"subprocess.run(['git', 'clone', '--depth', '1', '--branch', {args.git_branch!r}, {REPO_URL!r}, '/tmp/Jumpvex'], check=True)\n"
            "subprocess.run([sys.executable, '-u', '/tmp/Jumpvex/training/vm_pipeline/jgt_var_runner.py', "
            "'--stage', 'package-jvf8', '--repo-root', '/tmp/Jumpvex', "
            "'--stage1-dir', '/kaggle/input', '--var-results-dir', '/kaggle/input', "
            f"'--weights-dir', '/kaggle/input/{weights_slug}', '--out-dir', '/kaggle/working', "
            f"'--pack-prefix', {args.pack_prefix!r}], check=True)\n"
        )
        payload = {
            "slug": f"{username}/{pkg_slug}",
            "newTitle": pkg_title,
            "text": wrapper,
            "language": "python",
            "kernelType": "script",
            "isPrivate": True,
            "enableGpu": False,
            "enableTpu": False,
            "enableInternet": True,
            "datasetDataSources": [args.weights_dataset],
            "competitionDataSources": [],
            "kernelDataSources": kernel_refs,
            "modelDataSources": [],
        }
        code, resp = _kaggle_req_json("https://www.kaggle.com/api/v1/kernels/push", hdr, payload, method="POST")
        ver = int(resp.get("versionNumber") or resp.get("version_number") or 0)
        err = resp.get("error") or resp.get("errorNullable") or resp.get("invalidDatasetSources")
        has_err = bool(resp.get("hasError"))
        if code in (200, 201) and not err and not has_err and ver > 0:
            print(f"[OK] PKG CPU pushed -> {username}/{pkg_slug} (v{ver}) | mounts={len(kernel_refs)} kernels", flush=True)
            return 0
        print(f"[ERR] PKG CPU push rejected (HTTP {code}): {resp}", flush=True)
        return 1

    target_stage = args.kaggle_target
    jobs = _kernel_titles_and_slugs(prefix, target_stage, args.num_shards)

    if action == "status":
        for s_idx, slug, _ in jobs:
            url = f"https://www.kaggle.com/api/v1/kernels/status?userName={username}&kernelSlug={slug}"
            code, resp = _kaggle_req_json(url, hdr, method="GET")
            st = str(resp.get("status") or f"HTTP_{code}")
            fail = str(resp.get("failureMessage") or "")
            print(f"  [{target_stage.upper()} S{s_idx}] {slug}: {st}" + (f" | {fail}" if fail else ""), flush=True)
        return 0

    if action == "poll":
        t0 = time.time()
        while True:
            done_cnt = 0
            err_cnt = 0
            for s_idx, slug, _ in jobs:
                url = f"https://www.kaggle.com/api/v1/kernels/status?userName={username}&kernelSlug={slug}"
                code, resp = _kaggle_req_json(url, hdr, method="GET")
                st = str(resp.get("status") or f"HTTP_{code}")
                st_u = st.upper()
                fail = str(resp.get("failureMessage") or "")
                elapsed = int(time.time() - t0)
                print(f"  [{elapsed:4d}s] [{target_stage.upper()} S{s_idx}] {slug}: {st}" + (f" | {fail}" if fail else ""), flush=True)
                if "COMPLETE" in st_u:
                    done_cnt += 1
                elif "ERROR" in st_u or "CANCEL" in st_u:
                    err_cnt += 1
            if done_cnt + err_cnt == len(jobs):
                return 0 if err_cnt == 0 else 1
            time.sleep(max(5, args.poll_interval))

    if action == "download":
        out_dir = Path(args.out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        downloaded = 0
        for s_idx, slug, _ in jobs:
            out_url = f"https://www.kaggle.com/api/v1/kernels/output?userName={username}&kernelSlug={slug}"
            code, resp = _kaggle_req_json(out_url, hdr, method="GET")
            if code != 200:
                print(f"[ERR] Failed to list outputs for {slug} (HTTP {code})", flush=True)
                continue
            log_raw = resp.get("log")
            if log_raw:
                try:
                    events = json.loads(log_raw)
                    stdout_lines = [
                        str(ev.get("data", ""))
                        for ev in events
                        if isinstance(ev, dict) and ev.get("stream_name") == "stdout"
                    ]
                    (out_dir / f"{slug}_stdout.log").write_text("".join(stdout_lines), encoding="utf-8")
                except Exception:
                    pass
            for fobj in resp.get("files") or []:
                fname = str(fobj.get("fileName") or "")
                furl = str(fobj.get("url") or "")
                if not fname or not furl:
                    continue
                if fname.endswith((".json", ".jsonl", ".zip", ".jvxbin", ".npz")):
                    raw = _kaggle_download_bytes(furl, hdr)
                    dest = out_dir / fname
                    dest.write_bytes(raw)
                    print(f"[DL] {slug} -> {dest} ({len(raw):,} B)", flush=True)
                    downloaded += 1
        return 0 if downloaded > 0 else 1

    print(f"[ERR] Unsupported --kaggle-action: {action}", flush=True)
    return 1


def run_ref5_stage(args: argparse.Namespace) -> int:
    vm_dir = str(Path(__file__).resolve().parent)
    if vm_dir not in sys.path:
        sys.path.insert(0, vm_dir)
    import jgt_referee5_vjepa  # lazy import so cpu/gpu stages stay lightweight

    mp4_dir = str(resolve_input_dir(args.mp4_root)) if args.mp4_root else str(args.mp4_root)
    argv = [
        "--video-dir",
        mp4_dir,
        "--out-dir",
        str(args.out_dir),
        "--shard-idx",
        str(args.shard_idx),
        "--num-shards",
        str(args.num_shards),
        "--limit",
        str(args.limit if args.limit is not None else 0),
        "--batch-size",
        str(args.ref5_batch_size),
    ]
    if args.ref5_model:
        argv.extend(["--model", str(args.ref5_model)])
    if args.dry_run:
        argv.append("--dry-run")
    return jgt_referee5_vjepa.main(argv)


def run_ref6_stage(args: argparse.Namespace) -> int:
    vm_dir = str(Path(__file__).resolve().parent)
    if vm_dir not in sys.path:
        sys.path.insert(0, vm_dir)
    import jgt_referee6_qwen_vl  # lazy import so cpu/gpu stages stay lightweight

    mp4_dir = str(resolve_input_dir(args.mp4_root)) if args.mp4_root else str(args.mp4_root)
    argv = [
        "--video-dir",
        mp4_dir,
        "--out-dir",
        str(args.out_dir),
        "--shard-idx",
        str(args.shard_idx),
        "--num-shards",
        str(args.num_shards),
        "--limit",
        str(args.limit if args.limit is not None else 0),
        "--keyframes",
        str(args.ref6_keyframes),
        "--max-edge",
        str(args.ref6_max_edge),
        "--max-memory",
        str(args.ref6_max_memory),
        "--cascade-skip-neg-thresh",
        str(args.cascade_skip_neg_thresh),
    ]
    if args.ref6_model:
        argv.extend(["--model", str(args.ref6_model)])
    if args.stage1_hints:
        argv.extend(["--stage1-hints", str(args.stage1_hints)])
    if args.dry_run:
        argv.append("--dry-run")
    return jgt_referee6_qwen_vl.main(argv)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Jumpvex Canonical 6-Referee Cloud VAR Runner & Kaggle Dispatcher")
    p.add_argument(
        "--stage",
        required=True,
        choices=["cpu", "gpu", "all", "dispatch-kaggle", "package-jvf8", "ref5", "ref6"],
    )
    p.add_argument("--var-results-dir", default="")
    p.add_argument("--pack-prefix", default="wave1_ig_reels")
    p.add_argument("--repo-root", default="/content/Jumpvex")
    p.add_argument("--weights-dir", default="/content/drive/MyDrive/Jumpvex/AI GLOBAL")
    p.add_argument("--mp4-root", default="/content/drive/MyDrive/Jumpvex/mp4")
    p.add_argument("--stage1-dir", default="/kaggle/input")
    p.add_argument("--out-dir", default="/content/drive/MyDrive/Jumpvex/experiments/var_run")
    p.add_argument("--pose-model", default="")
    p.add_argument("--batches", nargs="*", default=None)
    p.add_argument("--n-pos", type=int, default=None)
    p.add_argument("--n-neg", type=int, default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--shard-idx", type=int, default=0)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--max-dur-s", type=float, default=0.0)
    p.add_argument("--mp-max-side", type=int, default=DEFAULT_MP_MAX_SIDE)
    p.add_argument("--s1-workers", type=int, default=2)
    p.add_argument("--raft-batch", type=int, default=32)
    p.add_argument("--dino-batch", type=int, default=64)
    p.add_argument("--save-stage1-zip", action="store_true")

    # Referee 5 (V-JEPA 2.1) & Referee 6 (Qwen3.8-27B 4-bit) flags
    p.add_argument("--ref5-model", default="")
    p.add_argument("--ref5-batch-size", type=int, default=1)
    p.add_argument("--ref6-model", default="")
    p.add_argument("--ref6-keyframes", type=int, default=10)
    p.add_argument("--ref6-max-edge", type=int, default=448)
    p.add_argument("--ref6-max-memory", default="0:13GiB,1:14.2GiB")
    p.add_argument("--cascade-skip-neg-thresh", type=float, default=0.0)
    p.add_argument("--stage1-hints", default="")
    p.add_argument("--dry-run", action="store_true")

    # Kaggle dispatcher flags
    p.add_argument(
        "--kaggle-action",
        default="status",
        choices=["push-cpu", "push-gpu", "push-package", "push-ref5", "push-ref6", "status", "poll", "download"],
    )
    p.add_argument("--kaggle-target", default="cpu", choices=["cpu", "gpu", "package", "ref5", "ref6"])
    p.add_argument("--kaggle-json", default="")
    p.add_argument("--kaggle-title-prefix", default="Jumpvex VAR Smoke")
    p.add_argument("--mp4-dataset", default=DEFAULT_MP4_DATASET)
    p.add_argument("--weights-dataset", default=DEFAULT_WEIGHTS_DATASET)
    p.add_argument("--ref5-dataset", default=DEFAULT_REF5_DATASET)
    p.add_argument("--ref6-dataset", default=DEFAULT_REF6_DATASET)
    p.add_argument("--cpu-shards", type=int, default=1)
    p.add_argument("--git-branch", default="main")
    p.add_argument("--poll-interval", type=int, default=15)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "dispatch-kaggle":
        return run_dispatch_kaggle(args)
    if args.stage == "package-jvf8":
        return run_package_jvf8(args)
    if args.stage == "ref5":
        return run_ref5_stage(args)
    if args.stage == "ref6":
        return run_ref6_stage(args)
    return run_local_stage(args)


if __name__ == "__main__":
    raise SystemExit(main())
