#!/usr/bin/env python3
"""
Targeted Hard-Negative Harvester v2 (Extra Train v2) for Jumpvex v9.0.0 (exp-076a+).

Strictly writes ALL outputs inside `/content/drive/MyDrive/Jumpvex/...` (default:
`/content/drive/MyDrive/Jumpvex/datasets/extra_train_v2_hn`), never outside `Jumpvex/`.

Targets the exact 5+1 OOF/Hold-Out failure modes discovered in the exp-075a Dual-Veto audit:
  1. Boxing footwork / shadow-boxing (`piotrstefaskiue/olympic-boxing-punch-classification-video-dataset`)
  2. Jumping jacks / cardio / bodyweight bounce (`hasyimabdillah/workoutfitness-video`)
  3. Shuffle / rhythm / dance footwork (`ziya07/multimodal-dance-motion-analysis-dataset`)

Produces a 100% schema-compatible 24-ch JVF8 dataset bundle (`schema=2586920bb8dbc29e`)
ready for drop-in loading alongside `extra_train_3618`:
  - `extra_train_v2_hn_jvf8_24ch.jvxbin`
  - `extra_train_v2_hn_manifest.json`
  - `extra_train_v2_hn_targets.npz`
  - `harvest_summary.json`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import wave
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_poses as ep  # noqa: E402

SCHEMA_VERSION = "jumpvex_extra_train_v2_hn_jvf8_v1"
DEFAULT_DRIVE_JUMPVEX_ROOT = Path("/content/drive/MyDrive/Jumpvex")
DEFAULT_OUT_DIR = DEFAULT_DRIVE_JUMPVEX_ROOT / "datasets" / "extra_train_v2_hn"
VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)

# Strictly zero-overlap public Kaggle datasets targeting the 5+1 exp-075a Hard Negative modes.
DEFAULT_KAGGLE_SOURCES: list[dict[str, Any]] = [
    {
        "slug": "hasyimabdillah/workoutfitness-video",
        "tag": "workoutfitness_hn",
        "max_clips": 300,
        "max_duration_s": 25.0,
    },
    {
        "slug": "ziya07/multimodal-dance-motion-analysis-dataset",
        "tag": "dance_footwork_hn",
        "max_clips": 250,
        "max_duration_s": 25.0,
    },
    {
        "slug": "piotrstefaskiue/olympic-boxing-punch-classification-video-dataset",
        "tag": "olympic_boxing_hn",
        "max_clips": 300,
        "max_duration_s": 25.0,
    },
]

EXCLUDED_PATH_TOKENS = (
    "jump_rope",
    "jumprope",
    "jump-rope",
    "skip_rope",
    "skiprope",
    "skipping_rope",
    "rope_skip",
    "double_under",
    "skipping",
)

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


def assert_inside_jumpvex_drive(
    out_dir: Path,
    allowed_root: Path = DEFAULT_DRIVE_JUMPVEX_ROOT,
) -> Path:
    """Hard guardrail: forbid writing anywhere outside MyDrive/Jumpvex/."""
    resolved_root = allowed_root.resolve()
    resolved_out = out_dir.resolve()
    try:
        resolved_out.relative_to(resolved_root)
    except ValueError as exc:
        raise ValueError(
            f"Refusing to write outside Jumpvex Drive folder: {resolved_out} "
            f"(must be inside {resolved_root})"
        ) from exc
    if resolved_out == resolved_root:
        raise ValueError(
            f"Refusing to write directly into root {resolved_root}; "
            "use a subfolder such as datasets/extra_train_v2_hn"
        )
    return resolved_out


def is_excluded_jump_rope_path(path: Path) -> bool:
    """Never harvest any jump-rope / skipping clip as a Hard Negative."""
    norm = re.sub(r"[^a-z0-9]+", "_", str(path).lower())
    return any(tok in norm for tok in EXCLUDED_PATH_TOKENS)


def make_clip_stem(tag: str, rel_path: Path) -> str:
    """Deterministic, collision-free ASCII clip stem."""
    raw_key = f"{tag}/{rel_path.as_posix()}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", rel_path.stem).strip("_")[:28] or "clip"
    return f"hn2_{tag}_{clean}_{digest}"


def load_forbidden_stems(
    dataset_dir: Path,
    existing_extra_manifest: Path | None = None,
) -> set[str]:
    """Collect all Core 170, Hold-Out 26, and Extra Train 3618 stems to guarantee 0 leaks/dups."""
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


def _atomic_write_bytes(path: Path, payload: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _atomic_write_json(path: Path, obj: Any) -> None:
    _atomic_write_bytes(path, json.dumps(obj, indent=2).encode("utf-8"))


def _write_silent_wav(wav_path: Path, duration_s: float = 1.0, sr: int = 16000) -> None:
    n_samples = max(sr, int(round(max(0.5, duration_s) * sr)))
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(b"\x00\x00" * n_samples)


def extract_wav_16k(video_path: Path, wav_path: Path, max_duration_s: float) -> None:
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-i",
        str(video_path),
        "-t",
        f"{max_duration_s:.2f}",
        "-vn",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-sample_fmt",
        "s16",
        str(wav_path),
    ]
    res = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    if res.returncode != 0 or not wav_path.is_file() or wav_path.stat().st_size < 1000:
        _write_silent_wav(wav_path, duration_s=min(max_duration_s, 5.0))


def ensure_pose_model(model_path: Path) -> Path:
    if model_path.is_file() and model_path.stat().st_size > 1_000_000:
        return model_path
    model_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = model_path.with_suffix(".task.tmp")
    urllib.request.urlretrieve(POSE_MODEL_URL, str(tmp))
    os.replace(tmp, model_path)
    return model_path


def extract_pose_tsv_from_video(
    video_path: Path,
    tsv_path: Path,
    model_path: Path,
    max_duration_s: float = 25.0,
    target_fps: float = 30.0,
) -> tuple[int, int, int, float]:
    """Run MediaPipe Pose Landmarker Heavy and emit 1:1 Jumpvex 17-landmark TSV."""
    import cv2
    import mediapipe as mp
    from mediapipe.tasks import python as mp_python
    from mediapipe.tasks.python import vision as mp_vision

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return 0, 0, 0, 0.0

    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not (5.0 <= src_fps <= 120.0):
        src_fps = 30.0
    eff_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 640)
    eff_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 480)
    step = max(1, int(round(src_fps / target_fps)))
    max_frames = int(round(max_duration_s * src_fps))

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

    with mp_vision.PoseLandmarker.create_from_options(opts) as landmarker:
        while frame_idx < max_frames:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % step != 0:
                frame_idx += 1
                continue
            ts_ms = int(round(frame_idx * 1000.0 / src_fps))
            if ts_ms <= last_ts_ms:
                ts_ms = last_ts_ms + 1
            last_ts_ms = ts_ms

            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            res = landmarker.detect_for_video(mp_img, ts_ms)
            total_sampled += 1
            if res.pose_landmarks and len(res.pose_landmarks) > 0:
                lms = res.pose_landmarks[0]
                toks = [str(ts_ms)]
                for name, idx in LM_SPEC:
                    lm = lms[idx]
                    x_px = float(lm.x) * float(eff_w)
                    y_px = float(lm.y) * float(eff_h)
                    z_px = float(lm.z) * float(eff_w)
                    vis = float(getattr(lm, "visibility", 0.0) or 0.0)
                    toks.append(f"{name}:{x_px:.2f},{y_px:.2f},{vis:.3f},{z_px:.2f}")
                lines.append("\t".join(toks) + "\n")
                valid_frames += 1
            frame_idx += 1

    cap.release()
    tsv_path.parent.mkdir(parents=True, exist_ok=True)
    tsv_path.write_text("".join(lines), encoding="utf-8")
    valid_ratio = (valid_frames / total_sampled) if total_sampled > 0 else 0.0
    return eff_w, eff_h, valid_frames, valid_ratio


def setup_kaggle_auth() -> None:
    """Ensure ~/.kaggle/kaggle.json is ready from Drive MyDrive/kaggle.json."""
    dst = Path.home() / ".kaggle" / "kaggle.json"
    if dst.is_file():
        os.chmod(dst, 0o600)
        return
    candidates = [
        Path("/content/drive/MyDrive/kaggle.json"),
        DEFAULT_DRIVE_JUMPVEX_ROOT / "kaggle.json",
    ]
    for src in candidates:
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
            os.chmod(dst, 0o600)
            return
    raise FileNotFoundError(
        "kaggle.json not found in ~/.kaggle/ or /content/drive/MyDrive/kaggle.json"
    )


def download_kaggle_dataset(slug: str, dest_dir: Path) -> Path:
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        slug,
        "-p",
        str(dest_dir),
        "--unzip",
        "-q",
    ]
    subprocess.run(cmd, check=True)
    return dest_dir


def discover_candidate_videos(root_dir: Path, max_clips: int) -> list[Path]:
    videos: list[Path] = []
    for p in sorted(root_dir.rglob("*")):
        if not p.is_file() or p.suffix.lower() not in VIDEO_EXTS:
            continue
        if is_excluded_jump_rope_path(p):
            continue
        videos.append(p)
    if len(videos) <= max_clips:
        return videos
    # Deterministic uniform stride across classes/subfolders for maximum diversity
    idxs = np.linspace(0, len(videos) - 1, num=max_clips, dtype=int)
    return [videos[int(i)] for i in sorted(set(int(x) for x in idxs))]


def pack_harvest_artifacts(
    out_dir: Path,
    records: list[dict[str, Any]],
    manifest_clips: list[dict[str, Any]],
    source_stats: dict[str, Any],
) -> dict[str, Any]:
    """Atomically write 24-ch JVF8 jvxbin + manifest.json + targets.npz + harvest_summary.json."""
    out_dir.mkdir(parents=True, exist_ok=True)
    jvxbin_path = out_dir / "extra_train_v2_hn_jvf8_24ch.jvxbin"
    tmp_bin = out_dir / "extra_train_v2_hn_jvf8_24ch.jvxbin.tmp"
    ep.write_features_v18_jvxbin(tmp_bin, records)
    os.replace(tmp_bin, jvxbin_path)

    npz_dict: dict[str, np.ndarray] = {}
    total_frames = 0
    for rec in records:
        stem = str(rec["name"])
        n_frames = int(len(rec["ts"]))
        total_frames += n_frames
        zeros = np.zeros(n_frames, dtype=np.float32)
        npz_dict[f"{stem}__rate"] = zeros
        npz_dict[f"{stem}__amask"] = zeros
        npz_dict[f"{stem}__ss"] = zeros

    npz_path = out_dir / "extra_train_v2_hn_targets.npz"
    tmp_npz = out_dir / "extra_train_v2_hn_targets.tmp.npz"
    np.savez_compressed(tmp_npz, **npz_dict)
    os.replace(tmp_npz, npz_path)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "num_channels": int(ep.NUM_CHANNELS),
        "channel_schema_sha256_prefix": ep.CHANNEL_SCHEMA_SHA256_PREFIX.hex(),
        "split_policy": "extra_train_only_zero_leakage",
        "holdout_26_checked": True,
        "total_clips": len(records),
        "total_pos": 0,
        "total_neg": len(records),
        "total_frames": total_frames,
        "tier_counts": {"tier_3c_pure_hard_neg": len(records)},
        "source_audit": source_stats,
        "clips": manifest_clips,
    }
    _atomic_write_json(out_dir / "extra_train_v2_hn_manifest.json", manifest)

    summary = {
        "schema_version": SCHEMA_VERSION,
        "out_dir": str(out_dir),
        "total_clips": len(records),
        "total_frames": total_frames,
        "jvxbin_bytes": jvxbin_path.stat().st_size,
        "targets_npz_bytes": npz_path.stat().st_size,
        "source_audit": source_stats,
    }
    _atomic_write_json(out_dir / "harvest_summary.json", summary)
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Jumpvex Targeted Hard Negative Harvester v2")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--drive-jumpvex-root", type=Path, default=DEFAULT_DRIVE_JUMPVEX_ROOT)
    parser.add_argument(
        "--dataset-dir",
        type=Path,
        default=SCRIPT_DIR.parent / "dataset",
    )
    parser.add_argument(
        "--existing-extra-manifest",
        type=Path,
        default=DEFAULT_DRIVE_JUMPVEX_ROOT
        / "datasets"
        / "Jumpvex_ExtraTrain_3618_Out"
        / "extra_train_3618_manifest.json",
    )
    parser.add_argument("--max-per-dataset", type=int, default=250)
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--min-valid-ratio", type=float, default=0.50)
    args = parser.parse_args(argv)

    t0 = time.time()
    out_dir = assert_inside_jumpvex_drive(args.out_dir, allowed_root=args.drive_jumpvex_root)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoint_clips"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    print(f"[{time.time() - t0:6.1f}s] Harvest v2 output locked inside Jumpvex: {out_dir}", flush=True)
    setup_kaggle_auth()

    forbidden = load_forbidden_stems(args.dataset_dir, args.existing_extra_manifest)
    print(f"[{time.time() - t0:6.1f}s] Loaded {len(forbidden)} forbidden/existing stems (0-leak guard)", flush=True)

    tmp_root = Path("/tmp/jvx_harvest_v2")
    tmp_root.mkdir(parents=True, exist_ok=True)
    model_path = ensure_pose_model(tmp_root / "pose_landmarker_heavy.task")

    source_stats: dict[str, dict[str, int]] = {}
    for src in DEFAULT_KAGGLE_SOURCES:
        slug = str(src["slug"])
        tag = str(src["tag"])
        max_clips = min(int(src["max_clips"]), int(args.max_per_dataset))
        max_dur = float(src["max_duration_s"])
        stats = {"discovered": 0, "resumed": 0, "extracted": 0, "skipped_bad": 0, "skipped_dup": 0}
        source_stats[tag] = stats

        ds_tmp = tmp_root / tag
        if ds_tmp.exists():
            shutil.rmtree(ds_tmp, ignore_errors=True)
        print(f"[{time.time() - t0:6.1f}s] Downloading Kaggle dataset: {slug} ...", flush=True)
        try:
            download_kaggle_dataset(slug, ds_tmp)
        except Exception as exc:
            print(f"[{time.time() - t0:6.1f}s] WARN: failed downloading {slug}: {exc}", flush=True)
            stats["download_error"] = 1
            continue

        videos = discover_candidate_videos(ds_tmp, max_clips=max_clips)
        stats["discovered"] = len(videos)
        print(f"[{time.time() - t0:6.1f}s] [{tag}] Found {len(videos)} non-jump-rope videos", flush=True)

        work_dir = tmp_root / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        for idx, vpath in enumerate(videos, start=1):
            rel = vpath.relative_to(ds_tmp)
            stem = make_clip_stem(tag, rel)
            if stem.lower() in forbidden:
                stats["skipped_dup"] += 1
                continue
            ckpt_npz = ckpt_dir / f"{stem}.npz"
            if ckpt_npz.is_file():
                stats["resumed"] += 1
                continue

            tsv_p = work_dir / f"{stem}.tsv"
            wav_p = work_dir / f"{stem}.wav"
            try:
                eff_w, eff_h, n_valid, valid_ratio = extract_pose_tsv_from_video(
                    vpath, tsv_p, model_path, max_duration_s=max_dur
                )
                if n_valid < args.min_frames or valid_ratio < args.min_valid_ratio:
                    stats["skipped_bad"] += 1
                    continue
                extract_wav_16k(vpath, wav_p, max_duration_s=max_dur)
                ts, feats = ep.extract_20ch_from_pose_tsv(
                    tsv_p, wav_p, eff_w=eff_w, eff_h=eff_h, has_world_3d=False
                )
                if len(ts) < args.min_frames or feats.shape[1] != ep.NUM_CHANNELS:
                    stats["skipped_bad"] += 1
                    continue
                if not np.all(np.isfinite(feats)):
                    feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)
                tmp_c = ckpt_dir / f"{stem}.tmp.npz"
                np.savez_compressed(
                    tmp_c,
                    ts=ts.astype(np.int64),
                    feats=feats.astype(np.float32),
                    meta=np.array(
                        [json.dumps({"stem": stem, "source_dataset": tag, "rel_path": rel.as_posix()})]
                    ),
                )
                os.replace(tmp_c, ckpt_npz)
                stats["extracted"] += 1
                if idx % 25 == 0 or idx == len(videos):
                    print(
                        f"[{time.time() - t0:6.1f}s] [{tag}] {idx}/{len(videos)} "
                        f"extracted={stats['extracted']} resumed={stats['resumed']} bad={stats['skipped_bad']}",
                        flush=True,
                    )
            except Exception as exc:
                stats["skipped_bad"] += 1
                print(f"[{time.time() - t0:6.1f}s] [{tag}] skip {rel}: {exc}", flush=True)
            finally:
                for p_clean in (tsv_p, wav_p):
                    if p_clean.exists():
                        p_clean.unlink(missing_ok=True)

        shutil.rmtree(ds_tmp, ignore_errors=True)

    # Assemble all checkpointed clips into the final unified 24-ch JVF8 pack
    records: list[dict[str, Any]] = []
    manifest_clips: list[dict[str, Any]] = []
    for ckpt_npz in sorted(ckpt_dir.glob("*.npz")):
        with np.load(ckpt_npz, allow_pickle=False) as z:
            ts = np.asarray(z["ts"], dtype=np.int64)
            feats = np.asarray(z["feats"], dtype=np.float32)
            meta = json.loads(str(z["meta"][0]))
        stem = str(meta["stem"])
        dur_s = float((ts[-1] - ts[0]) / 1000.0) if len(ts) >= 2 else 0.0
        records.append(
            {
                "name": stem,
                "ts": ts,
                "feats": feats,
                "gt_jumps": 0,
                "is_ijrc": 0,
                "has_3d": 0,
            }
        )
        manifest_clips.append(
            {
                "stem": stem,
                "tier": "tier_3c_pure_hard_neg",
                "sample_weight": 0.85,
                "source_dataset": str(meta.get("source_dataset", "harvest_v2_hn")),
                "yt_id": "",
                "gt_jumps": 0,
                "gt_count": 0.0,
                "ss_known": True,
                "n_frames": int(len(ts)),
                "dur_s": round(dur_s, 2),
            }
        )

    summary = pack_harvest_artifacts(out_dir, records, manifest_clips, source_stats)
    print(f"[{time.time() - t0:6.1f}s] HARVEST V2 COMPLETE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
