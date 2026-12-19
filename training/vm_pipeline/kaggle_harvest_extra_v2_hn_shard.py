#!/usr/bin/env python3
"""
Kaggle 4-vCPU Parallel Shard Worker for Targeted Hard Negative v2 (100% AI Global VAR SOP).

Runs inside Kaggle CPU (`enableGpu: false`, 0% GPU) with 3 native mounted Kaggle datasets
(`datasetDataSources`, zero download wait) using true multi-process `ProcessPoolExecutor(max_workers=4)`.

100% SOP Flow per raw MP4:
  1. Extract MediaPipe Pose Heavy 17-landmark TSV + 16 kHz mono WAV.
  2. Run AI Global VAR Referees LIVE on raw MP4 + WAV BEFORE converting to 24-ch JVF8:
       - Referee 2 (Eyes): `app/src/main/assets/models/jgt_v13_referee2_v2.onnx` (wrist-crop handle detector)
       - Referee 3 (Ears): `app/src/main/assets/models/jgt_v13_referee3.onnx` (audio whip detector)
     Any clip suspected of containing a real jump rope is QUARANTINED (never enters JVF8).
  3. Only VAR-verified clean Hard Negatives are converted to 24-ch JVF8 (`schema=2586920bb8dbc29e`)
     with full `ref2_handle_prob` and `ref3_whip_prob` audit metadata preserved.

Outputs per shard `s` in `/kaggle/working/`:
  - `shard_{s}_jvf8_24ch.jvxbin`
  - `shard_{s}_manifest.json`
  - `shard_{s}_quarantine.json`
  - `shard_{s}_summary.json`
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_harvest_extra_v2_hn as hv2  # noqa: E402
import extract_poses as ep  # noqa: E402
import jgt_referee2_wrist_handle as r2_mod  # noqa: E402
import jgt_referee3_audio_whip as r3_mod  # noqa: E402

KAGGLE_INPUT_ROOT = Path("/kaggle/input")
DEFAULT_WORK_OUT = Path("/kaggle/working")
DEFAULT_REF2_ONNX = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "jgt_v13_referee2_v2.onnx"
DEFAULT_REF3_ONNX = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "jgt_v13_referee3.onnx"

SOURCE_FOLDER_HINTS: list[tuple[str, str, int, float]] = [
    ("workoutfitness-video", "workoutfitness_hn", 300, 25.0),
    ("multimodal-dance-motion-analysis-dataset", "dance_footwork_hn", 250, 25.0),
    ("olympic-boxing-punch-classification-video-dataset", "olympic_boxing_hn", 300, 25.0),
]

# Per-process cached ONNX sessions (initialized lazily inside each worker process)
_WORKER_REF2_SESS: Any = None
_WORKER_REF3_SESS: Any = None


def should_quarantine_hard_neg(
    handle_prob: float | None,
    scale_conf: float,
    whip_prob: float | None,
    audio_conf: float,
) -> tuple[bool, str]:
    """
    AI Global VAR Hard-Negative Quarantine Gate:
    Rejects any candidate Hard Negative clip where Eyes (Ref2) or Eyes+Ears (Ref2+Ref3)
    detect a real jump rope handle/whip so poisoned positives can never enter tier_3c.
    """
    if handle_prob is not None and scale_conf >= 0.35 and handle_prob >= 0.55:
        return True, f"REF2_EYES_ROPE_SUSPECT(p={handle_prob:.3f},c={scale_conf:.2f})"
    if (
        handle_prob is not None
        and whip_prob is not None
        and scale_conf >= 0.35
        and audio_conf >= 0.25
        and handle_prob >= 0.40
        and whip_prob >= 0.50
    ):
        return True, f"REF2_REF3_JOINT_ROPE_SUSPECT(eyes={handle_prob:.3f},ears={whip_prob:.3f})"
    return False, ""


def _get_worker_onnx_sessions(ref2_onnx: Path, ref3_onnx: Path) -> tuple[Any, Any]:
    global _WORKER_REF2_SESS, _WORKER_REF3_SESS
    import onnxruntime as ort

    if _WORKER_REF2_SESS is None and ref2_onnx.is_file():
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        _WORKER_REF2_SESS = ort.InferenceSession(str(ref2_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    if _WORKER_REF3_SESS is None and ref3_onnx.is_file():
        so = ort.SessionOptions()
        so.intra_op_num_threads = 1
        so.inter_op_num_threads = 1
        _WORKER_REF3_SESS = ort.InferenceSession(str(ref3_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    return _WORKER_REF2_SESS, _WORKER_REF3_SESS


def run_ai_global_var_on_mp4(
    vpath: Path,
    tmp_dir: Path,
    ref2_onnx: Path,
    ref3_onnx: Path,
) -> dict[str, Any]:
    """Run live AI Global Ref2 (Eyes) + Ref3 (Ears) ONNX inference on raw MP4 + WAV."""
    sess2, sess3 = _get_worker_onnx_sessions(ref2_onnx, ref3_onnx)

    handle_prob: float | None = None
    scale_conf = 0.0
    valid_crops = 0
    if sess2 is not None:
        crop_res = r2_mod.extract_wrist_crops_for_video(vpath, poses_dir=tmp_dir)
        valid_crops = int(crop_res.crops_rgb.shape[0]) if crop_res.crops_rgb is not None else 0
        scale_conf = float(r2_mod.compute_scale_confidence(float(crop_res.wrist_crop_px_median)))
        if valid_crops > 0:
            x2 = np.transpose(crop_res.crops_rgb, (0, 3, 1, 2)).astype(np.float32) / 255.0
            in_name2 = sess2.get_inputs()[0].name
            probs2 = np.asarray(sess2.run(None, {in_name2: x2})[0], dtype=np.float32).reshape(-1)
            if probs2.size > 0 and np.all(np.isfinite(probs2)):
                handle_prob = float(np.mean(probs2))

    whip_prob: float | None = None
    audio_conf = 0.0
    valid_aud = 0
    if sess3 is not None:
        aud_res = r3_mod.extract_audio_windows_for_video(vpath, wavs_dir=tmp_dir)
        valid_aud = int(aud_res.valid_count)
        audio_conf = float(aud_res.audio_confidence)
        if valid_aud > 0 and aud_res.specs is not None and aud_res.specs.shape[0] > 0:
            x3 = np.asarray(aud_res.specs, dtype=np.float32)
            in_name3 = sess3.get_inputs()[0].name
            probs3 = np.asarray(sess3.run(None, {in_name3: x3})[0], dtype=np.float32).reshape(-1)
            if probs3.size > 0 and np.all(np.isfinite(probs3)):
                whip_prob = float(np.mean(probs3))

    quarantined, q_reason = should_quarantine_hard_neg(handle_prob, scale_conf, whip_prob, audio_conf)
    return {
        "ref2_handle_prob": round(handle_prob, 5) if handle_prob is not None else None,
        "ref2_scale_conf": round(scale_conf, 4),
        "ref2_valid_crops": valid_crops,
        "ref3_whip_prob": round(whip_prob, 5) if whip_prob is not None else None,
        "ref3_audio_conf": round(audio_conf, 4),
        "ref3_valid_windows": valid_aud,
        "quarantined": quarantined,
        "quarantine_reason": q_reason,
    }


def select_shard_items(items: list[Any], shard_id: int, num_shards: int) -> list[Any]:
    """Deterministic MECE modulo sharding across 5 parallel Kaggle CPU sessions."""
    if num_shards <= 0:
        raise ValueError(f"num_shards must be > 0, got {num_shards}")
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id {shard_id} out of range [0, {num_shards})")
    return [item for idx, item in enumerate(items) if idx % num_shards == shard_id]


def _find_dataset_dirs_depth3(input_root: Path) -> list[Path]:
    """Find mounted Kaggle dataset dirs at depth 1..3 (handles /kaggle/input/datasets/<owner>/<slug>)."""
    found: list[Path] = []
    for p1 in sorted(input_root.iterdir()):
        if not p1.is_dir():
            continue
        found.append(p1)
        for p2 in sorted(p1.iterdir()):
            if not p2.is_dir():
                continue
            found.append(p2)
            for p3 in sorted(p2.iterdir()):
                if p3.is_dir():
                    found.append(p3)
    return found


def discover_mounted_tasks(
    input_root: Path = KAGGLE_INPUT_ROOT,
    max_per_dataset: int = 300,
) -> list[tuple[str, Path, Path, float]]:
    """Discover non-jump-rope videos across all mounted Kaggle datasets deterministically."""
    tasks: list[tuple[str, Path, Path, float]] = []
    if not input_root.is_dir():
        return tasks

    all_dirs = _find_dataset_dirs_depth3(input_root)
    matched_dirs: set[Path] = set()
    for folder_hint, tag, cap, max_dur in SOURCE_FOLDER_HINTS:
        cand_dirs = [d for d in all_dirs if folder_hint in d.name.lower()]
        for ds_dir in cand_dirs:
            if any(ds_dir.is_relative_to(m) for m in matched_dirs):
                continue
            matched_dirs.add(ds_dir)
            vids = hv2.discover_candidate_videos(ds_dir, max_clips=min(cap, max_per_dataset))
            for vp in vids:
                tasks.append((tag, ds_dir, vp, max_dur))

    if not matched_dirs:
        for ds_dir in sorted(input_root.iterdir()):
            if not ds_dir.is_dir():
                continue
            tag = f"kaggle_{ds_dir.name[:24].lower().replace('-', '_')}"
            vids = hv2.discover_candidate_videos(ds_dir, max_clips=max_per_dataset)
            for vp in vids:
                tasks.append((tag, ds_dir, vp, 25.0))

    return tasks


def _extract_one_video_worker(job: tuple[str, str, str, float, str, int, float, str, str]) -> dict[str, Any]:
    """Top-level picklable worker for `ProcessPoolExecutor(max_workers=4)`."""
    tag, ds_root_s, vpath_s, max_dur, model_path_s, min_frames, min_valid_ratio, ref2_s, ref3_s = job
    ds_root = Path(ds_root_s)
    vpath = Path(vpath_s)
    model_path = Path(model_path_s)
    rel = vpath.relative_to(ds_root)
    stem = hv2.make_clip_stem(tag, rel)

    pid = os.getpid()
    tmp_dir = Path(f"/tmp/jvx_w_{pid}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    # Match exact video stem so Ref2/Ref3 helpers find our freshly extracted TSV & WAV directly
    tsv_p = tmp_dir / f"{vpath.stem}.tsv"
    wav_p = tmp_dir / f"{vpath.stem}.wav"

    try:
        eff_w, eff_h, n_valid, valid_ratio = hv2.extract_pose_tsv_from_video(
            vpath, tsv_p, model_path, max_duration_s=max_dur
        )
        if n_valid < min_frames or valid_ratio < min_valid_ratio:
            return {"status": "bad", "stem": stem, "tag": tag, "reason": f"valid={n_valid} ratio={valid_ratio:.2f}"}

        hv2.extract_wav_16k(vpath, wav_p, max_duration_s=max_dur)

        # 100% SOP: Run AI Global VAR Referees LIVE on raw MP4 + WAV before 24-ch conversion
        var_audit = run_ai_global_var_on_mp4(vpath, tmp_dir, Path(ref2_s), Path(ref3_s))
        if var_audit["quarantined"]:
            return {
                "status": "quarantined",
                "stem": stem,
                "tag": tag,
                "rel_path": rel.as_posix(),
                "var_audit": var_audit,
            }

        ts, feats = ep.extract_20ch_from_pose_tsv(
            tsv_p, wav_p, eff_w=eff_w, eff_h=eff_h, has_world_3d=False
        )
        if len(ts) < min_frames or feats.shape[1] != ep.NUM_CHANNELS:
            return {"status": "bad", "stem": stem, "tag": tag, "reason": f"frames={len(ts)}"}

        if not np.all(np.isfinite(feats)):
            feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

        dur_s = float((ts[-1] - ts[0]) / 1000.0) if len(ts) >= 2 else 0.0
        return {
            "status": "ok",
            "stem": stem,
            "tag": tag,
            "ts": ts.astype(np.int64),
            "feats": feats.astype(np.float32),
            "dur_s": round(dur_s, 2),
            "var_audit": var_audit,
        }
    except Exception as exc:
        return {"status": "err", "stem": stem, "tag": tag, "reason": str(exc)[:120]}
    finally:
        tsv_p.unlink(missing_ok=True)
        wav_p.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kaggle 4-vCPU Shard Worker (100% AI Global VAR SOP)")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-per-dataset", type=int, default=300)
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--min-valid-ratio", type=float, default=0.50)
    parser.add_argument("--input-root", type=Path, default=KAGGLE_INPUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_WORK_OUT)
    parser.add_argument("--dataset-dir", type=Path, default=SCRIPT_DIR.parent / "dataset")
    parser.add_argument("--ref2-onnx", type=Path, default=DEFAULT_REF2_ONNX)
    parser.add_argument("--ref3-onnx", type=Path, default=DEFAULT_REF3_ONNX)
    args = parser.parse_args(argv)

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    assert args.ref2_onnx.is_file(), f"Missing AI Global Ref2 Eyes ONNX: {args.ref2_onnx}"
    assert args.ref3_onnx.is_file(), f"Missing AI Global Ref3 Ears ONNX: {args.ref3_onnx}"

    model_path = hv2.ensure_pose_model(Path("/tmp/jvx_mp/pose_landmarker_heavy.task"))
    forbidden = hv2.load_forbidden_stems(args.dataset_dir, existing_extra_manifest=None)

    all_tasks = discover_mounted_tasks(args.input_root, max_per_dataset=args.max_per_dataset)
    shard_tasks = select_shard_items(all_tasks, args.shard, args.num_shards)
    print(
        f"[{time.time() - t0:6.1f}s] Shard {args.shard}/{args.num_shards} (AI Global Ref2+Ref3 VAR LIVE): "
        f"{len(shard_tasks)} of {len(all_tasks)} videos | workers={args.workers}",
        flush=True,
    )

    jobs: list[tuple[str, str, str, float, str, int, float, str, str]] = []
    skipped_dup = 0
    for tag, ds_dir, vp, max_dur in shard_tasks:
        stem = hv2.make_clip_stem(tag, vp.relative_to(ds_dir))
        if stem.lower() in forbidden:
            skipped_dup += 1
            continue
        jobs.append(
            (
                tag,
                str(ds_dir),
                str(vp),
                max_dur,
                str(model_path),
                args.min_frames,
                args.min_valid_ratio,
                str(args.ref2_onnx),
                str(args.ref3_onnx),
            )
        )

    records: list[dict[str, Any]] = []
    manifest_clips: list[dict[str, Any]] = []
    quarantined_clips: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats_by_tag: dict[str, dict[str, int]] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for idx, res in enumerate(pool.map(_extract_one_video_worker, jobs), start=1):
            tag = str(res["tag"])
            st = stats_by_tag.setdefault(tag, {"ok": 0, "quarantined": 0, "bad": 0, "err": 0})
            if res["status"] == "ok":
                st["ok"] += 1
                va = res["var_audit"]
                records.append(
                    {
                        "name": res["stem"],
                        "ts": res["ts"],
                        "feats": res["feats"],
                        "gt_jumps": 0,
                        "is_ijrc": 0,
                        "has_3d": 0,
                    }
                )
                manifest_clips.append(
                    {
                        "stem": res["stem"],
                        "tier": "tier_3c_pure_hard_neg",
                        "sample_weight": 0.85,
                        "source_dataset": tag,
                        "yt_id": "",
                        "gt_jumps": 0,
                        "gt_count": 0.0,
                        "ss_known": True,
                        "n_frames": int(len(res["ts"])),
                        "dur_s": float(res["dur_s"]),
                        "ai_global_var_verified": True,
                        "ref2_handle_prob": va["ref2_handle_prob"],
                        "ref2_scale_conf": va["ref2_scale_conf"],
                        "ref3_whip_prob": va["ref3_whip_prob"],
                        "ref3_audio_conf": va["ref3_audio_conf"],
                    }
                )
            elif res["status"] == "quarantined":
                st["quarantined"] += 1
                quarantined_clips.append(
                    {
                        "stem": res["stem"],
                        "source_dataset": tag,
                        "rel_path": res["rel_path"],
                        **res["var_audit"],
                    }
                )
            elif res["status"] == "bad":
                st["bad"] += 1
            else:
                st["err"] += 1
                if len(sample_errors) < 5:
                    reason = str(res.get("reason", "unknown"))
                    sample_errors.append(f"{res.get('stem')}: {reason}")
                    print(f"[{time.time() - t0:6.1f}s] ERR sample: {res.get('stem')}: {reason}", flush=True)

            if idx % 20 == 0 or idx == len(jobs):
                print(
                    f"[{time.time() - t0:6.1f}s] Shard {args.shard} progress {idx}/{len(jobs)} | "
                    f"ok={len(records)} quarantined={len(quarantined_clips)} stats={stats_by_tag}",
                    flush=True,
                )

    bin_path = args.out_dir / f"shard_{args.shard}_jvf8_24ch.jvxbin"
    ep.write_features_v18_jvxbin(bin_path, records)

    (args.out_dir / f"shard_{args.shard}_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": hv2.SCHEMA_VERSION,
                "ai_global_var_sop": "ref2_eyes_plus_ref3_ears_live_mp4",
                "shard": args.shard,
                "num_shards": args.num_shards,
                "num_channels": int(ep.NUM_CHANNELS),
                "channel_schema_sha256_prefix": ep.CHANNEL_SCHEMA_SHA256_PREFIX.hex(),
                "total_clips": len(records),
                "quarantined_clips": len(quarantined_clips),
                "skipped_dup": skipped_dup,
                "stats_by_tag": stats_by_tag,
                "clips": manifest_clips,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    (args.out_dir / f"shard_{args.shard}_quarantine.json").write_text(
        json.dumps(
            {
                "shard": args.shard,
                "quarantined_total": len(quarantined_clips),
                "clips": quarantined_clips,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "shard": args.shard,
        "num_shards": args.num_shards,
        "ai_global_var_sop": "ref2_eyes_plus_ref3_ears_live_mp4",
        "total_clips": len(records),
        "quarantined_clips": len(quarantined_clips),
        "skipped_dup": skipped_dup,
        "jvxbin_bytes": bin_path.stat().st_size,
        "elapsed_s": round(time.time() - t0, 1),
        "stats_by_tag": stats_by_tag,
        "sample_errors": sample_errors,
    }
    (args.out_dir / f"shard_{args.shard}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[{time.time() - t0:6.1f}s] SHARD {args.shard} DONE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
