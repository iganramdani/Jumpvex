#!/usr/bin/env python3
"""
Kaggle 4-vCPU Parallel Shard Worker for Targeted Hard Negative v2 (Extra Train v2).

Runs inside Kaggle CPU (`enableGpu: false`, 0% GPU) with 3 native mounted Kaggle datasets
(`datasetDataSources`, zero download wait) using true multi-process `ProcessPoolExecutor(max_workers=4)`.

Outputs per shard `s` in `/kaggle/working/`:
  - `shard_{s}_jvf8_24ch.jvxbin`
  - `shard_{s}_manifest.json`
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
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_harvest_extra_v2_hn as hv2  # noqa: E402
import extract_poses as ep  # noqa: E402

KAGGLE_INPUT_ROOT = Path("/kaggle/input")
DEFAULT_WORK_OUT = Path("/kaggle/working")

SOURCE_FOLDER_HINTS: list[tuple[str, str, int, float]] = [
    ("workoutfitness-video", "workoutfitness_hn", 300, 25.0),
    ("multimodal-dance-motion-analysis-dataset", "dance_footwork_hn", 250, 25.0),
    ("olympic-boxing-punch-classification-video-dataset", "olympic_boxing_hn", 300, 25.0),
]


def select_shard_items(items: list[Any], shard_id: int, num_shards: int) -> list[Any]:
    """Deterministic MECE modulo sharding across 5 parallel Kaggle CPU sessions."""
    if num_shards <= 0:
        raise ValueError(f"num_shards must be > 0, got {num_shards}")
    if not (0 <= shard_id < num_shards):
        raise ValueError(f"shard_id {shard_id} out of range [0, {num_shards})")
    return [item for idx, item in enumerate(items) if idx % num_shards == shard_id]


def discover_mounted_tasks(
    input_root: Path = KAGGLE_INPUT_ROOT,
    max_per_dataset: int = 300,
) -> list[tuple[str, Path, Path, float]]:
    """Discover non-jump-rope videos across all mounted Kaggle datasets deterministically."""
    tasks: list[tuple[str, Path, Path, float]] = []
    if not input_root.is_dir():
        return tasks

    matched_dirs: set[Path] = set()
    for folder_hint, tag, cap, max_dur in SOURCE_FOLDER_HINTS:
        cand_dirs = [
            d for d in sorted(input_root.iterdir())
            if d.is_dir() and folder_hint in d.name.lower()
        ]
        for ds_dir in cand_dirs:
            matched_dirs.add(ds_dir)
            vids = hv2.discover_candidate_videos(ds_dir, max_clips=min(cap, max_per_dataset))
            for vp in vids:
                tasks.append((tag, ds_dir, vp, max_dur))

    # Fallback: pick up any additional mounted dataset directory cleanly
    for ds_dir in sorted(input_root.iterdir()):
        if not ds_dir.is_dir() or ds_dir in matched_dirs:
            continue
        tag = f"kaggle_{ds_dir.name[:24].lower().replace('-', '_')}"
        vids = hv2.discover_candidate_videos(ds_dir, max_clips=max_per_dataset)
        for vp in vids:
            tasks.append((tag, ds_dir, vp, 25.0))

    return tasks


def _extract_one_video_worker(job: tuple[str, str, str, float, str, int, float]) -> dict[str, Any]:
    """Top-level picklable worker for `ProcessPoolExecutor(max_workers=4)`."""
    tag, ds_root_s, vpath_s, max_dur, model_path_s, min_frames, min_valid_ratio = job
    ds_root = Path(ds_root_s)
    vpath = Path(vpath_s)
    model_path = Path(model_path_s)
    rel = vpath.relative_to(ds_root)
    stem = hv2.make_clip_stem(tag, rel)

    pid = os.getpid()
    tmp_dir = Path(f"/tmp/jvx_w_{pid}")
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tsv_p = tmp_dir / f"{stem}.tsv"
    wav_p = tmp_dir / f"{stem}.wav"

    try:
        eff_w, eff_h, n_valid, valid_ratio = hv2.extract_pose_tsv_from_video(
            vpath, tsv_p, model_path, max_duration_s=max_dur
        )
        if n_valid < min_frames or valid_ratio < min_valid_ratio:
            return {"status": "bad", "stem": stem, "tag": tag, "reason": f"valid={n_valid} ratio={valid_ratio:.2f}"}

        hv2.extract_wav_16k(vpath, wav_p, max_duration_s=max_dur)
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
        }
    except Exception as exc:
        return {"status": "err", "stem": stem, "tag": tag, "reason": str(exc)[:120]}
    finally:
        tsv_p.unlink(missing_ok=True)
        wav_p.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kaggle 4-vCPU Shard Worker for Hard Negative v2")
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-per-dataset", type=int, default=300)
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--min-valid-ratio", type=float, default=0.50)
    parser.add_argument("--input-root", type=Path, default=KAGGLE_INPUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_WORK_OUT)
    parser.add_argument("--dataset-dir", type=Path, default=SCRIPT_DIR.parent / "dataset")
    args = parser.parse_args(argv)

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    model_path = hv2.ensure_pose_model(Path("/tmp/jvx_mp/pose_landmarker_heavy.task"))
    forbidden = hv2.load_forbidden_stems(args.dataset_dir, existing_extra_manifest=None)

    all_tasks = discover_mounted_tasks(args.input_root, max_per_dataset=args.max_per_dataset)
    shard_tasks = select_shard_items(all_tasks, args.shard, args.num_shards)
    print(
        f"[{time.time() - t0:6.1f}s] Shard {args.shard}/{args.num_shards}: "
        f"{len(shard_tasks)} of {len(all_tasks)} videos | workers={args.workers}",
        flush=True,
    )

    jobs: list[tuple[str, str, str, float, str, int, float]] = []
    skipped_dup = 0
    for tag, ds_dir, vp, max_dur in shard_tasks:
        stem = hv2.make_clip_stem(tag, vp.relative_to(ds_dir))
        if stem.lower() in forbidden:
            skipped_dup += 1
            continue
        jobs.append((tag, str(ds_dir), str(vp), max_dur, str(model_path), args.min_frames, args.min_valid_ratio))

    records: list[dict[str, Any]] = []
    manifest_clips: list[dict[str, Any]] = []
    stats_by_tag: dict[str, dict[str, int]] = {}

    with concurrent.futures.ProcessPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for idx, res in enumerate(pool.map(_extract_one_video_worker, jobs), start=1):
            tag = str(res["tag"])
            st = stats_by_tag.setdefault(tag, {"ok": 0, "bad": 0, "err": 0})
            if res["status"] == "ok":
                st["ok"] += 1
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
                    }
                )
            elif res["status"] == "bad":
                st["bad"] += 1
            else:
                st["err"] += 1

            if idx % 20 == 0 or idx == len(jobs):
                print(
                    f"[{time.time() - t0:6.1f}s] Shard {args.shard} progress {idx}/{len(jobs)} | "
                    f"ok={len(records)} stats={stats_by_tag}",
                    flush=True,
                )

    bin_path = args.out_dir / f"shard_{args.shard}_jvf8_24ch.jvxbin"
    ep.write_features_v18_jvxbin(bin_path, records)

    manifest_path = args.out_dir / f"shard_{args.shard}_manifest.json"
    manifest_path.write_text(
        json.dumps(
            {
                "schema_version": hv2.SCHEMA_VERSION,
                "shard": args.shard,
                "num_shards": args.num_shards,
                "num_channels": int(ep.NUM_CHANNELS),
                "channel_schema_sha256_prefix": ep.CHANNEL_SCHEMA_SHA256_PREFIX.hex(),
                "total_clips": len(records),
                "skipped_dup": skipped_dup,
                "stats_by_tag": stats_by_tag,
                "clips": manifest_clips,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    summary = {
        "shard": args.shard,
        "num_shards": args.num_shards,
        "total_clips": len(records),
        "skipped_dup": skipped_dup,
        "jvxbin_bytes": bin_path.stat().st_size,
        "elapsed_s": round(time.time() - t0, 1),
        "stats_by_tag": stats_by_tag,
    }
    (args.out_dir / f"shard_{args.shard}_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(f"[{time.time() - t0:6.1f}s] SHARD {args.shard} DONE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
