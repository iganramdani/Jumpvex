#!/usr/bin/env python3
"""Extract 96x96 Ref-2 wrist-crop cache (.npz) from Muse IG Reels MP4s on Kaggle CPU.

Reuses the exact MediaPipe PoseLandmarker cropper, schema, and atomic .npz writer from
`jgt_referee2_wrist_handle.py` with 4-core spawn parallelism and zero Core/Hold-Out leakage.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import multiprocessing
import pathlib
import sys
import time
from typing import Any, Optional

import numpy as np

THIS_DIR = pathlib.Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

import jgt_referee2_wrist_handle as r2  # noqa: E402

VIDEO_EXTS = {".mp4", ".mkv", ".webm", ".avi", ".mov"}
POS_TOKENS = {"pos", "positive", "jumprope_pos", "jumprope positive", "jump_rope_pos", "jump_rope"}
NEG_TOKENS = {"neg", "negative", "shuffle_neg", "suffle negative", "shuffle_negative", "hard_neg", "hn"}

_WORKER_LANDMARKER: Any = None


def _init_worker(pose_model_path_str: str) -> None:
    global _WORKER_LANDMARKER
    _WORKER_LANDMARKER = r2._create_pose_landmarker(pathlib.Path(pose_model_path_str))


def _extract_worker(
    task: tuple[str, int, str, int],
) -> tuple[str, int, str, np.ndarray, int, float, str]:
    mp4_path_s, label, source_tag, max_frames = task
    mp4_path = pathlib.Path(mp4_path_s)
    try:
        res = r2.extract_wrist_crops_for_video(
            mp4_path,
            poses_dir=None,
            manifest_dims=None,
            mp_landmarker=_WORKER_LANDMARKER,
            max_frames=max_frames,
        )
        return (
            mp4_path.stem,
            label,
            source_tag,
            res.crops_rgb,
            int(res.valid_count),
            float(res.wrist_crop_px_median),
            "",
        )
    except Exception as exc:  # noqa: BLE001
        return (
            mp4_path.stem,
            label,
            source_tag,
            np.zeros((0, r2.CROP_SIZE, r2.CROP_SIZE, 3), dtype=np.uint8),
            0,
            0.0,
            str(exc),
        )


def find_kaggle_input_dir(slug: str, owner: str = "iganramdani") -> Optional[pathlib.Path]:
    for cand in (
        pathlib.Path("/kaggle/input") / slug,
        pathlib.Path("/kaggle/input/datasets") / owner / slug,
    ):
        if cand.is_dir():
            return cand
    return None


def infer_label_from_path(rel_parent_parts: tuple[str, ...]) -> Optional[tuple[int, str]]:
    for part in reversed(rel_parent_parts):
        tok = part.strip().lower()
        if tok in POS_TOKENS:
            return 1, "muse_ig_pos"
        if tok in NEG_TOKENS:
            return 0, "muse_ig_neg"
    return None


def extract_muse_wrist_crops(
    local_dir: pathlib.Path,
    out_npz: pathlib.Path,
    pose_model_path: pathlib.Path,
    holdout_manifest_path: Optional[pathlib.Path] = None,
    core_cache_npz: Optional[pathlib.Path] = None,
    min_valid_crops: int = 4,
    checkpoint_every: int = 50,
    workers: int = 4,
) -> dict[str, Any]:
    t0 = time.time()
    if not local_dir.is_dir():
        raise FileNotFoundError(f"Input MP4 directory not found: {local_dir}")

    holdout_stems = (
        r2.load_holdout_stems(holdout_manifest_path)
        if holdout_manifest_path is not None and holdout_manifest_path.is_file()
        else set()
    )
    core_stems: set[str] = set()
    if core_cache_npz is not None and core_cache_npz.is_file():
        with np.load(core_cache_npz, allow_pickle=False) as z:
            core_stems = {r2.strip_media_ext(str(s)) for s in z["stems"].tolist()}

    stems, bags, valid_counts, labels, source_tags, wrist_px = r2._load_extra_npz(out_npz)
    seen_norm = {r2.strip_media_ext(s) for s in stems}

    tasks: list[tuple[str, int, str, int]] = []
    skipped_leak = 0
    skipped_unlabeled = 0
    for fp in sorted(local_dir.rglob("*")):
        if not fp.is_file() or fp.suffix.lower() not in VIDEO_EXTS:
            continue
        inferred = infer_label_from_path(fp.relative_to(local_dir).parent.parts)
        if inferred is None:
            skipped_unlabeled += 1
            continue
        label, source_tag = inferred
        norm_stem = r2.strip_media_ext(fp.stem)
        if norm_stem in holdout_stems or norm_stem in core_stems:
            skipped_leak += 1
            continue
        if norm_stem in seen_norm:
            continue
        seen_norm.add(norm_stem)
        tasks.append((str(fp), int(label), source_tag, r2.MAX_FRAMES_PER_VIDEO))

    print(
        f"[{time.time() - t0:6.1f}s] [MUSE-EXTRACT] dir={local_dir} | resumed={len(stems)} "
        f"| queued={len(tasks)} | skipped_leak={skipped_leak} | skipped_unlabeled={skipped_unlabeled} "
        f"| workers={workers}",
        flush=True,
    )
    if not tasks and len(stems) == 0:
        raise RuntimeError(f"No labeled MP4 videos found under {local_dir} (expected pos/ and neg/ subdirs)")

    newly_added = 0
    dropped_low = 0
    error_count = 0
    processed = 0

    def _consume(item: tuple[str, int, str, np.ndarray, int, float, str]) -> None:
        nonlocal newly_added, dropped_low, error_count, processed
        processed += 1
        clip_stem, label, source_tag, crops_rgb, vcnt, px_med, err = item
        if err:
            error_count += 1
            if error_count <= 10:
                print(f"[{time.time() - t0:6.1f}s] [WARN] {clip_stem}: {err}", flush=True)
            return
        if vcnt < min_valid_crops:
            dropped_low += 1
            return
        bag = np.zeros((r2.MAX_CROPS_PER_VIDEO, r2.CROP_SIZE, r2.CROP_SIZE, 3), dtype=np.uint8)
        cnt = min(vcnt, r2.MAX_CROPS_PER_VIDEO)
        bag[:cnt] = crops_rgb[:cnt]
        stems.append(clip_stem)
        bags.append(bag)
        valid_counts.append(cnt)
        labels.append(int(label))
        source_tags.append(source_tag)
        wrist_px.append(float(px_med))
        newly_added += 1
        if newly_added % checkpoint_every == 0:
            r2._atomic_save_extra_npz(out_npz, stems, bags, valid_counts, labels, source_tags, wrist_px)
            n_pos = sum(1 for y in labels if y == 1)
            n_neg = sum(1 for y in labels if y == 0)
            print(
                f"[{time.time() - t0:6.1f}s] [CKPT] processed={processed}/{len(tasks)} "
                f"| kept={len(stems)} (pos={n_pos}, neg={n_neg}) "
                f"| dropped_low={dropped_low} | err={error_count}",
                flush=True,
            )

    if tasks:
        n_workers = max(1, int(workers))
        if n_workers == 1:
            lm = r2._create_pose_landmarker(pose_model_path)
            try:
                for mp4_s, label, source_tag, max_f in tasks:
                    mp4_p = pathlib.Path(mp4_s)
                    try:
                        res = r2.extract_wrist_crops_for_video(
                            mp4_p, poses_dir=None, manifest_dims=None, mp_landmarker=lm, max_frames=max_f
                        )
                        _consume((mp4_p.stem, label, source_tag, res.crops_rgb, int(res.valid_count), float(res.wrist_crop_px_median), ""))
                    except Exception as exc:  # noqa: BLE001
                        _consume((mp4_p.stem, label, source_tag, np.zeros((0, r2.CROP_SIZE, r2.CROP_SIZE, 3), dtype=np.uint8), 0, 0.0, str(exc)))
            finally:
                lm.close()
        else:
            ctx = multiprocessing.get_context("spawn")
            with concurrent.futures.ProcessPoolExecutor(
                max_workers=n_workers,
                mp_context=ctx,
                initializer=_init_worker,
                initargs=(str(pose_model_path),),
            ) as pool:
                for item in pool.map(_extract_worker, tasks, chunksize=4):
                    _consume(item)

    if len(stems) == 0:
        raise RuntimeError(
            f"MUSE-EXTRACT produced 0 valid clips from {len(tasks)} videos "
            f"(dropped_low={dropped_low}, errors={error_count})"
        )

    r2._atomic_save_extra_npz(out_npz, stems, bags, valid_counts, labels, source_tags, wrist_px)
    summary = {
        "out_npz": str(out_npz),
        "total_clips": len(stems),
        "n_pos": sum(1 for y in labels if y == 1),
        "n_neg": sum(1 for y in labels if y == 0),
        "newly_added": newly_added,
        "dropped_low": dropped_low,
        "error_count": error_count,
        "skipped_leak": skipped_leak,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    print(f"[{time.time() - t0:6.1f}s] [MUSE-EXTRACT COMPLETE] {summary}", flush=True)
    return summary


def main() -> int:
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    default_pose = repo_root / "app" / "src" / "main" / "assets" / "models" / "pose_landmarker_full.task"
    default_holdout = repo_root / "training" / "dataset" / "manifest_holdout20.tsv"

    ap = argparse.ArgumentParser(description="Extract Ref-2 96x96 wrist crops from Muse IG Reels MP4s")
    ap.add_argument("--input-dir", type=pathlib.Path, default=None)
    ap.add_argument("--out-npz", type=pathlib.Path, default=pathlib.Path("/kaggle/working/wrist_crops_cache_v4_muse.npz"))
    ap.add_argument("--core-cache", type=pathlib.Path, default=None)
    ap.add_argument("--pose-model", type=pathlib.Path, default=default_pose)
    ap.add_argument("--holdout-manifest", type=pathlib.Path, default=default_holdout)
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    input_dir = args.input_dir or find_kaggle_input_dir("jumpvex-muse-ig-reels")
    if input_dir is None:
        raise FileNotFoundError("Could not locate jumpvex-muse-ig-reels under /kaggle/input; pass --input-dir")

    core_cache = args.core_cache
    if core_cache is None:
        core_dir = find_kaggle_input_dir("jumpvex-referee2-cache-v2")
        if core_dir is not None:
            hits = sorted(core_dir.rglob("wrist_crops_cache*.npz"))
            if hits:
                core_cache = hits[0]

    extract_muse_wrist_crops(
        local_dir=input_dir,
        out_npz=args.out_npz,
        pose_model_path=args.pose_model,
        holdout_manifest_path=args.holdout_manifest,
        core_cache_npz=core_cache,
        workers=int(args.workers),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
