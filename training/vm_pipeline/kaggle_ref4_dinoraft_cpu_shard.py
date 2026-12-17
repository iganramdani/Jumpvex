#!/usr/bin/env python3
"""Kaggle 4-vCPU Shard Worker (0% GPU): Extract DINOv2-Small (5 FPS) + RAFT-Small (15 FPS)
for 1/5th of the 185 Core Pure Freestyle videos (~37 videos per shard).

5 parallel shards = 20 vCPU total, 0% GPU quota.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import sys
import time
import zipfile
from typing import Any

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

import numpy as np
import torch

T0 = time.time()


def _find_dataset_root() -> pathlib.Path:
    for base in (
        pathlib.Path("/kaggle/input/jumpvex-core185-256-mp4"),
        pathlib.Path("/kaggle/input/datasets/iganramdani/jumpvex-core185-256-mp4"),
    ):
        if base.is_dir():
            return base
    inp = pathlib.Path("/kaggle/input")
    if inp.is_dir():
        for p in inp.rglob("manifest_core185.json"):
            return p.parent
    raise FileNotFoundError("Could not locate jumpvex-core185-256-mp4 in /kaggle/input")


def _unpack_if_zipped(ds_root: pathlib.Path, work_tmp: pathlib.Path) -> pathlib.Path:
    if (ds_root / "mp4").is_dir():
        return ds_root
    # Kaggle --dir-mode zip stores subfolders as mp4.zip / poses.zip
    work_tmp.mkdir(parents=True, exist_ok=True)
    for zname in ("mp4.zip", "poses.zip"):
        zp = ds_root / zname
        if zp.is_file():
            sub = work_tmp / zname.replace(".zip", "")
            sub.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(zp, "r") as zf:
                zf.extractall(sub)
    # Also copy manifest
    mf = ds_root / "manifest_core185.json"
    if mf.is_file():
        (work_tmp / "manifest_core185.json").write_bytes(mf.read_bytes())
    return work_tmp


def main() -> int:
    ap = argparse.ArgumentParser(description="Kaggle 4-vCPU Shard Extractor for Referee 4 (DINOv2 + RAFT)")
    ap.add_argument("--shard", type=int, required=True, choices=[0, 1, 2, 3, 4])
    ap.add_argument("--n-shards", type=int, default=5)
    ap.add_argument("--raft-updates", type=int, default=6)
    args = ap.parse_args()

    n_threads = max(1, os.cpu_count() or 4)
    torch.set_num_threads(n_threads)
    device = torch.device("cpu")
    print(
        f"=== KAGGLE CPU SHARD {args.shard}/{args.n_shards} (threads={n_threads}, 0% GPU) ===",
        flush=True,
    )

    pipe_dir = pathlib.Path(__file__).resolve().parent
    if str(pipe_dir) not in sys.path:
        sys.path.insert(0, str(pipe_dir))
    import extract_jgt_sym108_raft_dino as sym_ex

    ds_raw = _find_dataset_root()
    ds_root = _unpack_if_zipped(ds_raw, pathlib.Path(f"/tmp/ref4_ds_s{args.shard}"))
    manifest = json.loads((ds_root / "manifest_core185.json").read_text(encoding="utf-8"))
    all_videos: list[dict[str, Any]] = manifest["videos"]
    shard_videos = [v for i, v in enumerate(all_videos) if (i % args.n_shards) == args.shard]
    print(
        f"[{time.time() - T0:5.1f}s] Assigned {len(shard_videos)}/{len(all_videos)} videos to shard {args.shard}",
        flush=True,
    )

    mp4_dir = ds_root / "mp4"
    poses_dir = ds_root / "poses"
    tmp_out = pathlib.Path(f"/tmp/ref4_out_s{args.shard}")
    raft_dir = tmp_out / "raft_sym"
    dino_dir = tmp_out / "dino_sym"
    raft_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)

    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    print(f"[{time.time() - T0:5.1f}s] Loading RAFT-Small + DINOv2-Small on CPU...", flush=True)
    raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()
    dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device).eval()

    ok_stems: list[str] = []
    failed_stems: list[str] = []

    for idx, rec in enumerate(shard_videos, 1):
        tv = time.time()
        stem = rec["stem"]
        mp4_p = mp4_dir / f"{stem}.mp4"
        if not mp4_p.is_file():
            failed_stems.append(stem)
            print(f"[{idx:2d}/{len(shard_videos)}] [MISSING] {stem}", flush=True)
            continue

        raft_frames, raft_times, dino_frames = sym_ex.decode_sampled_frames(
            mp4_p,
            raft_fps=15.0,
            raft_size=256,
            dino_fps=5.0,
            dino_size=224,
        )
        if not raft_frames or not dino_frames:
            failed_stems.append(stem)
            print(f"[{idx:2d}/{len(shard_videos)}] [DECODE-FAIL] {stem}", flush=True)
            continue

        # Load pose boxes using original video dimensions (matches TSV pixel coords if present)
        orig_w = int(rec.get("orig_w") or 256)
        orig_h = int(rec.get("orig_h") or 256)
        pose_ts, pose_boxes = sym_ex.load_pose_boxes(
            poses_dir / f"{stem}.tsv",
            frame_size=(orig_w, orig_h),
        )

        # Compute RAFT 4-ch with configurable updates for CPU efficiency
        n_r = len(raft_frames)
        if n_r < 2:
            raft_arr = np.zeros((max(1, n_r), 4), dtype=np.float32)
        else:
            boxes = sym_ex.interp_boxes_to_times(raft_times, pose_ts, pose_boxes)
            arr_u8 = np.stack(raft_frames, axis=0)
            out_r = np.zeros((n_r, 4), dtype=np.float32)
            with torch.no_grad():
                for b0 in range(0, n_r - 1, 8):
                    b1 = min(b0 + 8, n_r - 1)
                    f1 = torch.from_numpy(arr_u8[b0:b1]).permute(0, 3, 1, 2).float()
                    f2 = torch.from_numpy(arr_u8[b0 + 1 : b1 + 1]).permute(0, 3, 1, 2).float()
                    f1 = (f1 / 127.5) - 1.0
                    f2 = (f2 / 127.5) - 1.0
                    flows = raft_model(f1, f2, num_flow_updates=args.raft_updates)[-1]
                    mag = torch.linalg.norm(flows, dim=1).numpy()
                    mag = np.nan_to_num(mag, nan=0.0, posinf=0.0, neginf=0.0)
                    for k in range(b1 - b0):
                        ti = b0 + k
                        out_r[ti + 1] = sym_ex.compute_4ch_roi_flow(mag[k], boxes[ti + 1])
            out_r[0] = out_r[1]
            raft_arr = np.nan_to_num(out_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

        sym_ex.atomic_save_npy(raft_dir / f"{stem}.npy", raft_arr)

        dino_arr = sym_ex.extract_dinov2_fp16(
            dino_model,
            dino_frames,
            device=device,
            batch_size=16,
        )
        sym_ex.atomic_save_npy(dino_dir / f"{stem}.npy", dino_arr)

        ok_stems.append(stem)
        del raft_frames, dino_frames
        gc.collect()
        print(
            f"[{idx:2d}/{len(shard_videos)}] {stem} | {time.time() - tv:.1f}s | total={time.time() - T0:.0f}s",
            flush=True,
        )

    out_work = pathlib.Path("/kaggle/working")
    out_work.mkdir(parents=True, exist_ok=True)
    zip_path = out_work / f"ref4_shard_{args.shard}.zip"
    tmp_zip = out_work / f"ref4_shard_{args.shard}.tmp.zip"
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for sub, folder in (("raft_sym", raft_dir), ("dino_sym", dino_dir)):
            for p in sorted(folder.glob("*.npy")):
                zf.write(p, arcname=f"{sub}/{p.name}")
    os.replace(tmp_zip, zip_path)

    summary = {
        "shard": args.shard,
        "n_assigned": len(shard_videos),
        "n_ok": len(ok_stems),
        "n_failed": len(failed_stems),
        "failed_stems": failed_stems,
        "zip_mb": round(zip_path.stat().st_size / (1024 * 1024), 2),
        "elapsed_sec": round(time.time() - T0, 1),
    }
    (out_work / f"ref4_shard_{args.shard}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== SHARD SUMMARY ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0 if len(ok_stems) > 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
