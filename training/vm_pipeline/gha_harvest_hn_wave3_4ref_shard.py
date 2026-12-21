#!/usr/bin/env python3
"""
GitHub Actions 20-Job CPU Swarm (80 vCPU) Hard Negative Harvester
(100% Full 4-Referee AI Global VAR v2 SOP, 0% Silver Tier).

Supports selectable profiles via `--profile`:
  - `hn3_wave3`: Original 11 Kinetics-600 rhythmic-bounce / footwork classes.
  - `hn4_cardio_dance`: Targeted Cardio/Warmup + Dance/Footwork Hard Negative expansion
    with non-overlapping `train` offsets (`skip_first_clips=80` on classes previously
    scanned in `hn3_wave3`) to eliminate `cardio_or_warmup` and `dance_or_footwork` FP.

Each shard `s` in `0..num_shards-1` extracts ONLY its assigned slice (`idx % num_shards == s`),
runs Full 4-Referee AI Global VAR v2 live (Ref1 Pose + Ref2 Eyes+TC2 + Ref3 Ears + Ref4 DINOv2+RAFT),
applies `kaggle_harvest_extra_v2_hn_shard.evaluate_hard_negative_binary_gate` (0% Silver),
deletes raw MP4/WAV/TSV per clip, and writes `shard_{s}_jvf8_24ch.jvxbin` + `_targets.npz` +
`_manifest.json` + `_quarantine.json` compatible with `kaggle_merge_extra_train_master.py`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import sys
import tarfile
import time
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_hn_wave3_v2_binary_gate"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
UA = "Mozilla/5.0 (compatible; Jumpvex-HN-Swarm/2.0)"

# (source_tag, split, class_name, skip_first_clips, max_clips_to_scan; 0 = all remaining clips)
K600_HN_SOURCES: tuple[tuple[str, str, str, int, int], ...] = (
    ("k600_hn3_jumping_jacks", "val", "jumping jacks", 0, 0),
    ("k600_hn3_jogging", "val", "jogging", 0, 0),
    ("k600_hn3_treadmill", "val", "running on treadmill", 0, 0),
    ("k600_hn3_punching_bag", "val", "punching bag", 0, 0),
    ("k600_hn3_hopscotch", "val", "hopscotch", 0, 0),
    ("k600_hn3_trampoline", "val", "bouncing on trampoline", 0, 0),
    ("k600_hn3_jumpstyle", "val", "jumpstyle dancing", 0, 0),
    ("k600_hn3_tap_dancing", "val", "tap dancing", 0, 0),
    ("k600_hn3_squat", "val", "squat", 0, 0),
    ("k600_hn3_lunge", "val", "lunge", 0, 0),
    ("k600_hn3_zumba", "val", "zumba", 0, 0),
    # High-impact rhythmic/boxing/footwork train slices (early-stopped streaming)
    ("k600_hn3_jumping_jacks", "train", "jumping jacks", 0, 80),
    ("k600_hn3_punching_bag", "train", "punching bag", 0, 80),
    ("k600_hn3_jumpstyle", "train", "jumpstyle dancing", 0, 80),
    ("k600_hn3_jogging", "train", "jogging", 0, 80),
)

K600_HN4_CARDIO_DANCE_SOURCES: tuple[tuple[str, str, str, int, int], ...] = (
    # Cardio & Warmup (targets exp-080a cardio_or_warmup +19 FP villain)
    ("k600_hn4_aerobics", "val", "doing aerobics", 0, 0),
    ("k600_hn4_aerobics", "train", "doing aerobics", 0, 120),
    ("k600_hn4_mountain_climber", "val", "mountain climber (exercise)", 0, 0),
    ("k600_hn4_mountain_climber", "train", "mountain climber (exercise)", 0, 100),
    ("k600_hn4_high_kick", "val", "high kick", 0, 0),
    ("k600_hn4_high_kick", "train", "high kick", 0, 80),
    ("k600_hn4_zumba", "train", "zumba", 0, 140),
    ("k600_hn4_lunge", "train", "lunge", 0, 100),
    ("k600_hn4_squat", "train", "squat", 0, 100),
    ("k600_hn4_jumping_jacks", "train", "jumping jacks", 80, 140),
    ("k600_hn4_jogging", "train", "jogging", 80, 100),
    ("k600_hn4_stretch_leg", "val", "stretching leg", 0, 0),
    ("k600_hn4_stretch_arm", "val", "stretching arm", 0, 0),
    # Dance & Footwork (targets exp-080a dance_or_footwork +9 FP villain)
    ("k600_hn4_jumpstyle", "train", "jumpstyle dancing", 80, 160),
    ("k600_hn4_tap_dancing", "train", "tap dancing", 0, 140),
    ("k600_hn4_charleston", "val", "dancing charleston", 0, 0),
    ("k600_hn4_charleston", "train", "dancing charleston", 0, 120),
    ("k600_hn4_krumping", "train", "krumping", 0, 120),
    ("k600_hn4_salsa", "val", "salsa dancing", 0, 0),
    ("k600_hn4_line_dance", "val", "country line dancing", 0, 0),
    ("k600_hn4_capoeira", "val", "capoeira", 0, 0),
    ("k600_hn4_capoeira", "train", "capoeira", 0, 80),
    ("k600_hn4_breakdancing", "val", "breakdancing", 0, 0),
)

K600_HN5_BOXING_FOOTWORK_SOURCES: tuple[tuple[str, str, str, int, int], ...] = (
    # Boxing & Striking Footwork (targets exp-081a Hold-Out boxing_neg & OOF boxing_or_footwork +6 FP)
    ("k600_hn5_punching_person", "val", "punching person (boxing)", 0, 0),
    ("k600_hn5_punching_person", "train", "punching person (boxing)", 0, 220),
    ("k600_hn5_punching_bag", "train", "punching bag", 80, 260),
    ("k600_hn5_side_kick", "val", "side kick", 0, 0),
    ("k600_hn5_side_kick", "train", "side kick", 0, 160),
    ("k600_hn5_high_kick", "train", "high kick", 80, 120),
    ("k600_hn5_drop_kicking", "val", "drop kicking", 0, 0),
    ("k600_hn5_drop_kicking", "train", "drop kicking", 0, 100),
    ("k600_hn5_capoeira", "train", "capoeira", 80, 120),
    # Upright Rhythmic Footwork / Split-Step / Wrist-Pump (zero-rope lookalikes)
    ("k600_hn5_fencing", "val", "fencing (sport)", 0, 0),
    ("k600_hn5_fencing", "train", "fencing (sport)", 0, 140),
    ("k600_hn5_pumping_fist", "val", "pumping fist", 0, 0),
    ("k600_hn5_pumping_fist", "train", "pumping fist", 0, 100),
    ("k600_hn5_dodgeball", "val", "dodgeball", 0, 0),
    ("k600_hn5_dodgeball", "train", "dodgeball", 0, 100),
    ("k600_hn5_badminton", "val", "playing badminton", 0, 0),
    ("k600_hn5_badminton", "train", "playing badminton", 0, 120),
)

K600_HN_PROFILES: dict[str, tuple[tuple[str, str, str, int, int], ...]] = {
    "hn3_wave3": K600_HN_SOURCES,
    "hn4_cardio_dance": K600_HN4_CARDIO_DANCE_SOURCES,
    "hn5_boxing_footwork": K600_HN5_BOXING_FOOTWORK_SOURCES,
}


def build_k600_tar_url(split: str, class_name: str) -> str:
    return f"https://s3.amazonaws.com/kinetics/600/{split}/{urllib.parse.quote(class_name)}.tar.gz"


def extract_youtube_id_from_kinetics_name(filename: str) -> str | None:
    stem = Path(filename).stem
    m = re.match(r"^([A-Za-z0-9_-]{11})_\d{6}_\d{6}$", stem)
    return m.group(1) if m else None


def make_hn3_clip_stem(source_tag: str, rel_name: str) -> str:
    base = re.sub(r"[^A-Za-z0-9_-]+", "_", Path(rel_name).stem).strip("_")[:48] or "clip"
    h10 = hashlib.sha1(f"{source_tag}::{rel_name}".encode("utf-8")).hexdigest()[:10]
    return f"hn3_{source_tag}_{base}_{h10}"


def stream_tar_slice_for_shard(
    tar_stream: Any,
    source_tag: str,
    shard_id: int,
    num_shards: int,
    out_dir: Path,
    max_clips_to_scan: int = 0,
    start_global_idx: int = 0,
    skip_first_clips: int = 0,
) -> tuple[list[dict[str, Any]], int]:
    """Stream `.tar.gz` sequentially and extract ONLY video members belonging to `shard_id`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks: list[dict[str, Any]] = []
    seen_in_tar = 0
    scanned_in_tar = 0
    gidx = start_global_idx

    with tarfile.open(fileobj=tar_stream, mode="r|gz") as tf:
        for member in tf:
            if not member.isfile():
                continue
            ext = Path(member.name).suffix.lower()
            if ext not in VIDEO_EXTS:
                continue
            if seen_in_tar < skip_first_clips:
                seen_in_tar += 1
                continue
            seen_in_tar += 1
            if max_clips_to_scan > 0 and scanned_in_tar >= max_clips_to_scan:
                break
            cur_idx = gidx
            gidx += 1
            scanned_in_tar += 1
            if cur_idx % num_shards != shard_id:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            orig_name = Path(member.name).name
            safe_fn = f"{cur_idx:05d}_{re.sub(r'[^A-Za-z0-9._-]+', '_', orig_name)}"
            dst = out_dir / safe_fn
            with dst.open("wb") as out_f:
                shutil.copyfileobj(fh, out_f, length=512 * 1024)
            tasks.append({"source_tag": source_tag, "orig_name": orig_name, "video_path": str(dst)})
    return tasks, gidx


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="GHA 20-Job 4-Ref VAR v2 Hard Negative Shard Worker")
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--ref4-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--profile",
        type=str,
        default="hn3_wave3",
        choices=sorted(K600_HN_PROFILES.keys()),
        help="Kinetics-600 Hard Negative source profile to harvest",
    )
    parser.add_argument("--max-duration-s", type=float, default=25.0)
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--min-valid-ratio", type=float, default=0.55)
    parser.add_argument("--raft-updates", type=int, default=6)
    args = parser.parse_args(argv)

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(f"/tmp/hn3_shard_{args.shard_id}")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)
    stage_dir = tmp_root / "videos"

    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import colab_harvest_extra_v2_hn as base_h
    import extract_poses as ep
    import jgt_v13_var_4referee_panel as var4_mod
    import kaggle_harvest_extra_v2_hn_shard as hn_shard
    import kaggle_harvest_gold_pos_var_shard as pos_shard

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))

    forbidden_stems = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)
    sources = K600_HN_PROFILES[args.profile]
    print(f"[0.0s] Profile={args.profile} ({len(sources)} S3 source slices)", flush=True)

    shard_tasks: list[dict[str, Any]] = []
    gidx = 0
    for source_tag, split, cls_name, skip_first, max_scan in sources:
        url = build_k600_tar_url(split, cls_name)
        t_dl = time.time()
        last_exc: Exception | None = None
        for attempt in range(1, 4):
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                with urllib.request.urlopen(req, timeout=180) as resp:
                    sub_tasks, gidx = stream_tar_slice_for_shard(
                        resp,
                        source_tag=source_tag,
                        shard_id=args.shard_id,
                        num_shards=args.num_shards,
                        out_dir=stage_dir / f"{split}_{source_tag}",
                        max_clips_to_scan=max_scan,
                        start_global_idx=gidx,
                        skip_first_clips=skip_first,
                    )
                shard_tasks.extend(sub_tasks)
                print(
                    f"[{time.time() - t0:5.1f}s] Streamed {split}/{cls_name} (skip={skip_first}, max={max_scan}): "
                    f"+{len(sub_tasks)} shard clips (cum={len(shard_tasks)}) in {time.time() - t_dl:.1f}s",
                    flush=True,
                )
                last_exc = None
                break
            except Exception as exc:
                last_exc = exc
                if attempt < 3:
                    time.sleep(2.0 * attempt)
        if last_exc is not None:
            print(f"[{time.time() - t0:5.1f}s] WARN failed streaming {url} after 3 attempts: {last_exc}", flush=True)

    print(f"[{time.time() - t0:5.1f}s] Shard {args.shard_id}/{args.num_shards}: total assigned={len(shard_tasks)}", flush=True)
    if not shard_tasks:
        print(f"FATAL: Shard {args.shard_id} staged 0 videos from Kinetics-600 S3.", flush=True)
        return 1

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

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    clip_meta_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats_by_tag: dict[str, dict[str, int]] = {}
    total_err = 0

    for idx, task in enumerate(shard_tasks, start=1):
        tag = str(task["source_tag"])
        orig_name = str(task["orig_name"])
        local_mp4 = Path(task["video_path"])
        st = stats_by_tag.setdefault(tag, {"gold_hn": 0, "quarantined": 0, "bad": 0, "err": 0})

        name = make_hn3_clip_stem(tag, orig_name)
        yt_id = extract_youtube_id_from_kinetics_name(orig_name)
        if name.lower() in forbidden_stems or (yt_id and yt_id.lower() in forbidden_stems):
            continue

        clip_tmp = tmp_root / f"c_{idx:04d}"
        clip_tmp.mkdir(parents=True, exist_ok=True)
        try:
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

            passed, gate_reason = hn_shard.evaluate_hard_negative_binary_gate(
                var_dec, var23, dinoraft_prob, ref4_rope_max=0.50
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
                    "ts": ts.astype(np.int64),
                    "feats": feats.astype(np.float32),
                    "gt_jumps": 0,
                    "is_ijrc": 0,
                    "has_3d": 0,
                }
            )
            targets_map[name] = np.zeros(len(ts), dtype=np.float32)
            clip_meta_rows.append(
                {
                    "name": name,
                    "tier": "GOLD_HARD_NEGATIVE",
                    "source_tag": tag,
                    "gt_jumps": 0,
                    "n_frames": int(len(ts)),
                    "var_audit": audit,
                }
            )
            st["gold_hn"] += 1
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
                "profile": args.profile,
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
        "profile": args.profile,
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
    print(f"[{time.time() - t0:6.1f}s] GHA HN SHARD {args.shard_id} ({args.profile}) DONE: {json.dumps(summary_log)}", flush=True)

    if total_err >= len(shard_tasks) and len(shard_tasks) > 0:
        print(f"FATAL: All {len(shard_tasks)} clips failed in shard {args.shard_id}.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
