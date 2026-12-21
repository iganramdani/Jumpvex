#!/usr/bin/env python3
"""
GitHub Actions 20-Job CPU Swarm (80 vCPU) JumpScore 0-Jump Rope-In-Hand Gap Harvester
(Double-Lock: Human JumpScore Timestamps + Full 4-Referee AI Global VAR v2 Audit, 0% Silver Tier).

Mines genuine in-domain Rope-In-Hand 0-Jump Hard Negatives from `lmms-lab-encoder/JumpScore`
by extracting contiguous zero-jump intervals (leading prep, mid-session pauses/side-swings/resets,
trailing cooldowns) separated by a strict safety buffer (`>= 0.75s`) from every human-annotated
jump timestamp.

Unlike ropeless Hard Negatives (Kinetics-600), the athlete here IS holding a real jump rope,
so high Ref2 (Handle) / Ref4 (DINOv2+RAFT) rope scores are expected and logged in `var_audit`,
while any hidden/unannotated jump (`phys_est_jumps > 0` or `pose_prob > max_pose_prob`) or
missing human presence (`valid_ratio < min_valid_ratio`) is strictly quarantined.

Outputs are 100% compatible with `kaggle_merge_extra_train_master.py`.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gha_harvest_jumpscore_4ref_shard as js_base

HF_REPO_ID = js_base.HF_REPO_ID
SOURCE_TAG = "jumpscore_gap_hn"
AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_jumpscore_rope_in_hand_zero_jump_gate"


def find_zero_jump_gap_segments(
    jump_times_s: list[float],
    duration_s: float,
    buffer_s: float = 0.75,
    min_gap_s: float = 3.0,
    max_seg_s: float = 15.0,
    max_segments_per_video: int = 4,
) -> list[tuple[float, float]]:
    """
    Find contiguous zero-jump intervals strictly buffered away from all JumpScore timestamps.

    Returns up to `max_segments_per_video` longest valid `(start_s, end_s)` segments,
    sorted chronologically by `start_s`.
    """
    dur = float(duration_s)
    buf = max(0.0, float(buffer_s))
    min_len = max(0.5, float(min_gap_s))
    max_len = max(min_len, float(max_seg_s))

    if not math.isfinite(dur) or dur < min_len:
        return []

    clean_ts = sorted(t for t in jump_times_s if math.isfinite(t) and 0.0 <= t <= dur + 0.5)
    raw_gaps: list[tuple[float, float]] = []

    if not clean_ts:
        raw_gaps.append((0.0, dur))
    else:
        # Leading gap before first jump
        lead_end = clean_ts[0] - buf
        if lead_end >= min_len:
            raw_gaps.append((0.0, min(lead_end, dur)))

        # Interior gaps between consecutive jumps
        for i in range(len(clean_ts) - 1):
            g_start = clean_ts[i] + buf
            g_end = clean_ts[i + 1] - buf
            if g_end - g_start >= min_len:
                raw_gaps.append((max(0.0, g_start), min(g_end, dur)))

        # Trailing gap after last jump
        trail_start = clean_ts[-1] + buf
        if dur - trail_start >= min_len:
            raw_gaps.append((max(0.0, trail_start), dur))

    valid: list[tuple[float, float]] = []
    for s, e in raw_gaps:
        if e - s < min_len:
            continue
        if e - s > max_len:
            # Keep the center slice to stay maximally away from boundary transitions
            mid = 0.5 * (s + e)
            half = 0.5 * max_len
            s = max(s, mid - half)
            e = min(e, s + max_len)
        valid.append((round(float(s), 3), round(float(e), 3)))

    if len(valid) > max_segments_per_video:
        valid.sort(key=lambda seg: (-(seg[1] - seg[0]), seg[0]))
        valid = valid[:max_segments_per_video]

    valid.sort(key=lambda seg: seg[0])
    return valid


def make_jumpscore_gap_clip_stem(clip_id: str, video_path: str, seg_idx: int, start_s: float, end_s: float) -> str:
    """Deterministic ASCII clip stem for JumpScore 0-jump rope-in-hand gap clips."""
    raw_key = f"jumpscore_gap/{clip_id}/{video_path}/{seg_idx}/{start_s:.3f}-{end_s:.3f}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", str(clip_id)).strip("_")[:18] or "clip"
    return f"hn_jumpscore_gap_{clean}_s{seg_idx}_{digest}"


def probe_video_duration_s(mp4_path: Path) -> float:
    """Return video duration in seconds via ffprobe, with OpenCV fallback."""
    if shutil.which("ffprobe"):
        cmd = [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(mp4_path),
        ]
        try:
            res = subprocess.run(cmd, capture_output=True, text=True, timeout=30, check=False)
            if res.returncode == 0 and res.stdout.strip():
                val = float(res.stdout.strip())
                if math.isfinite(val) and val > 0.0:
                    return val
        except Exception:
            pass

    try:
        import cv2

        cap = cv2.VideoCapture(str(mp4_path))
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            frames = float(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
            if fps > 0.1 and frames > 0.0:
                return frames / fps
        finally:
            cap.release()
    except Exception:
        pass
    return 0.0


def trim_video_segment(src_mp4: Path, dst_mp4: Path, start_s: float, end_s: float) -> bool:
    """Trim `[start_s, end_s]` into a standalone MP4 segment using frame-accurate ffmpeg re-encode."""
    dur_s = float(end_s) - float(start_s)
    if dur_s <= 0.1:
        return False
    dst_mp4.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-ss",
        f"{start_s:.3f}",
        "-t",
        f"{dur_s:.3f}",
        "-i",
        str(src_mp4),
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "23",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-ar",
        "16000",
        "-ac",
        "1",
        "-movflags",
        "+faststart",
        str(dst_mp4),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=120, check=False)
    return res.returncode == 0 and dst_mp4.is_file() and dst_mp4.stat().st_size > 1024


def evaluate_rope_in_hand_zero_jump_gate(
    phys: dict[str, Any],
    dinoraft_prob: float | None,
    n_valid: int,
    valid_ratio: float,
    min_frames: int = 75,
    min_valid_ratio: float = 0.65,
    max_pose_prob: float = 0.30,
) -> tuple[bool, str]:
    """
    Strict Double-Lock Binary Gate for Rope-In-Hand 0-Jump Hard Negatives (0% Silver Tier):
      - Human presence must be solid (`n_valid >= min_frames` and `valid_ratio >= min_valid_ratio`).
      - Ref4 DINOv2+RAFT must be finite (indivisible 4-Referee telemetry package).
      - Physics jump estimator must detect ZERO jumps (`phys["est_jumps"] == 0`).
      - Ref1 Pose jump probability must stay low (`pose_prob <= max_pose_prob`).
      - High Ref2 (handle) / Ref4 (rope) is explicitly ALLOWED because the athlete holds a real rope.
    """
    if int(n_valid) < int(min_frames):
        return False, f"TOO_FEW_VALID_FRAMES(n={n_valid})"
    if not math.isfinite(float(valid_ratio)) or float(valid_ratio) < float(min_valid_ratio):
        return False, f"LOW_HUMAN_VISIBILITY(ratio={valid_ratio:.3f})"
    if dinoraft_prob is None or not math.isfinite(float(dinoraft_prob)):
        return False, "REF4_DINORAFT_MISSING"

    est_jumps = int(phys.get("est_jumps", 0))
    pose_prob = float(phys.get("pose_prob", 1.0))
    if est_jumps > 0:
        return False, f"HIDDEN_JUMP_DETECTED(est_jumps={est_jumps},pose_p={pose_prob:.3f})"
    if not math.isfinite(pose_prob) or pose_prob > float(max_pose_prob):
        return False, f"HIGH_POSE_JUMP_PROB(pose_p={pose_prob:.3f})"

    return True, "GOLD_HN_ROPE_IN_HAND_ZERO_JUMP_VERIFIED"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GHA 20-Job CPU Swarm Full 4-Referee VAR JumpScore 0-Jump Rope-In-Hand Gap Harvester"
    )
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=20)
    parser.add_argument("--ref4-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--buffer-s", type=float, default=0.75)
    parser.add_argument("--min-gap-s", type=float, default=3.0)
    parser.add_argument("--max-seg-s", type=float, default=15.0)
    parser.add_argument("--max-segments-per-video", type=int, default=4)
    parser.add_argument("--min-frames", type=int, default=75)
    parser.add_argument("--min-valid-ratio", type=float, default=0.65)
    parser.add_argument("--max-pose-prob", type=float, default=0.30)
    parser.add_argument("--raft-updates", type=int, default=6)
    args = parser.parse_args(argv)

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(f"/tmp/jvx_gha_jsgap_s{args.shard_id}")
    if tmp_root.exists():
        shutil.rmtree(tmp_root)
    tmp_root.mkdir(parents=True, exist_ok=True)

    import torch
    from datasets import load_dataset
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import colab_harvest_extra_v2_hn as base_h
    import extract_poses as ep
    import jgt_v13_var_4referee_panel as var4_mod
    import kaggle_harvest_extra_v2_hn_shard as hn_shard
    import kaggle_harvest_gold_pos_var_shard as pos_shard

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))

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

    ds = load_dataset(HF_REPO_ID, split="test")
    all_rows = [
        {
            "id": str(row.get("id", f"row_{i}")),
            "video_path": str(row.get("video_path", "")),
            "answer": row.get("answer", "[]"),
        }
        for i, row in enumerate(ds)
        if str(row.get("video_path", "")).strip()
    ]
    all_rows.sort(key=lambda r: (r["id"], r["video_path"]))
    shard_rows = hn_shard.select_shard_items(all_rows, args.shard_id, args.num_shards)

    forbidden_stems = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)
    print(
        f"[{time.time() - t0:6.1f}s] GHA JumpScore Gap Shard {args.shard_id}/{args.num_shards}: "
        f"{len(shard_rows)} of {len(all_rows)} source videos | ref4_folds={len(ref4_ckpts)}",
        flush=True,
    )

    stage_dir = tmp_root / "staged_mp4"
    staged_videos = js_base.stage_shard_videos_from_hf(HF_REPO_ID, shard_rows, stage_dir)
    print(
        f"[{time.time() - t0:6.1f}s] Staged {len(staged_videos)}/{len(shard_rows)} shard MP4s from {HF_REPO_ID}",
        flush=True,
    )
    if shard_rows and not staged_videos:
        print(f"FATAL: Shard {args.shard_id} staged 0 videos from {HF_REPO_ID}.", flush=True)
        return 1

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    clip_meta_rows: list[dict[str, Any]] = []
    quarantine_rows: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats = {
        "source_videos": len(shard_rows),
        "candidate_gaps": 0,
        "gold_hn": 0,
        "rope_confirmed_hn": 0,
        "quarantined": 0,
        "bad": 0,
        "err": 0,
    }

    for v_idx, row in enumerate(shard_rows, start=1):
        clip_id = row["id"]
        rel_vpath = row["video_path"]
        local_mp4 = staged_videos.get(rel_vpath)
        if local_mp4 is None or not local_mp4.is_file():
            stats["err"] += 1
            if len(sample_errors) < 5:
                sample_errors.append(f"{rel_vpath}: staged file missing")
            continue

        try:
            dur_s = probe_video_duration_s(local_mp4)
            gt_ts = js_base.parse_jumpscore_timestamps(row["answer"], max_time_s=dur_s + 0.5)
            segments = find_zero_jump_gap_segments(
                gt_ts,
                duration_s=dur_s,
                buffer_s=args.buffer_s,
                min_gap_s=args.min_gap_s,
                max_seg_s=args.max_seg_s,
                max_segments_per_video=args.max_segments_per_video,
            )
            stats["candidate_gaps"] += len(segments)

            for seg_idx, (seg_start, seg_end) in enumerate(segments):
                name = make_jumpscore_gap_clip_stem(clip_id, rel_vpath, seg_idx, seg_start, seg_end)
                if name.lower() in forbidden_stems:
                    continue

                clip_tmp = tmp_root / f"v{v_idx:03d}_s{seg_idx:02d}"
                clip_tmp.mkdir(parents=True, exist_ok=True)
                try:
                    seg_mp4 = clip_tmp / f"{name}.mp4"
                    ok_trim = trim_video_segment(local_mp4, seg_mp4, seg_start, seg_end)
                    if not ok_trim:
                        stats["bad"] += 1
                        continue

                    tsv_path = clip_tmp / f"{name}.tsv"
                    wav_path = clip_tmp / f"{name}.wav"
                    seg_dur = seg_end - seg_start + 0.5
                    base_h.extract_wav_16k(seg_mp4, wav_path, max_duration_s=seg_dur)
                    eff_w, eff_h, n_valid, valid_ratio = base_h.extract_pose_tsv_from_video(
                        seg_mp4, tsv_path, mp_model, max_duration_s=seg_dur, target_fps=30.0
                    )
                    if n_valid < args.min_frames or valid_ratio < args.min_valid_ratio:
                        stats["bad"] += 1
                        continue

                    ts, feats = ep.extract_20ch_from_pose_tsv(
                        tsv_path, wav_path, eff_w=eff_w, eff_h=eff_h, has_world_3d=False
                    )
                    if len(ts) < args.min_frames or feats.shape[1] != ep.NUM_CHANNELS:
                        stats["bad"] += 1
                        continue
                    if not np.all(np.isfinite(feats)):
                        feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

                    phys = pos_shard.estimate_physics_jumps_and_targets(ts, feats)
                    var23 = hn_shard.run_ai_global_var_on_mp4(seg_mp4, clip_tmp, ref2_onnx, ref3_onnx)
                    dinoraft_prob = pos_shard.run_ref4_dinoraft_on_mp4(
                        seg_mp4, tsv_path, eff_w, eff_h, raft_model, dino_model, ref4_ckpts, raft_updates=args.raft_updates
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

                    passed, gate_reason = evaluate_rope_in_hand_zero_jump_gate(
                        phys=phys,
                        dinoraft_prob=dinoraft_prob,
                        n_valid=n_valid,
                        valid_ratio=valid_ratio,
                        min_frames=args.min_frames,
                        min_valid_ratio=args.min_valid_ratio,
                        max_pose_prob=args.max_pose_prob,
                    )
                    rope_confirmed = bool(
                        float(var23.get("ref2_handle_prob", 0.0)) >= 0.40
                        or (dinoraft_prob is not None and float(dinoraft_prob) >= 0.40)
                    )
                    audit = {
                        "parent_clip_id": clip_id,
                        "seg_start_s": seg_start,
                        "seg_end_s": seg_end,
                        "seg_dur_s": round(seg_end - seg_start, 3),
                        "valid_ratio": round(float(valid_ratio), 4),
                        "var_prob": var_dec.var_prob,
                        "verdict": var_dec.verdict,
                        "var_reason": var_dec.reason,
                        "gate_reason": gate_reason,
                        "rope_present_confirmed": rope_confirmed,
                        "pose_prob": phys["pose_prob"],
                        "phys_est_jumps": phys["est_jumps"],
                        "ref2_handle_prob": var23["ref2_handle_prob"],
                        "ref2_topk_prob": var23.get("ref2_topk_prob"),
                        "ref3_whip_prob": var23["ref3_whip_prob"],
                        "ref4_dinoraft_prob": round(float(dinoraft_prob), 5) if dinoraft_prob is not None else None,
                    }

                    if not passed:
                        stats["quarantined"] += 1
                        quarantine_rows.append(
                            {"name": name, "source_tag": SOURCE_TAG, "orig_file": rel_vpath, "reason": gate_reason, **audit}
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
                            "source_tag": SOURCE_TAG,
                            "gt_jumps": 0,
                            "n_frames": int(len(ts)),
                            "var_audit": audit,
                        }
                    )
                    stats["gold_hn"] += 1
                    if rope_confirmed:
                        stats["rope_confirmed_hn"] += 1
                except Exception as exc:
                    stats["err"] += 1
                    if len(sample_errors) < 5:
                        msg = f"{clip_id}_s{seg_idx}: {type(exc).__name__}: {str(exc)[:140]}"
                        sample_errors.append(msg)
                        print(f"[{time.time() - t0:6.1f}s] ERR: {msg}", flush=True)
                finally:
                    shutil.rmtree(clip_tmp, ignore_errors=True)
        finally:
            if local_mp4.is_file() and str(local_mp4).startswith(str(tmp_root)):
                local_mp4.unlink(missing_ok=True)
            if v_idx % 3 == 0:
                gc.collect()

        if v_idx % 3 == 0 or v_idx == len(shard_rows):
            print(
                f"[{time.time() - t0:6.1f}s] Shard {args.shard_id} video {v_idx}/{len(shard_rows)} | stats={stats}",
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
        "stats": stats,
        "sample_errors": sample_errors,
        "clips": clip_meta_rows,
    }
    mf_path.write_text(json.dumps(manifest_obj, indent=2), encoding="utf-8")
    summary_log = {k: v for k, v in manifest_obj.items() if k != "clips"}
    print(f"[{time.time() - t0:6.1f}s] GHA JUMPSCORE GAP SHARD {args.shard_id} DONE: {json.dumps(summary_log)}", flush=True)

    if stats["candidate_gaps"] > 0 and stats["err"] >= stats["candidate_gaps"]:
        print(f"FATAL: All {stats['candidate_gaps']} candidate gaps errored in shard {args.shard_id}.", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
