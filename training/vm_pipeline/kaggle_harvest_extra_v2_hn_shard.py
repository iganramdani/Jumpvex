#!/usr/bin/env python3
"""
Kaggle 4-vCPU Shard Worker for Targeted Hard Negative v2 (100% Full 4-Referee AI Global VAR SOP).

Runs inside Kaggle CPU (`enableGpu: false`, 0% GPU) with 3 native mounted Kaggle datasets
(`datasetDataSources`, zero download wait) plus mounted 5-Fold Ref4 weights
(`kernelDataSources: jumpvex-ref4-dinoraft-train`).

100% Full 4-Referee AI Global VAR SOP Flow per raw MP4 (indivisible 4-Referee package, 0% Silver):
  1. Extract MediaPipe Pose Heavy 17-landmark TSV + 16 kHz mono WAV into /tmp.
  2. Extract 24-ch JVF8 Student features and run ALL 4 AI Global VAR Referees LIVE on raw MP4 + WAV:
       - Referee 1 (Pose): Dual-signal physics jump counter + cadence consistency (`pose_prob`)
       - Referee 2 (Eyes): `app/src/main/assets/models/jgt_v13_referee2_v2.onnx` (wrist-crop handle)
       - Referee 3 (Ears): `app/src/main/assets/models/jgt_v13_referee3.onnx` (audio whip)
       - Referee 4 (Wide Eyes): 5-Fold `DinoRaftFusionNet` ensemble (DINOv2-Small + RAFT-Small)
  3. Strict Binary Quality Gate (`GOLD_HARD_NEGATIVE` IN vs `QUARANTINE` OUT, 0% Silver):
       - Any clip where Ref4 is missing, any referee suspects a real rope, or 4-Referee consensus
         verdict != `GOLD_HARD_NEGATIVE` is QUARANTINED and never enters JVF8.
  4. Immediately delete all raw staging files in `/tmp` per clip.

Outputs per shard `s` in `/kaggle/working/`:
  - `shard_{s}_jvf8_24ch.jvxbin`
  - `shard_{s}_manifest.json`
  - `shard_{s}_quarantine.json`
  - `shard_{s}_summary.json`
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import shutil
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
import jgt_v13_var_4referee_panel as var4_mod  # noqa: E402

KAGGLE_INPUT_ROOT = Path("/kaggle/input")
DEFAULT_WORK_OUT = Path("/kaggle/working")
DEFAULT_REF2_ONNX = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "jgt_v13_referee2_v2.onnx"
DEFAULT_REF3_ONNX = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "jgt_v13_referee3.onnx"

AI_GLOBAL_VAR_SOP = "4ref_pose_ref2_ref3_ref4_hard_neg_binary_gate"

SOURCE_FOLDER_HINTS: list[tuple[str, str, int, float]] = [
    ("workoutfitness-video", "workoutfitness_hn", 300, 25.0),
    ("multimodal-dance-motion-analysis-dataset", "dance_footwork_hn", 250, 25.0),
    ("olympic-boxing-punch-classification-video-dataset", "olympic_boxing_hn", 300, 25.0),
]

# Per-process cached ONNX sessions (initialized lazily)
_WORKER_REF2_SESS: Any = None
_WORKER_REF3_SESS: Any = None


def should_quarantine_hard_neg(
    handle_prob: float | None,
    scale_conf: float,
    whip_prob: float | None,
    audio_conf: float,
) -> tuple[bool, str]:
    """
    AI Global VAR Hard-Negative Eyes/Ears Quarantine Guard:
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


def evaluate_hard_negative_binary_gate(
    var_dec: var4_mod.Var4Decision,
    var23: dict[str, Any],
    dinoraft_prob: float | None,
    ref4_rope_max: float = 0.50,
) -> tuple[bool, str]:
    """
    Strict Full 4-Referee Binary Quality Gate for Hard Negatives (0% Silver Tier):
      - Enforces indivisible 4-Referee package (Ref4 DINOv2+RAFT must be present and finite).
      - Rejects if Ref2/Ref3 rope-suspect guard triggers.
      - Rejects if Ref4 Wide Eyes suspects a real rope (`dinoraft_prob >= ref4_rope_max`).
      - Passes ONLY when 4-Referee Panel verdict == `GOLD_HARD_NEGATIVE`.
    """
    q23, q23_reason = should_quarantine_hard_neg(
        var23.get("ref2_handle_prob"),
        float(var23.get("ref2_scale_conf", 0.0)),
        var23.get("ref3_whip_prob"),
        float(var23.get("ref3_audio_conf", 0.0)),
    )
    if q23:
        return False, q23_reason

    if dinoraft_prob is None or not math.isfinite(float(dinoraft_prob)):
        return False, "REF4_DINORAFT_MISSING"

    if float(dinoraft_prob) >= ref4_rope_max:
        return False, f"REF4_DINORAFT_ROPE_SUSPECT(p={float(dinoraft_prob):.3f})"

    if var_dec.verdict != "GOLD_HARD_NEGATIVE":
        return False, f"VAR_{var_dec.verdict}:{var_dec.reason}(p={var_dec.var_prob:.3f})"

    return True, f"GOLD_HARD_NEGATIVE_4REF_VERIFIED:{var_dec.reason}"


def _get_worker_onnx_sessions(ref2_onnx: Path, ref3_onnx: Path) -> tuple[Any, Any]:
    global _WORKER_REF2_SESS, _WORKER_REF3_SESS
    import onnxruntime as ort

    if _WORKER_REF2_SESS is None and ref2_onnx.is_file():
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
        so.inter_op_num_threads = 1
        _WORKER_REF2_SESS = ort.InferenceSession(str(ref2_onnx), sess_options=so, providers=["CPUExecutionProvider"])
    if _WORKER_REF3_SESS is None and ref3_onnx.is_file():
        so = ort.SessionOptions()
        so.intra_op_num_threads = 2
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
    handle_topk_prob: float | None = None
    scale_conf = 0.0
    valid_crops = 0
    if sess2 is not None:
        expected_tsv = tmp_dir / f"{vpath.stem}.tsv"
        if not expected_tsv.is_file():
            other_tsvs = sorted(p.name for p in tmp_dir.glob("*.tsv"))
            if other_tsvs:
                raise RuntimeError(
                    f"Ref2 pose TSV stem mismatch: video={vpath.stem!r}, expected={expected_tsv.name!r}, found={other_tsvs}"
                )
        crop_res = r2_mod.extract_wrist_crops_for_video(vpath, poses_dir=tmp_dir)
        valid_crops = int(crop_res.crops_rgb.shape[0]) if crop_res.crops_rgb is not None else 0
        scale_conf = float(r2_mod.compute_scale_confidence(float(crop_res.wrist_crop_px_median)))
        if valid_crops > 0:
            x2 = np.transpose(crop_res.crops_rgb, (0, 3, 1, 2)).astype(np.float32) / 255.0
            in_name2 = sess2.get_inputs()[0].name
            probs2 = np.asarray(sess2.run(None, {in_name2: x2})[0], dtype=np.float32).reshape(-1)
            if probs2.size > 0 and np.all(np.isfinite(probs2)):
                handle_prob = float(np.mean(probs2))
                k2 = max(1, min(int(probs2.size), max(2, int(math.ceil(0.35 * probs2.size)))))
                handle_topk_prob = float(np.mean(np.sort(probs2)[-k2:]))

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
        "ref2_topk_prob": round(handle_topk_prob, 5) if handle_topk_prob is not None else None,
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


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Kaggle 4-vCPU Hard Negative Shard Worker (100% Full 4-Referee AI Global VAR SOP)"
    )
    parser.add_argument("--shard", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=5)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-per-dataset", type=int, default=300)
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--min-valid-ratio", type=float, default=0.50)
    parser.add_argument("--raft-updates", type=int, default=6)
    parser.add_argument("--input-root", type=Path, default=KAGGLE_INPUT_ROOT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_WORK_OUT)
    parser.add_argument("--dataset-dir", type=Path, default=SCRIPT_DIR.parent / "dataset")
    parser.add_argument("--ref2-onnx", type=Path, default=DEFAULT_REF2_ONNX)
    parser.add_argument("--ref3-onnx", type=Path, default=DEFAULT_REF3_ONNX)
    args = parser.parse_args(argv)

    t0 = time.time()
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small
    import kaggle_harvest_gold_pos_var_shard as pos_shard  # lazy import avoids top-level cycle

    torch.set_num_threads(max(1, min(4, args.workers, os.cpu_count() or 4)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    assert args.ref2_onnx.is_file(), f"Missing AI Global Ref2 Eyes ONNX: {args.ref2_onnx}"
    assert args.ref3_onnx.is_file(), f"Missing AI Global Ref3 Ears ONNX: {args.ref3_onnx}"

    tmp_root = Path(f"/tmp/jvx_hn4ref_s{args.shard}")
    tmp_root.mkdir(parents=True, exist_ok=True)

    model_path = hv2.ensure_pose_model(tmp_root / "pose_landmarker_heavy.task")
    forbidden = hv2.load_forbidden_stems(args.dataset_dir, existing_extra_manifest=None)

    ref4_ckpts = pos_shard.load_ref4_ensemble(args.input_root, tmp_root)
    assert ref4_ckpts, f"Missing AI Global Ref4 5-Fold checkpoints under {args.input_root}"
    raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval()
    dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval()

    all_tasks = discover_mounted_tasks(args.input_root, max_per_dataset=args.max_per_dataset)
    shard_tasks = select_shard_items(all_tasks, args.shard, args.num_shards)
    print(
        f"[{time.time() - t0:6.1f}s] HN Shard {args.shard}/{args.num_shards} "
        f"(FULL 4-Referee AI Global VAR LIVE): {len(shard_tasks)} of {len(all_tasks)} videos | "
        f"ref4_folds={len(ref4_ckpts)} | threads={torch.get_num_threads()}",
        flush=True,
    )

    records: list[dict[str, Any]] = []
    manifest_clips: list[dict[str, Any]] = []
    quarantined_clips: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats_by_tag: dict[str, dict[str, int]] = {}
    skipped_dup = 0

    for idx, (tag, ds_dir, vp, max_dur) in enumerate(shard_tasks, start=1):
        rel = vp.relative_to(ds_dir)
        stem = hv2.make_clip_stem(tag, rel)
        if stem.lower() in forbidden:
            skipped_dup += 1
            continue

        st = stats_by_tag.setdefault(tag, {"ok": 0, "quarantined": 0, "bad": 0, "err": 0})
        clip_tmp = tmp_root / f"c_{idx:05d}"
        clip_tmp.mkdir(parents=True, exist_ok=True)
        tsv_p = clip_tmp / f"{vp.stem}.tsv"
        wav_p = clip_tmp / f"{vp.stem}.wav"

        try:
            eff_w, eff_h, n_valid, valid_ratio = hv2.extract_pose_tsv_from_video(
                vp, tsv_p, model_path, max_duration_s=max_dur
            )
            if n_valid < args.min_frames or valid_ratio < args.min_valid_ratio:
                st["bad"] += 1
                continue

            hv2.extract_wav_16k(vp, wav_p, max_duration_s=max_dur)

            ts, feats = ep.extract_20ch_from_pose_tsv(
                tsv_p, wav_p, eff_w=eff_w, eff_h=eff_h, has_world_3d=False
            )
            if len(ts) < args.min_frames or feats.shape[1] != ep.NUM_CHANNELS:
                st["bad"] += 1
                continue
            if not np.all(np.isfinite(feats)):
                feats = np.nan_to_num(feats, nan=0.0, posinf=0.0, neginf=0.0)

            # 100% Full 4-Referee AI Global VAR LIVE on raw MP4 + WAV:
            # Ref1 (Pose Physics) + Ref2 (Eyes) + Ref3 (Ears) + Ref4 (DINOv2+RAFT 5-Fold)
            phys = pos_shard.estimate_physics_jumps_and_targets(ts, feats)
            var23 = run_ai_global_var_on_mp4(vp, clip_tmp, args.ref2_onnx, args.ref3_onnx)
            dinoraft_prob = pos_shard.run_ref4_dinoraft_on_mp4(
                vp,
                tsv_p,
                eff_w,
                eff_h,
                raft_model,
                dino_model,
                ref4_ckpts,
                raft_updates=args.raft_updates,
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
            passed, gate_reason = evaluate_hard_negative_binary_gate(var_dec, var23, dinoraft_prob)

            full_audit = {
                "var_prob": var_dec.var_prob,
                "var_verdict": var_dec.verdict,
                "var_reason": var_dec.reason,
                "gate_reason": gate_reason,
                "ropeless_veto": var_dec.ropeless_veto,
                "active_referees": var_dec.active_referees,
                "ref1_pose_prob": phys["pose_prob"],
                "ref2_handle_prob": var23["ref2_handle_prob"],
                "ref2_scale_conf": var23["ref2_scale_conf"],
                "ref3_whip_prob": var23["ref3_whip_prob"],
                "ref3_audio_conf": var23["ref3_audio_conf"],
                "ref4_dinoraft_prob": round(float(dinoraft_prob), 5) if dinoraft_prob is not None else None,
            }

            if not passed:
                st["quarantined"] += 1
                quarantined_clips.append(
                    {
                        "stem": stem,
                        "source_dataset": tag,
                        "rel_path": rel.as_posix(),
                        "quarantined": True,
                        "quarantine_reason": gate_reason,
                        **full_audit,
                    }
                )
                continue

            dur_s = round(float((ts[-1] - ts[0]) / 1000.0), 2) if len(ts) >= 2 else 0.0
            st["ok"] += 1
            records.append(
                {
                    "name": stem,
                    "ts": ts.astype(np.int64),
                    "feats": feats.astype(np.float32),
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
                    "source_dataset": tag,
                    "yt_id": "",
                    "gt_jumps": 0,
                    "gt_count": 0.0,
                    "ss_known": True,
                    "n_frames": int(len(ts)),
                    "dur_s": dur_s,
                    "ai_global_var_verified": True,
                    **full_audit,
                }
            )
        except Exception as exc:
            st["err"] += 1
            if len(sample_errors) < 5:
                reason = f"{type(exc).__name__}: {str(exc)[:120]}"
                sample_errors.append(f"{stem}: {reason}")
                print(f"[{time.time() - t0:6.1f}s] ERR sample: {stem}: {reason}", flush=True)
        finally:
            shutil.rmtree(clip_tmp, ignore_errors=True)
            if idx % 10 == 0:
                gc.collect()

        if idx % 10 == 0 or idx == len(shard_tasks):
            print(
                f"[{time.time() - t0:6.1f}s] HN Shard {args.shard} progress {idx}/{len(shard_tasks)} | "
                f"ok={len(records)} quarantined={len(quarantined_clips)} stats={stats_by_tag}",
                flush=True,
            )

    bin_path = args.out_dir / f"shard_{args.shard}_jvf8_24ch.jvxbin"
    ep.write_features_v18_jvxbin(bin_path, records)

    (args.out_dir / f"shard_{args.shard}_manifest.json").write_text(
        json.dumps(
            {
                "schema_version": hv2.SCHEMA_VERSION,
                "ai_global_var_sop": AI_GLOBAL_VAR_SOP,
                "silver_tier_enabled": False,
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
                "ai_global_var_sop": AI_GLOBAL_VAR_SOP,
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
        "ai_global_var_sop": AI_GLOBAL_VAR_SOP,
        "silver_tier_enabled": False,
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
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"[{time.time() - t0:6.1f}s] SHARD {args.shard} DONE: {json.dumps(summary)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
