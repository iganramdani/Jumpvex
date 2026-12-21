#!/usr/bin/env python3
"""
Kaggle 4-vCPU Shard Worker (0% GPU): 100% SOP 4-Referee AI Global VAR Gold Positive Harvester.

Runs live 4-Referee AI Global VAR on raw MP4 + WAV BEFORE converting passing clips into
24-ch JVF8 Student features (binary quality gate only: GOLD_POSITIVE IN vs QUARANTINE OUT,
zero Silver tier):
  - Ref1 (Pose Physics + Dual-Signal Jump Counter + Cadence Consistency Gate)
  - Ref2 (Eyes: jgt_v13_referee2_v2.onnx wrist-crop handle vision)
  - Ref3 (Ears: jgt_v13_referee3.onnx audio whip/slap vision)
  - Ref4 (Wide Eyes: 5-Fold DinoRaftFusionNet ensemble from jumpvex-ref4-dinoraft-train)

All raw MP4/WAV staging files are stored in /tmp and deleted immediately per clip.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import re
import json
import math
import os
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_harvest_extra_v2_hn as base_h  # noqa: E402
import extract_jgt_sym108_raft_dino as sym_ex  # noqa: E402
import extract_poses as ep  # noqa: E402
import jgt_referee2_wrist_handle as r2_mod  # noqa: E402
import jgt_referee3_audio_whip as r3_mod  # noqa: E402
import jgt_referee4_dinoraft as r4_mod  # noqa: E402
import jgt_v13_var_4referee_panel as var4_mod  # noqa: E402
import kaggle_harvest_extra_v2_hn_shard as hn_shard  # noqa: E402

VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm", ".mpg", ".mpeg"}


def make_pos_clip_stem(tag: str, vpath: Path) -> str:
    """Deterministic, collision-free ASCII clip stem for Gold Positive clips."""
    raw_key = f"{tag}/{vpath.parent.name}/{vpath.name}"
    digest = hashlib.sha1(raw_key.encode("utf-8")).hexdigest()[:10]
    clean = re.sub(r"[^A-Za-z0-9_-]+", "_", vpath.stem).strip("_")[:28] or "clip"
    return f"pos_{tag}_{clean}_{digest}"

POSITIVE_DATASETS: tuple[tuple[str, tuple[str, ...], int], ...] = (
    ("ucf101_jumprope_pos", ("ucf101", "ucf-101"), 250),
    ("kinetics_skipping_pos", ("kinetics",), 250),
    ("kaggle_jumprope_pos", ("jumprope", "jump-rope", "jump_rope", "skipping"), 250),
)


def is_positive_jump_rope_path(path_str: str) -> bool:
    """Return True strictly for paths whose folder or filename indicates jump rope / skipping rope."""
    low = path_str.lower().replace("-", "_").replace(" ", "_")
    if "jumprope" in low or "jump_rope" in low or "skipping_rope" in low or "rope_skip" in low:
        return True
    if "skipping" in low and ("rope" in low or "kinetics" in low or "ucf" in low):
        return True
    return False


def discover_positive_tasks(input_root: Path, max_per_dataset: int = 250) -> list[tuple[str, Path]]:
    """Discover jump-rope candidate videos across nested /kaggle/input/datasets/<owner>/<slug> mounts."""
    tasks: list[tuple[str, Path]] = []
    if not input_root.is_dir():
        return tasks

    seen_dirs: set[Path] = set()
    for ds_dir in hn_shard._find_dataset_dirs_depth3(input_root):
        if ds_dir in seen_dirs:
            continue
        seen_dirs.add(ds_dir)
        dlow = ds_dir.name.lower()
        tag = None
        cap = max_per_dataset
        for cand_tag, kws, default_cap in POSITIVE_DATASETS:
            if any(k in dlow for k in kws):
                tag = cand_tag
                cap = min(max_per_dataset, default_cap)
                break
        if tag is None:
            continue
        vids = sorted(
            p for p in ds_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in VIDEO_EXTS and is_positive_jump_rope_path(str(p))
        )
        for vp in vids[:cap]:
            tasks.append((tag, vp))

    return tasks


def _detect_1d_peaks(
    sig: np.ndarray,
    ts_ms: np.ndarray,
    min_prom: float = 0.045,
    min_dist_ms: float = 220.0,
) -> list[int]:
    """Simple zero-dependency 1D local maxima detector with refractory distance and prominence."""
    n = len(sig)
    if n < 5:
        return []
    # Smooth with a 3-tap triangle kernel [0.25, 0.5, 0.25]
    sm = sig.astype(np.float64, copy=True)
    sm[1:-1] = 0.25 * sig[:-2] + 0.50 * sig[1:-1] + 0.25 * sig[2:]

    cands: list[tuple[int, float]] = []
    half_win = 6
    for i in range(1, n - 1):
        if sm[i] >= sm[i - 1] and sm[i] > sm[i + 1]:
            lo = max(0, i - half_win)
            hi = min(n, i + half_win + 1)
            left_min = float(np.min(sm[lo:i])) if i > lo else float(sm[i])
            right_min = float(np.min(sm[i + 1 : hi])) if i + 1 < hi else float(sm[i])
            prom = float(sm[i]) - max(left_min, right_min)
            if prom >= min_prom and float(sm[i]) > 0.02:
                cands.append((i, float(sm[i])))

    # Greedy non-maximum suppression by height within min_dist_ms
    cands.sort(key=lambda x: x[1], reverse=True)
    kept: list[int] = []
    for idx, _ in cands:
        t_cur = float(ts_ms[idx])
        if all(abs(t_cur - float(ts_ms[k])) >= min_dist_ms for k in kept):
            kept.append(idx)
    kept.sort()
    return kept


def estimate_physics_jumps_and_targets(
    ts_ms: np.ndarray,
    feats: np.ndarray,
) -> dict[str, Any]:
    """
    Dual-signal physics jump counter + cadence consistency gate on 24-ch JVF8 features.
    Returns estimated jump count, cadence CV, pose_prob [0..1], consistency flag, and
    Gaussian per-frame target_probs[T] float32.
    """
    t_len = int(len(ts_ms))
    if t_len < 15 or feats.shape[0] != t_len or feats.shape[1] < 16:
        return {
            "est_jumps": 0,
            "hip_jumps": 0,
            "cadence_cv": 1.0,
            "mean_distal_conf": 0.0,
            "pose_prob": 0.05,
            "count_consistent": False,
            "target_probs": np.zeros(max(0, t_len), dtype=np.float32),
        }

    hip_lift = np.nan_to_num(feats[:, 0], nan=0.0, posinf=0.0, neginf=0.0)
    ank_lift = np.maximum(
        np.nan_to_num(feats[:, 2], nan=0.0, posinf=0.0, neginf=0.0),
        np.nan_to_num(feats[:, 3], nan=0.0, posinf=0.0, neginf=0.0),
    )
    comb = 0.60 * ank_lift + 0.40 * hip_lift
    mean_distal = float(np.mean(np.clip(np.nan_to_num(feats[:, 15], nan=0.0), 0.0, 1.0)))

    comb_peaks = _detect_1d_peaks(comb, ts_ms, min_prom=0.045, min_dist_ms=220.0)
    hip_peaks = _detect_1d_peaks(hip_lift, ts_ms, min_prom=0.035, min_dist_ms=220.0)

    n_comb = len(comb_peaks)
    n_hip = len(hip_peaks)
    if n_comb >= 3:
        gaps = np.diff(ts_ms[comb_peaks].astype(np.float64))
        gaps = gaps[(gaps >= 200.0) & (gaps <= 1500.0)]
        if len(gaps) >= 2 and float(np.mean(gaps)) > 1e-3:
            cadence_cv = float(np.std(gaps) / np.mean(gaps))
        else:
            cadence_cv = 1.0
    else:
        cadence_cv = 1.0

    max_diff = max(2, int(round(0.30 * max(1, n_comb))))
    count_consistent = (
        n_comb >= 3
        and n_hip >= 2
        and abs(n_comb - n_hip) <= max_diff
        and cadence_cv <= 0.40
        and mean_distal >= 0.45
    )

    # Smooth physics pose probability for Ref1 slot in evaluate_clip_4ref
    if n_comb == 0:
        pose_prob = 0.05
    else:
        cnt_score = min(1.0, n_comb / 6.0)
        cad_score = max(0.0, 1.0 - max(0.0, cadence_cv - 0.12) / 0.45)
        cons_bonus = 1.0 if count_consistent else 0.55
        pose_prob = float(np.clip(0.10 + 0.85 * cnt_score * (0.45 + 0.55 * cad_score) * cons_bonus, 0.05, 0.96))

    # Build Gaussian soft target curve centered at each verified peak (sigma=2.0 frames @ 30Hz)
    target_probs = np.zeros(t_len, dtype=np.float32)
    idx_grid = np.arange(t_len, dtype=np.float32)
    for pk in comb_peaks:
        g = np.exp(-0.5 * ((idx_grid - float(pk)) / 2.0) ** 2).astype(np.float32)
        target_probs = np.maximum(target_probs, g)

    return {
        "est_jumps": int(n_comb),
        "hip_jumps": int(n_hip),
        "cadence_cv": round(float(cadence_cv), 4),
        "mean_distal_conf": round(float(mean_distal), 4),
        "pose_prob": round(float(pose_prob), 5),
        "count_consistent": bool(count_consistent),
        "target_probs": target_probs,
    }


def load_ref4_ensemble(input_root: Path, work_tmp: Path) -> list[dict[str, Any]]:
    """Locate and load 5-Fold DinoRaftFusionNet checkpoints from mounted jumpvex-ref4-dinoraft-train."""
    import torch

    ckpts: list[dict[str, Any]] = []
    zips = list(input_root.rglob("jgt_v13_referee4_folds.zip"))
    pt_files: list[Path] = []
    if zips:
        unpack_dir = work_tmp / "ref4_ckpts"
        unpack_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zips[0], "r") as zf:
            zf.extractall(unpack_dir)
        pt_files = sorted(unpack_dir.glob("fold_*_best.pt"))
    else:
        pt_files = sorted(input_root.rglob("fold_*_best.pt"))

    for pf in pt_files:
        raw = torch.load(pf, map_location="cpu", weights_only=False)
        model = r4_mod.DinoRaftFusionNet()
        model.load_state_dict(raw["state_dict"])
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


def run_ref4_dinoraft_on_mp4(
    mp4_path: Path,
    tsv_path: Path,
    orig_w: int,
    orig_h: int,
    raft_model: Any,
    dino_model: Any,
    ref4_ckpts: list[dict[str, Any]],
    raft_updates: int = 6,
) -> float | None:
    """Extract live DINOv2-Small (5 FPS) + RAFT-Small (15 FPS) features and score with 5-Fold Ref4."""
    import torch

    if not ref4_ckpts or raft_model is None or dino_model is None:
        return None
    raft_frames, raft_times, dino_frames = sym_ex.decode_sampled_frames(
        mp4_path,
        raft_fps=15.0,
        raft_size=256,
        dino_fps=5.0,
        dino_size=224,
    )
    if not raft_frames or not dino_frames:
        return None

    pose_ts, pose_boxes = sym_ex.load_pose_boxes(tsv_path, frame_size=(max(1, orig_w), max(1, orig_h)))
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
                flows = raft_model(f1, f2, num_flow_updates=raft_updates)[-1]
                mag = torch.linalg.norm(flows, dim=1).numpy()
                mag = np.nan_to_num(mag, nan=0.0, posinf=0.0, neginf=0.0)
                for k in range(b1 - b0):
                    ti = b0 + k
                    out_r[ti + 1] = sym_ex.compute_4ch_roi_flow(mag[k], boxes[ti + 1])
        out_r[0] = out_r[1]
        raft_arr = np.nan_to_num(out_r, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)

    dino_arr = sym_ex.extract_dinov2_fp16(
        dino_model,
        dino_frames,
        device=torch.device("cpu"),
        batch_size=16,
    ).astype(np.float32)

    dino_clean, d_len = r4_mod.sanitize_sequence(dino_arr, r4_mod.DINO_DIM, r4_mod.MAX_DINO_FRAMES)
    raft_clean, r_len = r4_mod.sanitize_sequence(raft_arr, r4_mod.RAFT_CHANNELS, r4_mod.MAX_RAFT_FRAMES)
    r_stats = r4_mod.extract_raft_physics_stats(raft_clean[: max(1, r_len)])

    dino_t = torch.from_numpy(dino_clean[: max(1, d_len)]).unsqueeze(0)
    dino_m = torch.ones((1, max(1, d_len)), dtype=torch.bool)
    raft_m = torch.ones((1, max(1, r_len)), dtype=torch.bool)

    fold_probs: list[float] = []
    with torch.no_grad():
        for ck in ref4_ckpts:
            r_norm = (raft_clean[: max(1, r_len)] - ck["raft_mu"]) / np.maximum(ck["raft_sd"], 1e-5)
            s_norm = (r_stats - ck["stat_mu"]) / np.maximum(ck["stat_sd"], 1e-5)
            r_norm = np.clip(np.nan_to_num(r_norm, nan=0.0), -10.0, 10.0).astype(np.float32)
            s_norm = np.clip(np.nan_to_num(s_norm, nan=0.0), -10.0, 10.0).astype(np.float32)
            out = ck["model"](
                dino_t,
                dino_m,
                torch.from_numpy(r_norm).unsqueeze(0),
                raft_m,
                torch.from_numpy(s_norm).unsqueeze(0),
            )
            logit = float(out["fused_logit"].item())
            temp = max(0.05, float(ck["temperature"]))
            prob = 1.0 / (1.0 + math.exp(-max(-30.0, min(30.0, logit / temp))))
            if math.isfinite(prob):
                fold_probs.append(prob)

    if not fold_probs:
        return None
    return float(np.mean(fold_probs))


def evaluate_gold_positive_binary_gate(
    var_dec: var4_mod.Var4Decision,
    phys: dict[str, Any],
    min_jumps: int = 3,
    max_cadence_cv: float = 0.40,
) -> tuple[bool, str]:
    """
    Strict Binary Quality Gate (0% Silver Tier):
      - GOLD_POSITIVE IN only when 4-Referee VAR verdict == GOLD_POSITIVE AND jump count is
        consistent (>= min_jumps, cadence_cv <= max_cadence_cv).
      - Everything else goes straight to QUARANTINE OUT.
    """
    if var_dec.verdict != "GOLD_POSITIVE":
        return False, f"VAR_{var_dec.verdict}:{var_dec.reason}(p={var_dec.var_prob:.3f})"
    eff_w = var_dec.eff_weights or {}
    missing_refs = []
    if float(eff_w.get("pose", 0.0)) <= 0.0:
        missing_refs.append("ref1_pose")
    if float(eff_w.get("eyes", 0.0)) <= 0.0:
        missing_refs.append("ref2_handle")
    if float(eff_w.get("dinoraft", 0.0)) <= 0.0:
        missing_refs.append("ref4_dinoraft")
    if missing_refs:
        return False, f"MISSING_MANDATORY_REFEREE({','.join(missing_refs)})"
    if int(phys["est_jumps"]) < min_jumps:
        return False, f"TOO_FEW_JUMPS(n={phys['est_jumps']})"
    if not bool(phys["count_consistent"]) or float(phys["cadence_cv"]) > max_cadence_cv:
        return False, f"COUNT_INCONSISTENT(comb={phys['est_jumps']},hip={phys['hip_jumps']},cv={phys['cadence_cv']:.3f})"
    return True, "GOLD_POSITIVE_4REF_VERIFIED"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Kaggle 4-vCPU 4-Referee VAR Gold Positive Shard")
    parser.add_argument("--shard-id", type=int, required=True)
    parser.add_argument("--num-shards", type=int, default=5)
    parser.add_argument("--input-root", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--out-dir", type=Path, default=Path("/kaggle/working"))
    parser.add_argument("--max-per-dataset", type=int, default=250)
    parser.add_argument("--min-frames", type=int, default=45)
    parser.add_argument("--min-valid-ratio", type=float, default=0.50)
    parser.add_argument("--raft-updates", type=int, default=6)
    args = parser.parse_args(argv)

    t0 = time.time()
    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    torch.set_num_threads(max(1, min(4, os.cpu_count() or 4)))

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = Path(f"/tmp/jumpvex_pos_var_s{args.shard_id}")
    tmp_root.mkdir(parents=True, exist_ok=True)

    mp_model = base_h.ensure_pose_model(tmp_root / "pose_landmarker_heavy.task")
    ref2_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee2_v2.onnx"
    ref3_onnx = REPO_ROOT / "app/src/main/assets/models/jgt_v13_referee3.onnx"

    all_tasks = discover_positive_tasks(args.input_root, max_per_dataset=args.max_per_dataset)
    shard_tasks = hn_shard.select_shard_items(all_tasks, args.shard_id, args.num_shards)

    print(
        f"[{time.time()-t0:6.1f}s] GoldPos Shard {args.shard_id}/{args.num_shards} "
        f"(4-Referee AI Global VAR LIVE): {len(shard_tasks)} of {len(all_tasks)} videos",
        flush=True,
    )

    ref4_ckpts = load_ref4_ensemble(args.input_root, tmp_root)
    raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).eval() if ref4_ckpts else None
    dino_model = (
        torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).eval()
        if ref4_ckpts
        else None
    )
    print(f"[{time.time()-t0:6.1f}s] Loaded Ref4 folds={len(ref4_ckpts)} | Ref2={ref2_onnx.is_file()} | Ref3={ref3_onnx.is_file()}", flush=True)

    # Zero-leak guard against core170 & holdout26
    forbidden_stems = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)

    records: list[dict[str, Any]] = []
    targets_map: dict[str, np.ndarray] = {}
    quarantine_rows: list[dict[str, Any]] = []
    sample_errors: list[str] = []
    stats_by_tag: dict[str, dict[str, int]] = {}

    for idx, (tag, vpath) in enumerate(shard_tasks, start=1):
        st = stats_by_tag.setdefault(tag, {"gold_pos": 0, "quarantined": 0, "bad": 0, "err": 0})
        if vpath.stem.lower() in forbidden_stems:
            continue

        clip_tmp = tmp_root / f"c_{idx:05d}"
        clip_tmp.mkdir(parents=True, exist_ok=True)
        try:
            stem = vpath.stem
            tsv_path = clip_tmp / f"{stem}.tsv"
            wav_path = clip_tmp / f"{stem}.wav"
            base_h.extract_wav_16k(vpath, wav_path, max_duration_s=25.0)
            eff_w, eff_h, n_valid, valid_ratio = base_h.extract_pose_tsv_from_video(
                vpath, tsv_path, mp_model, max_duration_s=25.0, target_fps=30.0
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

            phys = estimate_physics_jumps_and_targets(ts, feats)
            var23 = hn_shard.run_ai_global_var_on_mp4(vpath, clip_tmp, ref2_onnx, ref3_onnx)
            dinoraft_prob = run_ref4_dinoraft_on_mp4(
                vpath, tsv_path, eff_w, eff_h, raft_model, dino_model, ref4_ckpts, raft_updates=args.raft_updates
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

            passed, reason = evaluate_gold_positive_binary_gate(var_dec, phys)
            name = make_pos_clip_stem(tag, vpath)
            if not passed:
                st["quarantined"] += 1
                quarantine_rows.append(
                    {
                        "name": name,
                        "source_tag": tag,
                        "orig_file": vpath.name,
                        "reason": reason,
                        "var_prob": var_dec.var_prob,
                        "var_verdict": var_dec.verdict,
                        "pose_prob": phys["pose_prob"],
                        "est_jumps": phys["est_jumps"],
                        "hip_jumps": phys["hip_jumps"],
                        "cadence_cv": phys["cadence_cv"],
                        "ref2_handle_prob": var23["ref2_handle_prob"],
                        "ref3_whip_prob": var23["ref3_whip_prob"],
                        "ref4_dinoraft_prob": round(dinoraft_prob, 5) if dinoraft_prob is not None else None,
                    }
                )
                continue

            records.append(
                {
                    "name": name,
                    "source_tag": tag,
                    "tier": "GOLD_POSITIVE",
                    "orig_file": vpath.name,
                    "ts": ts.astype(np.int64),
                    "feats": feats.astype(np.float32),
                    "gt_jumps": int(phys["est_jumps"]),
                    "is_ijrc": 0,
                    "has_3d": 0,
                    "var_audit": {
                        "var_prob": var_dec.var_prob,
                        "verdict": var_dec.verdict,
                        "active_referees": var_dec.active_referees,
                        "pose_prob": phys["pose_prob"],
                        "cadence_cv": phys["cadence_cv"],
                        "ref2_handle_prob": var23["ref2_handle_prob"],
                        "ref3_whip_prob": var23["ref3_whip_prob"],
                        "ref4_dinoraft_prob": round(dinoraft_prob, 5) if dinoraft_prob is not None else None,
                    },
                }
            )
            targets_map[name] = phys["target_probs"].astype(np.float32)
            st["gold_pos"] += 1
        except Exception as exc:
            st["err"] += 1
            if len(sample_errors) < 5:
                sample_errors.append(f"{vpath.name}: {type(exc).__name__}: {exc}")
        finally:
            # Immediately delete all raw staging files in /tmp
            shutil.rmtree(clip_tmp, ignore_errors=True)
            if idx % 10 == 0:
                gc.collect()

        if idx % 10 == 0 or idx == len(shard_tasks):
            print(
                f"[{time.time()-t0:6.1f}s] GoldPos Shard {args.shard_id} progress {idx}/{len(shard_tasks)} "
                f"| gold_pos={len(records)} quarantined={len(quarantine_rows)} stats={stats_by_tag}",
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
                "ai_global_var_sop": "4ref_pose_ref2_ref3_ref4_gold_positive_binary_gate",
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
        "ai_global_var_sop": "4ref_pose_ref2_ref3_ref4_gold_positive_binary_gate",
        "silver_tier_enabled": False,
        "total_clips": len(records),
        "quarantined_clips": len(quarantine_rows),
        "jvxbin_bytes": bin_path.stat().st_size,
        "elapsed_s": round(time.time() - t0, 1),
        "stats_by_tag": stats_by_tag,
        "sample_errors": sample_errors,
        "clips": [
            {
                "name": r["name"],
                "source_tag": r["source_tag"],
                "tier": r["tier"],
                "gt_jumps": r["gt_jumps"],
                "n_frames": int(len(r["ts"])),
                "var_audit": r["var_audit"],
            }
            for r in records
        ],
    }
    mf_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    shutil.rmtree(tmp_root, ignore_errors=True)
    print(f"[{time.time()-t0:6.1f}s] GOLD POS SHARD {args.shard_id} DONE: {json.dumps({k: v for k, v in summary.items() if k != 'clips'})}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
