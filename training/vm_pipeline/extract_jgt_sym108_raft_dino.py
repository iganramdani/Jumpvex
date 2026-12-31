#!/usr/bin/env python3
"""
Stage 2 Symmetric Extractor for Jumpvex Global Teacher (JGT-v12 Real Advance).

Extracts 100% distribution-matched, zero-domain-shift visual features across ALL
benchmark positives (Pure Freestyle) AND verified zero-jump hard negatives:
  1. Bandpass-ready RAFT-Small FP16 4-channel pose-guided ROI optical flow:
       [oh_flow, uf_flow, body_flow, bg_flow] at 15 FPS -> raft_sym/<stem>.npy (float32, [N, 4])
  2. DINOv2-Small (dinov2_vits14) FP16 384-d embeddings:
       5 FPS -> dino_sym/<stem>.npy (float16, [M, 384])

Mobile-Colab / Kaggle Safe:
  - Scans MP4 directories with os.walk(..., followlinks=True) for Google Drive shortcuts.
  - Atomic per-video checkpointing (.tmp -> os.replace) directly to --checkpoint-dir so
    screen-off / Colab disconnects resume cleanly with --resume.
  - Packs final permanent cache (~12-15 MB) into --zip-out with manifest_sym108.json.
"""

from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import os
import sys
import time
import zipfile
from pathlib import Path

import numpy as np

EXCL_TOKENS = ("ijrc", "ijru", "speed_30s", "speed_180s", "speed-sprint", "cenxiaolin1")
POSE_LANDMARKS = (
    "NOSE",
    "LEFT_SHOULDER",
    "RIGHT_SHOULDER",
    "LEFT_HIP",
    "RIGHT_HIP",
    "LEFT_ANKLE",
    "RIGHT_ANKLE",
    "LEFT_HEEL",
    "RIGHT_HEEL",
    "LEFT_FOOT_INDEX",
    "RIGHT_FOOT_INDEX",
)


def load_target_stems(dataset_dir: Path) -> tuple[list[str], list[str], dict[str, int]]:
    """Return sorted (pos_stems, neg_stems, gt_map) matching JGT-v11+ benchmark lists."""
    poses_dir = dataset_dir / "poses"
    grp_map: dict[str, str] = {}
    grp_csv = dataset_dir / "verified_groups.csv"
    if grp_csv.exists():
        with open(grp_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fn = (r.get("filename") or "").strip()
                if fn:
                    grp_map[Path(fn).stem] = (r.get("group") or r.get("group_id") or "").strip()

    gt_map: dict[str, int] = {}
    gt_csv = dataset_dir / "ground_truth_all_videos.csv"
    if gt_csv.exists():
        with open(gt_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fn = (r.get("filename") or "").strip()
                gt_s = (r.get("ground_truth_jumps") or "").strip()
                notes = (r.get("notes") or "").lower()
                if not fn or not gt_s.isdigit():
                    continue
                stem = Path(fn).stem
                gv = int(gt_s)
                if gv <= 0:
                    continue
                grp = grp_map.get(stem, "").lower()
                if any(tok in stem.lower() or tok in grp or tok in notes for tok in EXCL_TOKENS):
                    continue
                if (poses_dir / f"{stem}.tsv").exists():
                    gt_map[stem] = gv

    pos_stems = sorted(gt_map.keys())

    neg_candidates: list[str] = []
    neg_csv = dataset_dir / "verified_zero_jump_sources.csv"
    if neg_csv.exists():
        with open(neg_csv, "r", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                fn = (r.get("filename") or "").strip()
                if not fn:
                    continue
                s = Path(fn).stem
                if (poses_dir / f"{s}.tsv").exists() and s not in gt_map and s not in neg_candidates:
                    neg_candidates.append(s)

    oneshots = [s for s in neg_candidates if "oneshot" in s.lower() or "one_shot" in s.lower()]
    others = sorted(s for s in neg_candidates if s not in oneshots)
    neg_stems = oneshots + others
    return pos_stems, neg_stems, gt_map


def index_mp4_files(mp4_dirs: list[Path]) -> dict[str, Path]:
    """Recursively index MP4 files by stem (and lowercase stem) with followlinks=True."""
    exact_map: dict[str, Path] = {}
    for base in mp4_dirs:
        if not base.exists():
            continue
        for root, _, files in os.walk(str(base), followlinks=True):
            for fn in files:
                if fn.lower().endswith(".mp4"):
                    p = Path(root) / fn
                    stem = p.stem
                    if stem not in exact_map:
                        exact_map[stem] = p
    return exact_map


def resolve_mp4(stem: str, mp4_index: dict[str, Path]) -> Path | None:
    if stem in mp4_index:
        return mp4_index[stem]
    low = stem.lower()
    for k, p in mp4_index.items():
        if k.lower() == low:
            return p
    return None


def probe_video_size(mp4_path: Path) -> tuple[int, int] | None:
    """Return (width, height) in pixels from MP4 video header, or None if unavailable."""
    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return None
    w = int(round(float(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0.0)))
    h = int(round(float(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0.0)))
    cap.release()
    if w > 0 and h > 0:
        return (w, h)
    return None


def load_pose_boxes(
    tsv_path: Path,
    frame_size: tuple[float, float] | None = None,
) -> tuple[np.ndarray, np.ndarray] | tuple[None, None]:
    """Load per-frame normalized [x_min, x_max, head_y, sh_y, hip_y, ankle_y] in [0, 1]."""
    if not tsv_path.exists():
        return None, None
    raw_rows: list[tuple[float, dict[str, tuple[float, float, float]]]] = []
    max_abs_x = 0.0
    max_abs_y = 0.0
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) < 5:
                continue
            try:
                t_sec = float(parts[0]) / 1000.0
            except ValueError:
                continue
            raw_pts: dict[str, tuple[float, float, float]] = {}
            for tok in parts[1:]:
                if ":" not in tok:
                    continue
                k, v = tok.split(":", 1)
                if k in POSE_LANDMARKS:
                    vals = v.split(",")
                    if len(vals) >= 3:
                        try:
                            rx = float(vals[0])
                            ry = float(vals[1])
                            vis = float(vals[2])
                            if math.isfinite(rx) and math.isfinite(ry) and vis >= 0.15:
                                raw_pts[k] = (rx, ry, vis)
                                max_abs_x = max(max_abs_x, abs(rx))
                                max_abs_y = max(max_abs_y, abs(ry))
                        except ValueError:
                            pass
            if len(raw_pts) >= 4:
                raw_rows.append((t_sec, raw_pts))

    if len(raw_rows) < 2:
        return None, None

    if max(max_abs_x, max_abs_y) <= 1.5:
        scale_x, scale_y = 1.0, 1.0
    elif frame_size is not None and frame_size[0] > 0 and frame_size[1] > 0:
        scale_x, scale_y = float(frame_size[0]), float(frame_size[1])
    else:
        scale_x = max(1.0, max_abs_x)
        scale_y = max(1.0, max_abs_y)

    ts_list: list[float] = []
    box_list: list[list[float]] = []
    for t_sec, raw_pts in raw_rows:
        pts: dict[str, tuple[float, float, float]] = {
            k: (
                max(0.0, min(1.0, rx / scale_x)),
                max(0.0, min(1.0, ry / scale_y)),
                vis,
            )
            for k, (rx, ry, vis) in raw_pts.items()
        }
        xs = [p[0] for p in pts.values()]
        x_min = max(0.0, min(xs))
        x_max = min(1.0, max(xs))
        if x_max - x_min < 0.08:
            cx = 0.5 * (x_min + x_max)
            x_min = max(0.0, cx - 0.08)
            x_max = min(1.0, cx + 0.08)

        def _avg_y(names: tuple[str, ...], fallback: float) -> float:
            ys = [pts[n][1] for n in names if n in pts]
            return float(sum(ys) / len(ys)) if ys else fallback

        sh_y = _avg_y(("LEFT_SHOULDER", "RIGHT_SHOULDER"), 0.28)
        head_y = _avg_y(("NOSE",), max(0.05, sh_y - 0.10))
        hip_y = _avg_y(("LEFT_HIP", "RIGHT_HIP"), min(0.75, sh_y + 0.25))
        ankle_y = _avg_y(
            ("LEFT_ANKLE", "RIGHT_ANKLE", "LEFT_HEEL", "RIGHT_HEEL", "LEFT_FOOT_INDEX", "RIGHT_FOOT_INDEX"),
            min(0.95, hip_y + 0.30),
        )
        ts_list.append(t_sec)
        box_list.append([x_min, x_max, head_y, sh_y, hip_y, ankle_y])

    if len(ts_list) < 2:
        return None, None
    ts = np.asarray(ts_list, dtype=np.float32)
    boxes = np.asarray(box_list, dtype=np.float32)
    keep = np.concatenate([[True], np.diff(ts) > 1e-4])
    return ts[keep], boxes[keep]


def interp_boxes_to_times(
    t_frames: np.ndarray,
    pose_ts: np.ndarray | None,
    pose_boxes: np.ndarray | None,
) -> np.ndarray:
    """Interpolate [N, 6] pose boxes onto frame timestamps, with clean fallback."""
    n = len(t_frames)
    if pose_ts is None or pose_boxes is None or len(pose_ts) < 2:
        out = np.zeros((n, 6), dtype=np.float32)
        out[:, 0] = 0.25  # x_min
        out[:, 1] = 0.75  # x_max
        out[:, 2] = 0.20  # head_y
        out[:, 3] = 0.28  # sh_y
        out[:, 4] = 0.55  # hip_y
        out[:, 5] = 0.82  # ankle_y
        return out
    out = np.zeros((n, 6), dtype=np.float32)
    for c in range(6):
        out[:, c] = np.interp(t_frames, pose_ts, pose_boxes[:, c]).astype(np.float32)
    return out


def compute_4ch_roi_flow(mag_hw: np.ndarray, box: np.ndarray) -> tuple[float, float, float, float]:
    """Compute [oh_flow, uf_flow, body_flow, bg_flow] on a single [H, W] flow magnitude map."""
    h, w = mag_hw.shape
    x_min, x_max, head_y, sh_y, hip_y, ankle_y = [float(v) for v in box]
    bw = max(0.10, x_max - x_min)
    bh = max(0.20, ankle_y - head_y)

    def _slice_mean(y0: float, y1: float, x0: float, x1: float) -> float:
        iy0 = max(0, min(h - 1, int(round(y0 * h))))
        iy1 = max(iy0 + 1, min(h, int(round(y1 * h))))
        ix0 = max(0, min(w - 1, int(round(x0 * w))))
        ix1 = max(ix0 + 1, min(w, int(round(x1 * w))))
        patch = mag_hw[iy0:iy1, ix0:ix1]
        if patch.size == 0:
            return 0.0
        return float(np.mean(patch))

    # 1. Overhead rope whip zone above head
    oh_val = _slice_mean(max(0.0, head_y - 0.35 * bh), min(1.0, head_y + 0.05 * bh), max(0.0, x_min - 0.15 * bw), min(1.0, x_max + 0.15 * bw))
    # 2. Underfoot rope whip zone around/below ankles
    uf_val = _slice_mean(max(0.0, ankle_y - 0.12 * bh), min(1.0, ankle_y + 0.22 * bh), max(0.0, x_min - 0.20 * bw), min(1.0, x_max + 0.20 * bw))
    # 3. Core body motion (shoulders to hips)
    bd_val = _slice_mean(min(sh_y, hip_y), max(sh_y + 0.05, hip_y), x_min, x_max)

    # 4. Background / camera-shake zone outside expanded person box
    ex0 = max(0, min(w - 1, int(round((x_min - 0.25 * bw) * w))))
    ex1 = max(ex0 + 1, min(w, int(round((x_max + 0.25 * bw) * w))))
    left_strip = mag_hw[:, :ex0] if ex0 >= 8 else None
    right_strip = mag_hw[:, ex1:] if (w - ex1) >= 8 else None
    bg_vals = []
    if left_strip is not None and left_strip.size > 0:
        bg_vals.append(float(np.mean(left_strip)))
    if right_strip is not None and right_strip.size > 0:
        bg_vals.append(float(np.mean(right_strip)))
    if bg_vals:
        bg_val = float(sum(bg_vals) / len(bg_vals))
    else:
        border = max(4, w // 10)
        bg_val = 0.5 * (float(np.mean(mag_hw[:, :border])) + float(np.mean(mag_hw[:, -border:])))

    return oh_val, uf_val, bd_val, bg_val


def atomic_save_npy(target_path: Path, arr: np.ndarray) -> None:
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target_path.with_name(f"{target_path.stem}.tmp.npy")
    np.save(tmp_path, arr)
    os.replace(tmp_path, target_path)


def decode_sampled_frames(
    mp4_path: Path,
    raft_fps: float,
    raft_size: int,
    dino_fps: float,
    dino_size: int,
) -> tuple[list[np.ndarray], np.ndarray, list[np.ndarray]]:
    """Single-pass OpenCV decode returning 15-FPS RGB frames for RAFT and 5-FPS RGB frames for DINOv2."""
    import cv2

    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        return [], np.zeros((0,), dtype=np.float32), []
    fps_v = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    if not math.isfinite(fps_v) or fps_v < 5.0 or fps_v > 240.0:
        fps_v = 30.0

    raft_step_s = 1.0 / max(1e-3, float(raft_fps))
    dino_step_s = 1.0 / max(1e-3, float(dino_fps))
    next_raft_t = 0.0
    next_dino_t = 0.0
    eps = 1e-6

    raft_frames: list[np.ndarray] = []
    raft_times: list[float] = []
    dino_frames: list[np.ndarray] = []

    fi = 0
    while True:
        if not cap.grab():
            break
        t_s = fi / fps_v
        need_r = (t_s + eps) >= next_raft_t
        need_d = (t_s + eps) >= next_dino_t
        if need_r or need_d:
            ok, bgr = cap.retrieve()
            if not ok or bgr is None:
                break
            if need_r:
                bgr_r = cv2.resize(bgr, (raft_size, raft_size), interpolation=cv2.INTER_AREA)
                raft_frames.append(cv2.cvtColor(bgr_r, cv2.COLOR_BGR2RGB))
                raft_times.append(t_s)
                while (t_s + eps) >= next_raft_t:
                    next_raft_t += raft_step_s
            if need_d:
                bgr_d = cv2.resize(bgr, (dino_size, dino_size), interpolation=cv2.INTER_AREA)
                dino_frames.append(cv2.cvtColor(bgr_d, cv2.COLOR_BGR2RGB))
                while (t_s + eps) >= next_dino_t:
                    next_dino_t += dino_step_s
        fi += 1
    cap.release()
    return raft_frames, np.asarray(raft_times, dtype=np.float32), dino_frames


def extract_raft_4ch(
    raft_model,
    raft_frames: list[np.ndarray],
    raft_times: np.ndarray,
    pose_ts: np.ndarray | None,
    pose_boxes: np.ndarray | None,
    device,
    batch_size: int,
) -> np.ndarray:
    """Compute [N, 4] float32 [oh_flow, uf_flow, body_flow, bg_flow] using RAFT-Small FP16."""
    import torch

    n = len(raft_frames)
    if n < 2:
        return np.zeros((max(1, n), 4), dtype=np.float32)

    boxes = interp_boxes_to_times(raft_times, pose_ts, pose_boxes)
    out = np.zeros((n, 4), dtype=np.float32)

    # Convert to uint8 stack once: [N, H, W, 3]
    arr_u8 = np.stack(raft_frames, axis=0)
    n_pairs = n - 1

    with torch.no_grad():
        for b0 in range(0, n_pairs, batch_size):
            b1 = min(n_pairs, b0 + batch_size)
            # RAFT expects float tensors in [-1, 1], shape [B, 3, H, W]
            f1 = torch.from_numpy(arr_u8[b0:b1]).to(device, non_blocking=True).permute(0, 3, 1, 2).float()
            f2 = torch.from_numpy(arr_u8[b0 + 1 : b1 + 1]).to(device, non_blocking=True).permute(0, 3, 1, 2).float()
            f1 = (f1 / 127.5) - 1.0
            f2 = (f2 / 127.5) - 1.0
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16, enabled=(device.type == "cuda")):
                flows = raft_model(f1, f2, num_flow_updates=8)
                flow_last = flows[-1]  # [B, 2, H, W]
            mag = torch.sqrt(flow_last[:, 0].float() ** 2 + flow_last[:, 1].float() ** 2 + 1e-8).cpu().numpy()
            mag = np.nan_to_num(mag, nan=0.0, posinf=0.0, neginf=0.0)
            for k in range(b1 - b0):
                idx = b0 + k + 1
                out[idx] = compute_4ch_roi_flow(mag[k], boxes[idx])

    out[0] = out[1]
    out = np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)
    return out


def extract_dinov2_fp16(
    dino_model,
    dino_frames: list[np.ndarray],
    device,
    batch_size: int,
) -> np.ndarray:
    """Compute [M, 384] float16 DINOv2-Small CLS embeddings."""
    import torch

    if not dino_frames:
        return np.zeros((1, 384), dtype=np.float16)

    dtype_t = torch.float16 if device.type == "cuda" else torch.float32
    mean_t = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=dtype_t).view(1, 3, 1, 1)
    std_t = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=dtype_t).view(1, 3, 1, 1)

    embs: list[np.ndarray] = []
    with torch.no_grad():
        for b0 in range(0, len(dino_frames), batch_size):
            batch = np.stack(dino_frames[b0 : b0 + batch_size], axis=0)
            bt = torch.from_numpy(batch).to(device, dtype=dtype_t, non_blocking=True).permute(0, 3, 1, 2) / 255.0
            bt = (bt - mean_t) / std_t
            fe = dino_model(bt)
            fe_np = np.nan_to_num(fe.float().cpu().numpy(), nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)
            embs.append(fe_np)
    return np.concatenate(embs, axis=0)


def compute_quick_separability_audit(
    raft_dir: Path,
    pos_stems: list[str],
    neg_stems: list[str],
) -> dict[str, float]:
    """Quick sanity check: mean underfoot/body flow ratio on positives vs negatives."""
    from scipy.ndimage import uniform_filter1d
    from scipy.signal import butter, filtfilt

    def _stats(stems: list[str]) -> tuple[float, float, int]:
        uf_rms_list, ratio_list = [], []
        for s in stems:
            p = raft_dir / f"{s}.npy"
            if not p.exists():
                continue
            arr = np.load(p).astype(np.float32)
            if arr.ndim != 2 or arr.shape[0] < 25 or arr.shape[1] < 3:
                continue
            fs = 15.0
            b, a = butter(3, [1.2 / (fs / 2.0), 4.8 / (fs / 2.0)], btype="band")
            uf_bp = filtfilt(b, a, arr[:, 1])
            bd_bp = filtfilt(b, a, arr[:, 2])
            win = min(len(uf_bp), 15)
            uf_rms = float(np.mean(np.sqrt(uniform_filter1d(uf_bp ** 2, size=win) + 1e-8)))
            bd_rms = float(np.mean(np.sqrt(uniform_filter1d(bd_bp ** 2, size=win) + 1e-8)))
            uf_rms_list.append(uf_rms)
            ratio_list.append(uf_rms / (bd_rms + 0.15))
        if not uf_rms_list:
            return 0.0, 0.0, 0
        return float(np.mean(uf_rms_list)), float(np.mean(ratio_list)), len(uf_rms_list)

    pos_uf, pos_rat, n_pos = _stats(pos_stems)
    neg_uf, neg_rat, n_neg = _stats(neg_stems)
    return {
        "n_pos_audited": n_pos,
        "n_neg_audited": n_neg,
        "pos_mean_uf_rms": round(pos_uf, 4),
        "neg_mean_uf_rms": round(neg_uf, 4),
        "pos_mean_uf_ratio": round(pos_rat, 4),
        "neg_mean_uf_ratio": round(neg_rat, 4),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Stage 2 Symmetric BP-RAFT + DINOv2 extractor for JGT-v12.")
    ap.add_argument("--dataset-dir", type=Path, required=True, help="Path to Jumpvex/training/dataset")
    ap.add_argument("--mp4-dir", type=Path, action="append", required=True, help="MP4 root dir(s); supports Drive shortcuts")
    ap.add_argument("--checkpoint-dir", type=Path, required=True, help="Persistent dir for atomic per-video .npy caches")
    ap.add_argument("--zip-out", type=Path, required=True, help="Output zip path for permanent Kaggle dataset upload")
    ap.add_argument("--resume", action="store_true", help="Skip videos whose raft_sym + dino_sym .npy already exist")
    ap.add_argument("--raft-fps", type=float, default=15.0)
    ap.add_argument("--raft-size", type=int, default=256)
    ap.add_argument("--raft-batch", type=int, default=24)
    ap.add_argument("--dino-fps", type=float, default=5.0)
    ap.add_argument("--dino-size", type=int, default=224)
    ap.add_argument("--dino-batch", type=int, default=64)
    ap.add_argument("--skip-dino", action="store_true", help="Only extract symmetric BP-RAFT")
    args = ap.parse_args()

    import torch
    from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

    t0 = time.time()
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"=== JGT Stage 2 Symmetric Extractor | Device={device} ===", flush=True)
    if device.type == "cuda":
        print(f"  GPU: {torch.cuda.get_device_name(0)}", flush=True)

    pos_stems, neg_stems, gt_map = load_target_stems(args.dataset_dir)
    all_targets = [(s, "pos") for s in pos_stems] + [(s, "neg") for s in neg_stems]
    print(f"Target benchmark stems: {len(pos_stems)} positives + {len(neg_stems)} negatives = {len(all_targets)} total", flush=True)

    mp4_index = index_mp4_files(args.mp4_dir)
    print(f"Indexed {len(mp4_index)} MP4 files across {[str(p) for p in args.mp4_dir]}", flush=True)

    raft_dir = args.checkpoint_dir / "raft_sym"
    dino_dir = args.checkpoint_dir / "dino_sym"
    raft_dir.mkdir(parents=True, exist_ok=True)
    dino_dir.mkdir(parents=True, exist_ok=True)

    found_pos = sum(1 for s in pos_stems if resolve_mp4(s, mp4_index) is not None)
    found_neg = sum(1 for s in neg_stems if resolve_mp4(s, mp4_index) is not None)
    print(f"Matched MP4 coverage: Positives={found_pos}/{len(pos_stems)} | Negatives={found_neg}/{len(neg_stems)}", flush=True)

    # Check how many still need extraction
    pending = []
    for s, kind in all_targets:
        need_r = not (args.resume and (raft_dir / f"{s}.npy").exists())
        need_d = (not args.skip_dino) and not (args.resume and (dino_dir / f"{s}.npy").exists())
        if need_r or need_d:
            pending.append((s, kind, need_r, need_d))
        else:
            pass

    print(f"Resume check: {len(all_targets) - len(pending)} already cached | {len(pending)} pending", flush=True)

    raft_model = None
    dino_model = None
    if pending:
        print("Loading RAFT-Small (torchvision) FP16...", flush=True)
        raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()
        if not args.skip_dino:
            print("Loading DINOv2-Small (dinov2_vits14) FP16...", flush=True)
            dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device).eval()
            if device.type == "cuda":
                dino_model = dino_model.half()

    missing_stems: list[str] = []
    processed = 0
    for idx, (stem, kind, need_r, need_d) in enumerate(pending, 1):
        mp4_p = resolve_mp4(stem, mp4_index)
        if mp4_p is None:
            missing_stems.append(stem)
            print(f"[{idx:3d}/{len(pending)}] [MISSING-MP4] ({kind}) {stem}", flush=True)
            continue

        tv = time.time()
        raft_frames, raft_times, dino_frames = decode_sampled_frames(
            mp4_p,
            raft_fps=args.raft_fps,
            raft_size=args.raft_size,
            dino_fps=args.dino_fps,
            dino_size=args.dino_size,
        )
        if not raft_frames:
            missing_stems.append(stem)
            print(f"[{idx:3d}/{len(pending)}] [DECODE-FAIL] ({kind}) {stem}", flush=True)
            continue

        if need_r:
            frame_size = probe_video_size(mp4_p)
            pose_ts, pose_boxes = load_pose_boxes(
                args.dataset_dir / "poses" / f"{stem}.tsv",
                frame_size=frame_size,
            )
            raft_arr = extract_raft_4ch(
                raft_model,
                raft_frames,
                raft_times,
                pose_ts,
                pose_boxes,
                device=device,
                batch_size=args.raft_batch,
            )
            atomic_save_npy(raft_dir / f"{stem}.npy", raft_arr)

        if need_d and dino_model is not None:
            dino_arr = extract_dinov2_fp16(
                dino_model,
                dino_frames,
                device=device,
                batch_size=args.dino_batch,
            )
            atomic_save_npy(dino_dir / f"{stem}.npy", dino_arr)

        processed += 1
        del raft_frames, dino_frames
        if device.type == "cuda":
            torch.cuda.empty_cache()
        if idx % 5 == 0 or idx == len(pending):
            print(
                f"[{idx:3d}/{len(pending)}] ({kind}) {stem} | {time.time() - tv:.1f}s | "
                f"total={time.time() - t0:.0f}s",
                flush=True,
            )

    if raft_model is not None:
        del raft_model
    if dino_model is not None:
        del dino_model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    raft_pos_done = [s for s in pos_stems if (raft_dir / f"{s}.npy").exists()]
    raft_neg_done = [s for s in neg_stems if (raft_dir / f"{s}.npy").exists()]
    dino_pos_done = [s for s in pos_stems if (dino_dir / f"{s}.npy").exists()]
    dino_neg_done = [s for s in neg_stems if (dino_dir / f"{s}.npy").exists()]

    audit = compute_quick_separability_audit(raft_dir, pos_stems, neg_stems)
    manifest = {
        "schema": "jgt_sym108_v1",
        "raft_fps": args.raft_fps,
        "raft_size": args.raft_size,
        "raft_channels": ["oh_flow", "uf_flow", "body_flow", "bg_flow"],
        "dino_model": "dinov2_vits14",
        "dino_fps": args.dino_fps,
        "dino_dtype": "float16",
        "counts": {
            "raft_pos": len(raft_pos_done),
            "raft_neg": len(raft_neg_done),
            "dino_pos": len(dino_pos_done),
            "dino_neg": len(dino_neg_done),
            "target_pos": len(pos_stems),
            "target_neg": len(neg_stems),
        },
        "missing_stems": missing_stems,
        "separability_audit": audit,
    }
    manifest_path = args.checkpoint_dir / "manifest_sym108.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Pack permanent zip atomically
    args.zip_out.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = args.zip_out.with_name(f"{args.zip_out.stem}.tmp.zip")
    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.write(manifest_path, arcname="manifest_sym108.json")
        for sub, folder in (("raft_sym", raft_dir), ("dino_sym", dino_dir)):
            for p in sorted(folder.glob("*.npy")):
                zf.write(p, arcname=f"{sub}/{p.name}")
    os.replace(tmp_zip, args.zip_out)
    zip_mb = args.zip_out.stat().st_size / (1024 * 1024)

    print("\n================ STAGE 2 SYMMETRIC CACHE SUMMARY ================", flush=True)
    print(f"RAFT-Small 4ch : Pos={len(raft_pos_done)}/{len(pos_stems)} | Neg={len(raft_neg_done)}/{len(neg_stems)}", flush=True)
    print(f"DINOv2-Small   : Pos={len(dino_pos_done)}/{len(pos_stems)} | Neg={len(dino_neg_done)}/{len(neg_stems)}", flush=True)
    print(
        f"BP-RAFT Audit  : Pos uf_rms={audit['pos_mean_uf_rms']:.4f} (ratio={audit['pos_mean_uf_ratio']:.4f}) | "
        f"Neg uf_rms={audit['neg_mean_uf_rms']:.4f} (ratio={audit['neg_mean_uf_ratio']:.4f})",
        flush=True,
    )
    if missing_stems:
        print(f"Missing MP4s ({len(missing_stems)}): {missing_stems[:10]}", flush=True)
    print(f"Permanent Zip  : {args.zip_out} ({zip_mb:.2f} MB) | Elapsed={time.time() - t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
