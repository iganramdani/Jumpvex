#!/usr/bin/env python3
"""
Backfill real ch19 (opticalSubFootRopeEnergy) into training/dataset/poses/*.tsv
from raw MP4 videos (e.g. mounted Google Drive in Colab or local --mp4-dir).

Mirrors Android OpticalRopeTracker.kt:
- Sub-foot ROI: 80x24 luma patch directly beneath the ankles.
- Overhead ROI: 64x20 luma patch above the head/shoulders (optional secondary).
- Static floor grout mask: 1-second EMA background rejection.
- 50/60 Hz AC flicker guard: global frame mean luma shift subtraction.

Usage (Google Colab with Drive mounted):
    python3 training/vm_pipeline/backfill_ch19_optical.py \
        --mp4-dir "/content/drive/MyDrive/Jumpvex" \
        --poses-dir training/dataset/poses
"""

import argparse
import os
from pathlib import Path
import cv2
import numpy as np


def find_mp4_index(mp4_dir: Path) -> dict[str, Path]:
    index: dict[str, Path] = {}
    for root, _, files in os.walk(mp4_dir):
        for fn in files:
            if fn.lower().endswith(".mp4"):
                stem = Path(fn).stem
                index[stem] = Path(root) / fn
                index[stem.replace(" ", "_").replace("[", "").replace("]", "")] = Path(root) / fn
    return index


def parse_ankle_and_head_coords(tsv_path: Path):
    rows = []
    with open(tsv_path, "r", encoding="utf-8") as f:
        for line in f:
            raw = line.rstrip("\n")
            if not raw or raw.startswith("#") or raw.startswith("ts_ms"):
                continue
            parts = raw.split("\t")
            if len(parts) < 3:
                continue
            ts_ms = int(float(parts[0]))
            lm = {}
            for tok in parts[1:]:
                if ":" not in tok:
                    continue
                k, v = tok.split(":", 1)
                if k in ("LEFT_ANKLE", "RIGHT_ANKLE", "NOSE", "LEFT_SHOULDER", "RIGHT_SHOULDER"):
                    vals = v.split(",")
                    if len(vals) >= 3:
                        lm[k] = (float(vals[0]), float(vals[1]), float(vals[2]))
            rows.append((ts_ms, parts, lm))
    return rows


def extract_optical_series(mp4_path: Path, rows) -> list[tuple[float, float]]:
    cap = cv2.VideoCapture(str(mp4_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {mp4_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    # Build frame lookup by nearest frame index for each TSV timestamp
    target_frames = [max(0, int(round((ts_ms / 1000.0) * fps))) for ts_ms, _, _ in rows]
    max_target = max(target_frames) if target_frames else 0

    results = [(0.0, 0.0)] * len(rows)
    frame_to_row_idxs: dict[int, list[int]] = {}
    for r_idx, f_idx in enumerate(target_frames):
        frame_to_row_idxs.setdefault(f_idx, []).append(r_idx)

    prev_sub = None
    prev_ovh = None
    bg_sub = None
    prev_global_mean = None
    alpha_bg = 1.0 / max(fps, 15.0)  # ~1s static floor EMA

    f_idx = 0
    while f_idx <= max_target:
        ok, frame = cap.read()
        if not ok:
            break
        if f_idx in frame_to_row_idxs:
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32)
            global_mean = float(np.mean(gray))
            flicker_delta = (global_mean - prev_global_mean) if prev_global_mean is not None else 0.0
            prev_global_mean = global_mean

            for r_idx in frame_to_row_idxs[f_idx]:
                _, _, lm = rows[r_idx]
                la = lm.get("LEFT_ANKLE")
                ra = lm.get("RIGHT_ANKLE")
                sub_e = 0.0
                ovh_e = 0.0
                if la and ra and la[2] >= 0.25 and ra[2] >= 0.25:
                    ank_y = int(max(la[1], ra[1]))
                    ank_x = int(0.5 * (la[0] + ra[0]))
                    span = max(36, int(abs(la[0] - ra[0]) * 1.8))
                    y0 = max(0, min(h - 10, ank_y - 4))
                    y1 = max(0, min(h, y0 + max(16, int(0.08 * h))))
                    x0 = max(0, min(w - 4, ank_x - span // 2))
                    x1 = max(0, min(w, ank_x + span // 2))
                    sub_patch = gray[y0:y1, x0:x1]
                    if sub_patch.shape[0] > 2 and sub_patch.shape[1] > 2:
                        roi = cv2.resize(sub_patch, (80, 24), interpolation=cv2.INTER_AREA)
                        if bg_sub is None:
                            bg_sub = roi.copy()
                        else:
                            bg_sub = (1.0 - alpha_bg) * bg_sub + alpha_bg * roi
                        if prev_sub is not None:
                            # AC flicker compensation + static floor grout + horizontal cable-sweep Sobel weighting
                            diff = np.abs((roi - prev_sub) - flicker_delta)
                            v_grad = np.zeros_like(diff)
                            v_grad[1:, :] = np.abs(diff[1:, :] - diff[:-1, :])
                            cable_weight = np.clip(0.5 + v_grad / 10.0, 0.5, 2.0)
                            fg_weight = np.clip(np.abs(roi - bg_sub) / 12.0, 0.25, 1.0)
                            sub_e = float(np.mean(diff * fg_weight * cable_weight))
                        prev_sub = roi

                nose = lm.get("NOSE")
                if nose and nose[2] >= 0.25:
                    nx, ny = int(nose[0]), int(nose[1])
                    oy1 = max(0, min(h, ny - int(0.06 * h)))
                    oy0 = max(0, min(h, oy1 - max(16, int(0.08 * h))))
                    ox0 = max(0, min(w, nx - max(32, int(0.12 * w))))
                    ox1 = max(0, min(w, nx + max(32, int(0.12 * w))))
                    ovh_patch = gray[oy0:oy1, ox0:ox1]
                    if ovh_patch.shape[0] > 2 and ovh_patch.shape[1] > 2:
                        roi_o = cv2.resize(ovh_patch, (64, 20), interpolation=cv2.INTER_AREA)
                        if prev_ovh is not None:
                            ovh_e = float(np.mean(np.abs((roi_o - prev_ovh) - flicker_delta)))
                        prev_ovh = roi_o

                results[r_idx] = (sub_e, ovh_e)
        f_idx += 1

    cap.release()
    return results


def update_tsv_opt(tsv_path: Path, opt_series: list[tuple[float, float]], rows) -> None:
    out_lines = []
    for (ts_ms, parts, _), (sub_e, ovh_e) in zip(rows, opt_series):
        opt_tok = f"OPT:{sub_e:.2f},{ovh_e:.2f}"
        body = [p for p in parts[1:] if not p.startswith("OPT:")]
        out_lines.append("\t".join([parts[0], opt_tok] + body))
    tsv_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description="Backfill ch19 opticalSubFootRopeEnergy into pose TSVs.")
    ap.add_argument("--mp4-dir", required=True, help="Root directory containing dataset MP4 videos.")
    ap.add_argument("--poses-dir", default="training/dataset/poses", help="Directory containing pose TSVs.")
    ap.add_argument("--dry-run", action="store_true", help="Report matched files without modifying TSVs.")
    args = ap.parse_args()

    mp4_index = find_mp4_index(Path(args.mp4_dir))
    poses_dir = Path(args.poses_dir)
    tsvs = sorted(poses_dir.glob("*.tsv"))
    matched = 0
    missing = []

    for tsv_p in tsvs:
        stem = tsv_p.stem
        mp4_p = mp4_index.get(stem)
        if mp4_p is None:
            missing.append(stem)
            continue
        matched += 1
        if args.dry_run:
            continue
        rows = parse_ankle_and_head_coords(tsv_p)
        opt_series = extract_optical_series(mp4_p, rows)
        update_tsv_opt(tsv_p, opt_series, rows)
        mean_sub = float(np.mean([x[0] for x in opt_series])) if opt_series else 0.0
        print(f"[OK] {stem}: {len(rows)} frames | mean_subfoot={mean_sub:.2f}")

    print(f"Summary: matched={matched}/{len(tsvs)}, missing={len(missing)}")
    if missing:
        print("Missing MP4s:", ", ".join(missing[:10]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
