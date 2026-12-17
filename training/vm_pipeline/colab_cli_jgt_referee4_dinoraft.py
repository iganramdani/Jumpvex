#!/usr/bin/env python3
"""1-Click Colab T4 GPU Runner: JGT-v13 Stage 5 Referee 4 (DINOv2-Small + RAFT-Small Full-Frame Vision).

Designed for Colab VM background execution via Termux launcher:
  1. Fail-fast CUDA T4 + Google Drive mount self-test.
  2. Sync Jumpvex repo + scan MyDrive/Jumpvex/mp4/ with the EXACT 185-video zero-leakage filter
     (26 Hold-Out excluded, IJRC/IJRU excluded, gt_overrides + NON_JUMP_GROUPS applied).
  3. Uniformly re-extract ALL 185 videos from scratch (atomic per-video auto-save/auto-resume)
     using RAFT-Small FP16 (15 FPS, 4-ch [oh_flow, uf_flow, body_flow, bg_flow]) +
     DINOv2-Small FP16 (5 FPS, 384-d full-frame CLS embeddings).
  4. Train 5-Fold Stratified GroupKFold (verified_groups.csv, zero leakage) DinoRaftFusionNet
     with per-fold StandardScaler fit on train split only and atomic fold auto-save/resume.
  5. Save jgt_v13_referee4_oof.json + jgt_v13_referee4_verdict.json + permanent cache zip to Drive.
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pathlib
import random
import subprocess
import sys
import time
import zipfile
from typing import Any

os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import numpy as np
import torch
import torch.nn as nn

T0 = time.time()
SEED = 42
N_SPLITS = 5
EPOCHS = 36
BATCH_SIZE = 16
LR = 1.2e-3
WEIGHT_DECAY = 2e-2
MAX_DINO_FRAMES = 256
MAX_RAFT_FRAMES = 768
NON_JUMP_GROUPS = {"source-dark-wall-hand-dance"}
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
KEY_DIAGNOSTIC_STEMS = (
    "VID_20261128_112922_562",
    "VID_20261123_041057_815",
    "VID_20261123_041108_722",
    "CA4qlPSnJ-e_0jump",
    "VID_20261213_071856_406",
    "VID_20261128_045635_193",
    "batch_process_2",
    "VID_20261128_081347_668",
    "VID_20261128_112031_395",
)


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _atomic_write_json(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def _scan_mp4s(folder: pathlib.Path) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    for root, _, files in os.walk(folder, followlinks=True):
        for fname in sorted(files):
            p = pathlib.Path(root) / fname
            if p.suffix.lower() in VIDEO_EXTENSIONS:
                found.append(p)
    found.sort(key=lambda x: x.name.lower())
    return found


def _fit_transform_stats(
    train_stats: np.ndarray,
    val_stats: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    mu = train_stats.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(train_stats.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
    tr = np.clip((train_stats - mu) / sd, -8.0, 8.0)
    va = np.clip((val_stats - mu) / sd, -8.0, 8.0)
    return tr, va, mu.squeeze(0), sd.squeeze(0)


def _fit_transform_raft_seq(
    train_seqs: list[np.ndarray],
    val_seqs: list[np.ndarray],
) -> tuple[list[np.ndarray], list[np.ndarray], np.ndarray, np.ndarray]:
    cat = np.concatenate([s for s in train_seqs if s.size > 0], axis=0)
    mu = cat.mean(axis=0, keepdims=True).astype(np.float32)
    sd = np.maximum(cat.std(axis=0, keepdims=True), 1e-4).astype(np.float32)
    tr = [np.clip((s - mu) / sd, -8.0, 8.0).astype(np.float32) for s in train_seqs]
    va = [np.clip((s - mu) / sd, -8.0, 8.0).astype(np.float32) for s in val_seqs]
    return tr, va, mu.squeeze(0), sd.squeeze(0)


def _eval_split(
    model: nn.Module,
    dino_list: list[np.ndarray],
    raft_list: list[np.ndarray],
    stats_arr: np.ndarray,
    device: torch.device,
    ref4: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    fused_all: list[float] = []
    dino_all: list[float] = []
    raft_all: list[float] = []
    with torch.no_grad():
        for b0 in range(0, len(dino_list), BATCH_SIZE):
            b1 = min(b0 + BATCH_SIZE, len(dino_list))
            d_t, d_m = ref4.pad_batch_sequences(dino_list[b0:b1], ref4.DINO_DIM, MAX_DINO_FRAMES)
            r_t, r_m = ref4.pad_batch_sequences(raft_list[b0:b1], ref4.RAFT_CHANNELS, MAX_RAFT_FRAMES)
            s_t = torch.from_numpy(stats_arr[b0:b1])
            out = model(
                d_t.to(device),
                d_m.to(device),
                r_t.to(device),
                r_m.to(device),
                s_t.to(device),
            )
            fused_all.extend(out["fused_logit"].detach().cpu().numpy().tolist())
            dino_all.extend(out["dino_logit"].detach().cpu().numpy().tolist())
            raft_all.extend(out["raft_logit"].detach().cpu().numpy().tolist())
    return (
        np.asarray(fused_all, dtype=np.float32),
        np.asarray(dino_all, dtype=np.float32),
        np.asarray(raft_all, dtype=np.float32),
    )


def main() -> int:
    ap = argparse.ArgumentParser(description="JGT-v13 Referee 4 (DINOv2-Small + RAFT-Small) Colab T4 Runner")
    ap.add_argument("--force-reextract", action="store_true", help="Ignore existing cache and re-extract all MP4s")
    ap.add_argument("--skip-extract", action="store_true", help="Use existing Drive cache and only run 5-fold training")
    ap.add_argument("--raft-fps", type=float, default=15.0)
    ap.add_argument("--raft-size", type=int, default=256)
    ap.add_argument("--raft-batch", type=int, default=32)
    ap.add_argument("--dino-fps", type=float, default=5.0)
    ap.add_argument("--dino-size", type=int, default=224)
    ap.add_argument("--dino-batch", type=int, default=64)
    args = ap.parse_args()

    print("=== [1/5] FAIL-FAST CUDA T4 + GOOGLE DRIVE SELF-TEST ===", flush=True)
    _set_seed(SEED)
    use_cuda = torch.cuda.is_available()
    device = torch.device("cuda" if use_cuda else "cpu")
    with torch.no_grad():
        a = torch.randn(128, 128, device=device)
        b = (a @ a.T).sum().item()
    assert np.isfinite(b), f"{device} matmul self-test failed"
    gpu_name = torch.cuda.get_device_name(0) if use_cuda else f"CPU ({os.cpu_count() or 1} cores)"
    print(f"[{time.time() - T0:5.1f}s] DEVICE OK: {gpu_name} | torch={torch.__version__}", flush=True)

    drive_root = pathlib.Path("/content/drive/MyDrive")
    assert drive_root.is_dir(), "Google Drive not mounted! Run: colab drivemount -s jvx2"

    jumpvex_drive = drive_root / "Jumpvex"
    mp4_root = jumpvex_drive / "mp4"
    pos_dir = mp4_root / "JumpRope Positive"
    neg_dir = mp4_root / "Suffle Negative"
    assert pos_dir.is_dir(), f"Missing positive MP4 folder: {pos_dir}"
    assert neg_dir.is_dir(), f"Missing negative MP4 folder: {neg_dir}"

    out_root = jumpvex_drive / "jgt" / "JGT_v13_Referee4_DinoRaft_Out"
    cache_root = out_root / "cache"
    raft_dir = cache_root / "raft_sym"
    dino_dir = cache_root / "dino_sym"
    folds_dir = out_root / "folds"
    for d in (raft_dir, dino_dir, folds_dir):
        d.mkdir(parents=True, exist_ok=True)

    tmp_root = pathlib.Path("/tmp/jumpvex_jgt_referee4")
    tmp_root.mkdir(parents=True, exist_ok=True)
    repo_dir = tmp_root / "Jumpvex"

    print("=== [2/5] SYNC JUMPVEX REPO + SCAN 185 CORE MP4s (ZERO-LEAKAGE) ===", flush=True)
    if not (repo_dir / ".git").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/iganramdani/Jumpvex.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=True)

    pipe_dir = repo_dir / "training" / "vm_pipeline"
    ds_dir = repo_dir / "training" / "dataset"
    poses_dir = ds_dir / "poses"
    if str(pipe_dir) not in sys.path:
        sys.path.insert(0, str(pipe_dir))

    import extract_jgt_sym108_raft_dino as sym_ex
    import jgt_referee2_wrist_handle as ref2
    import jgt_referee4_dinoraft as ref4

    holdout_stems = ref2.load_holdout_stems(ds_dir / "manifest_holdout20.tsv")
    verified_groups = ref2.load_verified_groups(ds_dir / "verified_groups.csv")
    gt_overrides = ref2.load_gt_label_overrides(ds_dir / "ground_truth_all_videos.csv")

    raw_pos = _scan_mp4s(pos_dir)
    raw_neg = _scan_mp4s(neg_dir)

    records: list[dict[str, Any]] = []
    seen_stems: set[str] = set()
    excluded_holdout = 0
    excluded_ijrc = 0

    for label, paths in ((1, raw_pos), (0, raw_neg)):
        for mp4_p in paths:
            stem_low = mp4_p.stem.lower()
            if stem_low in holdout_stems:
                excluded_holdout += 1
                continue
            if "ijrc" in stem_low or "ijru" in stem_low:
                excluded_ijrc += 1
                continue
            if stem_low in seen_stems:
                continue
            seen_stems.add(stem_low)
            grp = ref2.resolve_athlete_group(mp4_p.name, verified_groups)
            if "ijrc" in grp.lower() or "ijru" in grp.lower():
                excluded_ijrc += 1
                continue
            norm_stem = ref2.strip_media_ext(mp4_p.name)
            eff_label = int(label)
            if norm_stem in gt_overrides:
                eff_label = int(gt_overrides[norm_stem])
            elif grp.lower() in NON_JUMP_GROUPS:
                eff_label = 0
            records.append(
                {
                    "stem": mp4_p.stem,
                    "filename": mp4_p.name,
                    "path": mp4_p,
                    "label": eff_label,
                    "group": grp,
                    "has_tsv": (poses_dir / f"{mp4_p.stem}.tsv").is_file(),
                }
            )

    n_pos = sum(1 for r in records if r["label"] == 1)
    n_neg = sum(1 for r in records if r["label"] == 0)
    print(
        f"[{time.time() - T0:5.1f}s] Discovered {len(records)} trainable MP4s "
        f"(Pos={n_pos}, Neg={n_neg} | Excluded HoldOut={excluded_holdout}, IJRC={excluded_ijrc})",
        flush=True,
    )
    assert len(records) >= 40 and n_pos >= 15 and n_neg >= 15, "Too few trainable videos discovered!"

    print("=== [3/5] UNIFORM RE-EXTRACTION: DINOv2-Small (5 FPS) + RAFT-Small (15 FPS) ===", flush=True)
    if not args.skip_extract:
        pending = []
        for rec in records:
            s = rec["stem"]
            need_r = args.force_reextract or not (raft_dir / f"{s}.npy").is_file()
            need_d = args.force_reextract or not (dino_dir / f"{s}.npy").is_file()
            if need_r or need_d:
                pending.append((rec, need_r, need_d))
        print(
            f"[{time.time() - T0:5.1f}s] Cache status: {len(records) - len(pending)}/{len(records)} ready | "
            f"{len(pending)} pending",
            flush=True,
        )

        if pending:
            from torchvision.models.optical_flow import Raft_Small_Weights, raft_small

            print(f"[{time.time() - T0:5.1f}s] Loading RAFT-Small + DINOv2-Small FP16 on {device}...", flush=True)
            raft_model = raft_small(weights=Raft_Small_Weights.DEFAULT).to(device).eval()
            dino_model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14", verbose=False).to(device).eval()
            if device.type == "cuda":
                dino_model = dino_model.half()

            decode_failed: list[str] = []
            for idx, (rec, need_r, need_d) in enumerate(pending, 1):
                tv = time.time()
                stem = rec["stem"]
                mp4_p = rec["path"]
                raft_frames, raft_times, dino_frames = sym_ex.decode_sampled_frames(
                    mp4_p,
                    raft_fps=args.raft_fps,
                    raft_size=args.raft_size,
                    dino_fps=args.dino_fps,
                    dino_size=args.dino_size,
                )
                if not raft_frames or not dino_frames:
                    decode_failed.append(stem)
                    print(f"[{idx:3d}/{len(pending)}] [DECODE-FAIL] {stem}", flush=True)
                    continue

                if need_r:
                    frame_size = sym_ex.probe_video_size(mp4_p)
                    pose_ts, pose_boxes = sym_ex.load_pose_boxes(
                        poses_dir / f"{stem}.tsv",
                        frame_size=frame_size,
                    )
                    raft_arr = sym_ex.extract_raft_4ch(
                        raft_model,
                        raft_frames,
                        raft_times,
                        pose_ts,
                        pose_boxes,
                        device=device,
                        batch_size=args.raft_batch,
                    )
                    sym_ex.atomic_save_npy(raft_dir / f"{stem}.npy", raft_arr)

                if need_d:
                    dino_arr = sym_ex.extract_dinov2_fp16(
                        dino_model,
                        dino_frames,
                        device=device,
                        batch_size=args.dino_batch,
                    )
                    sym_ex.atomic_save_npy(dino_dir / f"{stem}.npy", dino_arr)

                del raft_frames, dino_frames
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                if idx % 5 == 0 or idx == len(pending):
                    print(
                        f"[{idx:3d}/{len(pending)}] {stem} | {time.time() - tv:.1f}s | total={time.time() - T0:.0f}s",
                        flush=True,
                    )

            del raft_model, dino_model
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if decode_failed:
                print(f"[WARN] Decode failed on {len(decode_failed)} clips: {decode_failed[:10]}", flush=True)

        # Pack permanent zip cache atomically
        zip_out = out_root / "jgt_v13_referee4_dinoraft_185_cache.zip"
        tmp_zip = out_root / "jgt_v13_referee4_dinoraft_185_cache.tmp.zip"
        with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
            for sub, folder in (("raft_sym", raft_dir), ("dino_sym", dino_dir)):
                for p in sorted(folder.glob("*.npy")):
                    zf.write(p, arcname=f"{sub}/{p.name}")
        os.replace(tmp_zip, zip_out)
        print(
            f"[{time.time() - T0:5.1f}s] Permanent cache zip ready: {zip_out.name} "
            f"({zip_out.stat().st_size / (1024 * 1024):.2f} MB)",
            flush=True,
        )

    print("=== [4/5] 5-FOLD STRATIFIED GROUPKFOLD TRAINING (ZERO-LEAKAGE) ===", flush=True)
    valid_records: list[dict[str, Any]] = []
    dino_seqs: list[np.ndarray] = []
    raft_seqs: list[np.ndarray] = []
    raft_stats_list: list[np.ndarray] = []

    for rec in records:
        s = rec["stem"]
        rp = raft_dir / f"{s}.npy"
        dp = dino_dir / f"{s}.npy"
        if not rp.is_file() or not dp.is_file():
            continue
        r_arr, _ = ref4.sanitize_sequence(np.load(rp), ref4.RAFT_CHANNELS, MAX_RAFT_FRAMES)
        d_arr, _ = ref4.sanitize_sequence(np.load(dp), ref4.DINO_DIM, MAX_DINO_FRAMES)
        valid_records.append(rec)
        raft_seqs.append(r_arr)
        dino_seqs.append(d_arr)
        raft_stats_list.append(ref4.extract_raft_physics_stats(r_arr))

    n_valid = len(valid_records)
    assert n_valid >= 40, f"Too few cached videos for training: {n_valid}"
    labels_all = np.array([r["label"] for r in valid_records], dtype=np.int64)
    groups_all = [r["group"] for r in valid_records]
    stats_all = np.stack(raft_stats_list, axis=0).astype(np.float32)

    stems_all = [r["stem"] for r in valid_records]
    folds = ref2.build_stratified_group_folds(stems_all, labels_all.tolist(), groups_all, n_splits=N_SPLITS)

    oof_predictions: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold_id, (tr_idx, va_idx) in enumerate(folds):
        tf = time.time()
        fold_oof_path = folds_dir / f"fold_{fold_id}_oof.json"
        fold_ckpt_path = folds_dir / f"fold_{fold_id}_best.pt"

        if fold_oof_path.is_file() and fold_ckpt_path.is_file() and not args.force_reextract:
            saved = json.loads(fold_oof_path.read_text(encoding="utf-8"))
            fold_summaries.append(saved["summary"])
            oof_predictions.extend(saved["predictions"])
            print(
                f"[Fold {fold_id}] Resumed from Drive: best_auroc={saved['summary']['best_val_auroc']:.4f} "
                f"(ep={saved['summary']['best_epoch']}, T={saved['summary']['temperature']:.2f})",
                flush=True,
            )
            continue

        _set_seed(SEED + fold_id)
        tr_dino = [dino_seqs[i] for i in tr_idx]
        va_dino = [dino_seqs[i] for i in va_idx]
        tr_raft_raw = [raft_seqs[i] for i in tr_idx]
        va_raft_raw = [raft_seqs[i] for i in va_idx]
        tr_raft, va_raft, raft_mu, raft_sd = _fit_transform_raft_seq(tr_raft_raw, va_raft_raw)
        tr_stats, va_stats, stat_mu, stat_sd = _fit_transform_stats(stats_all[tr_idx], stats_all[va_idx])
        tr_y = labels_all[tr_idx]
        va_y = labels_all[va_idx]

        pos_w = float(np.sum(tr_y == 0)) / max(1.0, float(np.sum(tr_y == 1)))
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w], device=device))

        model = ref4.DinoRaftFusionNet().to(device)
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.05)

        best_auroc = -1.0
        best_epoch = 0
        best_state: dict[str, Any] | None = None
        best_val_logits = (np.zeros(len(va_idx)), np.zeros(len(va_idx)), np.zeros(len(va_idx)))

        for ep in range(1, EPOCHS + 1):
            model.train()
            order = np.random.permutation(len(tr_idx))
            for b0 in range(0, len(order), BATCH_SIZE):
                sel = order[b0 : b0 + BATCH_SIZE]
                d_t, d_m = ref4.pad_batch_sequences([tr_dino[i] for i in sel], ref4.DINO_DIM, MAX_DINO_FRAMES)
                r_t, r_m = ref4.pad_batch_sequences([tr_raft[i] for i in sel], ref4.RAFT_CHANNELS, MAX_RAFT_FRAMES)
                s_t = torch.from_numpy(tr_stats[sel])
                y_t = torch.from_numpy(tr_y[sel].astype(np.float32))

                opt.zero_grad(set_to_none=True)
                out = model(
                    d_t.to(device),
                    d_m.to(device),
                    r_t.to(device),
                    r_m.to(device),
                    s_t.to(device),
                )
                y_dev = y_t.to(device)
                loss = (
                    criterion(out["fused_logit"], y_dev)
                    + 0.30 * criterion(out["dino_logit"], y_dev)
                    + 0.25 * criterion(out["raft_logit"], y_dev)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            f_z, d_z, r_z = _eval_split(model, va_dino, va_raft, va_stats, device, ref4)
            va_auroc = ref4.compute_roc_auc(va_y, f_z)
            if ep >= 6 and va_auroc > best_auroc:
                best_auroc = va_auroc
                best_epoch = ep
                best_val_logits = (f_z.copy(), d_z.copy(), r_z.copy())
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

            if ep % 12 == 0 or ep == EPOCHS:
                print(
                    f"[Fold {fold_id}] ep={ep:02d}/{EPOCHS} val_auroc={va_auroc:.4f} "
                    f"(best={best_auroc:.4f}@ep{best_epoch})",
                    flush=True,
                )

        assert best_state is not None
        f_z, d_z, r_z = best_val_logits
        temp = ref4.calibrate_temperature(f_z, va_y)
        temp_d = ref4.calibrate_temperature(d_z, va_y)
        temp_r = ref4.calibrate_temperature(r_z, va_y)

        probs_f = 1.0 / (1.0 + np.exp(-np.clip(f_z / temp, -30.0, 30.0)))
        probs_d = 1.0 / (1.0 + np.exp(-np.clip(d_z / temp_d, -30.0, 30.0)))
        probs_r = 1.0 / (1.0 + np.exp(-np.clip(r_z / temp_r, -30.0, 30.0)))

        # Atomic checkpoint save
        tmp_ckpt = fold_ckpt_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "state_dict": best_state,
                "fold": fold_id,
                "best_epoch": best_epoch,
                "best_val_auroc": best_auroc,
                "temperature": temp,
                "raft_mu": raft_mu,
                "raft_sd": raft_sd,
                "stat_mu": stat_mu,
                "stat_sd": stat_sd,
            },
            tmp_ckpt,
        )
        os.replace(tmp_ckpt, fold_ckpt_path)

        f_preds: list[dict[str, Any]] = []
        for local_i, global_i in enumerate(va_idx):
            rec = valid_records[global_i]
            f_preds.append(
                {
                    "stem": rec["stem"],
                    "filename": rec["filename"],
                    "label": int(rec["label"]),
                    "group": rec["group"],
                    "fold": fold_id,
                    "dinoraft_prob": round(float(probs_f[local_i]), 6),
                    "dino_prob": round(float(probs_d[local_i]), 6),
                    "raft_prob": round(float(probs_r[local_i]), 6),
                    "fused_logit": round(float(f_z[local_i]), 6),
                }
            )

        f_summary = {
            "fold": fold_id,
            "n_val": len(va_idx),
            "best_epoch": best_epoch,
            "best_val_auroc": round(float(best_auroc), 6),
            "dino_only_auroc": round(float(ref4.compute_roc_auc(va_y, d_z)), 6),
            "raft_only_auroc": round(float(ref4.compute_roc_auc(va_y, r_z)), 6),
            "temperature": temp,
            "elapsed_sec": round(time.time() - tf, 2),
        }
        _atomic_write_json(fold_oof_path, {"summary": f_summary, "predictions": f_preds})
        fold_summaries.append(f_summary)
        oof_predictions.extend(f_preds)

    print("=== [5/5] FULL OOF AUDIT & DIAGNOSTICS ===", flush=True)
    y_all = [p["label"] for p in oof_predictions]
    pooled_fused = ref4.compute_roc_auc(y_all, [p["dinoraft_prob"] for p in oof_predictions])
    pooled_dino = ref4.compute_roc_auc(y_all, [p["dino_prob"] for p in oof_predictions])
    pooled_raft = ref4.compute_roc_auc(y_all, [p["raft_prob"] for p in oof_predictions])
    mean_fold = float(np.mean([s["best_val_auroc"] for s in fold_summaries]))

    by_stem = {p["stem"]: p for p in oof_predictions}
    diag = {s: by_stem[s] for s in KEY_DIAGNOSTIC_STEMS if s in by_stem}

    verdict = {
        "model": "jgt_v13_referee4_dinoraft",
        "n_videos": len(oof_predictions),
        "n_pos": sum(1 for y in y_all if y == 1),
        "n_neg": sum(1 for y in y_all if y == 0),
        "mean_fold_auroc": round(mean_fold, 6),
        "pooled_oof_auroc": round(pooled_fused, 6),
        "pooled_dino_only_auroc": round(pooled_dino, 6),
        "pooled_raft_only_auroc": round(pooled_raft, 6),
        "folds": fold_summaries,
        "key_diagnostics": diag,
        "elapsed_sec": round(time.time() - T0, 1),
    }
    _atomic_write_json(out_root / "jgt_v13_referee4_oof.json", {"verdict": verdict, "predictions": oof_predictions})
    _atomic_write_json(out_root / "jgt_v13_referee4_verdict.json", verdict)
    print(json.dumps(verdict, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
