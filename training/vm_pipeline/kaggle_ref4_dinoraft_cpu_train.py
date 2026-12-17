#!/usr/bin/env python3
"""Kaggle 1-CPU Trainer (0% GPU, ~2 min): Merge all 5 Referee 4 DINOv2+RAFT shards
and train 5-Fold Stratified GroupKFold DinoRaftFusionNet (zero leakage).
"""

from __future__ import annotations

import json
import os
import pathlib
import random
import sys
import time
import zipfile
from typing import Any

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["TORCH_COMPILE_DISABLE"] = "1"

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
    ref4: Any,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    fused_all, dino_all, raft_all = [], [], []
    with torch.no_grad():
        for b0 in range(0, len(dino_list), BATCH_SIZE):
            b1 = min(b0 + BATCH_SIZE, len(dino_list))
            d_t, d_m = ref4.pad_batch_sequences(dino_list[b0:b1], ref4.DINO_DIM, MAX_DINO_FRAMES)
            r_t, r_m = ref4.pad_batch_sequences(raft_list[b0:b1], ref4.RAFT_CHANNELS, MAX_RAFT_FRAMES)
            s_t = torch.from_numpy(stats_arr[b0:b1])
            out = model(d_t, d_m, r_t, r_m, s_t)
            fused_all.extend(out["fused_logit"].numpy().tolist())
            dino_all.extend(out["dino_logit"].numpy().tolist())
            raft_all.extend(out["raft_logit"].numpy().tolist())
    return (
        np.asarray(fused_all, dtype=np.float32),
        np.asarray(dino_all, dtype=np.float32),
        np.asarray(raft_all, dtype=np.float32),
    )


def main() -> int:
    torch.set_num_threads(max(1, os.cpu_count() or 4))
    pipe_dir = pathlib.Path(__file__).resolve().parent
    if str(pipe_dir) not in sys.path:
        sys.path.insert(0, str(pipe_dir))
    import jgt_referee2_wrist_handle as ref2
    import jgt_referee4_dinoraft as ref4

    inp = pathlib.Path("/kaggle/input")
    mf_hits = list(inp.rglob("manifest_core185.json"))
    assert mf_hits, "manifest_core185.json not found in /kaggle/input"
    manifest = json.loads(mf_hits[0].read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = manifest["videos"]

    # Unpack all 5 shard zips into /tmp/ref4_merged/
    merged_dir = pathlib.Path("/tmp/ref4_merged")
    merged_dir.mkdir(parents=True, exist_ok=True)
    shard_zips = sorted(inp.rglob("ref4_shard_*.zip"))
    print(f"Found {len(shard_zips)} shard zips in /kaggle/input", flush=True)
    assert len(shard_zips) >= 1, "No ref4_shard_*.zip found in /kaggle/input"
    for zp in shard_zips:
        with zipfile.ZipFile(zp, "r") as zf:
            zf.extractall(merged_dir)

    raft_dir = merged_dir / "raft_sym"
    dino_dir = merged_dir / "dino_sym"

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

    print(f"Loaded {len(valid_records)}/{len(records)} complete DINOv2+RAFT videos", flush=True)
    assert len(valid_records) >= 40, f"Too few cached videos: {len(valid_records)}"

    labels_all = np.array([r["label"] for r in valid_records], dtype=np.int64)
    groups_all = [r["group"] for r in valid_records]
    stats_all = np.stack(raft_stats_list, axis=0).astype(np.float32)

    stems_all = [r["stem"] for r in valid_records]
    folds = ref2.build_stratified_group_folds(stems_all, labels_all.tolist(), groups_all, n_splits=N_SPLITS)

    out_work = pathlib.Path("/kaggle/working")
    out_work.mkdir(parents=True, exist_ok=True)
    ckpt_tmp_dir = pathlib.Path("/tmp/ref4_ckpts")
    ckpt_tmp_dir.mkdir(parents=True, exist_ok=True)

    oof_predictions: list[dict[str, Any]] = []
    fold_summaries: list[dict[str, Any]] = []

    for fold_id, (tr_idx, va_idx) in enumerate(folds):
        tf = time.time()
        _set_seed(SEED + fold_id)
        tr_dino = [dino_seqs[i] for i in tr_idx]
        va_dino = [dino_seqs[i] for i in va_idx]
        tr_raft, va_raft, raft_mu, raft_sd = _fit_transform_raft_seq(
            [raft_seqs[i] for i in tr_idx],
            [raft_seqs[i] for i in va_idx],
        )
        tr_stats, va_stats, stat_mu, stat_sd = _fit_transform_stats(stats_all[tr_idx], stats_all[va_idx])
        tr_y = labels_all[tr_idx]
        va_y = labels_all[va_idx]

        pos_w = float(np.sum(tr_y == 0)) / max(1.0, float(np.sum(tr_y == 1)))
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_w]))

        model = ref4.DinoRaftFusionNet()
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=EPOCHS, eta_min=LR * 0.05)

        best_auroc = -1.0
        best_epoch = 0
        best_state: dict[str, Any] | None = None
        best_logits = (np.zeros(len(va_idx)), np.zeros(len(va_idx)), np.zeros(len(va_idx)))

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
                out = model(d_t, d_m, r_t, r_m, s_t)
                loss = (
                    criterion(out["fused_logit"], y_t)
                    + 0.30 * criterion(out["dino_logit"], y_t)
                    + 0.25 * criterion(out["raft_logit"], y_t)
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            f_z, d_z, r_z = _eval_split(model, va_dino, va_raft, va_stats, ref4)
            va_auroc = ref4.compute_roc_auc(va_y, f_z)
            if ep >= 6 and va_auroc > best_auroc:
                best_auroc = va_auroc
                best_epoch = ep
                best_logits = (f_z.copy(), d_z.copy(), r_z.copy())
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_state is not None
        f_z, d_z, r_z = best_logits
        temp = ref4.calibrate_temperature(f_z, va_y)
        temp_d = ref4.calibrate_temperature(d_z, va_y)
        temp_r = ref4.calibrate_temperature(r_z, va_y)
        probs_f = 1.0 / (1.0 + np.exp(-np.clip(f_z / temp, -30.0, 30.0)))
        probs_d = 1.0 / (1.0 + np.exp(-np.clip(d_z / temp_d, -30.0, 30.0)))
        probs_r = 1.0 / (1.0 + np.exp(-np.clip(r_z / temp_r, -30.0, 30.0)))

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
            ckpt_tmp_dir / f"fold_{fold_id}_best.pt",
        )

        for local_i, global_i in enumerate(va_idx):
            rec = valid_records[global_i]
            oof_predictions.append(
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
        fold_summaries.append(f_summary)
        print(
            f"[Fold {fold_id}] fused={best_auroc:.4f} | dino={f_summary['dino_only_auroc']:.4f} | "
            f"raft={f_summary['raft_only_auroc']:.4f} | ep={best_epoch} | {f_summary['elapsed_sec']}s",
            flush=True,
        )

    y_all = [p["label"] for p in oof_predictions]
    by_stem = {p["stem"]: p for p in oof_predictions}
    verdict = {
        "model": "jgt_v13_referee4_dinoraft",
        "n_videos": len(oof_predictions),
        "n_pos": sum(1 for y in y_all if y == 1),
        "n_neg": sum(1 for y in y_all if y == 0),
        "mean_fold_auroc": round(float(np.mean([s["best_val_auroc"] for s in fold_summaries])), 6),
        "pooled_oof_auroc": round(ref4.compute_roc_auc(y_all, [p["dinoraft_prob"] for p in oof_predictions]), 6),
        "pooled_dino_only_auroc": round(ref4.compute_roc_auc(y_all, [p["dino_prob"] for p in oof_predictions]), 6),
        "pooled_raft_only_auroc": round(ref4.compute_roc_auc(y_all, [p["raft_prob"] for p in oof_predictions]), 6),
        "folds": fold_summaries,
        "key_diagnostics": {s: by_stem[s] for s in KEY_DIAGNOSTIC_STEMS if s in by_stem},
        "elapsed_sec": round(time.time() - T0, 1),
    }

    (out_work / "jgt_v13_referee4_oof.json").write_text(
        json.dumps({"verdict": verdict, "predictions": oof_predictions}, indent=2),
        encoding="utf-8",
    )
    (out_work / "jgt_v13_referee4_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    with zipfile.ZipFile(out_work / "jgt_v13_referee4_folds.zip", "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(ckpt_tmp_dir.glob("*.pt")):
            zf.write(p, arcname=p.name)

    print("\n=== REFEREE 4 (DINOv2 + RAFT) VERDICT ===", flush=True)
    print(json.dumps(verdict, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
