#!/usr/bin/env python3
"""Kaggle 4-vCPU Single-Fold Worker for JGT-v13 Referee 2 v2 + Bonus Referee 3 Audio (on Fold 0).

Designed to run 5 parallel Kaggle CPU sessions (Fold 0..4, 4 vCPU each = 20 vCPU total, 0% GPU quota).
Reads locked manifest + wrist crops cache from `/kaggle/input/jumpvex-referee2-cache-v2/`.
Outputs per fold to `/kaggle/working/`:
  - fold_{k}_best.pt
  - fold_{k}_oof.json
  - fold_{k}_ref2_wrist_handle.onnx
On Fold 0, also trains full 5-fold Referee 3 Audio Whip & Slap (~1.5 min on 4 vCPU) from repo WAVs:
  - ref3_audio_oof.json
  - ref3_audio_verdict.json
  - jgt_v13_referee3_audio_whip.onnx
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import random
import subprocess
import sys
import time
from typing import Any

os.environ.setdefault("TORCH_COMPILE_DISABLE", "1")
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Dataset

REPO_URL = "https://github.com/iganramdani/Jumpvex.git"
SEED = 42
BACKBONE = "mobilenet_v3_small"
WARMUP_EPOCHS = 4
TOTAL_EPOCHS = 24
MIN_CKPT_EPOCH = 10
BATCH_SIZE = 12


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _ensure_pkg(import_name: str, pip_spec: str) -> None:
    try:
        __import__(import_name)
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_spec], check=True)


def _find_dataset_file(filename: str) -> pathlib.Path:
    roots = [
        pathlib.Path("/kaggle/input/jumpvex-referee2-cache-v2"),
        pathlib.Path("/kaggle/input"),
    ]
    for r in roots:
        if not r.is_dir():
            continue
        direct = r / filename
        if direct.is_file():
            return direct
        hits = list(r.rglob(filename))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"Could not locate {filename} under /kaggle/input")


def _run_ref3_audio_5fold(repo_dir: pathlib.Path, manifest_records: list[dict[str, Any]], out_dir: pathlib.Path, t0: float) -> None:
    """Train full 5-fold Referee 3 Audio Whip & Slap on 4 vCPU (~1.5 min) from repo WAVs."""
    import jgt_referee3_audio_whip as ref3

    print(f"\n[{time.time() - t0:5.1f}s] === BONUS (FOLD 0): REFEREE 3 AUDIO WHIP & SLAP 5-FOLD ===", flush=True)
    wav_dir = repo_dir / "training" / "dataset" / "wavs"
    wav_index: dict[str, pathlib.Path] = {}
    if wav_dir.is_dir():
        for wp in wav_dir.glob("*.wav"):
            wav_index[ref3.strip_media_ext(wp.name)] = wp

    bags_map: dict[str, np.ndarray] = {}
    meta_map: dict[str, dict[str, Any]] = {}
    usable_audio: list[dict[str, Any]] = []
    n_silent = 0
    for rec in manifest_records:
        stem = rec["stem"]
        wp = wav_index.get(stem)
        if wp is None:
            continue
        res = ref3.extract_audio_bag_from_wav(wp)
        if res.mode == "silent" or res.bags.shape[0] < 1:
            n_silent += 1
        bags_map[stem] = res.bags.astype(np.float32)
        meta_map[stem] = {
            "mode": res.mode,
            "rms_db": round(float(res.rms_db), 2),
            "percussive_ratio": round(float(res.percussive_ratio), 4),
            "audio_confidence": round(float(res.audio_confidence), 4),
            "n_windows": int(res.bags.shape[0]),
        }
        if res.bags.shape[0] >= 1:
            usable_audio.append(rec)

    print(f"[{time.time() - t0:5.1f}s] Ref3 WAVs matched: {len(usable_audio)}/{len(manifest_records)} (silent={n_silent})", flush=True)
    if len(usable_audio) < 30:
        print("[WARN] Too few matched WAVs for Referee 3; skipping.", flush=True)
        return

    class AudioBagDS(Dataset):
        def __init__(self, idxs: list[int]):
            self.idxs = idxs

        def __len__(self) -> int:
            return len(self.idxs)

        def __getitem__(self, i: int):
            r = usable_audio[self.idxs[i]]
            arr = bags_map[r["stem"]]
            n = min(arr.shape[0], ref3.MAX_WINDOWS_PER_VIDEO)
            bag = np.zeros((ref3.MAX_WINDOWS_PER_VIDEO, 2, ref3.N_MELS, ref3.SPEC_FRAMES), dtype=np.float32)
            bag[:n] = arr[:n]
            mask = np.zeros((ref3.MAX_WINDOWS_PER_VIDEO,), dtype=bool)
            mask[:n] = True
            return torch.from_numpy(bag), torch.from_numpy(mask), torch.tensor(float(r["label"]), dtype=torch.float32), self.idxs[i]

    oof_rows: list[dict[str, Any]] = []
    oof_probs = np.full((len(usable_audio),), np.nan, dtype=np.float64)
    fold_aucs: list[float] = []
    best_auc = -1.0
    best_state_overall = None
    best_temp_overall = 1.0

    for f in range(5):
        tr_idx = [i for i, r in enumerate(usable_audio) if r["fold"] != f]
        va_idx = [i for i, r in enumerate(usable_audio) if r["fold"] == f]
        _set_seed(SEED + f * 101)
        tr_pos = sum(1 for i in tr_idx if usable_audio[i]["label"] == 1)
        tr_neg = len(tr_idx) - tr_pos
        pos_w = float(tr_neg) / float(max(1, tr_pos))

        model = ref3.AudioWhipMILNet(hidden_dim=64, dropout=0.25, topk_frac=0.40, topk_min=2, topk_blend=0.80)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=28, eta_min=5e-5)
        tr_loader = DataLoader(AudioBagDS(tr_idx), batch_size=16, shuffle=True)
        va_loader = DataLoader(AudioBagDS(va_idx), batch_size=16, shuffle=False)

        f_best_auc = -1.0
        f_best_state = None
        f_best_logits = None
        f_best_topk = None
        f_best_ys = None
        f_best_ridxs = None

        for ep in range(1, 29):
            model.train()
            for bags, masks, ys, _ in tr_loader:
                bags = ref3.augment_audio_bags(bags, masks)
                opt.zero_grad(set_to_none=True)
                out = model(bags, masks)
                loss = ref3.compute_audio_mil_loss(out["bag_logit"], out["topk_logit"], ys, pos_weight=pos_w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            va_logits, va_topk, va_ys, va_ridxs = [], [], [], []
            with torch.no_grad():
                for bags, masks, ys, ridxs in va_loader:
                    out = model(bags, masks)
                    va_logits.extend(out["bag_logit"].numpy().tolist())
                    va_topk.extend(torch.sigmoid(out["topk_logit"]).numpy().tolist())
                    va_ys.extend(ys.numpy().tolist())
                    va_ridxs.extend(ridxs.numpy().tolist())
            va_arr = np.array(va_logits, dtype=np.float64)
            y_arr = np.array(va_ys, dtype=np.int64)
            auc = float(roc_auc_score(y_arr, 1.0 / (1.0 + np.exp(-va_arr)))) if len(np.unique(y_arr)) > 1 else 0.5
            if ep >= 8 and auc > f_best_auc:
                f_best_auc = auc
                f_best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                f_best_logits = va_arr
                f_best_topk = np.array(va_topk, dtype=np.float64)
                f_best_ys = y_arr
                f_best_ridxs = va_ridxs

        temp = float(ref3.fit_temperature_scale(f_best_logits, f_best_ys))
        cal_probs = 1.0 / (1.0 + np.exp(-(f_best_logits / temp)))
        fold_aucs.append(f_best_auc)
        print(f"  [Ref3 Fold {f}] best_va_auc={f_best_auc:.4f} temp={temp:.3f}", flush=True)
        for pos_i, ridx in enumerate(f_best_ridxs):
            rec = usable_audio[int(ridx)]
            oof_probs[int(ridx)] = float(cal_probs[pos_i])
            oof_rows.append({
                "stem": rec["stem"],
                "label": int(rec["label"]),
                "athlete_group": rec["athlete_group"],
                "fold": int(f),
                "whip_prob": round(float(cal_probs[pos_i]), 6),
                "topk_prob": round(float(f_best_topk[pos_i]), 6),
                **meta_map[rec["stem"]],
            })
        if f_best_auc > best_auc:
            best_auc = f_best_auc
            best_state_overall = f_best_state
            best_temp_overall = temp

    y_all = np.array([r["label"] for r in usable_audio], dtype=np.int64)
    pooled_auc = float(roc_auc_score(y_all, oof_probs))
    mean_auc = float(np.mean(fold_aucs))
    print(f"[{time.time() - t0:5.1f}s] Ref3 Audio DONE: mean_fold_auc={mean_auc:.4f} | pooled_oof_auc={pooled_auc:.4f}", flush=True)

    (out_dir / "ref3_audio_oof.json").write_text(json.dumps(oof_rows, indent=2), encoding="utf-8")
    verdict = {
        "model": "jgt_v13_referee3_audio_whip",
        "n_videos": len(usable_audio),
        "mean_fold_auroc": round(mean_auc, 6),
        "pooled_oof_auroc": round(pooled_auc, 6),
        "fold_aurocs": [round(x, 6) for x in fold_aucs],
        "best_fold_temp": round(best_temp_overall, 4),
    }

    _ensure_pkg("onnx", "onnx>=1.16.0")
    export_m = ref3.AudioWhipMILNet(hidden_dim=64, dropout=0.0, topk_frac=0.40, topk_min=2, topk_blend=0.80)
    export_m.load_state_dict(best_state_overall)
    export_m.eval()
    onnx_path = out_dir / "jgt_v13_referee3_audio_whip.onnx"
    ref3.export_audio_onnx(export_m, onnx_path)
    verdict["onnx_size_mb"] = round(onnx_path.stat().st_size / (1024 * 1024), 4)
    (out_dir / "ref3_audio_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(f"[{time.time() - t0:5.1f}s] Exported Ref3 ONNX: {onnx_path.name} ({verdict['onnx_size_mb']:.3f} MB)", flush=True)


def main() -> int:
    t0 = time.time()
    ap = argparse.ArgumentParser()
    ap.add_argument("--fold", type=int, default=int(os.environ.get("JUMPVEX_FOLD_ID", "0")))
    args = ap.parse_args()
    fold_id = int(args.fold)
    assert 0 <= fold_id < 5, f"Invalid fold_id: {fold_id}"

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    _set_seed(SEED + fold_id * 101)
    out_dir = pathlib.Path("/kaggle/working") if pathlib.Path("/kaggle/working").is_dir() else pathlib.Path("./out_kaggle_fold")
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== KAGGLE 4-vCPU WORKER: REFEREE 2 v2 FOLD {fold_id} | cpus={os.cpu_count()} | torch={torch.__version__} ===", flush=True)

    repo_dir = pathlib.Path("/tmp/Jumpvex")
    if not repo_dir.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(repo_dir)], check=True)
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=False)
    sys.path.insert(0, str(repo_dir / "training" / "vm_pipeline"))

    import jgt_referee2_wrist_handle as ref2  # noqa: E402

    manifest_path = _find_dataset_file("referee2_manifest_v2.json")
    cache_npz = _find_dataset_file("wrist_crops_cache_v1.npz")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = manifest["records"]
    print(f"[{time.time() - t0:5.1f}s] Loaded manifest: {len(records)} videos (Pos={manifest['n_pos']}, Neg={manifest['n_neg']})", flush=True)

    crops_cache: dict[str, np.ndarray] = {}
    with np.load(cache_npz, allow_pickle=False) as data:
        for r in records:
            crops_cache[r["stem"]] = data[f"crops__{r['stem']}"]
    print(f"[{time.time() - t0:5.1f}s] Loaded crop cache into RAM.", flush=True)

    tr_idx = [i for i, r in enumerate(records) if int(r["fold"]) != fold_id]
    va_idx = [i for i, r in enumerate(records) if int(r["fold"]) == fold_id]
    tr_pos = sum(1 for i in tr_idx if int(records[i]["label"]) == 1)
    tr_neg = len(tr_idx) - tr_pos
    pos_weight = float(tr_neg) / float(max(1, tr_pos))
    print(f"[{time.time() - t0:5.1f}s] Fold {fold_id}: train={len(tr_idx)} (pos={tr_pos}, neg={tr_neg}), val={len(va_idx)}", flush=True)

    class WristBagDS(Dataset):
        def __init__(self, idxs: list[int]):
            self.idxs = idxs

        def __len__(self) -> int:
            return len(self.idxs)

        def __getitem__(self, i: int):
            ridx = self.idxs[i]
            arr = crops_cache[records[ridx]["stem"]]
            cnt = min(arr.shape[0], ref2.MAX_CROPS_PER_VIDEO)
            bag = np.zeros((ref2.MAX_CROPS_PER_VIDEO, ref2.CROP_SIZE, ref2.CROP_SIZE, 3), dtype=np.uint8)
            bag[:cnt] = arr[:cnt]
            mask = np.zeros((ref2.MAX_CROPS_PER_VIDEO,), dtype=bool)
            mask[:cnt] = True
            bag_t = torch.from_numpy(bag).permute(0, 3, 1, 2).float().div_(255.0)
            return bag_t, torch.from_numpy(mask), torch.tensor(float(records[ridx]["label"]), dtype=torch.float32), ridx

    model = ref2.WristHandleMILNet(
        backbone=BACKBONE,
        pretrained=True,
        hidden_dim=128,
        dropout=0.30,
        topk_frac=0.35,
        topk_min=3,
        topk_blend=0.85,
    )
    model.set_backbone_trainable(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=2e-5)

    tr_loader = DataLoader(WristBagDS(tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=0)
    va_loader = DataLoader(WristBagDS(va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=0)

    best_auc = -1.0
    best_ep = 0
    best_state = None
    best_logits = None
    best_topk = None
    best_ys = None
    best_ridxs = None

    for ep in range(1, TOTAL_EPOCHS + 1):
        if ep == WARMUP_EPOCHS + 1:
            model.set_backbone_trainable(True)
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.encoder.parameters(), "lr": 1.5e-4, "weight_decay": 1e-2},
                    {"params": model.head.parameters(), "lr": 8.0e-4, "weight_decay": 1e-2},
                    {"params": model.attn_V.parameters(), "lr": 8.0e-4, "weight_decay": 1e-2},
                    {"params": model.attn_U.parameters(), "lr": 8.0e-4, "weight_decay": 1e-2},
                    {"params": model.attn_w.parameters(), "lr": 8.0e-4, "weight_decay": 1e-2},
                    {"params": model.bag_head.parameters(), "lr": 8.0e-4, "weight_decay": 1e-2},
                ]
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS - WARMUP_EPOCHS, eta_min=1e-5)

        model.train()
        tr_losses = []
        for bags, masks, ys, _ in tr_loader:
            bags = ref2.augment_wrist_bags(bags, masks)
            optimizer.zero_grad(set_to_none=True)
            out = model(bags, masks)
            loss = ref2.compute_mil_loss(out["bag_logit"], out["topk_logit"], ys, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        va_losses, va_logits, va_topk, va_ys, va_ridxs = [], [], [], [], []
        with torch.no_grad():
            for bags, masks, ys, ridxs in va_loader:
                out = model(bags, masks)
                vloss = ref2.compute_mil_loss(out["bag_logit"], out["topk_logit"], ys, pos_weight=pos_weight)
                va_losses.append(float(vloss.item()))
                va_logits.extend(out["bag_logit"].numpy().tolist())
                va_topk.extend(torch.sigmoid(out["topk_logit"]).numpy().tolist())
                va_ys.extend(ys.numpy().tolist())
                va_ridxs.extend(ridxs.numpy().tolist())

        va_arr = np.array(va_logits, dtype=np.float64)
        y_arr = np.array(va_ys, dtype=np.int64)
        auc = float(roc_auc_score(y_arr, 1.0 / (1.0 + np.exp(-va_arr)))) if len(np.unique(y_arr)) > 1 else 0.5
        if ep >= MIN_CKPT_EPOCH and auc > best_auc:
            best_auc = auc
            best_ep = ep
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            best_logits = va_arr
            best_topk = np.array(va_topk, dtype=np.float64)
            best_ys = y_arr
            best_ridxs = va_ridxs

        if ep in (1, 4, 10, 16, 20, TOTAL_EPOCHS):
            print(
                f"[{time.time() - t0:5.1f}s] [Fold {fold_id}] ep={ep:02d}/{TOTAL_EPOCHS} "
                f"tr={np.mean(tr_losses):.4f} va={np.mean(va_losses):.4f} auc={auc:.4f} (best={best_auc:.4f}@ep{best_ep})",
                flush=True,
            )

    assert best_state is not None
    temp = float(ref2.fit_temperature_scale(best_logits, best_ys))
    cal_probs = 1.0 / (1.0 + np.exp(-(best_logits / temp)))
    torch.save({"state_dict": best_state, "fold": fold_id, "best_val_auroc": best_auc, "best_epoch": best_ep, "temperature": temp}, out_dir / f"fold_{fold_id}_best.pt")

    val_rows = []
    for pos_i, ridx in enumerate(best_ridxs):
        rec = records[int(ridx)]
        val_rows.append({
            "stem": rec["stem"],
            "label": int(rec["label"]),
            "athlete_group": rec["athlete_group"],
            "fold": fold_id,
            "handle_prob": round(float(cal_probs[pos_i]), 6),
            "topk_prob": round(float(best_topk[pos_i]), 6),
            "median_handle_px": rec["median_handle_px"],
            "scale_confidence": rec["scale_confidence"],
        })

    oof_payload = {
        "summary": {
            "fold": fold_id,
            "best_val_auroc": round(best_auc, 6),
            "best_epoch": best_ep,
            "temperature": round(temp, 4),
            "n_val": len(val_rows),
            "elapsed_sec": round(time.time() - t0, 1),
        },
        "val_predictions": val_rows,
    }
    (out_dir / f"fold_{fold_id}_oof.json").write_text(json.dumps(oof_payload, indent=2), encoding="utf-8")
    print(f"[{time.time() - t0:5.1f}s] Saved fold_{fold_id}_oof.json (best_auroc={best_auc:.4f}, temp={temp:.3f})", flush=True)

    # Export fold ONNX so the best fold ONNX can be picked immediately after merge
    _ensure_pkg("onnx", "onnx>=1.16.0")
    exp_m = ref2.WristHandleMILNet(backbone=BACKBONE, pretrained=False, hidden_dim=128, dropout=0.0, topk_frac=0.35, topk_min=3, topk_blend=0.85)
    exp_m.load_state_dict(best_state)
    exp_m.eval()
    onnx_path = out_dir / f"fold_{fold_id}_ref2_wrist_handle.onnx"
    ref2.export_referee2_onnx(exp_m, onnx_path)
    print(f"[{time.time() - t0:5.1f}s] Exported {onnx_path.name} ({onnx_path.stat().st_size / (1024 * 1024):.2f} MB)", flush=True)

    # On Fold 0, also run Referee 3 Audio Whip & Slap 5-fold (~1.5 min on 4 vCPU)
    if fold_id == 0:
        _run_ref3_audio_5fold(repo_dir, records, out_dir, t0)

    print(f"[{time.time() - t0:5.1f}s] FOLD {fold_id} COMPLETE.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
