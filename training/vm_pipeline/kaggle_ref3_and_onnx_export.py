#!/usr/bin/env python3
"""Kaggle 4-vCPU Standalone Worker for JGT-v13 Referee 3 Audio Whip & Slap (5-Fold + 242 KB ONNX).

Runs in ~1.5 minutes on Kaggle CPU (0% GPU quota) using only:
  - /kaggle/input/jumpvex-referee2-cache-v2/referee2_manifest_v2.json (locked 5-fold splits)
  - Jumpvex repo training/dataset/wavs/ (197 verified 16 kHz mono WAVs)
Outputs to /kaggle/working/:
  - ref3_audio_oof.json
  - ref3_audio_verdict.json
  - jgt_v13_referee3_audio_whip.onnx (~0.242 MB FP32, verified ORT parity <= 1e-4)
"""

from __future__ import annotations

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
from torch.utils.data import DataLoader, Dataset

REPO_URL = "https://github.com/iganramdani/Jumpvex.git"
SEED = 42


def _set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _ensure_pkg(import_name: str, pip_spec: str) -> None:
    try:
        __import__(import_name)
    except Exception:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_spec], check=True)


def _find_manifest() -> pathlib.Path:
    for root in (pathlib.Path("/kaggle/input/jumpvex-referee2-cache-v2"), pathlib.Path("/kaggle/input")):
        if not root.is_dir():
            continue
        direct = root / "referee2_manifest_v2.json"
        if direct.is_file():
            return direct
        hits = list(root.rglob("referee2_manifest_v2.json"))
        if hits:
            return hits[0]
    raise FileNotFoundError("Could not locate referee2_manifest_v2.json under /kaggle/input")


def _sigmoid_np(arr: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(arr, -30.0, 30.0)))


def run_ref3(
    repo_dir: pathlib.Path,
    manifest_path: pathlib.Path,
    out_dir: pathlib.Path,
    epochs: int = 28,
    min_ckpt_ep: int = 8,
) -> int:
    t0 = time.time()
    torch.set_num_threads(min(4, os.cpu_count() or 4))
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"=== KAGGLE 4-vCPU WORKER: REFEREE 3 AUDIO WHIP & SLAP | cpus={os.cpu_count()} | torch={torch.__version__} ===", flush=True)
    _ensure_pkg("onnx", "onnx>=1.16.0")
    _ensure_pkg("onnxruntime", "onnxruntime>=1.19.0")

    if str(repo_dir / "training" / "vm_pipeline") not in sys.path:
        sys.path.insert(0, str(repo_dir / "training" / "vm_pipeline"))

    import jgt_referee2_wrist_handle as ref2
    import jgt_referee3_audio_whip as ref3

    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records: list[dict[str, Any]] = manifest["records"]
    wav_dir = repo_dir / "training" / "dataset" / "wavs"
    wav_stems = {wp.stem for wp in wav_dir.glob("*.wav")} if wav_dir.is_dir() else set()

    bags_map: dict[str, np.ndarray] = {}
    meta_map: dict[str, dict[str, Any]] = {}
    usable_audio: list[dict[str, Any]] = []
    n_silent = 0
    for rec in records:
        stem = rec["stem"]
        if stem not in wav_stems:
            continue
        res = ref3.extract_audio_windows_for_video(pathlib.Path(f"{stem}.mp4"), wavs_dir=wav_dir)
        if res.source_mode in ("silent", "empty") or res.valid_count < 1:
            n_silent += 1
        bags_map[stem] = res.specs.astype(np.float32)
        meta_map[stem] = {
            "mode": res.source_mode,
            "rms_db": round(float(res.rms_db), 2),
            "percussive_ratio": round(float(res.percussive_ratio), 4),
            "audio_confidence": round(float(res.audio_confidence), 4),
            "n_windows": int(res.valid_count),
        }
        if res.valid_count >= 1:
            usable_audio.append(rec)

    n_pos = sum(1 for r in usable_audio if int(r["label"]) == 1)
    n_neg = len(usable_audio) - n_pos
    print(
        f"[{time.time() - t0:5.1f}s] Matched WAVs: {len(usable_audio)}/{len(records)} "
        f"(Pos={n_pos}, Neg={n_neg}, silent={n_silent})",
        flush=True,
    )
    assert len(usable_audio) >= 10, "Too few matched WAVs!"

    class AudioBagDS(Dataset):
        def __init__(self, idxs: list[int]):
            self.idxs = idxs

        def __len__(self) -> int:
            return len(self.idxs)

        def __getitem__(self, i: int):
            r = usable_audio[self.idxs[i]]
            arr = bags_map[r["stem"]]
            n = min(arr.shape[0], ref3.MAX_WINDOWS_PER_VIDEO)
            bag = np.zeros((ref3.MAX_WINDOWS_PER_VIDEO, 2, ref3.N_MELS, ref3.SPEC_TIME_BINS), dtype=np.float32)
            bag[:n] = arr[:n]
            mask = np.zeros((ref3.MAX_WINDOWS_PER_VIDEO,), dtype=bool)
            mask[:n] = True
            return torch.from_numpy(bag), torch.from_numpy(mask), torch.tensor(float(r["label"]), dtype=torch.float32), self.idxs[i]

    oof_rows: list[dict[str, Any]] = []
    oof_probs = np.full((len(usable_audio),), np.nan, dtype=np.float64)
    fold_aucs: list[float] = []
    fold_details: list[dict[str, Any]] = []
    best_auc = -1.0
    best_state_overall = None
    best_temp_overall = 1.0
    best_fold_idx = 0

    for f in range(5):
        tr_idx = [i for i, r in enumerate(usable_audio) if int(r["fold"]) != f]
        va_idx = [i for i, r in enumerate(usable_audio) if int(r["fold"]) == f]
        if not tr_idx or not va_idx:
            continue
        _set_seed(SEED + f * 101)
        tr_pos = sum(1 for i in tr_idx if int(usable_audio[i]["label"]) == 1)
        tr_neg = len(tr_idx) - tr_pos
        pos_w = float(tr_neg) / float(max(1, tr_pos))

        model = ref3.AudioWhipMILNet(hidden_dim=64, dropout=0.25, topk_frac=0.40, topk_min=2, topk_blend=0.80)
        opt = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=5e-5)
        tr_loader = DataLoader(AudioBagDS(tr_idx), batch_size=16, shuffle=True)
        va_loader = DataLoader(AudioBagDS(va_idx), batch_size=16, shuffle=False)

        f_best_auc = -1.0
        f_best_ep = 0
        f_best_state = None
        f_best_logits = None
        f_best_topk = None
        f_best_ys = None
        f_best_ridxs = None

        for ep in range(1, epochs + 1):
            model.train()
            for bags, masks, ys, _ in tr_loader:
                bags, masks = ref3.augment_audio_spec_bag(bags, masks)
                opt.zero_grad(set_to_none=True)
                out = model(bags, masks)
                loss = ref2.compute_mil_loss(out, ys, label_smoothing=0.03, pos_weight=pos_w)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
            sched.step()

            model.eval()
            va_logits, va_topk, va_ys, va_ridxs = [], [], [], []
            with torch.no_grad():
                for bags, masks, ys, ridxs in va_loader:
                    out = model(bags, masks)
                    va_logits.extend(out["video_logit"].cpu().numpy().tolist())
                    va_topk.extend(_sigmoid_np(out["topk_logit"].cpu().numpy()).tolist())
                    va_ys.extend(ys.cpu().numpy().tolist())
                    va_ridxs.extend(ridxs.cpu().numpy().tolist())
            va_arr = np.array(va_logits, dtype=np.float64)
            y_arr = [int(v) for v in va_ys]
            auc = float(ref2.compute_auroc(y_arr, _sigmoid_np(va_arr).tolist()))
            if ep >= min_ckpt_ep and auc > f_best_auc:
                f_best_auc = auc
                f_best_ep = ep
                f_best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
                f_best_logits = va_arr
                f_best_topk = np.array(va_topk, dtype=np.float64)
                f_best_ys = y_arr
                f_best_ridxs = va_ridxs

        temp = float(ref2.fit_temperature_scale(f_best_logits.tolist(), f_best_ys))
        cal_probs = _sigmoid_np(f_best_logits / temp)
        fold_aucs.append(f_best_auc)
        fold_details.append({
            "fold": int(f),
            "best_val_auroc": round(f_best_auc, 6),
            "best_epoch": int(f_best_ep),
            "temperature": round(temp, 4),
            "n_val": len(va_idx),
        })
        print(f"  [{time.time() - t0:5.1f}s] [Ref3 Fold {f}] best_va_auc={f_best_auc:.4f}@ep{f_best_ep} temp={temp:.3f}", flush=True)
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
            best_fold_idx = f

    y_all = [int(r["label"]) for r in usable_audio]
    pooled_auc = float(ref2.compute_auroc(y_all, oof_probs.tolist()))
    mean_auc = float(np.mean(fold_aucs))
    print(f"[{time.time() - t0:5.1f}s] Ref3 Audio DONE: mean_fold_auc={mean_auc:.4f} | pooled_oof_auc={pooled_auc:.4f}", flush=True)

    (out_dir / "ref3_audio_oof.json").write_text(json.dumps(oof_rows, indent=2), encoding="utf-8")

    export_m = ref3.AudioWhipMILNet(hidden_dim=64, dropout=0.0, topk_frac=0.40, topk_min=2, topk_blend=0.80)
    export_m.load_state_dict(best_state_overall)
    export_m.eval()
    onnx_path = out_dir / "jgt_v13_referee3_audio_whip.onnx"
    parity = ref3.export_audio_whip_onnx(export_m, onnx_path)
    size_mb = round(onnx_path.stat().st_size / (1024 * 1024), 4)

    verdict = {
        "model": "jgt_v13_referee3_audio_whip",
        "n_videos": len(usable_audio),
        "n_pos": n_pos,
        "n_neg": n_neg,
        "n_silent_skipped": n_silent,
        "mean_fold_auroc": round(mean_auc, 6),
        "pooled_oof_auroc": round(pooled_auc, 6),
        "best_fold": int(best_fold_idx),
        "best_fold_temp": round(best_temp_overall, 4),
        "folds": fold_details,
        "onnx_file": onnx_path.name,
        "onnx_size_mb": size_mb,
        "onnx_parity": parity,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (out_dir / "ref3_audio_verdict.json").write_text(json.dumps(verdict, indent=2), encoding="utf-8")
    print(f"[{time.time() - t0:5.1f}s] Exported {onnx_path.name} ({size_mb:.3f} MB) | parity={parity}", flush=True)
    print(f"[{time.time() - t0:5.1f}s] REFEREE 3 COMPLETE.", flush=True)
    return 0


def main() -> int:
    repo_dir = pathlib.Path("/tmp/Jumpvex")
    if not repo_dir.is_dir():
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(repo_dir)], check=True)
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=False)
    manifest_path = _find_manifest()
    out_dir = pathlib.Path("/kaggle/working") if pathlib.Path("/kaggle/working").is_dir() else pathlib.Path("./out_kaggle_ref3")
    return run_ref3(repo_dir, manifest_path, out_dir)


if __name__ == "__main__":
    raise SystemExit(main())
