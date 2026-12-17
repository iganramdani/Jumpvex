"""1-Click Colab T4 Runner: JGT-v13 Stage 5 Referee 2 (Wrist-Crop Handle Vision Referee).

Designed for direct terminal execution via:
    colab exec -s jvx2 -f training/vm_pipeline/colab_cli_jgt_referee2_wrist.py

Pipeline:
[1/5] Fail-fast CUDA T4 + Google Drive mount self-test.
[2/5] Sync Jumpvex repo + scan MyDrive/Jumpvex/mp4/ with strict 26-video Hold-Out exclusion.
[3/5] Extract & atomically cache 96x96 wrist crops (TSV fast-path + MediaPipe fallback).
[4/5] 5-Fold Stratified GroupKFold training (MobileNetV3-Small + Top-K/Gated-Attention MIL)
      with atomic per-fold auto-save/auto-resume.
[5/5] Full OOF AUROC, 4-Villain ropeless rejection report, wide-shot safety audit,
      and verified single-crop ONNX export (PyTorch vs ONNXRuntime parity <= 1e-4).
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

os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

T0 = time.time()
SEED = 42
BACKBONE = "mobilenet_v3_small"
N_SPLITS = 5
WARMUP_EPOCHS = 4
MIN_CKPT_EPOCH = 10
TOTAL_EPOCHS = 24
NON_JUMP_GROUPS = {'source-dark-wall-hand-dance'}
BATCH_SIZE = 16
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
KEY_DIAGNOSTIC_STEMS = (
    "VID_20261128_112922_562",
    "VID_20261123_041057_815",
    "VID_20261123_041108_722",
    "CA4qlPSnJ-e_0jump",
    "VID_20261213_071856_406",
    "VID_20261128_045635_193",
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
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(path)


def _ensure_pkg(import_name: str, pip_spec: str) -> None:
    try:
        __import__(import_name)
    except ImportError:
        print(f"[deps] Installing {pip_spec} ...", flush=True)
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", pip_spec],
            check=True,
        )


print("=== [1/5] FAIL-FAST DEVICE + DRIVE SELF-TEST ===", flush=True)
_set_seed(SEED)
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
with torch.no_grad():
    _a = torch.randn(128, 128, device=DEVICE)
    _b = (_a @ _a.T).sum().item()
assert np.isfinite(_b), f"{DEVICE} matmul self-test failed"
GPU_NAME = torch.cuda.get_device_name(0) if USE_CUDA else f"CPU ({os.cpu_count() or 1} cores)"
print(f"[{time.time() - T0:5.1f}s] DEVICE OK: {GPU_NAME} | torch={torch.__version__}", flush=True)

DRIVE_ROOT = pathlib.Path("/content/drive/MyDrive")
assert DRIVE_ROOT.is_dir(), "Google Drive not mounted! Run: colab drivemount -s jvx2"

JUMPVEX_DRIVE_ROOT = DRIVE_ROOT / "Jumpvex"
MP4_ROOT = JUMPVEX_DRIVE_ROOT / "mp4"
POS_DIR = MP4_ROOT / "JumpRope Positive"
NEG_DIR = MP4_ROOT / "Suffle Negative"
assert POS_DIR.is_dir(), f"Missing positive MP4 folder: {POS_DIR}"
assert NEG_DIR.is_dir(), f"Missing negative MP4 folder: {NEG_DIR}"

OUT_ROOT = JUMPVEX_DRIVE_ROOT / "jgt" / "JGT_v13_Referee2_WristHandle_Out"
FOLDS_DIR = OUT_ROOT / "folds_v2"
FOLDS_DIR.mkdir(parents=True, exist_ok=True)

TMP_ROOT = pathlib.Path("/tmp/jumpvex_jgt_referee2")
TMP_ROOT.mkdir(parents=True, exist_ok=True)
REPO_DIR = TMP_ROOT / "Jumpvex"

print("=== [2/5] SYNC JUMPVEX REPO + SCAN MP4 DATASET (ZERO-LEAKAGE) ===", flush=True)
if not (REPO_DIR / ".git").is_dir():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/iganramdani/Jumpvex.git", str(REPO_DIR)],
        check=True,
    )
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

PIPE_DIR = REPO_DIR / "training" / "vm_pipeline"
DS_DIR = REPO_DIR / "training" / "dataset"
POSES_DIR = DS_DIR / "poses"
POSE_TASK_PATH = REPO_DIR / "app" / "src" / "main" / "assets" / "models" / "pose_landmarker_full.task"

if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))

import jgt_referee2_wrist_handle as ref2

holdout_stems = ref2.load_holdout_stems(DS_DIR / "manifest_holdout20.tsv")
verified_groups = ref2.load_verified_groups(DS_DIR / "verified_groups.csv")
manifest_dims = ref2.load_manifest_dimensions(DS_DIR / "manifest_all.tsv")
gt_overrides = ref2.load_gt_label_overrides(DS_DIR / "ground_truth_all_videos.csv")


def _scan_mp4s(folder: pathlib.Path) -> list[pathlib.Path]:
    found: list[pathlib.Path] = []
    for root, _, files in os.walk(folder, followlinks=True):
        for fname in sorted(files):
            p = pathlib.Path(root) / fname
            if p.suffix.lower() in VIDEO_EXTENSIONS:
                found.append(p)
    found.sort(key=lambda x: x.name.lower())
    return found


raw_pos = _scan_mp4s(POS_DIR)
raw_neg = _scan_mp4s(NEG_DIR)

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
                "has_tsv": (POSES_DIR / f"{mp4_p.stem}.tsv").is_file(),
            }
        )

n_pos = sum(1 for r in records if r["label"] == 1)
n_neg = sum(1 for r in records if r["label"] == 0)
n_tsv = sum(1 for r in records if r["has_tsv"])
print(
    f"[{time.time() - T0:5.1f}s] Discovered {len(records)} trainable MP4s "
    f"(Pos={n_pos}, Neg={n_neg} | TSV={n_tsv}, MP-fallback={len(records) - n_tsv} | "
    f"Excluded HoldOut={excluded_holdout}, IJRC={excluded_ijrc})",
    flush=True,
)
assert len(records) >= 40 and n_pos >= 15 and n_neg >= 15, "Too few trainable videos discovered!"

print("=== [3/5] EXTRACT & CACHE 96x96 WRIST CROPS ===", flush=True)
CACHE_PATH = OUT_ROOT / "wrist_crops_cache_v1.npz"
cached_crops: dict[str, np.ndarray] = {}
cached_px: dict[str, float] = {}
cached_mode: dict[str, str] = {}

if CACHE_PATH.is_file():
    print(f"[{time.time() - T0:5.1f}s] Loading existing crop cache: {CACHE_PATH}", flush=True)
    with np.load(CACHE_PATH, allow_pickle=False) as z:
        c_stems = z["stems"].tolist()
        c_bags = z["bags"]
        c_counts = z["valid_counts"]
        c_px = z["wrist_px_median"]
        c_modes = z["source_modes"].tolist()
    for i, st in enumerate(c_stems):
        cnt = int(c_counts[i])
        cached_crops[str(st)] = c_bags[i, :cnt].copy()
        cached_px[str(st)] = float(c_px[i])
        cached_mode[str(st)] = str(c_modes[i])
    print(f"[{time.time() - T0:5.1f}s] Cache loaded: {len(cached_crops)} videos.", flush=True)

missing_recs = [r for r in records if r["stem"] not in cached_crops]
if missing_recs:
    need_mp = any(not r["has_tsv"] for r in missing_recs)
    mp_landmarker = None
    if need_mp:
        _ensure_pkg("mediapipe", "mediapipe>=0.10.14")
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        assert POSE_TASK_PATH.is_file(), f"Missing pose_landmarker_full.task: {POSE_TASK_PATH}"
        opts = mp_vision.PoseLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=str(POSE_TASK_PATH)),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_poses=1,
            min_pose_detection_confidence=0.30,
            min_pose_presence_confidence=0.30,
        )
        mp_landmarker = mp_vision.PoseLandmarker.create_from_options(opts)

    for idx, rec in enumerate(missing_recs, 1):
        res = ref2.extract_wrist_crops_for_video(
            rec["path"],
            poses_dir=POSES_DIR,
            manifest_dims=manifest_dims,
            mp_landmarker=mp_landmarker,
            max_frames=ref2.MAX_FRAMES_PER_VIDEO,
        )
        cached_crops[rec["stem"]] = res.crops_rgb
        cached_px[rec["stem"]] = res.wrist_crop_px_median
        cached_mode[rec["stem"]] = res.source_mode
        if idx % 20 == 0 or idx == len(missing_recs):
            print(
                f"  [{time.time() - T0:5.1f}s] Extracted {idx}/{len(missing_recs)} "
                f"(last={rec['stem']} crops={res.valid_count} px={res.wrist_crop_px_median:.1f} mode={res.source_mode})",
                flush=True,
            )

    if mp_landmarker is not None:
        mp_landmarker.close()

    # Save merged cache atomically to Drive.
    all_stems_sorted = sorted(cached_crops.keys())
    n_all = len(all_stems_sorted)
    bags_arr = np.zeros((n_all, ref2.MAX_CROPS_PER_VIDEO, ref2.CROP_SIZE, ref2.CROP_SIZE, 3), dtype=np.uint8)
    counts_arr = np.zeros((n_all,), dtype=np.int32)
    px_arr = np.zeros((n_all,), dtype=np.float32)
    modes_arr = np.array([cached_mode[s] for s in all_stems_sorted], dtype=object)
    for i, st in enumerate(all_stems_sorted):
        arr = cached_crops[st]
        cnt = min(arr.shape[0], ref2.MAX_CROPS_PER_VIDEO)
        if cnt > 0:
            bags_arr[i, :cnt] = arr[:cnt]
        counts_arr[i] = cnt
        px_arr[i] = cached_px[st]
    tmp_npz = CACHE_PATH.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        stems=np.array(all_stems_sorted, dtype=str),
        bags=bags_arr,
        valid_counts=counts_arr,
        wrist_px_median=px_arr,
        source_modes=np.array([cached_mode[s] for s in all_stems_sorted], dtype=str),
    )
    tmp_npz.replace(CACHE_PATH)
    print(f"[{time.time() - T0:5.1f}s] Saved atomic crop cache -> {CACHE_PATH}", flush=True)

# Filter to videos with at least 2 valid wrist crops.
usable_records = [r for r in records if cached_crops.get(r["stem"], np.zeros((0,))).shape[0] >= 2]
skipped_empty = len(records) - len(usable_records)
print(
    f"[{time.time() - T0:5.1f}s] Usable videos with >=2 wrist crops: {len(usable_records)} "
    f"(skipped empty={skipped_empty})",
    flush=True,
)
assert len(usable_records) >= 30, "Too few usable videos after crop extraction!"

stems_list = [r["stem"] for r in usable_records]
labels_list = [r["label"] for r in usable_records]
groups_list = [r["group"] for r in usable_records]
splits = ref2.build_stratified_group_folds(
    stems=stems_list,
    labels=labels_list,
    groups=groups_list,
    n_splits=N_SPLITS,
    holdout_stems=holdout_stems,
)


class WristBagDataset(Dataset):
    def __init__(self, indices: np.ndarray) -> None:
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        rec_idx = int(self.indices[item])
        st = stems_list[rec_idx]
        arr = cached_crops[st]
        cnt = min(arr.shape[0], ref2.MAX_CROPS_PER_VIDEO)
        bag = np.zeros((ref2.MAX_CROPS_PER_VIDEO, ref2.CROP_SIZE, ref2.CROP_SIZE, 3), dtype=np.uint8)
        if cnt > 0:
            bag[:cnt] = arr[:cnt]
        mask = np.zeros((ref2.MAX_CROPS_PER_VIDEO,), dtype=bool)
        mask[:cnt] = True
        # [N, H, W, 3] uint8 -> [N, 3, H, W] float32 in [0, 1]
        bag_t = torch.from_numpy(bag).permute(0, 3, 1, 2).float().div_(255.0)
        return bag_t, torch.from_numpy(mask), torch.tensor(labels_list[rec_idx], dtype=torch.float32), rec_idx


print("=== [4/5] 5-FOLD STRATIFIED GROUPKFOLD TRAINING ON TESLA T4 ===", flush=True)
device = DEVICE
oof_probs = np.full((len(usable_records),), np.nan, dtype=np.float64)
oof_topk_probs = np.full((len(usable_records),), np.nan, dtype=np.float64)
fold_summaries: list[dict[str, Any]] = []
best_overall_auc = -1.0
best_overall_ckpt: pathlib.Path | None = None

for fold_idx, (tr_idx, va_idx) in enumerate(splits):
    fold_ckpt = FOLDS_DIR / f"fold_{fold_idx}_best.pt"
    fold_json = FOLDS_DIR / f"fold_{fold_idx}_oof.json"

    if fold_ckpt.is_file() and fold_json.is_file():
        saved = json.loads(fold_json.read_text(encoding="utf-8"))
        for row in saved["val_predictions"]:
            idx_map = stems_list.index(row["stem"])
            oof_probs[idx_map] = float(row["handle_prob"])
            oof_topk_probs[idx_map] = float(row["topk_prob"])
        fold_summaries.append(saved["summary"])
        f_auc = float(saved["summary"]["best_val_auroc"])
        if f_auc > best_overall_auc:
            best_overall_auc = f_auc
            best_overall_ckpt = fold_ckpt
        print(
            f"[Fold {fold_idx}] Auto-resumed from Drive (val_auroc={f_auc:.4f}, best_ep={saved['summary']['best_epoch']})",
            flush=True,
        )
        continue

    _set_seed(SEED + fold_idx * 101)
    tr_pos = sum(1 for i in tr_idx if labels_list[int(i)] == 1)
    tr_neg = len(tr_idx) - tr_pos
    pos_weight = float(tr_neg) / float(max(1, tr_pos))

    model = ref2.WristHandleMILNet(
        backbone=BACKBONE,
        pretrained=True,
        hidden_dim=128,
        dropout=0.25,
        topk_frac=0.35,
        topk_min=2,
        topk_blend=0.85,
    ).to(device)

    tr_loader = DataLoader(WristBagDataset(tr_idx), batch_size=BATCH_SIZE, shuffle=True, num_workers=2, pin_memory=USE_CUDA)
    va_loader = DataLoader(WristBagDataset(va_idx), batch_size=BATCH_SIZE, shuffle=False, num_workers=2, pin_memory=USE_CUDA)

    # Phase 1: warmup head with frozen backbone.
    for p in model.features.parameters():
        p.requires_grad = False
    head_params = [p for n, p in model.named_parameters() if not n.startswith("features.")]
    optimizer = torch.optim.AdamW(head_params, lr=1.5e-3, weight_decay=1e-2)
    scheduler = None

    best_auc = -1.0
    best_val_loss = 1e9
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_preds: list[dict[str, Any]] = []

    for epoch in range(1, TOTAL_EPOCHS + 1):
        if epoch == WARMUP_EPOCHS + 1:
            for p in model.features.parameters():
                p.requires_grad = True
            optimizer = torch.optim.AdamW(
                [
                    {"params": model.features.parameters(), "lr": 1.5e-4},
                    {"params": head_params, "lr": 6.0e-4},
                ],
                weight_decay=1e-2,
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, TOTAL_EPOCHS - WARMUP_EPOCHS), eta_min=1e-5
            )

        model.train()
        tr_losses = []
        for bags, masks, ys, _ in tr_loader:
            bags = bags.to(device, non_blocking=True)
            masks = masks.to(device, non_blocking=True)
            ys = ys.to(device, non_blocking=True)
            bags, masks = ref2.augment_wrist_crop_bag(bags, masks, drop_prob=0.15)
            optimizer.zero_grad(set_to_none=True)
            out = model(bags, masks)
            loss = ref2.compute_mil_loss(out, ys, label_smoothing=0.03, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))
        if scheduler is not None:
            scheduler.step()

        # Validation
        model.eval()
        va_losses = []
        va_y_true: list[int] = []
        va_y_prob: list[float] = []
        va_rows: list[dict[str, Any]] = []
        with torch.no_grad():
            for bags, masks, ys, rec_idxs in va_loader:
                bags = bags.to(device, non_blocking=True)
                masks = masks.to(device, non_blocking=True)
                ys = ys.to(device, non_blocking=True)
                out = model(bags, masks)
                v_loss = ref2.compute_mil_loss(out, ys, label_smoothing=0.0, pos_weight=pos_weight)
                va_losses.append(float(v_loss.item()))
                v_logits = out["video_logit"].cpu().numpy()
                tk_logits = out["topk_logit"].cpu().numpy()
                probs = 1.0 / (1.0 + np.exp(-np.clip(v_logits, -30.0, 30.0)))
                topk_p = 1.0 / (1.0 + np.exp(-np.clip(tk_logits, -30.0, 30.0)))
                for k_i, r_idx in enumerate(rec_idxs.tolist()):
                    st = stems_list[int(r_idx)]
                    px_med = cached_px[st]
                    va_y_true.append(int(labels_list[int(r_idx)]))
                    va_y_prob.append(float(probs[k_i]))
                    va_rows.append(
                        {
                            "stem": st,
                            "filename": usable_records[int(r_idx)]["filename"],
                            "group": groups_list[int(r_idx)],
                            "label": int(labels_list[int(r_idx)]),
                            "video_logit": round(float(v_logits[k_i]), 5),
                            "handle_prob": round(float(probs[k_i]), 5),
                            "topk_prob": round(float(topk_p[k_i]), 5),
                            "wrist_crop_px_median": round(float(px_med), 2),
                            "scale_confidence": round(ref2.compute_scale_confidence(px_med), 4),
                            "valid_crops": int(cached_crops[st].shape[0]),
                        }
                    )

        val_auc = ref2.compute_auroc(va_y_true, va_y_prob)
        val_loss = float(np.mean(va_losses))
        is_eligible = epoch >= MIN_CKPT_EPOCH
        if is_eligible and (val_auc > best_auc + 1e-4 or (abs(val_auc - best_auc) <= 1e-4 and val_loss < best_val_loss)):
            best_auc = val_auc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_preds = va_rows

        if epoch in (1, WARMUP_EPOCHS, 10, 16, TOTAL_EPOCHS):
            print(
                f"  [Fold {fold_idx}] ep={epoch:02d}/{TOTAL_EPOCHS} "
                f"tr_loss={np.mean(tr_losses):.4f} va_loss={val_loss:.4f} va_auc={val_auc:.4f} "
                f"(best={best_auc:.4f}@ep{best_epoch})",
                flush=True,
            )

    assert best_state is not None, f"Fold {fold_idx} produced no eligible checkpoint!"
    tmp_pt = fold_ckpt.with_suffix(".pt.tmp")
    torch.save(
        {
            "backbone": BACKBONE,
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "best_val_auroc": best_auc,
            "best_val_loss": best_val_loss,
            "state_dict": best_state,
        },
        tmp_pt,
    )
    tmp_pt.replace(fold_ckpt)

    temp_scale = ref2.fit_temperature_scale(
        [r["video_logit"] for r in best_val_preds],
        [r["label"] for r in best_val_preds],
    )
    for r in best_val_preds:
        cal_z = float(r["video_logit"]) / temp_scale
        r["handle_prob"] = round(float(1.0 / (1.0 + np.exp(-np.clip(cal_z, -30.0, 30.0)))), 5)

    summary = {
        "fold": fold_idx,
        "train_videos": int(len(tr_idx)),
        "val_videos": int(len(va_idx)),
        "best_epoch": best_epoch,
        "temperature_scale": temp_scale,
        "best_val_auroc": round(best_auc, 5),
        "best_val_loss": round(best_val_loss, 5),
    }
    _atomic_write_json(fold_json, {"summary": summary, "val_predictions": best_val_preds})
    fold_summaries.append(summary)

    for row in best_val_preds:
        idx_map = stems_list.index(row["stem"])
        oof_probs[idx_map] = float(row["handle_prob"])
        oof_topk_probs[idx_map] = float(row["topk_prob"])
    if best_auc > best_overall_auc:
        best_overall_auc = best_auc
        best_overall_ckpt = fold_ckpt

print("=== [5/5] OOF AUDIT, VILLAIN DIAGNOSTICS & VERIFIED ONNX EXPORT ===", flush=True)
assert np.all(np.isfinite(oof_probs)), "Missing OOF predictions!"
oof_auroc = ref2.compute_auroc(labels_list, oof_probs)
oof_topk_auroc = ref2.compute_auroc(labels_list, oof_topk_probs)

y_arr = np.array(labels_list, dtype=np.int64)
pos_probs = oof_probs[y_arr == 1]
neg_probs = oof_probs[y_arr == 0]

# Evaluate practical operating thresholds for Cloud JGT-v13 & Studio FP-Blocker.
thr_table = {}
for thr in (0.30, 0.40, 0.50, 0.60, 0.70):
    tp = int((pos_probs >= thr).sum())
    fn = int((pos_probs < thr).sum())
    tn = int((neg_probs < thr).sum())
    fp = int((neg_probs >= thr).sum())
    thr_table[f"{thr:.2f}"] = {
        "pos_recall_pct": round(100.0 * tp / max(1, len(pos_probs)), 2),
        "neg_rejection_pct": round(100.0 * tn / max(1, len(neg_probs)), 2),
        "neg_fp_passed": fp,
        "pos_fn_blocked": fn,
    }

# Diagnostics on the 4 ropeless villains + 071856_406 + wide-shot 045635_193.
stem_to_idx = {s: i for i, s in enumerate(stems_list)}
key_diagnostics = {}
for key_s in KEY_DIAGNOSTIC_STEMS:
    matched = [s for s in stems_list if key_s.lower() in s.lower()]
    for m_s in matched:
        idx_m = stem_to_idx[m_s]
        px_m = cached_px[m_s]
        key_diagnostics[m_s] = {
            "label": int(labels_list[idx_m]),
            "handle_prob": round(float(oof_probs[idx_m]), 5),
            "topk_prob": round(float(oof_topk_probs[idx_m]), 5),
            "wrist_crop_px_median": round(float(px_m), 2),
            "scale_confidence": round(ref2.compute_scale_confidence(px_m), 4),
        }

# Export verified FP32 ONNX single-crop scorer from best fold checkpoint.
_ensure_pkg("onnx", "onnx>=1.16.0")
_ensure_pkg("onnxruntime", "onnxruntime>=1.17.0")
assert best_overall_ckpt is not None
best_bundle = torch.load(best_overall_ckpt, map_location="cpu", weights_only=True)
export_model = ref2.WristHandleMILNet(backbone=BACKBONE, pretrained=False)
export_model.load_state_dict(best_bundle["state_dict"])
onnx_path = OUT_ROOT / "jgt_referee2_wrist_handle_v2_fp32.onnx"
onnx_meta = ref2.export_single_crop_onnx(export_model, onnx_path, opset_version=17, verify_atol=1e-4)

oof_rows = []
for i, rec in enumerate(usable_records):
    px_i = cached_px[rec["stem"]]
    oof_rows.append(
        {
            "stem": rec["stem"],
            "filename": rec["filename"],
            "group": rec["group"],
            "label": int(rec["label"]),
            "handle_prob": round(float(oof_probs[i]), 5),
            "topk_prob": round(float(oof_topk_probs[i]), 5),
            "wrist_crop_px_median": round(float(px_i), 2),
            "scale_confidence": round(ref2.compute_scale_confidence(px_i), 4),
            "valid_crops": int(cached_crops[rec["stem"]].shape[0]),
            "source_mode": cached_mode[rec["stem"]],
        }
    )

verdict = {
    "stage": "JGT-v13 Stage 5 Referee 2 (Wrist-Crop Handle Vision Referee)",
    "gpu": GPU_NAME,
    "elapsed_min": round((time.time() - T0) / 60.0, 2),
    "backbone": BACKBONE,
    "videos_total": len(usable_records),
    "videos_pos": int(len(pos_probs)),
    "videos_neg": int(len(neg_probs)),
    "excluded_holdout": excluded_holdout,
    "excluded_ijrc": excluded_ijrc,
    "oof_auroc": round(oof_auroc, 5),
    "oof_topk_auroc": round(oof_topk_auroc, 5),
    "pos_prob_p50": round(float(np.median(pos_probs)), 4),
    "neg_prob_p50": round(float(np.median(neg_probs)), 4),
    "thresholds": thr_table,
    "key_diagnostics": key_diagnostics,
    "fold_summaries": fold_summaries,
    "onnx_export": onnx_meta,
}

_atomic_write_json(OUT_ROOT / "jgt_v13_referee2_v2_oof.json", {"predictions": oof_rows})
_atomic_write_json(OUT_ROOT / "jgt_v13_referee2_v2_verdict.json", verdict)

print("\n=== JGT-v13 REFEREE 2 VERDICT ===", flush=True)
print(json.dumps(verdict, indent=2), flush=True)
print(f"\nDONE in {(time.time() - T0) / 60.0:.2f} min! Saved to: {OUT_ROOT}", flush=True)
