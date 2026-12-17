"""1-Click Colab T4 Runner: JGT-v13 Stage 5 Referee 3 (Audio Whip & Slap Referee).

Designed for background execution on Colab VM (logs streamed to Drive run.log).
Pipeline:
[1/5] Fail-fast CUDA T4 + Google Drive mount self-test.
[2/5] Sync Jumpvex repo + scan MyDrive/Jumpvex/mp4/ with GT label overrides & Hold-Out exclusion.
[3/5] Extract & atomically cache [8, 2, 64, 64] Log-Mel + Percussive Flux specs (repo WAVs + ffmpeg).
[4/5] 5-Fold Stratified GroupKFold training (AudioWhipMILNet) with per-fold temperature scaling.
[5/5] OOF AUROC, BGM/mute confidence audit, 4-Villain diagnostics, optional Joint Ref2+Ref3
      VAR fusion simulation, and verified FP32 ONNX export (parity <= 1e-4).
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
N_SPLITS = 5
MIN_CKPT_EPOCH = 10
TOTAL_EPOCHS = 32
BATCH_SIZE = 16
VIDEO_EXTENSIONS = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
NON_JUMP_GROUPS = {"source-dark-wall-hand-dance"}
KEY_DIAGNOSTIC_STEMS = (
    "VID_20261128_112922_562",
    "VID_20261123_041057_815",
    "VID_20261123_041108_722",
    "CA4qlPSnJ-e_0jump",
    "VID_20261213_071856_406",
    "VID_20261128_045635_193",
    "VID_20261211_105416_745",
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
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", pip_spec], check=True)


print("=== [1/5] FAIL-FAST DEVICE + DRIVE SELF-TEST ===", flush=True)
_set_seed(SEED)
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
with torch.no_grad():
    _a = torch.randn(128, 128, device=DEVICE)
    assert np.isfinite((_a @ _a.T).sum().item())
GPU_NAME = torch.cuda.get_device_name(0) if USE_CUDA else f"CPU ({os.cpu_count() or 1} cores)"
print(f"[{time.time() - T0:5.1f}s] DEVICE OK: {GPU_NAME} | torch={torch.__version__}", flush=True)

DRIVE_ROOT = pathlib.Path("/content/drive/MyDrive")
assert DRIVE_ROOT.is_dir(), "Google Drive not mounted!"
JUMPVEX_DRIVE_ROOT = DRIVE_ROOT / "Jumpvex"
MP4_ROOT = JUMPVEX_DRIVE_ROOT / "mp4"
POS_DIR = MP4_ROOT / "JumpRope Positive"
NEG_DIR = MP4_ROOT / "Suffle Negative"
assert POS_DIR.is_dir() and NEG_DIR.is_dir(), "Missing MP4 dataset directories!"

OUT_ROOT = JUMPVEX_DRIVE_ROOT / "jgt" / "JGT_v13_Referee3_AudioWhip_Out"
FOLDS_DIR = OUT_ROOT / "folds"
FOLDS_DIR.mkdir(parents=True, exist_ok=True)

TMP_ROOT = pathlib.Path("/tmp/jumpvex_jgt_referee3")
TMP_ROOT.mkdir(parents=True, exist_ok=True)
REPO_DIR = TMP_ROOT / "Jumpvex"

print("=== [2/5] SYNC JUMPVEX REPO + SCAN DATASET (GT-VERIFIED, ZERO-LEAKAGE) ===", flush=True)
if not (REPO_DIR / ".git").is_dir():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/iganramdani/Jumpvex.git", str(REPO_DIR)],
        check=True,
    )
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

PIPE_DIR = REPO_DIR / "training" / "vm_pipeline"
DS_DIR = REPO_DIR / "training" / "dataset"
WAVS_DIR = DS_DIR / "wavs"
if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))

import jgt_referee2_wrist_handle as ref2
import jgt_referee3_audio_whip as ref3

holdout_stems = ref2.load_holdout_stems(DS_DIR / "manifest_holdout20.tsv")
verified_groups = ref2.load_verified_groups(DS_DIR / "verified_groups.csv")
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


records: list[dict[str, Any]] = []
seen_stems: set[str] = set()
excluded_holdout = 0
excluded_ijrc = 0

for label, paths in ((1, _scan_mp4s(POS_DIR)), (0, _scan_mp4s(NEG_DIR))):
    for mp4_p in paths:
        norm_stem = ref2.strip_media_ext(mp4_p.name)
        if norm_stem in holdout_stems:
            excluded_holdout += 1
            continue
        grp = ref2.resolve_athlete_group(mp4_p.name, verified_groups)
        if "ijrc" in norm_stem or "ijru" in norm_stem or "ijrc" in grp.lower() or "ijru" in grp.lower():
            excluded_ijrc += 1
            continue
        if norm_stem in seen_stems:
            continue
        seen_stems.add(norm_stem)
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
            }
        )

n_pos = sum(1 for r in records if r["label"] == 1)
n_neg = sum(1 for r in records if r["label"] == 0)
print(
    f"[{time.time() - T0:5.1f}s] Discovered {len(records)} GT-verified MP4s "
    f"(Pos={n_pos}, Neg={n_neg} | Excluded HoldOut={excluded_holdout}, IJRC/IJRU={excluded_ijrc})",
    flush=True,
)

print("=== [3/5] EXTRACT & CACHE AUDIO WHIP-SLAP SPECTROGRAMS ===", flush=True)
CACHE_PATH = OUT_ROOT / "audio_specs_cache_v1.npz"
cached_specs: dict[str, np.ndarray] = {}
cached_meta: dict[str, tuple[float, float, float, str]] = {}

if CACHE_PATH.is_file():
    with np.load(CACHE_PATH, allow_pickle=False) as z:
        c_stems = z["stems"].tolist()
        c_bags = z["bags"]
        c_counts = z["valid_counts"]
        c_rms = z["rms_db"]
        c_perc = z["percussive_ratio"]
        c_conf = z["audio_confidence"]
        c_modes = z["source_modes"].tolist()
    for i, st in enumerate(c_stems):
        cnt = int(c_counts[i])
        cached_specs[str(st)] = c_bags[i, :cnt].copy()
        cached_meta[str(st)] = (float(c_rms[i]), float(c_perc[i]), float(c_conf[i]), str(c_modes[i]))
    print(f"[{time.time() - T0:5.1f}s] Loaded audio cache: {len(cached_specs)} videos.", flush=True)

missing_recs = [r for r in records if r["stem"] not in cached_specs]
if missing_recs:
    for idx, rec in enumerate(missing_recs, 1):
        res = ref3.extract_audio_windows_for_video(rec["path"], wavs_dir=WAVS_DIR)
        cached_specs[rec["stem"]] = res.specs
        cached_meta[rec["stem"]] = (res.rms_db, res.percussive_ratio, res.audio_confidence, res.source_mode)
        if idx % 30 == 0 or idx == len(missing_recs):
            print(
                f"  [{time.time() - T0:5.1f}s] Audio {idx}/{len(missing_recs)} "
                f"(last={rec['stem']} win={res.valid_count} rms={res.rms_db:.1f}dB conf={res.audio_confidence:.2f} mode={res.source_mode})",
                flush=True,
            )

    all_stems_sorted = sorted(cached_specs.keys())
    n_all = len(all_stems_sorted)
    bags_arr = np.zeros(
        (n_all, ref3.MAX_WINDOWS_PER_VIDEO, 2, ref3.N_MELS, ref3.SPEC_TIME_BINS),
        dtype=np.float32,
    )
    counts_arr = np.zeros((n_all,), dtype=np.int32)
    rms_arr = np.zeros((n_all,), dtype=np.float32)
    perc_arr = np.zeros((n_all,), dtype=np.float32)
    conf_arr = np.zeros((n_all,), dtype=np.float32)
    modes_arr = np.array([cached_meta[s][3] for s in all_stems_sorted], dtype=str)
    for i, st in enumerate(all_stems_sorted):
        arr = cached_specs[st]
        cnt = min(arr.shape[0], ref3.MAX_WINDOWS_PER_VIDEO)
        if cnt > 0:
            bags_arr[i, :cnt] = arr[:cnt]
        counts_arr[i] = cnt
        rms_arr[i], perc_arr[i], conf_arr[i], _ = cached_meta[st]
    tmp_npz = CACHE_PATH.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp_npz,
        stems=np.array(all_stems_sorted, dtype=str),
        bags=bags_arr,
        valid_counts=counts_arr,
        rms_db=rms_arr,
        percussive_ratio=perc_arr,
        audio_confidence=conf_arr,
        source_modes=modes_arr,
    )
    tmp_npz.replace(CACHE_PATH)
    print(f"[{time.time() - T0:5.1f}s] Saved atomic audio cache -> {CACHE_PATH}", flush=True)

usable_records = [r for r in records if cached_specs.get(r["stem"], np.zeros((0,))).shape[0] >= 1]
silent_skipped = len(records) - len(usable_records)
print(
    f"[{time.time() - T0:5.1f}s] Audible videos with >=1 window: {len(usable_records)} "
    f"(silent/muted skipped={silent_skipped})",
    flush=True,
)
assert len(usable_records) >= 30, "Too few audible videos!"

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


class AudioBagDataset(Dataset):
    def __init__(self, indices: np.ndarray) -> None:
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        rec_idx = int(self.indices[item])
        st = stems_list[rec_idx]
        arr = cached_specs[st]
        cnt = min(arr.shape[0], ref3.MAX_WINDOWS_PER_VIDEO)
        bag = np.zeros((ref3.MAX_WINDOWS_PER_VIDEO, 2, ref3.N_MELS, ref3.SPEC_TIME_BINS), dtype=np.float32)
        if cnt > 0:
            bag[:cnt] = arr[:cnt]
        mask = np.zeros((ref3.MAX_WINDOWS_PER_VIDEO,), dtype=bool)
        mask[:cnt] = True
        return torch.from_numpy(bag), torch.from_numpy(mask), torch.tensor(labels_list[rec_idx], dtype=torch.float32), rec_idx


print("=== [4/5] 5-FOLD STRATIFIED GROUPKFOLD TRAINING (AUDIOWHIPMILNET) ===", flush=True)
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
            oof_probs[idx_map] = float(row["whip_prob"])
            oof_topk_probs[idx_map] = float(row["topk_prob"])
        fold_summaries.append(saved["summary"])
        f_auc = float(saved["summary"]["best_val_auroc"])
        if f_auc > best_overall_auc:
            best_overall_auc = f_auc
            best_overall_ckpt = fold_ckpt
        print(f"[Fold {fold_idx}] Auto-resumed (va_auc={f_auc:.4f})", flush=True)
        continue

    _set_seed(SEED + fold_idx * 101)
    tr_pos = sum(1 for i in tr_idx if labels_list[int(i)] == 1)
    tr_neg = len(tr_idx) - tr_pos
    pos_weight = float(tr_neg) / float(max(1, tr_pos))

    model = ref3.AudioWhipMILNet(hidden_dim=64, dropout=0.25, topk_frac=0.40, topk_min=2, topk_blend=0.80).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1.2e-3, weight_decay=1e-2)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TOTAL_EPOCHS, eta_min=5e-5)

    tr_loader = DataLoader(AudioBagDataset(tr_idx), batch_size=BATCH_SIZE, shuffle=True)
    va_loader = DataLoader(AudioBagDataset(va_idx), batch_size=BATCH_SIZE, shuffle=False)

    best_auc = -1.0
    best_val_loss = 1e9
    best_epoch = 0
    best_state: dict[str, torch.Tensor] | None = None
    best_val_preds: list[dict[str, Any]] = []

    for epoch in range(1, TOTAL_EPOCHS + 1):
        model.train()
        tr_losses = []
        for bags, masks, ys, _ in tr_loader:
            bags, masks, ys = bags.to(device), masks.to(device), ys.to(device)
            bags, masks = ref3.augment_audio_spec_bag(bags, masks)
            optimizer.zero_grad(set_to_none=True)
            out = model(bags, masks)
            loss = ref2.compute_mil_loss(out, ys, label_smoothing=0.03, pos_weight=pos_weight)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            optimizer.step()
            tr_losses.append(float(loss.item()))
        scheduler.step()

        model.eval()
        va_losses, va_y_true, va_y_prob, va_rows = [], [], [], []
        with torch.no_grad():
            for bags, masks, ys, rec_idxs in va_loader:
                bags, masks, ys = bags.to(device), masks.to(device), ys.to(device)
                out = model(bags, masks)
                v_loss = ref2.compute_mil_loss(out, ys, label_smoothing=0.0, pos_weight=pos_weight)
                va_losses.append(float(v_loss.item()))
                v_logits = out["video_logit"].cpu().numpy()
                tk_logits = out["topk_logit"].cpu().numpy()
                probs = 1.0 / (1.0 + np.exp(-np.clip(v_logits, -30.0, 30.0)))
                tk_p = 1.0 / (1.0 + np.exp(-np.clip(tk_logits, -30.0, 30.0)))
                for k_i, r_idx in enumerate(rec_idxs.tolist()):
                    st = stems_list[int(r_idx)]
                    rms_db, perc_r, a_conf, src_m = cached_meta[st]
                    va_y_true.append(int(labels_list[int(r_idx)]))
                    va_y_prob.append(float(probs[k_i]))
                    va_rows.append(
                        {
                            "stem": st,
                            "filename": usable_records[int(r_idx)]["filename"],
                            "group": groups_list[int(r_idx)],
                            "label": int(labels_list[int(r_idx)]),
                            "video_logit": round(float(v_logits[k_i]), 5),
                            "whip_prob": round(float(probs[k_i]), 5),
                            "topk_prob": round(float(tk_p[k_i]), 5),
                            "rms_db": round(rms_db, 2),
                            "percussive_ratio": round(perc_r, 4),
                            "audio_confidence": round(a_conf, 4),
                            "source_mode": src_m,
                        }
                    )

        val_auc = ref2.compute_auroc(va_y_true, va_y_prob)
        val_loss = float(np.mean(va_losses))
        if epoch >= MIN_CKPT_EPOCH and (
            val_auc > best_auc + 1e-4 or (abs(val_auc - best_auc) <= 1e-4 and val_loss < best_val_loss)
        ):
            best_auc = val_auc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_val_preds = va_rows

        if epoch in (1, 10, 20, TOTAL_EPOCHS):
            print(
                f"  [Fold {fold_idx}] ep={epoch:02d}/{TOTAL_EPOCHS} tr={np.mean(tr_losses):.4f} "
                f"va={val_loss:.4f} va_auc={val_auc:.4f} (best={best_auc:.4f}@ep{best_epoch})",
                flush=True,
            )

    assert best_state is not None
    temp_scale = ref2.fit_temperature_scale(
        [r["video_logit"] for r in best_val_preds],
        [r["label"] for r in best_val_preds],
    )
    for r in best_val_preds:
        cal_z = float(r["video_logit"]) / temp_scale
        r["whip_prob"] = round(float(1.0 / (1.0 + np.exp(-np.clip(cal_z, -30.0, 30.0)))), 5)

    tmp_pt = fold_ckpt.with_suffix(".pt.tmp")
    torch.save(
        {
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "temperature_scale": temp_scale,
            "best_val_auroc": best_auc,
            "state_dict": best_state,
        },
        tmp_pt,
    )
    tmp_pt.replace(fold_ckpt)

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
        oof_probs[idx_map] = float(row["whip_prob"])
        oof_topk_probs[idx_map] = float(row["topk_prob"])
    if best_auc > best_overall_auc:
        best_overall_auc = best_auc
        best_overall_ckpt = fold_ckpt

print("=== [5/5] OOF AUDIT, JOINT REF2+REF3 VAR SIMULATION & ONNX EXPORT ===", flush=True)
oof_auroc = ref2.compute_auroc(labels_list, oof_probs)
oof_topk_auroc = ref2.compute_auroc(labels_list, oof_topk_probs)
y_arr = np.array(labels_list, dtype=np.int64)
pos_probs = oof_probs[y_arr == 1]
neg_probs = oof_probs[y_arr == 0]

stem_to_idx = {s: i for i, s in enumerate(stems_list)}
key_diagnostics = {}
for key_s in KEY_DIAGNOSTIC_STEMS:
    for m_s in [s for s in stems_list if key_s.lower() in s.lower()]:
        idx_m = stem_to_idx[m_s]
        rms_db, perc_r, a_conf, _ = cached_meta[m_s]
        key_diagnostics[m_s] = {
            "label": int(labels_list[idx_m]),
            "whip_prob": round(float(oof_probs[idx_m]), 5),
            "topk_prob": round(float(oof_topk_probs[idx_m]), 5),
            "rms_db": round(rms_db, 2),
            "audio_confidence": round(a_conf, 4),
        }

# Optional Joint Ref2 (Eyes) + Ref3 (Ears) confidence-weighted fusion audit!
fusion_audit: dict[str, Any] = {"available": False}
ref2_oof_path = JUMPVEX_DRIVE_ROOT / "jgt" / "JGT_v13_Referee2_WristHandle_Out" / "jgt_v13_referee2_v2_oof.json"
if ref2_oof_path.is_file():
    r2_data = json.loads(ref2_oof_path.read_text(encoding="utf-8"))
    r2_map = {row["stem"]: row for row in r2_data.get("predictions", [])}
    f_ys, f_r2, f_r3, f_joint = [], [], [], []
    for i, st in enumerate(stems_list):
        if st not in r2_map:
            continue
        p2 = float(r2_map[st]["handle_prob"])
        p3 = float(oof_probs[i])
        a_conf = float(cached_meta[st][2])
        w3 = 0.35 * a_conf
        w2 = 1.0 - w3
        f_ys.append(int(labels_list[i]))
        f_r2.append(p2)
        f_r3.append(p3)
        f_joint.append(w2 * p2 + w3 * p3)
    if len(f_ys) >= 30:
        fusion_audit = {
            "available": True,
            "matched_videos": len(f_ys),
            "ref2_only_auroc": round(ref2.compute_auroc(f_ys, f_r2), 5),
            "ref3_only_auroc": round(ref2.compute_auroc(f_ys, f_r3), 5),
            "joint_eyes_ears_auroc": round(ref2.compute_auroc(f_ys, f_joint), 5),
        }

_ensure_pkg("onnx", "onnx>=1.16.0")
_ensure_pkg("onnxruntime", "onnxruntime>=1.17.0")
assert best_overall_ckpt is not None
best_bundle = torch.load(best_overall_ckpt, map_location="cpu", weights_only=True)
export_model = ref3.AudioWhipMILNet(hidden_dim=64, dropout=0.25, topk_frac=0.40, topk_min=2, topk_blend=0.80)
export_model.load_state_dict(best_bundle["state_dict"])
onnx_path = OUT_ROOT / "jgt_referee3_audio_whip_fp32.onnx"
onnx_meta = ref3.export_audio_whip_onnx(export_model, onnx_path, opset_version=17, verify_atol=1e-4)

oof_rows = []
for i, rec in enumerate(usable_records):
    rms_db, perc_r, a_conf, src_m = cached_meta[rec["stem"]]
    oof_rows.append(
        {
            "stem": rec["stem"],
            "filename": rec["filename"],
            "group": rec["group"],
            "label": int(rec["label"]),
            "whip_prob": round(float(oof_probs[i]), 5),
            "topk_prob": round(float(oof_topk_probs[i]), 5),
            "rms_db": round(rms_db, 2),
            "percussive_ratio": round(perc_r, 4),
            "audio_confidence": round(a_conf, 4),
            "source_mode": src_m,
        }
    )

verdict = {
    "stage": "JGT-v13 Stage 5 Referee 3 (Audio Whip & Slap Referee)",
    "gpu": GPU_NAME,
    "elapsed_min": round((time.time() - T0) / 60.0, 2),
    "videos_total": len(usable_records),
    "videos_pos": int(len(pos_probs)),
    "videos_neg": int(len(neg_probs)),
    "silent_skipped": silent_skipped,
    "excluded_holdout": excluded_holdout,
    "excluded_ijrc": excluded_ijrc,
    "oof_auroc": round(oof_auroc, 5),
    "oof_topk_auroc": round(oof_topk_auroc, 5),
    "pos_prob_p50": round(float(np.median(pos_probs)), 4),
    "neg_prob_p50": round(float(np.median(neg_probs)), 4),
    "key_diagnostics": key_diagnostics,
    "joint_ref2_ref3_fusion": fusion_audit,
    "fold_summaries": fold_summaries,
    "onnx_export": onnx_meta,
}

_atomic_write_json(OUT_ROOT / "jgt_v13_referee3_oof.json", {"predictions": oof_rows})
_atomic_write_json(OUT_ROOT / "jgt_v13_referee3_verdict.json", verdict)

print("\n=== JGT-v13 REFEREE 3 VERDICT ===", flush=True)
print(json.dumps(verdict, indent=2), flush=True)
print(f"\nDONE in {(time.time() - T0) / 60.0:.2f} min! Saved to: {OUT_ROOT}", flush=True)
