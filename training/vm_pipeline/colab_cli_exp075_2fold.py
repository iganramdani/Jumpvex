"""1-Click Colab T4 2-Fold Escalation Runner (exp-075a: Pure Gate 0 ExtraClean 2,959 Control + Zero Count/JGT Mass Tug-of-War, Fold 0 + Fold 1).

Designed for direct terminal execution via `colab exec -s jvx -f training/vm_pipeline/colab_cli_exp075_2fold.py`.
Runs Fold 0 and Fold 1 for exp-075a (Pure Gate 0 Control, clean4_count_weight=0.05) on Tesla T4 GPU using
the unified 3,618-clip Extra Train 24-ch JVF8 arsenal on Google Drive, with atomic per-fold
auto-save/auto-resume and exact calibrate_ai08 6-gate 2-fold scoring.
"""

from __future__ import annotations

import base64
import csv
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import zipfile

os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import numpy as np
import torch

T0 = time.time()
print("=== [1/5] FAIL-FAST GPU + DRIVE + KAGGLE SELF-TEST ===", flush=True)
assert torch.cuda.is_available(), "CUDA GPU not available! Start session with: colab new -s jvx --gpu T4"
with torch.no_grad():
    _a = torch.randn(128, 128, device="cuda")
    _b = (_a @ _a.T).sum().item()
assert np.isfinite(_b), "CUDA matmul self-test produced non-finite value"
GPU_NAME = torch.cuda.get_device_name(0)
print(f"[{time.time() - T0:5.1f}s] GPU OK: {GPU_NAME} | torch={torch.__version__}", flush=True)

DRIVE_ROOT = pathlib.Path("/content/drive/MyDrive")
assert DRIVE_ROOT.is_dir(), "Google Drive not mounted! Run: colab drivemount -s jvx"

JUMPVEX_DRIVE_ROOT = DRIVE_ROOT / "Jumpvex"
EXTRA_DIR_CANDIDATES = [
    JUMPVEX_DRIVE_ROOT / "datasets" / "Jumpvex_ExtraTrain_3618_Out",
    DRIVE_ROOT / "Jumpvex_ExtraTrain_3618_Out",
]
EXTRA_DIR = next((d for d in EXTRA_DIR_CANDIDATES if (d / "extra_train_3618_jvf8_24ch.jvxbin").is_file()), EXTRA_DIR_CANDIDATES[-1])
EXTRA_BIN = EXTRA_DIR / "extra_train_3618_jvf8_24ch.jvxbin"
EXTRA_NPZ = EXTRA_DIR / "extra_train_3618_targets.npz"
EXTRA_MAN = EXTRA_DIR / "extra_train_3618_manifest.json"
for _p in (EXTRA_BIN, EXTRA_NPZ, EXTRA_MAN):
    assert _p.is_file(), f"Missing 3,618-clip Extra Train file: {_p}"

KAGGLE_CANDIDATES = [
    DRIVE_ROOT / "kaggle.json",
    DRIVE_ROOT / "Colab Notebooks" / "kaggle.json",
    pathlib.Path.home() / ".kaggle" / "kaggle.json",
]
KAGGLE_JSON = next((p for p in KAGGLE_CANDIDATES if p.is_file()), None)
KAGGLE_USER = ""
KAGGLE_KEY = ""
K_HEADERS: dict[str, str] = {}
if KAGGLE_JSON is not None:
    _kd = json.loads(KAGGLE_JSON.read_text(encoding="utf-8"))
    KAGGLE_USER = str(_kd["username"]).strip()
    KAGGLE_KEY = str(_kd["key"]).strip()
    K_HEADERS = {
        "Authorization": "Basic " + base64.b64encode(f"{KAGGLE_USER}:{KAGGLE_KEY}".encode()).decode("ascii"),
        "User-Agent": "Mozilla/5.0 (compatible; Jumpvex-ColabCLI/1.0)",
    }

OUT_ROOT = JUMPVEX_DRIVE_ROOT / "experiments" / "exp075"
OUT_ROOT.mkdir(parents=True, exist_ok=True)
TMP_ROOT = pathlib.Path("/tmp/jumpvex_exp075_3618")
TMP_ROOT.mkdir(parents=True, exist_ok=True)
REPO_DIR = TMP_ROOT / "Jumpvex"

print("=== [2/5] SYNC JUMPVEX REPO + FETCH CORE 24-CH DATASET TO /tmp/ ===", flush=True)
if not (REPO_DIR / ".git").is_dir():
    subprocess.run(
        ["git", "clone", "--depth", "1", "https://github.com/iganramdani/Jumpvex.git", str(REPO_DIR)],
        check=True,
    )
else:
    subprocess.run(["git", "-C", str(REPO_DIR), "pull", "--ff-only"], check=True)

PIPE_DIR = REPO_DIR / "training" / "vm_pipeline"
DS_DIR = REPO_DIR / "training" / "dataset"
if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))

import calibrate_ai08 as cal
import extra_train_gate0_filter as g0
import train_v20 as tv


def _is_valid_24ch(fp: pathlib.Path) -> bool:
    if not fp.is_file() or fp.stat().st_size < 20:
        return False
    with fp.open("rb") as fh:
        magic = fh.read(4)
        ver, n_ch, _ = struct.unpack("<HHI", fh.read(8))
    return magic == b"JVF8" and ver == 2 and n_ch == tv.NUM_CHANNELS


def _kaggle_fetch_kernel_file(slug: str, filename: str, dst: pathlib.Path) -> pathlib.Path:
    if dst.is_file():
        return dst
    by_name: dict[str, str] = {}
    page_token = ""
    for _ in range(25):
        params = {"userName": KAGGLE_USER, "kernelSlug": slug}
        if page_token:
            params["pageToken"] = page_token
        url = f"https://www.kaggle.com/api/v1/kernels/output?{urllib.parse.urlencode(params)}"
        with urllib.request.urlopen(urllib.request.Request(url, headers=K_HEADERS), timeout=45) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        batch = meta.get("files") or []
        for f_entry in batch:
            by_name[str(f_entry["fileName"])] = str(f_entry["url"])
        page_token = str(meta.get("nextPageToken") or "").strip()
        if not page_token or not batch:
            break
    if filename not in by_name:
        raise FileNotFoundError(f"Missing {filename} in {KAGGLE_USER}/{slug}")
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with urllib.request.urlopen(urllib.request.Request(by_name[filename], headers=K_HEADERS), timeout=180) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1024 * 1024)
    os.replace(tmp, dst)
    return dst


CORE_CACHE_DIR = JUMPVEX_DRIVE_ROOT / "cache"
CORE_DRIVE_CANDIDATES = [
    CORE_CACHE_DIR / "features_v19_core_24ch.jvxbin",
    DRIVE_ROOT / "Jumpvex_Core_Cache" / "features_v19_core_24ch.jvxbin",
    EXTRA_DIR / "features_v19_core_24ch.jvxbin",
]
CORE_BIN = TMP_ROOT / "features_v19_core_24ch.jvxbin"
if not _is_valid_24ch(CORE_BIN):
    for _cand in CORE_DRIVE_CANDIDATES:
        if _is_valid_24ch(_cand):
            shutil.copy2(_cand, CORE_BIN)
            print(f"[{time.time() - T0:5.1f}s] Core 24-ch HIT Drive cache: {_cand}", flush=True)
            break
if not _is_valid_24ch(CORE_BIN):
    assert KAGGLE_JSON is not None, "Core cache not in Drive and kaggle.json not found in MyDrive or ~/.kaggle"
    core_zip = _kaggle_fetch_kernel_file(
        "jumpvex-core-dataset-cpu", "jumpvex_core_dataset.zip", TMP_ROOT / "jumpvex_core_dataset.zip"
    )
    core_ext = TMP_ROOT / "core_ext"
    core_ext.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(core_zip, "r") as zf:
        zf.extractall(core_ext)
    cands = [c for c in sorted(core_ext.rglob("*.jvxbin")) if _is_valid_24ch(c)]
    if cands:
        shutil.copy2(cands[0], CORE_BIN)
    else:
        poses_dirs = [d for d in core_ext.rglob("poses") if d.is_dir()]
        assert poses_dirs, f"No 24-ch .jvxbin or poses/ in {core_zip}"
        core_ds = poses_dirs[0].parent
        for mf in DS_DIR.glob("*"):
            if mf.is_file() and mf.suffix in (".csv", ".tsv", ".json") and not (core_ds / mf.name).exists():
                shutil.copy2(mf, core_ds / mf.name)
        subprocess.run(
            [
                sys.executable, str(PIPE_DIR / "extract_poses.py"),
                "--dataset-dir", str(core_ds),
                "--gt-csv", str(DS_DIR / "ground_truth_all_videos.csv"),
                "--extra-gt-csv", str(DS_DIR / "ground_truth_new51_pseudo.csv"),
                "--verified-groups", str(DS_DIR / "verified_groups.csv"),
                "--out-bin", str(CORE_BIN),
                "--out-manifest", str(TMP_ROOT / "manifest_v19_core.tsv"),
            ],
            check=True,
        )
assert _is_valid_24ch(CORE_BIN), f"Core features invalid: {CORE_BIN}"
_drive_cache_dst = CORE_CACHE_DIR / "features_v19_core_24ch.jvxbin"
if not _is_valid_24ch(_drive_cache_dst):
    try:
        CORE_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        _tmp_c = _drive_cache_dst.with_suffix(".jvxbin.tmp")
        shutil.copy2(CORE_BIN, _tmp_c)
        os.replace(_tmp_c, _drive_cache_dst)
        print(f"[{time.time() - T0:5.1f}s] Cached Core 24-ch to Drive: {_drive_cache_dst}", flush=True)
    except Exception as _ce:
        print(f"[{time.time() - T0:5.1f}s] WARN: Drive Core cache save skipped: {_ce}", flush=True)
print(f"[{time.time() - T0:5.1f}s] Core 24-ch JVF8 ready: {CORE_BIN.stat().st_size / 1e6:.2f} MB", flush=True)


def _norm_stem(s: str) -> str:
    s = pathlib.Path(str(s)).name
    for ext in (".mp4", ".mkv", ".webm", ".mov", ".tsv", ".wav"):
        if s.lower().endswith(ext):
            s = s[: -len(ext)]
    return s.removesuffix("#mlkit").strip().lower()


def _extract_ytid(s: str) -> str:
    m = re.search(r"(?:^|_)([a-z0-9_-]{11})(?:_\d{6})?$", _norm_stem(s))
    return m.group(1) if m else ""


def _atomic_write_json(dst: pathlib.Path, obj: dict) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, dst)


def _atomic_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    with tmp.open("rb+") as f:
        os.fsync(f.fileno())
    os.replace(tmp, dst)


print("=== [3/5] LOAD CORE PF + UNIFIED 3,618 EXTRA TRAIN WITH ZERO-LEAKAGE GUARD ===", flush=True)
core_records = tv.load_features_v18(CORE_BIN)
core_records, n_ijrc = tv.filter_ijrc_records(core_records, exclude_ijrc=True)
groups_map = tv.load_verified_groups_map(DS_DIR / "verified_groups.csv")
folds = tv.validate_training_sources(core_records, groups_map, DS_DIR)
neg_intervals = tv.load_negative_intervals_map(DS_DIR / "intervals.csv")
jgt_core_npz = DS_DIR / "jgt_v12_full_30hz_distill.npz"
core_jgt_map = tv.load_jgt_distill_npz(jgt_core_npz, DS_DIR, tier1_boost=1.35) if jgt_core_npz.exists() else {}

# Hold-Out 26 guard
holdout_stems: set[str] = set()
holdout_ytids: set[str] = set()
for line in (DS_DIR / "manifest_holdout20.tsv").read_text(encoding="utf-8").splitlines():
    parts = line.strip().split("\t")
    if parts and parts[0]:
        holdout_stems.add(_norm_stem(parts[0]))
with (DS_DIR / "ground_truth_holdout20.csv").open(encoding="utf-8") as f:
    for row in csv.DictReader(f):
        if row.get("filename"):
            holdout_stems.add(_norm_stem(row["filename"]))
for st in list(holdout_stems):
    yt = _extract_ytid(st)
    if yt:
        holdout_ytids.add(yt)

extra_raw_recs = tv.load_features_v18(EXTRA_BIN)
extra_man = json.loads(EXTRA_MAN.read_text(encoding="utf-8"))
extra_meta_by_stem = {_norm_stem(c["stem"]): c for c in extra_man.get("clips", [])}
extra_npz_obj = np.load(EXTRA_NPZ, allow_pickle=False)
TIER_ID_MAP = {"tier_3a_gold_human": 1, "tier_3b_silver_teacher": 2, "tier_3c_pure_hard_neg": 3}

# Gate 0 Data-Centric Quarantine Filter (removes 623 flipped pos-to-neg + 36 borderline clips)
GATE0_QUARANTINE_PATH = DS_DIR / "extra_train_3618_gate0_quarantine.json"
assert GATE0_QUARANTINE_PATH.is_file(), f"Missing Gate 0 quarantine registry: {GATE0_QUARANTINE_PATH}"
gate0_quarantine = {_norm_stem(s) for s in g0.load_gate0_quarantine_stems(GATE0_QUARANTINE_PATH)}
assert len(gate0_quarantine) >= 600, f"Unexpectedly small Gate 0 quarantine set: {len(gate0_quarantine)}"

# Precompute per-clip window counts once for fast decoupled tier/weight alignment
extra_items = []
n_gate0_skipped = 0
for r in extra_raw_recs:
    st_raw = str(r["name"])
    st_norm = _norm_stem(st_raw)
    yt = _extract_ytid(st_norm)
    assert st_norm not in holdout_stems and (not yt or yt not in holdout_ytids), f"Hold-Out 26 leak: {st_raw}"
    if st_norm in gate0_quarantine:
        n_gate0_skipped += 1
        continue
    meta = extra_meta_by_stem.get(st_norm, {})
    t_id = int(TIER_ID_MAP.get(str(meta.get("tier") or ""), 3 if int(r["gt_jumps"]) == 0 else 2))
    sw = float(meta.get("sample_weight", 0.80))
    nw = len(tv.make_windows([r], neg_intervals=None)[0])
    jgt_e = None
    rk = f"{st_raw}__rate"
    if rk in extra_npz_obj:
        rate_arr = np.asarray(extra_npz_obj[rk], dtype=np.float32)
        amask_arr = np.asarray(extra_npz_obj[f"{st_raw}__amask"], dtype=np.float32) if f"{st_raw}__amask" in extra_npz_obj else np.ones_like(rate_arr, dtype=np.float32)
        ss_arr = np.asarray(extra_npz_obj[f"{st_raw}__ss"], dtype=np.float32) if f"{st_raw}__ss" in extra_npz_obj else np.ones_like(rate_arr, dtype=np.float32)
        jgt_e = {"rate": rate_arr, "amask": amask_arr, "ss_gate": ss_arr, "weight": 1.0}
    extra_items.append((r, st_norm, t_id, sw, nw, tv.normalize_video_stem(st_raw), jgt_e))
extra_npz_obj.close()
print(f"[{time.time() - T0:5.1f}s] Loaded Core={len(core_records)} (excl IJRC={n_ijrc}) | ExtraClean={len(extra_items)} (Gate0Skipped={n_gate0_skipped}, 0 Hold-Out leaks)", flush=True)

ARMS = [
    ("exp075a", REPO_DIR / "training" / "configs" / "exp075a_config.json"),
]
FAST_FAIL_FOLDS = [int(x) for x in os.environ.get("JUMPVEX_SCREEN_FOLDS", "0,1").split(",") if x.strip()]
TOP3_VILLAINS = ("112922_562", "071856_406", "041057_815")

print("=== [4/5] RUN 2-FOLD ESCALATION (exp-075a: Fold 0 + Fold 1 on JGT-Cleaned intervals.csv) ON T4 GPU ===", flush=True)
verdict_all: dict[str, dict] = {}

for arm_name, cfg_path in ARMS:
    arm_out = OUT_ROOT / arm_name
    arm_out.mkdir(parents=True, exist_ok=True)
    arm_tmp = TMP_ROOT / arm_name
    arm_tmp.mkdir(parents=True, exist_ok=True)
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cm = raw_cfg["model"]
    ct = raw_cfg["training"]

    hp = {
        "lr": float(ct["lr"]),
        "warmup_epochs": int(ct["warmup_epochs"]),
        "pos_weight": float(ct["pos_weight"]),
        "focal_gamma": float(ct["focal_gamma"]),
        "count_loss_weight": float(ct["count_loss_weight"]),
        "studio_arch": str(cm["studio_arch"]),
        "use_ema": True,
        "hard_neg_mult": float(ct["hard_neg_mult"]),
        "margin_weight": float(cm["margin_weight"]),
        "shuffle_loss_weight": float(cm["shuffle_loss_weight"]),
        "shuffle_veto_scale": float(cm["shuffle_veto_scale"]),
        "shuffle_veto_thresh": float(cm["shuffle_veto_thresh"]),
        "weight_decay": float(ct["weight_decay"]),
        "p_audio_dropout": float(ct["p_audio_dropout"]),
        "p_ch19_drop": float(ct["p_ch19_drop"]),
        "head_dropout": float(cm["head_dropout"]),
        "studio_hidden": int(cm["studio_hidden"]),
        "feature_noise_std": float(ct["feature_noise_std"]),
        "time_mask_prob": float(ct["time_mask_prob"]),
        "p_wrist_y_drop": float(ct["p_wrist_y_drop"]),
        "p_extra24_drop": float(ct["p_extra24_drop"]),
        "p_low_lift_aug": float(ct["p_low_lift_aug"]),
        "ckpt_min_agg80": float(ct["ckpt_min_agg80"]),
        "p_time_stretch": float(ct["p_time_stretch"]),
        "valley_weight": float(ct["valley_weight"]),
        "ohem_top_frac": float(ct["ohem_top_frac"]),
        "supcon_weight": float(ct["supcon_weight"]),
        "supcon_temp": float(ct["supcon_temp"]),
        "supcon_proj_dim": int(ct["supcon_proj_dim"]),
        "group_dro_eta": float(ct["group_dro_eta"]),
        "swa_start_frac": float(ct["swa_start_frac"]),
        "soup_top_k": int(ct["soup_top_k"]),
        "low_lift_scale_min": float(ct["low_lift_scale_min"]),
        "expected_count_weight": float(ct["expected_count_weight"]),
        "global_gatekeeper": bool(cm["global_gatekeeper"]),
        "clip_gate_weight": float(cm["clip_gate_weight"]),
        "gate_bias_scale": float(cm["gate_bias_scale"]),
        "ssl_pretrain_epochs": int(ct["ssl_pretrain_epochs"]),
        "ssl_mask_ratio": float(ct["ssl_mask_ratio"]),
        "distill_alpha": float(ct["distill_alpha"]),
        "distill_temp": float(ct["distill_temp"]),
        "jgt_distill_weight": float(ct["jgt_distill_weight"]),
        "jgt_distill_amask_weight": float(ct["jgt_distill_amask_weight"]),
        "jgt_distill_ss_veto_weight": float(ct["jgt_distill_ss_veto_weight"]),
        "jgt_window_sec": float(ct["jgt_window_sec"]),
        "jgt_warmup_epochs": int(ct["jgt_warmup_epochs"]),
        "jgt_peak_mass": float(ct["jgt_peak_mass"]),
        "neg_lse_weight": float(ct["neg_lse_weight"]),
        "neg_lse_beta": float(ct["neg_lse_beta"]),
        "neg_lse_margin": float(ct["neg_lse_margin"]),
        "neg_lse_topk_frac": float(ct["neg_lse_topk_frac"]),
        "preveto_nlse_weight": float(ct["preveto_nlse_weight"]),
        "shuf_fp_boost": float(ct["shuf_fp_boost"]),
        "pause_boundary_weight": float(ct["pause_boundary_weight"]),
        "pause_suppress_ch3": bool(ct["pause_suppress_ch3"]),
        "ckpt_max_epoch": int(ct["ckpt_max_epoch"]),
        "extra_loss_weighting": bool(ct["extra_loss_weighting"]),
        "extra_max_windows": int(ct["extra_max_windows"]),
        "extra_neg_ratio": float(ct["extra_neg_ratio"]),
        "studio_tslib_enhance": bool(cm["studio_tslib_enhance"]),
        "p_mag_warp": float(ct["p_mag_warp"]),
        "p_win_warp": float(ct["p_win_warp"]),
        "live_tslib_aux_weight": float(ct["live_tslib_aux_weight"]),
        "focal_gamma_pos": ct.get("focal_gamma_pos", 0.0),
        "ema_margin_weight": float(ct["ema_margin_weight"]),
        "ema_margin_gap": float(ct["ema_margin_gap"]),
        "ema_margin_momentum": float(ct["ema_margin_momentum"]),
        "ckpt_val_weight": float(ct["ckpt_val_weight"]),
        "ckpt_agg80_weight": float(ct["ckpt_agg80_weight"]),
        "ckpt_agg80_cap": float(ct["ckpt_agg80_cap"]),
        "ckpt_neg_max_weight": float(ct["ckpt_neg_max_weight"]),
        "ckpt_neg_max_thresh": float(ct["ckpt_neg_max_thresh"]),
        "loss_mode": str(ct.get("loss_mode", "legacy")),
        "clean4_tversky_weight": float(ct.get("clean4_tversky_weight", 0.35)),
        "clean4_tversky_delta": float(ct.get("clean4_tversky_delta", 0.60)),
        "clean4_smooth_weight": float(ct.get("clean4_smooth_weight", 0.15)),
        "clean4_smooth_tau": float(ct.get("clean4_smooth_tau", 4.0)),
        "clean4_hn_weight": float(ct.get("clean4_hn_weight", 1.25)),
        "clean4_hn_topk_frac": float(ct.get("clean4_hn_topk_frac", 0.10)),
        "clean4_hn_margin": (None if ct.get("clean4_hn_margin") is None else float(ct["clean4_hn_margin"])),
        "clean4_count_weight": float(ct.get("clean4_count_weight", 0.35)),
        "clean4_count_delta": float(ct.get("clean4_count_delta", 1.5)),
    }

    arm_oof_logits: dict[str, np.ndarray] = {}
    arm_val_recs: list[dict] = []
    fold_reports: dict[str, dict] = {}

    for fold_idx in FAST_FAIL_FOLDS:
        tr_idx, va_idx = folds[fold_idx]
        tr_core = [core_records[i] for i in tr_idx]
        va_recs = [core_records[i] for i in va_idx]
        arm_val_recs.extend([r for r in va_recs if not str(r["name"]).endswith("#mlkit")])

        saved_oof = arm_out / f"oof_fold_{fold_idx}.npz"
        saved_sum = arm_out / f"fold_{fold_idx}_summary.json"
        if saved_oof.is_file() and saved_sum.is_file():
            print(f"[{time.time() - T0:5.1f}s] RESUME {arm_name} Fold {fold_idx} from Drive", flush=True)
            with np.load(saved_oof, allow_pickle=False) as zf:
                for k in zf.files:
                    arm_oof_logits[k] = np.asarray(zf[k], dtype=np.float32)
            fold_reports[f"fold_{fold_idx}"] = json.loads(saved_sum.read_text(encoding="utf-8"))
            continue

        ft0 = time.time()
        val_stems = {_norm_stem(r["name"]) for r in va_recs}
        core_n_wins = len(tv.make_windows(tv.apply_reviewed_zero_jump_overrides(tr_core), neg_intervals=neg_intervals)[0])
        ex_recs_fold, ex_tids_fold, ex_ws_fold = [], [], []
        jgt_fold = dict(core_jgt_map)
        for r, st_norm, t_id, sw, nw, canon, jgt_e in extra_items:
            if st_norm in val_stems:
                continue
            ex_recs_fold.append(r)
            ex_tids_fold.extend([t_id] * nw)
            ex_ws_fold.extend([sw] * nw)
            if jgt_e is not None:
                jgt_fold[canon] = jgt_e

        print(
            f"\n--- [{arm_name}] Fold {fold_idx} | Core={len(tr_core)} + Extra={len(ex_recs_fold)} | "
            f"Val={len(va_recs)} | oof_epochs={ct['oof_epochs']} ssl={ct['ssl_pretrain_epochs']} ---",
            flush=True,
        )
        _, fold_studio, _, _ = tv.train(
            tr_core + ex_recs_fold,
            epochs=int(ct["oof_epochs"]),
            seed=42 + fold_idx,
            device="cuda",
            val_records=va_recs,
            neg_intervals=neg_intervals,
            batch_size=int(ct["batch_size"]),
            studio_only=True,
            groups_map=groups_map,
            jgt_distill_map=jgt_fold,
            telemetry_dir=arm_tmp,
            fold_index=fold_idx,
            win_tier_ids=[0] * core_n_wins + ex_tids_fold,
            win_tier_weights=[1.0] * core_n_wins + ex_ws_fold,
            **hp,
        )
        fold_studio = fold_studio.eval().cpu()

        local_ckpt = arm_tmp / f"studio_fold{fold_idx}.pt"
        torch.save(
            {
                "arm": arm_name,
                "fold_index": fold_idx,
                "studio_state_dict": {k: v.detach().cpu() for k, v in fold_studio.state_dict().items()},
                "hp": hp,
            },
            local_ckpt,
        )
        _atomic_copy(local_ckpt, arm_out / local_ckpt.name)

        local_scores: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for rec in va_recs:
                name = str(rec["name"])
                if name.endswith("#mlkit"):
                    continue
                feats = np.nan_to_num(np.asarray(rec["feats"], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0)
                logits = np.full((len(feats), tv.NUM_OUTPUTS), -16.0, dtype=np.float32)
                for lo, hi in tv.studio_session_ranges(rec["ts"], features=feats):
                    if hi - lo < 3:
                        continue
                    logits[lo:hi] = fold_studio(torch.from_numpy(feats[None, lo:hi, :]))[0].numpy().astype(np.float32)
                local_scores[name] = logits
                arm_oof_logits[name] = logits

        local_oof = arm_tmp / f"oof_fold_{fold_idx}.npz"
        np.savez_compressed(local_oof, **local_scores)
        _atomic_copy(local_oof, saved_oof)

        for fn in (f"fold_{fold_idx}_summary.json", f"oof_diag_fold_{fold_idx}.json"):
            fp = arm_tmp / fn
            if fp.is_file():
                _atomic_copy(fp, arm_out / fn)
        fold_reports[f"fold_{fold_idx}"] = json.loads(saved_sum.read_text(encoding="utf-8")) if saved_sum.is_file() else {}
        print(f"[{time.time() - T0:5.1f}s] SAVED {arm_name} Fold {fold_idx} in {(time.time() - ft0) / 60:.2f} min", flush=True)

    # Exact 2-fold calibration scoring via calibrate_ai08
    prepared = cal.prepare_records(arm_val_recs, session=None, oof_logits=arm_oof_logits)
    all_idx = list(range(len(prepared)))
    ub_best = None
    fp2_best = None
    for cand in cal.candidate_grid():
        res = cal.score_records(prepared, all_idx, cand, neg_intervals)
        row = {
            "strict_acc": round(float(res["strict_acc"]), 2),
            "vol_acc": round(float(res["vol_acc"]), 2),
            "negative_fp": int(res["negative_fp"]),
            "threshold": round(float(cand.threshold), 2),
            "offenders": res.get("offending_intervals", res.get("offenders", [])),
        }
        if ub_best is None or (row["strict_acc"], -row["negative_fp"]) > (ub_best["strict_acc"], -ub_best["negative_fp"]):
            ub_best = row
        if row["negative_fp"] <= 2 and row["threshold"] <= 0.85:
            if fp2_best is None or (row["strict_acc"], -row["negative_fp"]) > (fp2_best["strict_acc"], -fp2_best["negative_fp"]):
                fp2_best = row

    villain_fp = {v: 0 for v in TOP3_VILLAINS}
    for off in (ub_best or {}).get("offenders", []):
        fn = str(off.get("filename", ""))
        for v in TOP3_VILLAINS:
            if v in fn:
                villain_fp[v] += int(off.get("false_peaks", off.get("fp", 0)))
    villain_fp["combined"] = sum(villain_fp[v] for v in TOP3_VILLAINS)

    agg80s = [float(fold_reports[f"fold_{k}"].get("best_agg80", 0.0)) for k in FAST_FAIL_FOLDS]
    corrs = [float((fold_reports[f"fold_{k}"].get("val_diag") or fold_reports[f"fold_{k}"].get("best_val_diag") or {}).get("val_corr_p0_p3", 0.0)) for k in FAST_FAIL_FOLDS]
    b_eps = [int(fold_reports[f"fold_{k}"].get("selected_best_epoch", 0)) for k in FAST_FAIL_FOLDS]
    gates = {
        "A_val_agg80_ge_050": all(x >= 0.50 for x in agg80s),
        "B_corr_p0_p3_gt_020": all(x > 0.20 for x in corrs),
        "C_best_epoch_lt_62": all(0 < e < 62 for e in b_eps),
        "D_ub_strict_ge_79": bool(ub_best and ub_best["strict_acc"] >= 79.0),
        "E_fp2_strict_ge_74": bool(fp2_best and fp2_best["strict_acc"] >= 74.0),
        "F_villain_fp_le_6": villain_fp["combined"] <= 6,
    }
    verdict_all[arm_name] = {
        "videos_scored": len(prepared),
        "ub_best": {k: v for k, v in (ub_best or {}).items() if k != "offenders"},
        "fp_le_2_best": {k: v for k, v in fp2_best.items() if k != "offenders"} if fp2_best else None,
        "villain_fp": villain_fp,
        "fold_agg80": [round(x, 4) for x in agg80s],
        "fold_corr_p0_p3": [round(x, 4) for x in corrs],
        "fold_best_epoch": b_eps,
        "gates": gates,
        "gates_passed": sum(1 for v in gates.values() if v),
    }

verdict_path = OUT_ROOT / "exp075_3618_2fold_verdict.json"
_atomic_write_json(verdict_path, {"gpu": GPU_NAME, "elapsed_min": round((time.time() - T0) / 60.0, 2), "extra_clean_clips": len(extra_items), "gate0_quarantined_skipped": n_gate0_skipped, "arms": verdict_all})

print("\n" + "=" * 72, flush=True)
print(f"ALL DONE in {(time.time() - T0) / 60.0:.2f} min on {GPU_NAME}!", flush=True)
print(f"Saved to: {OUT_ROOT}", flush=True)
print(json.dumps(verdict_all, indent=2), flush=True)
print("=" * 72, flush=True)
