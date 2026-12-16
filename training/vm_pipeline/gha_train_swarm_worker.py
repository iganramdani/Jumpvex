"""GitHub Actions 20-Job (80 vCPU) Parallel Training Swarm Worker & Aggregator.

Executes 1 Fold per 4-vCPU runner (pilot 1-fold, 10-arm x 2-fold sweep, or
4-arm x 5-fold full OOF) using the unified 3,618-clip Extra Train 24-ch JVF8
arsenal fetched from a private Kaggle Dataset into /tmp/.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import platform
import re
import shutil
import sys
import time
import subprocess
import urllib.error
import urllib.parse
import urllib.request
import zipfile
from pathlib import Path
from typing import Any


REPO_ROOT = Path(__file__).resolve().parents[2]
PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))


# 10 principled sweep arms built on top of exp-066a / exp-066b, strictly
# respecting all Jumpvex retired dead-end guardrails:
# - neg_lse_weight=0.0 (no double-hit with preveto_nlse_weight)
# - pause_suppress_ch3=False, p_win_warp=0.0, gate_bias_scale=0.0
# - extra_neg_ratio <= 0.60, p3.detach() intact in train_v20.py
SWEEP_ARMS: list[dict[str, Any]] = [
    {
        "arm_id": "arm00_exp066a_ctrl",
        "base_config": "training/configs/active_config.json",
        "overrides": {},
        "desc": "exp-066a control (ex=1400, pw=4.2, pvn=0.75, pause=0.45)",
    },
    {
        "arm_id": "arm01_exp066b_pw28",
        "base_config": "training/configs/exp066b_config.json",
        "overrides": {},
        "desc": "exp-066b recalibrated (ex=1400, pw=2.8, pvn=0.90, pause=0.45)",
    },
    {
        "arm_id": "arm02_3618_ex1800_pw42",
        "base_config": "training/configs/active_config.json",
        "overrides": {"extra_max_windows": 1800, "extra_neg_ratio": 0.58},
        "desc": "3618 arsenal wider window cap (ex=1800, pw=4.2, pvn=0.75)",
    },
    {
        "arm_id": "arm03_3618_ex1800_pw28",
        "base_config": "training/configs/exp066b_config.json",
        "overrides": {"extra_max_windows": 1800, "extra_neg_ratio": 0.58},
        "desc": "3618 arsenal wider window cap (ex=1800, pw=2.8, pvn=0.90)",
    },
    {
        "arm_id": "arm04_ex2000_nr060",
        "base_config": "training/configs/active_config.json",
        "overrides": {"extra_max_windows": 2000, "extra_neg_ratio": 0.60, "preveto_nlse_weight": 0.85},
        "desc": "3618 high-coverage (ex=2000, nr=0.60, pw=4.2, pvn=0.85)",
    },
    {
        "arm_id": "arm05_pw34_pvn085",
        "base_config": "training/configs/active_config.json",
        "overrides": {"pos_weight": 3.4, "preveto_nlse_weight": 0.85, "extra_max_windows": 1600},
        "desc": "Mid pos_weight (pw=3.4, pvn=0.85, ex=1600)",
    },
    {
        "arm_id": "arm06_pause030_pw34",
        "base_config": "training/configs/active_config.json",
        "overrides": {"pos_weight": 3.4, "pause_boundary_weight": 0.30, "extra_max_windows": 1600},
        "desc": "Lighter pause penalty (pause=0.30, pw=3.4, ex=1600)",
    },
    {
        "arm_id": "arm07_pause060_pvn090",
        "base_config": "training/configs/active_config.json",
        "overrides": {"pause_boundary_weight": 0.60, "preveto_nlse_weight": 0.90, "extra_max_windows": 1600},
        "desc": "Stronger pause+preveto (pause=0.60, pvn=0.90, ex=1600)",
    },
    {
        "arm_id": "arm08_pm365_pw32",
        "base_config": "training/configs/active_config.json",
        "overrides": {"jgt_peak_mass": 3.65, "pos_weight": 3.2, "extra_max_windows": 1600},
        "desc": "Sharper JGT peak mass (pm=3.65, pw=3.2, ex=1600)",
    },
    {
        "arm_id": "arm09_emam025_pw28",
        "base_config": "training/configs/exp066b_config.json",
        "overrides": {"ema_margin_weight": 0.25, "extra_max_windows": 1800, "ckpt_neg_max_weight": 1.8},
        "desc": "Stronger EMA margin + ckpt neg guard (emam=0.25, ex=1800)",
    },
]

TOP3_VILLAINS = ("112922_562", "071856_406", "041057_815")
YTID_RE = re.compile(r"([A-Za-z0-9_-]{11})")


def _norm_stem(s: str) -> str:
    s = Path(str(s)).name
    for ext in (".mp4", ".mkv", ".webm", ".mov", ".tsv", ".wav"):
        if s.lower().endswith(ext):
            s = s[: -len(ext)]
    return s.removesuffix("#mlkit").strip().lower()


def _extract_ytid(s: str) -> str:
    st = _norm_stem(s)
    m = re.search(r"(?:^|_)([a-z0-9_-]{11})(?:_\d{6})?$", st)
    return m.group(1) if m else ""


def _load_holdout26_guards(dataset_dir: Path) -> tuple[set[str], set[str]]:
    stems: set[str] = set()
    ytids: set[str] = set()
    m_tsv = dataset_dir / "manifest_holdout20.tsv"
    if m_tsv.exists():
        for line in m_tsv.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t")
            if parts and parts[0]:
                stems.add(_norm_stem(parts[0]))
                if len(parts) > 1 and parts[1]:
                    stems.add(_norm_stem(parts[1]))
    gt_csv = dataset_dir / "ground_truth_holdout20.csv"
    if gt_csv.exists():
        with gt_csv.open(encoding="utf-8") as f:
            for row in csv.DictReader(f):
                fn = row.get("filename") or row.get("file_name") or ""
                if fn:
                    stems.add(_norm_stem(fn))
                did = (row.get("drive_id") or "").strip()
                if did:
                    stems.add(did.lower())
    for st in list(stems):
        yt = _extract_ytid(st)
        if yt:
            ytids.add(yt)
    return stems, ytids


def _kaggle_auth_header() -> dict[str, str]:
    user = os.environ.get("KAGGLE_USERNAME", "").strip()
    key = os.environ.get("KAGGLE_KEY", "").strip()
    if not user or not key:
        kjson = Path.home() / ".kaggle" / "kaggle.json"
        if kjson.exists():
            d = json.loads(kjson.read_text(encoding="utf-8"))
            user = str(d.get("username", "")).strip()
            key = str(d.get("key", "")).strip()
    if not user or not key:
        raise RuntimeError(
            "Missing Kaggle credentials. Set KAGGLE_USERNAME and KAGGLE_KEY in GitHub Secrets."
        )
    tok = base64.b64encode(f"{user}:{key}".encode("utf-8")).decode("ascii")
    return {
        "Authorization": f"Basic {tok}",
        "User-Agent": "Mozilla/5.0 (compatible; Jumpvex-GHA-Swarm/1.0)",
    }


def _download_url(url: str, dst: Path, headers: dict[str, str], retries: int = 3) -> Path:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    last_err: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=180) as resp, tmp.open("wb") as out:
                shutil.copyfileobj(resp, out, length=1024 * 1024)
            os.replace(tmp, dst)
            return dst
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_err = exc
            if tmp.exists():
                tmp.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(3 * attempt)
    raise RuntimeError(f"Failed downloading {url}: {last_err}")


def fetch_kaggle_dataset_zip(dataset_slug: str, dest_dir: Path) -> Path:
    headers = _kaggle_auth_header()
    owner, slug = dataset_slug.split("/", 1)
    url = f"https://www.kaggle.com/api/v1/datasets/download/{owner}/{slug}"
    zip_path = dest_dir / f"{slug}.zip"
    if not zip_path.exists():
        print(f"[swarm] Downloading Kaggle dataset {dataset_slug} -> {zip_path}", flush=True)
        _download_url(url, zip_path, headers)
    extract_dir = dest_dir / slug
    extract_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(extract_dir)
    return extract_dir


def fetch_kaggle_kernel_file(kernel_slug: str, filename: str, dest_path: Path) -> Path:
    if dest_path.exists():
        return dest_path
    headers = _kaggle_auth_header()
    owner, slug = kernel_slug.split("/", 1)
    by_name: dict[str, str] = {}
    page_token = ""
    for _ in range(25):
        params = {"userName": owner, "kernelSlug": slug}
        if page_token:
            params["pageToken"] = page_token
        qs = urllib.parse.urlencode(params)
        url = f"https://www.kaggle.com/api/v1/kernels/output?{qs}"
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=45) as resp:
            meta = json.loads(resp.read().decode("utf-8"))
        batch = meta.get("files") or []
        for f_entry in batch:
            by_name[str(f_entry["fileName"])] = str(f_entry["url"])
        page_token = str(meta.get("nextPageToken") or "").strip()
        if not page_token or not batch:
            break
    if filename not in by_name:
        raise FileNotFoundError(
            f"Missing {filename} in Kaggle kernel {kernel_slug} (found: {sorted(by_name)[:10]})"
        )
    print(f"[swarm] Downloading Kaggle kernel output {kernel_slug}/{filename}", flush=True)
    _download_url(by_name[filename], dest_path, headers)
    return dest_path


def build_matrix(mode: str) -> list[dict[str, Any]]:
    if mode == "pilot_1fold":
        return [{"arm_index": 0, "arm_id": SWEEP_ARMS[0]["arm_id"], "fold_index": 0}]
    if mode == "sweep_20x_2fold":
        jobs = []
        for idx, arm in enumerate(SWEEP_ARMS[:10]):
            for fold in (0, 1):
                jobs.append({"arm_index": idx, "arm_id": arm["arm_id"], "fold_index": fold})
        return jobs
    if mode == "full_20x_5fold":
        jobs = []
        for idx, arm in enumerate(SWEEP_ARMS[:4]):
            for fold in range(5):
                jobs.append({"arm_index": idx, "arm_id": arm["arm_id"], "fold_index": fold})
        return jobs
    raise ValueError(f"Unsupported mode: {mode}")


def _cmd_plan(args: argparse.Namespace) -> int:
    jobs = build_matrix(args.mode)
    payload = {"include": jobs}
    out = json.dumps(payload, separators=(",", ":"))
    if args.github_output:
        with Path(args.github_output).open("a", encoding="utf-8") as f:
            f.write(f"matrix={out}\n")
            f.write(f"job_count={len(jobs)}\n")
    print(out)
    return 0


def _load_extra_3618(
    extra_dir: Path,
    val_stems: set[str],
    holdout_stems: set[str],
    holdout_ytids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, dict[str, Any]], list[int], list[float], dict[str, int]]:
    import numpy as np
    from train_v20 import load_features_v18, normalize_video_stem

    bin_files = list(extra_dir.rglob("extra_train_3618_jvf8_24ch.jvxbin"))
    npz_files = list(extra_dir.rglob("extra_train_3618_targets.npz"))
    man_files = list(extra_dir.rglob("extra_train_3618_manifest.json"))
    if not bin_files or not npz_files or not man_files:
        raise FileNotFoundError(
            f"Missing 3618 extra train files under {extra_dir} "
            f"(bin={len(bin_files)}, npz={len(npz_files)}, man={len(man_files)})"
        )
    raw_recs = load_features_v18(bin_files[0])
    man = json.loads(man_files[0].read_text(encoding="utf-8"))
    meta_by_stem = {_norm_stem(c["stem"]): c for c in man.get("clips", [])}
    npz_data = np.load(npz_files[0], allow_pickle=False)

    tier_id_map = {
        "tier_3a_gold_human": 1,
        "tier_3b_silver_teacher": 2,
        "tier_3c_pure_hard_neg": 3,
    }
    kept_recs: list[dict[str, Any]] = []
    extra_jgt_map: dict[str, dict[str, Any]] = {}
    clip_tier_ids: list[int] = []
    clip_weights: list[float] = []
    stats = {"loaded": 0, "skipped_val_overlap": 0, "skipped_holdout_leak": 0, "pos": 0, "neg": 0}

    for r in raw_recs:
        st_raw = str(r.get("name", ""))
        st_norm = _norm_stem(st_raw)
        yt = _extract_ytid(st_norm)
        if st_norm in holdout_stems or (yt and yt in holdout_ytids):
            stats["skipped_holdout_leak"] += 1
            continue
        if st_norm in val_stems:
            stats["skipped_val_overlap"] += 1
            continue
        meta = meta_by_stem.get(st_norm, {})
        tier_name = str(meta.get("tier") or ("tier_3c_pure_hard_neg" if int(r.get("gt_jumps", 0)) == 0 else "tier_3b_silver_teacher"))
        t_id = int(tier_id_map.get(tier_name, 3))
        sw = float(meta.get("sample_weight", 0.80))
        kept_recs.append(r)
        clip_tier_ids.append(t_id)
        clip_weights.append(sw)
        stats["loaded"] += 1
        if int(r.get("gt_jumps", 0)) > 0:
            stats["pos"] += 1
        else:
            stats["neg"] += 1

        # Anti-w^2 invariant: set extra_jgt_map[canon]['weight'] = 1.0 so
        # win_tier_weights applies sample_weight exactly once.
        rate_k = f"{st_raw}__rate"
        if rate_k in npz_data:
            canon = normalize_video_stem(st_raw)
            rate_arr = np.asarray(npz_data[rate_k], dtype=np.float32)
            amask_arr = (
                np.asarray(npz_data[f"{st_raw}__amask"], dtype=np.float32)
                if f"{st_raw}__amask" in npz_data
                else np.ones_like(rate_arr, dtype=np.float32)
            )
            ss_arr = (
                np.asarray(npz_data[f"{st_raw}__ss"], dtype=np.float32)
                if f"{st_raw}__ss" in npz_data
                else np.ones_like(rate_arr, dtype=np.float32)
            )
            extra_jgt_map[canon] = {
                "rate": rate_arr,
                "amask": amask_arr,
                "ss_gate": ss_arr,
                "weight": 1.0,
            }

    npz_data.close()
    assert stats["skipped_holdout_leak"] == 0, f"Hold-Out 26 leak detected: {stats}"
    return kept_recs, extra_jgt_map, clip_tier_ids, clip_weights, stats


def _cmd_worker(args: argparse.Namespace) -> int:
    import numpy as np
    import torch
    import train_v20 as tv

    t0 = time.time()
    n_threads = max(1, int(args.num_threads))
    torch.set_num_threads(n_threads)
    os.environ["OMP_NUM_THREADS"] = str(n_threads)
    os.environ["MKL_NUM_THREADS"] = str(n_threads)

    arm = SWEEP_ARMS[int(args.arm_index)]
    arm_id = arm["arm_id"]
    fold_idx = int(args.fold_index)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path("/tmp/gha_train_swarm")
    tmp_dir.mkdir(parents=True, exist_ok=True)

    raw_cfg = json.loads((REPO_ROOT / arm["base_config"]).read_text(encoding="utf-8"))
    cfg_model = dict(raw_cfg.get("model") or {})
    cfg_train = dict(raw_cfg.get("training") or {})
    for k, v in (arm.get("overrides") or {}).items():
        if k in cfg_model:
            cfg_model[k] = v
        else:
            cfg_train[k] = v

    if args.oof_epochs is not None:
        cfg_train["oof_epochs"] = int(args.oof_epochs)
    if args.ssl_epochs is not None:
        cfg_train["ssl_pretrain_epochs"] = int(args.ssl_epochs)

    def _is_valid_24ch_jvxbin(fp: Path) -> bool:
        if not fp.exists() or fp.stat().st_size < 20:
            return False
        import struct
        with fp.open("rb") as fh:
            magic = fh.read(4)
            ver, n_ch, _ = struct.unpack("<HHI", fh.read(8))
        return magic == b"JVF8" and ver == 2 and n_ch == tv.NUM_CHANNELS

    dataset_dir = REPO_ROOT / "training" / "dataset"
    features_path: Path | None = None
    if args.core_features:
        cand = Path(args.core_features)
        if not _is_valid_24ch_jvxbin(cand):
            raise ValueError(f"Explicit --core-features is not a valid 24-ch JVF8 file: {cand}")
        features_path = cand
    else:
        for local_cand in (dataset_dir / "features_v19_mixed.jvxbin", dataset_dir / "features_v18.jvxbin"):
            if _is_valid_24ch_jvxbin(local_cand):
                features_path = local_cand
                break
    if features_path is None:
        # Fetch private core dataset zip from Kaggle CPU snapshot into /tmp/
        core_zip = fetch_kaggle_kernel_file(
            "iganramdani/jumpvex-core-dataset-cpu",
            "jumpvex_core_dataset.zip",
            tmp_dir / "jumpvex_core_dataset.zip",
        )
        core_extract = tmp_dir / "core_dataset"
        core_extract.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(core_zip, "r") as zf:
            zf.extractall(core_extract)
        candidates = [
            c for c in sorted(core_extract.rglob("*.jvxbin"))
            if _is_valid_24ch_jvxbin(c)
        ]
        if candidates:
            features_path = candidates[0]
        else:
            poses_dirs = [d for d in core_extract.rglob("poses") if d.is_dir()]
            if not poses_dirs:
                raise FileNotFoundError(f"No 24-ch .jvxbin or poses/ found inside {core_zip}")
            core_ds_root = poses_dirs[0].parent
            for csv_f in dataset_dir.glob("*"):
                if csv_f.is_file() and csv_f.suffix in (".csv", ".tsv", ".json"):
                    dst_meta = core_ds_root / csv_f.name
                    if not dst_meta.exists():
                        shutil.copy2(csv_f, dst_meta)
            built_bin = tmp_dir / "features_v19_core_24ch.jvxbin"
            print(f"[swarm] Building 24-ch Core JVF8 from {core_ds_root} -> {built_bin}", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    str(PIPELINE_DIR / "extract_poses.py"),
                    "--dataset-dir", str(core_ds_root),
                    "--gt-csv", str(dataset_dir / "ground_truth_all_videos.csv"),
                    "--extra-gt-csv", str(dataset_dir / "ground_truth_new51_pseudo.csv"),
                    "--verified-groups", str(dataset_dir / "verified_groups.csv"),
                    "--out-bin", str(built_bin),
                    "--out-manifest", str(tmp_dir / "manifest_v19_core.tsv"),
                ],
                check=True,
            )
            if not _is_valid_24ch_jvxbin(built_bin):
                raise RuntimeError(f"extract_poses.py did not produce valid 24-ch JVF8: {built_bin}")
            features_path = built_bin

    print(
        f"[swarm-worker] arm={arm_id} fold={fold_idx} threads={n_threads} "
        f"oof_epochs={cfg_train.get('oof_epochs')} ssl_epochs={cfg_train.get('ssl_pretrain_epochs')} "
        f"core={features_path}",
        flush=True,
    )

    records = tv.load_features_v18(features_path)
    if cfg_train.get("exclude_ijrc", True):
        records, n_excl = tv.filter_ijrc_records(records, exclude_ijrc=True)
        print(f"[swarm-worker] Excluded {n_excl} IJRC videos; {len(records)} Core PF records", flush=True)

    groups_map = tv.load_verified_groups_map(dataset_dir / "verified_groups.csv")
    folds = tv.validate_training_sources(records, groups_map, dataset_dir)
    neg_intervals = tv.load_negative_intervals_map(dataset_dir / "intervals.csv")

    jgt_npz = dataset_dir / "jgt_v12_full_30hz_distill.npz"
    jgt_distill_map = (
        tv.load_jgt_distill_npz(jgt_npz, dataset_dir, tier1_boost=float(cfg_train.get("jgt_tier1_boost", 1.35)))
        if jgt_npz.exists() and float(cfg_train.get("jgt_distill_weight", 0.0)) > 0.0
        else {}
    )

    tr_idx, va_idx = folds[fold_idx]
    tr_records = [records[i] for i in tr_idx]
    va_records = [records[i] for i in va_idx]
    val_stems = {_norm_stem(r["name"]) for r in va_records}
    holdout_stems, holdout_ytids = _load_holdout26_guards(dataset_dir)

    extra_stats: dict[str, int] = {"loaded": 0, "pos": 0, "neg": 0, "skipped_val_overlap": 0, "skipped_holdout_leak": 0}
    win_tier_ids: list[int] | None = None
    win_tier_weights: list[float] | None = None

    if args.extra_dataset_slug and not args.skip_extra:
        extra_dir = (
            Path(args.extra_local_dir)
            if args.extra_local_dir
            else fetch_kaggle_dataset_zip(args.extra_dataset_slug, tmp_dir / "extra_3618")
        )
        ex_recs, ex_jgt, ex_tids, ex_weights, extra_stats = _load_extra_3618(
            extra_dir, val_stems, holdout_stems, holdout_ytids
        )
        print(f"[swarm-worker] Loaded Extra Train 3618: {json.dumps(extra_stats)}", flush=True)

        # Build exact per-window tier IDs and sample weights aligned with make_windows
        core_mw = tv.make_windows(tv.apply_reviewed_zero_jump_overrides(tr_records), neg_intervals=neg_intervals)
        n_core_wins = len(core_mw[0])
        ex_win_tids: list[int] = []
        ex_win_weights: list[float] = []
        for rec, tid, sw in zip(ex_recs, ex_tids, ex_weights):
            r_mw = tv.make_windows([rec], neg_intervals=None)
            nw = len(r_mw[0])
            ex_win_tids.extend([tid] * nw)
            ex_win_weights.extend([sw] * nw)

        tr_records = tr_records + ex_recs
        win_tier_ids = [0] * n_core_wins + ex_win_tids
        win_tier_weights = [1.0] * n_core_wins + ex_win_weights
        merged_jgt = dict(jgt_distill_map)
        merged_jgt.update(ex_jgt)
        jgt_distill_map = merged_jgt

    hp = {
        "lr": float(cfg_train.get("lr", 8e-4)),
        "warmup_epochs": int(cfg_train.get("warmup_epochs", 5)),
        "pos_weight": float(cfg_train.get("pos_weight", 4.2)),
        "focal_gamma": float(cfg_train.get("focal_gamma", 0.25)),
        "count_loss_weight": float(cfg_train.get("count_loss_weight", 0.35)),
        "studio_arch": str(cfg_model.get("studio_arch", "v20")),
        "use_ema": True,
        "hard_neg_mult": float(cfg_train.get("hard_neg_mult", 2.8)),
        "margin_weight": float(cfg_model.get("margin_weight", 3.5)),
        "shuffle_loss_weight": float(cfg_model.get("shuffle_loss_weight", 0.75)),
        "shuffle_veto_scale": float(cfg_model.get("shuffle_veto_scale", 5.5)),
        "shuffle_veto_thresh": float(cfg_model.get("shuffle_veto_thresh", 0.35)),
        "weight_decay": float(cfg_train.get("weight_decay", 0.03)),
        "p_audio_dropout": float(cfg_train.get("p_audio_dropout", 0.35)),
        "p_ch19_drop": float(cfg_train.get("p_ch19_drop", 0.0)),
        "head_dropout": float(cfg_model.get("head_dropout", 0.45)),
        "studio_hidden": int(cfg_model.get("studio_hidden", 48)),
        "feature_noise_std": float(cfg_train.get("feature_noise_std", 0.06)),
        "time_mask_prob": float(cfg_train.get("time_mask_prob", 0.10)),
        "p_wrist_y_drop": float(cfg_train.get("p_wrist_y_drop", 0.0)),
        "p_extra24_drop": float(cfg_train.get("p_extra24_drop", 0.25)),
        "p_low_lift_aug": float(cfg_train.get("p_low_lift_aug", 0.35)),
        "ckpt_min_agg80": float(cfg_train.get("ckpt_min_agg80", 0.25)),
        "p_time_stretch": float(cfg_train.get("p_time_stretch", 0.0)),
        "valley_weight": float(cfg_train.get("valley_weight", 0.0)),
        "ohem_top_frac": float(cfg_train.get("ohem_top_frac", 0.0)),
        "supcon_weight": float(cfg_train.get("supcon_weight", 0.025)),
        "supcon_temp": float(cfg_train.get("supcon_temp", 0.10)),
        "supcon_proj_dim": int(cfg_train.get("supcon_proj_dim", 32)),
        "group_dro_eta": float(cfg_train.get("group_dro_eta", 0.0)),
        "swa_start_frac": float(cfg_train.get("swa_start_frac", 0.0)),
        "soup_top_k": int(cfg_train.get("soup_top_k", 1)),
        "low_lift_scale_min": float(cfg_train.get("low_lift_scale_min", 0.40)),
        "expected_count_weight": float(cfg_train.get("expected_count_weight", 0.0)),
        "global_gatekeeper": bool(cfg_model.get("global_gatekeeper", True)),
        "clip_gate_weight": float(cfg_model.get("clip_gate_weight", 0.35)),
        "gate_bias_scale": float(cfg_model.get("gate_bias_scale", 0.0)),
        "ssl_pretrain_epochs": int(cfg_train.get("ssl_pretrain_epochs", 25)),
        "ssl_mask_ratio": float(cfg_train.get("ssl_mask_ratio", 0.30)),
        "distill_alpha": float(cfg_train.get("distill_alpha", 0.30)),
        "distill_temp": float(cfg_train.get("distill_temp", 2.0)),
        "jgt_distill_weight": float(cfg_train.get("jgt_distill_weight", 0.25)),
        "jgt_distill_amask_weight": float(cfg_train.get("jgt_distill_amask_weight", 0.0)),
        "jgt_distill_ss_veto_weight": float(cfg_train.get("jgt_distill_ss_veto_weight", 0.0)),
        "jgt_window_sec": float(cfg_train.get("jgt_window_sec", 2.0)),
        "jgt_warmup_epochs": int(cfg_train.get("jgt_warmup_epochs", 5)),
        "jgt_peak_mass": float(cfg_train.get("jgt_peak_mass", 3.95)),
        "neg_lse_weight": float(cfg_train.get("neg_lse_weight", 0.0)),
        "neg_lse_beta": float(cfg_train.get("neg_lse_beta", 4.0)),
        "neg_lse_margin": float(cfg_train.get("neg_lse_margin", -3.2)),
        "neg_lse_topk_frac": float(cfg_train.get("neg_lse_topk_frac", 0.10)),
        "preveto_nlse_weight": float(cfg_train.get("preveto_nlse_weight", 0.75)),
        "shuf_fp_boost": float(cfg_train.get("shuf_fp_boost", 1.5)),
        "pause_boundary_weight": float(cfg_train.get("pause_boundary_weight", 0.45)),
        "pause_suppress_ch3": bool(cfg_train.get("pause_suppress_ch3", False)),
        "ckpt_max_epoch": int(cfg_train.get("ckpt_max_epoch", 50)),
        "extra_loss_weighting": bool(cfg_train.get("extra_loss_weighting", True)),
        "extra_max_windows": int(cfg_train.get("extra_max_windows", 1400)),
        "extra_neg_ratio": float(cfg_train.get("extra_neg_ratio", 0.58)),
        "studio_tslib_enhance": bool(cfg_model.get("studio_tslib_enhance", True)),
        "p_mag_warp": float(cfg_train.get("p_mag_warp", 0.25)),
        "p_win_warp": float(cfg_train.get("p_win_warp", 0.0)),
        "live_tslib_aux_weight": float(cfg_train.get("live_tslib_aux_weight", 0.15)),
        "focal_gamma_pos": cfg_train.get("focal_gamma_pos", 0.0),
        "ema_margin_weight": float(cfg_train.get("ema_margin_weight", 0.15)),
        "ema_margin_gap": float(cfg_train.get("ema_margin_gap", 1.2)),
        "ema_margin_momentum": float(cfg_train.get("ema_margin_momentum", 0.95)),
        "ckpt_val_weight": float(cfg_train.get("ckpt_val_weight", 0.45)),
        "ckpt_agg80_weight": float(cfg_train.get("ckpt_agg80_weight", 0.85)),
        "ckpt_agg80_cap": float(cfg_train.get("ckpt_agg80_cap", 0.65)),
        "ckpt_neg_max_weight": float(cfg_train.get("ckpt_neg_max_weight", 1.5)),
        "ckpt_neg_max_thresh": float(cfg_train.get("ckpt_neg_max_thresh", 0.65)),
    }

    _, fold_studio, _, _ = tv.train(
        tr_records,
        epochs=int(cfg_train.get("oof_epochs", 55)),
        seed=42 + fold_idx,
        device="cpu",
        val_records=va_records,
        neg_intervals=neg_intervals,
        batch_size=int(cfg_train.get("batch_size", 64)),
        studio_only=True,
        groups_map=groups_map,
        jgt_distill_map=jgt_distill_map,
        telemetry_dir=out_dir,
        fold_index=fold_idx,
        win_tier_ids=win_tier_ids,
        win_tier_weights=win_tier_weights,
        **hp,
    )
    fold_studio = fold_studio.eval().cpu()

    torch.save(
        {
            "arm_id": arm_id,
            "fold_index": fold_idx,
            "studio_state_dict": {k: v.detach().cpu() for k, v in fold_studio.state_dict().items()},
            "hp": hp,
        },
        out_dir / f"studio_fold{fold_idx}.pt",
    )

    local_scores: dict[str, np.ndarray] = {}
    with torch.no_grad():
        for rec in va_records:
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

    np.savez_compressed(out_dir / f"oof_fold_{fold_idx}.npz", **local_scores)

    fold_summary = {}
    fs_path = out_dir / f"fold_{fold_idx}_summary.json"
    if fs_path.exists():
        fold_summary = json.loads(fs_path.read_text(encoding="utf-8"))

    elapsed = time.time() - t0
    meta = {
        "arm_index": int(args.arm_index),
        "arm_id": arm_id,
        "desc": arm["desc"],
        "fold_index": fold_idx,
        "elapsed_sec": round(elapsed, 2),
        "elapsed_min": round(elapsed / 60.0, 2),
        "cpu_model": platform.processor() or platform.machine(),
        "num_threads": n_threads,
        "oof_epochs": int(cfg_train.get("oof_epochs", 55)),
        "ssl_epochs": int(cfg_train.get("ssl_pretrain_epochs", 25)),
        "extra_stats": extra_stats,
        "val_videos": len(local_scores),
        "best_epoch": fold_summary.get("selected_best_epoch") if fold_summary.get("selected_best_epoch") is not None else fold_summary.get("best_epoch"),
        "best_val_agg80": fold_summary.get("best_agg80") if fold_summary.get("best_agg80") is not None else fold_summary.get("val_agg80"),
        "best_neg_max": fold_summary.get("best_neg_max") if fold_summary.get("best_neg_max") is not None else fold_summary.get("val_neg_max"),
        "val_corr_p0_p3": (fold_summary.get("best_val_diag") or {}).get("val_corr_p0_p3", fold_summary.get("val_corr_p0_p3")),
    }
    (out_dir / "worker_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[swarm-worker] DONE arm={arm_id} fold={fold_idx} in {meta['elapsed_min']} min", flush=True)
    return 0


def _cmd_aggregate(args: argparse.Namespace) -> int:
    import numpy as np
    in_root = Path(args.input_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    metas = sorted(in_root.rglob("worker_meta.json"))
    by_arm: dict[str, list[dict[str, Any]]] = {}
    for mp in metas:
        d = json.loads(mp.read_text(encoding="utf-8"))
        d["_dir"] = str(mp.parent)
        by_arm.setdefault(d["arm_id"], []).append(d)

    rows: list[dict[str, Any]] = []
    for arm_id, folds in sorted(by_arm.items()):
        folds.sort(key=lambda x: int(x["fold_index"]))
        agg80_vals = [float(f["best_val_agg80"]) for f in folds if f.get("best_val_agg80") is not None]
        neg_vals = [float(f["best_neg_max"]) for f in folds if f.get("best_neg_max") is not None]
        corr_vals = [float(f["val_corr_p0_p3"]) for f in folds if f.get("val_corr_p0_p3") is not None]
        mins = [float(f["elapsed_min"]) for f in folds]
        rows.append(
            {
                "arm_id": arm_id,
                "desc": folds[0].get("desc", ""),
                "folds_completed": [int(f["fold_index"]) for f in folds],
                "mean_agg80": round(float(np.mean(agg80_vals)), 4) if agg80_vals else None,
                "mean_neg_max": round(float(np.mean(neg_vals)), 4) if neg_vals else None,
                "mean_corr_p0_p3": round(float(np.mean(corr_vals)), 4) if corr_vals else None,
                "best_epochs": [f.get("best_epoch") for f in folds],
                "max_wall_min": round(max(mins), 2) if mins else 0.0,
                "extra_clips": folds[0].get("extra_stats", {}).get("loaded", 0),
            }
        )

    rows.sort(key=lambda r: (r["mean_agg80"] is not None, r["mean_agg80"] or -1.0), reverse=True)
    summary_json = {"arms": rows, "total_workers": len(metas)}
    (out_dir / "swarm_leaderboard.json").write_text(json.dumps(summary_json, indent=2), encoding="utf-8")

    md_lines = [
        "# Jumpvex GitHub Actions Training Swarm Report",
        "",
        f"- **Total Workers Completed:** `{len(metas)}`",
        f"- **Total Arms Evaluated:** `{len(rows)}`",
        "",
        "| Arm | Folds | Mean val_agg80 | Mean neg_max | Mean corr(p0,p3) | Best Epochs | Max Wall (min) | Extra Clips |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md_lines.append(
            f"| `{r['arm_id']}` | `{r['folds_completed']}` | "
            f"`{r['mean_agg80']}` | `{r['mean_neg_max']}` | `{r['mean_corr_p0_p3']}` | "
            f"`{r['best_epochs']}` | `{r['max_wall_min']}` | `{r['extra_clips']}` |"
        )
    md = "\n".join(md_lines) + "\n"
    print(md, flush=True)
    gh_sum = os.environ.get("GITHUB_STEP_SUMMARY")
    if gh_sum:
        with Path(gh_sum).open("a", encoding="utf-8") as f:
            f.write(md)
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="role", required=True)

    p_plan = sub.add_parser("plan")
    p_plan.add_argument("--mode", choices=("pilot_1fold", "sweep_20x_2fold", "full_20x_5fold"), required=True)
    p_plan.add_argument("--github-output", default="")

    p_work = sub.add_parser("worker")
    p_work.add_argument("--arm-index", type=int, required=True)
    p_work.add_argument("--fold-index", type=int, required=True)
    p_work.add_argument("--out-dir", required=True)
    p_work.add_argument("--oof-epochs", type=int, default=None)
    p_work.add_argument("--ssl-epochs", type=int, default=None)
    p_work.add_argument("--num-threads", type=int, default=4)
    p_work.add_argument("--core-features", default="")
    p_work.add_argument("--extra-dataset-slug", default="iganramdani/jumpvex-extratrain-3618-jvf8")
    p_work.add_argument("--extra-local-dir", default="")
    p_work.add_argument("--skip-extra", action="store_true")

    p_agg = sub.add_parser("aggregate")
    p_agg.add_argument("--input-dir", required=True)
    p_agg.add_argument("--out-dir", required=True)

    args = ap.parse_args(argv)
    if args.role == "plan":
        return _cmd_plan(args)
    if args.role == "worker":
        return _cmd_worker(args)
    return _cmd_aggregate(args)


if __name__ == "__main__":
    raise SystemExit(main())
