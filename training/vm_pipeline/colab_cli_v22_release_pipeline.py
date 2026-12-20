"""1-Click Colab T4 Full 5-Fold v22 Release & Studio->Live JVX10 Distillation Runner.

Usage on Colab T4 (detached via google-colab-cli):
    python3 -u training/vm_pipeline/colab_cli_v22_release_pipeline.py \
        --config training/configs/exp075a_config.json \
        --live-arch jvx10_rglru \
        --seed-ckpt-dir /content/drive/MyDrive/Jumpvex/experiments/exp075/exp075a \
        --out-dir /content/drive/MyDrive/Jumpvex/experiments/exp075_5fold_release

Stages:
  1. GPU + Drive + Kaggle self-test & sync Core 24-ch + Gate 0 Filtered Extra Train (2,959 clean clips, 0 Hold-Out leaks).
  2. Full 5-Fold Studio OOF (v22_moderntcn_gru + clean4) with atomic Drive auto-resume and optional Fold 0/1 seed reuse.
  3. Fused 5-Fold Studio ONNX Export (studio_ensemble_v20.onnx <= 2.5 MB) + 170-Video OOF Calibration (calibrate_ai08).
  4. Sequential Studio->Live JVX10 Distillation (--live-only, distill_alpha=0.50 -> live_causal_v22.jvxmodel <= 400 KB).
  5. Cross-Runtime Gate (export_and_verify.verify_v22) + Hold-Out 26 Gate (eval_holdout.py) + release_bundle_v22.zip.
"""

from __future__ import annotations

import argparse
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


def _atomic_write_json(path: pathlib.Path, obj: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _atomic_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    shutil.copy2(src, tmp)
    with tmp.open("rb+") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, dst)


def _norm_stem(s: str) -> str:
    s = pathlib.Path(str(s)).name
    for ext in (".mp4", ".mkv", ".webm", ".mov", ".tsv", ".wav"):
        if s.lower().endswith(ext):
            s = s[: -len(ext)]
    return s.removesuffix("#mlkit").strip().lower()


def _extract_ytid(s: str) -> str:
    m = re.search(r"(?:^|_)([a-z0-9_-]{11})(?:_\d{6})?$", _norm_stem(s))
    return m.group(1) if m else ""


def _is_valid_24ch(fp: pathlib.Path, expected_ch: int) -> bool:
    if not fp.is_file() or fp.stat().st_size < 20:
        return False
    with fp.open("rb") as fh:
        magic = fh.read(4)
        ver, n_ch, _ = struct.unpack("<HHI", fh.read(8))
    return magic == b"JVF8" and ver == 2 and n_ch == expected_ch


def main() -> int:
    parser = argparse.ArgumentParser(description="Jumpvex v22 Full 5-Fold Studio + JVX10 Live Release Pipeline")
    parser.add_argument("--config", type=pathlib.Path, default=pathlib.Path("training/configs/exp075a_config.json"))
    parser.add_argument("--live-arch", choices=("jvx10_rglru", "jvx10_mingru"), default="jvx10_rglru")
    parser.add_argument("--live-hidden", type=int, default=48)
    parser.add_argument("--live-layers", type=int, default=3)
    parser.add_argument("--live-epochs", type=int, default=40)
    parser.add_argument("--distill-alpha", type=float, default=0.50)
    parser.add_argument(
        "--seed-ckpt-dir",
        type=pathlib.Path,
        default=pathlib.Path("/content/drive/MyDrive/Jumpvex/experiments/exp075/exp075a"),
        help="Optional Drive folder with verified fold checkpoints + OOF npz (e.g. Fold 0 & 1) to reuse.",
    )
    parser.add_argument(
        "--out-dir",
        type=pathlib.Path,
        default=pathlib.Path("/content/drive/MyDrive/Jumpvex/experiments/exp075_5fold_release"),
    )
    parser.add_argument(
        "--extra-master-dir",
        type=pathlib.Path,
        default=None,
        help="Optional Unified 1-Master 4-Ref VAR v2 directory (replaces legacy 3,618-clip Extra Train).",
    )
    parser.add_argument(
        "--exclude-source-prefix",
        type=str,
        default="",
        help="Optional comma-separated source_tag prefixes to exclude from Unified 1-Master (e.g. k600_hn3_).",
    )
    parser.add_argument(
        "--expected-extra-clips",
        type=int,
        default=0,
        help="Optional fail-fast assertion on exact loaded Extra Train clip count (0 disables).",
    )
    parser.add_argument(
        "--additive-hn-dirs",
        type=str,
        default="",
        help="Optional comma-separated Drive dirs with 0%-Silver Gold HN extra_train_master.* to append onto Base ExtraClean.",
    )
    parser.add_argument(
        "--baseline-oof-npz",
        type=pathlib.Path,
        default=pathlib.Path("/content/drive/MyDrive/Jumpvex/experiments/exp075_5fold_release/oof_studio_scores_v22.npz"),
        help="Optional champion 5-Fold OOF npz for Mandatory Post-Train X-Ray v2 paired bootstrap comparison.",
    )
    parser.add_argument(
        "--baseline-label",
        type=str,
        default="exp075a",
        help="Label for baseline champion in Mandatory Post-Train X-Ray v2.",
    )
    args = parser.parse_args()

    t0 = time.time()
    print("=== [1/5] FAIL-FAST GPU + DRIVE + KAGGLE SELF-TEST ===", flush=True)
    assert torch.cuda.is_available(), "CUDA GPU required! Start session with: colab new -s jvx --gpu T4"
    with torch.no_grad():
        _a = torch.randn(128, 128, device="cuda")
        _b = (_a @ _a.T).sum().item()
    assert np.isfinite(_b), "CUDA matmul self-test produced non-finite value"
    print(f"[{time.time() - t0:5.1f}s] GPU OK: {torch.cuda.get_device_name(0)} | torch={torch.__version__}", flush=True)

    drive_root = pathlib.Path("/content/drive/MyDrive")
    assert drive_root.is_dir(), "Google Drive not mounted! Run: colab drivemount -s jvx"
    jumpvex_drive_root = drive_root / "Jumpvex"

    use_unified_master = args.extra_master_dir is not None
    if use_unified_master:
        extra_dir = args.extra_master_dir
        extra_bin = extra_dir / "extra_train_master.jvxbin"
        extra_npz = extra_dir / "extra_train_master_targets.npz"
        extra_man = extra_dir / "extra_train_master_manifest.json"
        for fp in (extra_bin, extra_npz, extra_man):
            assert fp.is_file(), f"Missing Unified 1-Master Extra Train artifact: {fp}"
    else:
        extra_dir_candidates = [
            jumpvex_drive_root / "datasets" / "Jumpvex_ExtraTrain_3618_Out",
            drive_root / "Jumpvex_ExtraTrain_3618_Out",
        ]
        extra_dir = next(
            (d for d in extra_dir_candidates if (d / "extra_train_3618_jvf8_24ch.jvxbin").is_file()),
            extra_dir_candidates[-1],
        )
        extra_bin = extra_dir / "extra_train_3618_jvf8_24ch.jvxbin"
        extra_npz = extra_dir / "extra_train_3618_targets.npz"
        extra_man = extra_dir / "extra_train_3618_manifest.json"
        for fp in (extra_bin, extra_npz, extra_man):
            assert fp.is_file(), f"Missing 3,618-clip Extra Train artifact: {fp}"

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tmp_root = pathlib.Path("/tmp/jumpvex_v22_release")
    tmp_root.mkdir(parents=True, exist_ok=True)
    repo_dir = tmp_root / "Jumpvex"
    if not (repo_dir / ".git").is_dir():
        subprocess.run(
            ["git", "clone", "--depth", "1", "https://github.com/iganramdani/Jumpvex.git", str(repo_dir)],
            check=True,
        )
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=True)

    pipe_dir = repo_dir / "training" / "vm_pipeline"
    ds_dir = repo_dir / "training" / "dataset"
    if str(pipe_dir) not in sys.path:
        sys.path.insert(0, str(pipe_dir))

    import calibrate_ai08 as cal
    import export_and_verify as ev
    import eval_dual_veto_parity as dvp
    import export_studio_ensemble as ese
    import extra_train_gate0_filter as g0
    import train_v20 as tv
    import xray_oof as xoof

    cfg_path = args.config if args.config.is_absolute() else (repo_dir / args.config)
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cm, ct = raw_cfg["model"], raw_cfg["training"]
    print(
        f"[{time.time() - t0:5.1f}s] Config={raw_cfg['experiment_id']} studio={cm['studio_arch']} live={args.live_arch}",
        flush=True,
    )

    kaggle_json = next(
        (
            p
            for p in (
                drive_root / "kaggle.json",
                drive_root / "Colab Notebooks" / "kaggle.json",
                pathlib.Path.home() / ".kaggle" / "kaggle.json",
            )
            if p.is_file()
        ),
        None,
    )
    k_user, k_key = "", ""
    k_headers: dict[str, str] = {}
    if kaggle_json is not None:
        kd = json.loads(kaggle_json.read_text(encoding="utf-8"))
        k_user, k_key = str(kd["username"]).strip(), str(kd["key"]).strip()
        k_headers = {
            "Authorization": "Basic " + base64.b64encode(f"{k_user}:{k_key}".encode()).decode("ascii"),
            "User-Agent": "Mozilla/5.0 (compatible; Jumpvex-v22Release/1.0)",
        }

    def fetch_kaggle_file(slug: str, filename: str, dst: pathlib.Path) -> pathlib.Path:
        if dst.is_file():
            return dst
        assert kaggle_json is not None, f"kaggle.json required to fetch {slug}/{filename}"
        by_name: dict[str, str] = {}
        page_token = ""
        for _ in range(25):
            params = {"userName": k_user, "kernelSlug": slug}
            if page_token:
                params["pageToken"] = page_token
            url = f"https://www.kaggle.com/api/v1/kernels/output?{urllib.parse.urlencode(params)}"
            with urllib.request.urlopen(urllib.request.Request(url, headers=k_headers), timeout=45) as resp:
                meta = json.loads(resp.read().decode("utf-8"))
            batch = meta.get("files") or []
            for entry in batch:
                by_name[str(entry["fileName"])] = str(entry["url"])
            page_token = str(meta.get("nextPageToken") or "").strip()
            if not page_token or not batch:
                break
        if filename not in by_name:
            raise FileNotFoundError(f"Missing {filename} in {k_user}/{slug}")
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        with urllib.request.urlopen(urllib.request.Request(by_name[filename], headers=k_headers), timeout=180) as r, tmp.open("wb") as fh:
            shutil.copyfileobj(r, fh, length=1024 * 1024)
        os.replace(tmp, dst)
        return dst

    def ensure_core_extracted_dir() -> pathlib.Path:
        core_ext = tmp_root / "core_ext"
        poses_dirs = [d for d in core_ext.rglob("poses") if d.is_dir()] if core_ext.is_dir() else []
        if not poses_dirs:
            core_zip = fetch_kaggle_file(
                "jumpvex-core-dataset-cpu",
                "jumpvex_core_dataset.zip",
                tmp_root / "jumpvex_core_dataset.zip",
            )
            core_ext.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(core_zip, "r") as zf:
                zf.extractall(core_ext)
            poses_dirs = [d for d in core_ext.rglob("poses") if d.is_dir()]
        assert poses_dirs, f"No poses/ directory found in {core_ext}"
        core_ds = poses_dirs[0].parent
        for mf in ds_dir.glob("*"):
            if mf.is_file() and mf.suffix in (".csv", ".tsv", ".json") and not (core_ds / mf.name).exists():
                shutil.copy2(mf, core_ds / mf.name)
        return core_ds

    # 1. Core 24-ch JVF8 (Drive cache first, Kaggle fallback)
    core_cache_dir = jumpvex_drive_root / "cache"
    core_bin = tmp_root / "features_v19_core_24ch.jvxbin"
    if not _is_valid_24ch(core_bin, tv.NUM_CHANNELS):
        for cand in (
            core_cache_dir / "features_v19_core_24ch.jvxbin",
            drive_root / "Jumpvex_Core_Cache" / "features_v19_core_24ch.jvxbin",
            extra_dir / "features_v19_core_24ch.jvxbin",
        ):
            if _is_valid_24ch(cand, tv.NUM_CHANNELS):
                shutil.copy2(cand, core_bin)
                print(f"[{time.time() - t0:5.1f}s] Core 24-ch HIT Drive cache: {cand}", flush=True)
                break
    if not _is_valid_24ch(core_bin, tv.NUM_CHANNELS):
        core_ds = ensure_core_extracted_dir()
        cands = [c for c in sorted((tmp_root / "core_ext").rglob("*.jvxbin")) if _is_valid_24ch(c, tv.NUM_CHANNELS)]
        if cands:
            shutil.copy2(cands[0], core_bin)
        else:
            subprocess.run(
                [
                    sys.executable,
                    str(pipe_dir / "extract_poses.py"),
                    "--dataset-dir", str(core_ds),
                    "--gt-csv", str(ds_dir / "ground_truth_all_videos.csv"),
                    "--extra-gt-csv", str(ds_dir / "ground_truth_new51_pseudo.csv"),
                    "--verified-groups", str(ds_dir / "verified_groups.csv"),
                    "--out-bin", str(core_bin),
                    "--out-manifest", str(tmp_root / "manifest_v19_core.tsv"),
                ],
                check=True,
            )
    assert _is_valid_24ch(core_bin, tv.NUM_CHANNELS), f"Invalid Core 24-ch features: {core_bin}"

    # 2. Hold-Out 26 24-ch JVF8 (Drive cache first, extract from core zip fallback)
    holdout_bin = tmp_root / "features_holdout20_24ch.jvxbin"
    holdout_cache = core_cache_dir / "features_holdout20_24ch.jvxbin"
    if not _is_valid_24ch(holdout_bin, tv.NUM_CHANNELS) and _is_valid_24ch(holdout_cache, tv.NUM_CHANNELS):
        shutil.copy2(holdout_cache, holdout_bin)
        print(f"[{time.time() - t0:5.1f}s] Hold-Out 26 HIT Drive cache: {holdout_cache}", flush=True)
    if not _is_valid_24ch(holdout_bin, tv.NUM_CHANNELS) and kaggle_json is not None:
        try:
            core_ds = ensure_core_extracted_dir()
            subprocess.run(
                [
                    sys.executable,
                    str(pipe_dir / "extract_poses.py"),
                    "--dataset-dir", str(core_ds),
                    "--manifest", str(ds_dir / "manifest_holdout20.tsv"),
                    "--gt-csv", str(ds_dir / "ground_truth_holdout20.csv"),
                    "--out-bin", str(holdout_bin),
                    "--out-manifest", str(tmp_root / "manifest_holdout20_out.tsv"),
                ],
                check=True,
            )
            if _is_valid_24ch(holdout_bin, tv.NUM_CHANNELS):
                core_cache_dir.mkdir(parents=True, exist_ok=True)
                _atomic_copy(holdout_bin, holdout_cache)
                print(f"[{time.time() - t0:5.1f}s] Cached Hold-Out 26 24-ch to Drive: {holdout_cache}", flush=True)
        except Exception as exc:
            print(f"[{time.time() - t0:5.1f}s] WARN: Hold-Out 26 extraction deferred: {exc}", flush=True)

    # Zero-Leakage Hold-Out 26 guard (filename + YouTube ID)
    holdout_stems: set[str] = set()
    holdout_ytids: set[str] = set()
    for line in (ds_dir / "manifest_holdout20.tsv").read_text(encoding="utf-8").splitlines():
        parts = line.strip().split("\t")
        if parts and parts[0]:
            holdout_stems.add(_norm_stem(parts[0]))
    with (ds_dir / "ground_truth_holdout20.csv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            if row.get("filename"):
                holdout_stems.add(_norm_stem(row["filename"]))
    for st in list(holdout_stems):
        yt = _extract_ytid(st)
        if yt:
            holdout_ytids.add(yt)

    core_records = tv.load_features_v18(core_bin)
    core_records, n_ijrc = tv.filter_ijrc_records(core_records, exclude_ijrc=True)
    groups_map = tv.load_verified_groups_map(ds_dir / "verified_groups.csv")
    folds = tv.validate_training_sources(core_records, groups_map, ds_dir)
    neg_intervals = tv.load_negative_intervals_map(ds_dir / "intervals.csv")
    jgt_core_npz = ds_dir / "jgt_v12_full_30hz_distill.npz"
    jgt_core_map = (
        tv.load_jgt_distill_npz(jgt_core_npz, ds_dir, tier1_boost=float(ct.get("jgt_tier1_boost", 1.35)))
        if jgt_core_npz.exists()
        else {}
    )

    extra_recs = tv.load_features_v18(extra_bin)
    extra_manifest = json.loads(extra_man.read_text(encoding="utf-8"))
    extra_npz_obj = np.load(extra_npz, allow_pickle=False)
    extra_items = []
    n_gate0_skipped = 0
    if use_unified_master:
        assert not bool(extra_manifest.get("silver_tier_enabled", False)), (
            "Unified 1-Master manifest must have silver_tier_enabled == False (0% Silver)"
        )
        excl_prefixes = tuple(
            s.strip() for s in str(args.exclude_source_prefix or "").split(",") if s.strip()
        )
        man_by_stem = {}
        for c in extra_manifest.get("clips", []):
            if not isinstance(c, dict):
                continue
            rk_name = str(c.get("name") or c.get("stem") or "").strip()
            if rk_name:
                man_by_stem[_norm_stem(rk_name)] = c
        tier_id_map = {
            "GOLD_POSITIVE": 1,
            "GOLD_HARD_NEGATIVE": 3,
            "tier_3a_gold_human": 1,
            "tier_3c_pure_hard_neg": 3,
        }
        n_pos_u = 0
        n_neg_u = 0
        n_excl_u = 0
        npz_keys = set(extra_npz_obj.files)
        for r in extra_recs:
            st_raw = str(r["name"])
            st_norm = _norm_stem(st_raw)
            yt = _extract_ytid(st_norm)
            assert st_norm not in holdout_stems and (not yt or yt not in holdout_ytids), (
                f"HOLD-OUT LEAK DETECTED: {st_raw}"
            )
            meta = man_by_stem.get(st_norm, {})
            src_tag = str(meta.get("source_tag") or "")
            if excl_prefixes and any(src_tag.startswith(px) or st_raw.startswith(px) for px in excl_prefixes):
                n_excl_u += 1
                continue
            t_id = int(tier_id_map.get(str(meta.get("tier") or ""), 3 if int(r["gt_jumps"]) == 0 else 1))
            assert t_id != 2, f"Silver tier clip forbidden in Unified 1-Master: {st_raw}"
            if t_id == 3:
                n_neg_u += 1
            else:
                n_pos_u += 1
            sw = float(meta.get("sample_weight", 1.0))
            nw = len(tv.make_windows([r], neg_intervals=None)[0])
            jgt_e = None
            rate_arr = None
            if st_raw in npz_keys:
                rate_arr = np.asarray(extra_npz_obj[st_raw], dtype=np.float32)
            elif f"{st_raw}__rate" in npz_keys:
                rate_arr = np.asarray(extra_npz_obj[f"{st_raw}__rate"], dtype=np.float32)
            if rate_arr is not None and len(rate_arr) == len(r["ts"]):
                amask_arr = (
                    np.asarray(extra_npz_obj[f"{st_raw}__amask"], dtype=np.float32)
                    if f"{st_raw}__amask" in npz_keys
                    else np.ones_like(rate_arr, dtype=np.float32)
                )
                ss_arr = (
                    np.asarray(extra_npz_obj[f"{st_raw}__ss"], dtype=np.float32)
                    if f"{st_raw}__ss" in npz_keys
                    else np.ones_like(rate_arr, dtype=np.float32)
                )
                jgt_e = {"rate": rate_arr, "amask": amask_arr, "ss_gate": ss_arr, "weight": 1.0}
            extra_items.append((r, st_norm, t_id, sw, nw, tv.normalize_video_stem(st_raw), jgt_e))
        extra_npz_obj.close()
        if int(args.expected_extra_clips) > 0:
            assert len(extra_items) == int(args.expected_extra_clips), (
                f"Expected exact {args.expected_extra_clips} Extra Train clips, got {len(extra_items)} "
                f"(pos={n_pos_u}, neg={n_neg_u}, excl={n_excl_u})"
            )
        print(
            f"[{time.time() - t0:5.1f}s] Core={len(core_records)} (excl IJRC={n_ijrc}) | "
            f"Unified1Master={len(extra_items)} (GoldPos={n_pos_u}, GoldHN={n_neg_u}, "
            f"ExclPrefix={n_excl_u}, 0% Silver, 0 Hold-Out leaks)",
            flush=True,
        )
    else:
        # Gate 0 Data-Centric Quarantine Filter (removes 623 flipped pos-to-neg + 36 borderline clips)
        gate0_path = ds_dir / "extra_train_3618_gate0_quarantine.json"
        assert gate0_path.is_file(), f"Missing Gate 0 quarantine registry: {gate0_path}"
        gate0_quarantine = {_norm_stem(s) for s in g0.load_gate0_quarantine_stems(gate0_path)}
        assert len(gate0_quarantine) >= 600, f"Unexpectedly small Gate 0 quarantine set: {len(gate0_quarantine)}"
        man_by_stem = {_norm_stem(c["stem"]): c for c in extra_manifest.get("clips", [])}
        tier_id_map = {"tier_3a_gold_human": 1, "tier_3b_silver_teacher": 2, "tier_3c_pure_hard_neg": 3}
        for r in extra_recs:
            st_raw = str(r["name"])
            st_norm = _norm_stem(st_raw)
            yt = _extract_ytid(st_norm)
            assert st_norm not in holdout_stems and (not yt or yt not in holdout_ytids), (
                f"HOLD-OUT LEAK DETECTED: {st_raw}"
            )
            if st_norm in gate0_quarantine:
                n_gate0_skipped += 1
                continue
            meta = man_by_stem.get(st_norm, {})
            t_id = int(tier_id_map.get(str(meta.get("tier") or ""), 3 if int(r["gt_jumps"]) == 0 else 2))
            sw = float(meta.get("sample_weight", 0.80))
            nw = len(tv.make_windows([r], neg_intervals=None)[0])
            jgt_e = None
            rk = f"{st_raw}__rate"
            if rk in extra_npz_obj:
                rate_arr = np.asarray(extra_npz_obj[rk], dtype=np.float32)
                amask_arr = (
                    np.asarray(extra_npz_obj[f"{st_raw}__amask"], dtype=np.float32)
                    if f"{st_raw}__amask" in extra_npz_obj
                    else np.ones_like(rate_arr, dtype=np.float32)
                )
                ss_arr = (
                    np.asarray(extra_npz_obj[f"{st_raw}__ss"], dtype=np.float32)
                    if f"{st_raw}__ss" in extra_npz_obj
                    else np.ones_like(rate_arr, dtype=np.float32)
                )
                jgt_e = {"rate": rate_arr, "amask": amask_arr, "ss_gate": ss_arr, "weight": 1.0}
            extra_items.append((r, st_norm, t_id, sw, nw, tv.normalize_video_stem(st_raw), jgt_e))
        extra_npz_obj.close()
        seen_stems = {item[1] for item in extra_items}
        n_add_total = 0
        for raw_dir in [s.strip() for s in str(args.additive_hn_dirs or "").split(",") if s.strip()]:
            add_dir = pathlib.Path(raw_dir)
            add_bin = add_dir / "extra_train_master.jvxbin"
            add_man = add_dir / "extra_train_master_manifest.json"
            assert add_bin.is_file() and add_man.is_file(), f"Missing additive HN master in {add_dir}"
            add_man_obj = json.loads(add_man.read_text(encoding="utf-8"))
            assert not bool(add_man_obj.get("silver_tier_enabled", False)), (
                f"Additive HN manifest must have silver_tier_enabled == False: {add_man}"
            )
            add_recs = tv.load_features_v18(add_bin)
            n_dir_add = 0
            n_dir_dup = 0
            for r in add_recs:
                st_raw = str(r["name"])
                st_norm = _norm_stem(st_raw)
                yt = _extract_ytid(st_norm)
                assert st_norm not in holdout_stems and (not yt or yt not in holdout_ytids), (
                    f"HOLD-OUT LEAK DETECTED in additive HN: {st_raw}"
                )
                assert int(r["gt_jumps"]) == 0, f"Non-zero gt_jumps forbidden in additive HN: {st_raw}"
                if st_norm in seen_stems:
                    n_dir_dup += 1
                    continue
                nw = len(tv.make_windows([r], neg_intervals=None)[0])
                extra_items.append((r, st_norm, 3, 1.0, nw, tv.normalize_video_stem(st_raw), None))
                seen_stems.add(st_norm)
                n_dir_add += 1
            n_add_total += n_dir_add
            print(
                f"[{time.time() - t0:5.1f}s]   + AdditiveHN {add_dir.name}: added={n_dir_add} dup={n_dir_dup}",
                flush=True,
            )
        if int(args.expected_extra_clips) > 0:
            assert len(extra_items) == int(args.expected_extra_clips), (
                f"Expected exact {args.expected_extra_clips} Extra Train clips, got {len(extra_items)} "
                f"(base={len(extra_items) - n_add_total}, additive={n_add_total})"
            )
        print(
            f"[{time.time() - t0:5.1f}s] Core={len(core_records)} (excl IJRC={n_ijrc}) | "
            f"ExtraClean={len(extra_items)} (Gate0Skipped={n_gate0_skipped}, AdditiveHN={n_add_total}, 0 Hold-Out leaks)",
            flush=True,
        )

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
        "loss_mode": str(ct.get("loss_mode", "clean4")),
        "clean4_tversky_weight": float(ct.get("clean4_tversky_weight", 0.35)),
        "clean4_tversky_delta": float(ct.get("clean4_tversky_delta", 0.60)),
        "clean4_smooth_weight": float(ct.get("clean4_smooth_weight", 0.0)),
        "clean4_smooth_tau": float(ct.get("clean4_smooth_tau", 4.0)),
        "clean4_hn_weight": float(ct.get("clean4_hn_weight", 0.55)),
        "clean4_hn_topk_frac": float(ct.get("clean4_hn_topk_frac", 0.10)),
        "clean4_hn_margin": (None if ct.get("clean4_hn_margin") is None else float(ct["clean4_hn_margin"])),
        "clean4_count_weight": float(ct.get("clean4_count_weight", 0.05)),
        "clean4_count_delta": float(ct.get("clean4_count_delta", 1.5)),
    }

    print("=== [2/5] FULL 5-FOLD STUDIO OOF (WITH ATOMIC DRIVE AUTO-RESUME + SEED REUSE) ===", flush=True)
    oof_logits_map: dict[str, np.ndarray] = {}
    oof_gate_map: dict[str, float] = {}
    fold_ckpts: list[pathlib.Path] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ckpt_p = args.out_dir / f"studio_fold{fold_idx}.pt"
        oof_p = args.out_dir / f"oof_fold_{fold_idx}.npz"
        fold_ckpts.append(ckpt_p)

        # Optional seed reuse from verified 2-fold screening directory (e.g. exp075a Fold 0 & 1)
        if not (ckpt_p.is_file() and oof_p.is_file()) and args.seed_ckpt_dir is not None:
            seed_ckpt = args.seed_ckpt_dir / f"studio_fold{fold_idx}.pt"
            seed_oof = args.seed_ckpt_dir / f"oof_fold_{fold_idx}.npz"
            if seed_ckpt.is_file() and seed_oof.is_file():
                _ = ese.load_studio_fold_model(seed_ckpt, map_location="cpu", config_override=raw_cfg)
                _atomic_copy(seed_ckpt, ckpt_p)
                _atomic_copy(seed_oof, oof_p)
                for fn in (f"fold_{fold_idx}_summary.json", f"oof_diag_fold_{fold_idx}.json"):
                    sfp = args.seed_ckpt_dir / fn
                    if sfp.is_file() and not (args.out_dir / fn).is_file():
                        _atomic_copy(sfp, args.out_dir / fn)
                print(f"[{time.time() - t0:5.1f}s] SEED-REUSED Fold {fold_idx} from {args.seed_ckpt_dir}", flush=True)

        if ckpt_p.is_file() and oof_p.is_file():
            print(f"[{time.time() - t0:5.1f}s] RESUME Fold {fold_idx} from Drive", flush=True)
            with np.load(oof_p, allow_pickle=False) as zf:
                for k in zf.files:
                    oof_logits_map[k] = np.asarray(zf[k], dtype=np.float32)
            continue

        ft0 = time.time()
        tr_core = [core_records[i] for i in tr_idx]
        va_recs = [core_records[i] for i in va_idx]
        val_stems = {_norm_stem(r["name"]) for r in va_recs}
        fold_tmp = tmp_root / f"fold_{fold_idx}"
        fold_tmp.mkdir(parents=True, exist_ok=True)
        if ckpt_p.is_file() and not oof_p.is_file():
            print(f"[{time.time() - t0:5.1f}s] RESUME Fold {fold_idx} ckpt-only (computing missing OOF)", flush=True)
            fold_studio = ese.load_studio_fold_model(ckpt_p, map_location="cpu", config_override=raw_cfg).eval().cpu()
        else:
            core_n_wins = len(tv.make_windows(tv.apply_reviewed_zero_jump_overrides(tr_core), neg_intervals=neg_intervals)[0])
            ex_recs_fold, ex_tids_fold, ex_ws_fold = [], [], []
            fold_jgt = dict(jgt_core_map)
            for r, st_norm, t_id, sw, nw, canon, jgt_e in extra_items:
                if st_norm in val_stems or st_norm in holdout_stems:
                    continue
                ex_recs_fold.append(r)
                ex_tids_fold.extend([t_id] * nw)
                ex_ws_fold.extend([sw] * nw)
                if jgt_e is not None and canon not in fold_jgt:
                    fold_jgt[canon] = jgt_e

            fold_tmp = tmp_root / f"fold_{fold_idx}"
            fold_tmp.mkdir(parents=True, exist_ok=True)
            print(
                f"\n--- Fold {fold_idx}/4 | Core={len(tr_core)} + ExtraClean={len(ex_recs_fold)} | "
                f"Val={len(va_recs)} | epochs={ct['oof_epochs']} ---",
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
                jgt_distill_map=fold_jgt,
                telemetry_dir=fold_tmp,
                fold_index=fold_idx,
                win_tier_ids=[0] * core_n_wins + ex_tids_fold,
                win_tier_weights=[1.0] * core_n_wins + ex_ws_fold,
                **hp,
            )
            fold_studio = fold_studio.eval().cpu()

            local_ckpt = fold_tmp / f"studio_fold{fold_idx}.pt"
            torch.save(
                {
                    "fold_index": fold_idx,
                    "studio_state_dict": {k: v.detach().cpu() for k, v in fold_studio.state_dict().items()},
                    "model_config": {
                        "in_ch": tv.NUM_CHANNELS,
                        "out_ch": tv.NUM_OUTPUTS,
                        "hidden": int(cm["studio_hidden"]),
                        "studio_arch": str(cm["studio_arch"]),
                        "use_top_gru": (str(cm["studio_arch"]) == "v22_moderntcn_gru"),
                        "shuffle_veto_scale": float(cm["shuffle_veto_scale"]),
                        "shuffle_veto_thresh": float(cm["shuffle_veto_thresh"]),
                        "head_dropout": float(cm["head_dropout"]),
                        "global_gatekeeper": bool(cm["global_gatekeeper"]),
                        "gate_bias_scale": float(cm["gate_bias_scale"]),
                        "studio_tslib_enhance": bool(cm["studio_tslib_enhance"]),
                    },
                },
                local_ckpt,
            )
            _atomic_copy(local_ckpt, ckpt_p)

        # Save raw OOF logits + length-weighted clip_gate_prob (Android StudioOnnxTemporalCore parity)
        local_logits: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for vr in va_recs:
                name = str(vr["name"])
                if name.endswith("#mlkit"):
                    continue
                feats = np.nan_to_num(np.asarray(vr["feats"], dtype=np.float32), nan=0.0, posinf=8.0, neginf=-8.0)
                logits = np.full((len(feats), tv.NUM_OUTPUTS), -16.0, dtype=np.float32)
                gate_wsum = 0.0
                gate_wtot = 0
                for lo, hi in tv.studio_session_ranges(vr["ts"], features=feats):
                    if hi - lo < 3:
                        continue
                    x_slice = torch.from_numpy(feats[None, lo:hi, :])
                    if getattr(fold_studio, "global_gatekeeper", False):
                        diag = fold_studio.forward_diagnostics(x_slice)
                        logits[lo:hi] = diag["final_logits"][0].numpy().astype(np.float32)
                        gp = diag.get("gate_prob")
                        if gp is not None:
                            g_val = float(gp.reshape(-1)[0].item())
                            if np.isfinite(g_val):
                                gate_wsum += max(0.0, min(1.0, g_val)) * float(hi - lo)
                                gate_wtot += int(hi - lo)
                    else:
                        logits[lo:hi] = fold_studio(x_slice)[0].numpy().astype(np.float32)
                local_logits[name] = logits
                oof_logits_map[name] = logits
                agg_gate = dvp.aggregate_chunk_gate_prob(gate_wsum, gate_wtot)
                if agg_gate is not None:
                    oof_gate_map[name] = round(agg_gate, 6)
        local_oof = fold_tmp / f"oof_fold_{fold_idx}.npz"
        np.savez_compressed(local_oof, **local_logits)
        _atomic_copy(local_oof, oof_p)

        for fn in (f"fold_{fold_idx}_summary.json", f"oof_diag_fold_{fold_idx}.json"):
            fp = fold_tmp / fn
            if fp.is_file():
                _atomic_copy(fp, args.out_dir / fn)
        print(f"[{time.time() - t0:5.1f}s] Saved Fold {fold_idx} ckpt + OOF in {(time.time() - ft0) / 60:.2f} min", flush=True)

    print("=== [3/5] FUSED 5-FOLD STUDIO ONNX EXPORT + 170-VIDEO OOF CALIBRATION ===", flush=True)
    models_out = args.out_dir / "models"
    models_out.mkdir(parents=True, exist_ok=True)
    studio_onnx = models_out / "studio_ensemble_v20.onnx"
    fold_models = [ese.load_studio_fold_model(p, map_location="cpu", config_override=raw_cfg) for p in fold_ckpts]
    ens_report = ese.export_fused_ensemble_onnx(
        fold_models,
        studio_onnx,
        mode="logit_avg",
        verify=True,
        max_mb=2.5,
    )
    print(f"[{time.time() - t0:5.1f}s] Fused Studio ONNX ready: {ens_report}", flush=True)

    oof_npz_path = args.out_dir / "oof_studio_scores_v22.npz"
    local_oof_all = tmp_root / "oof_studio_scores_v22.npz"
    np.savez_compressed(local_oof_all, **oof_logits_map)
    _atomic_copy(local_oof_all, oof_npz_path)

    cal_summary_path = args.out_dir / "ai08_summary_v22.json"
    subprocess.run(
        [
            sys.executable,
            str(pipe_dir / "calibrate_ai08.py"),
            "--features", str(core_bin),
            "--oof-scores", str(oof_npz_path),
            "--groups", str(ds_dir / "verified_groups.csv"),
            "--intervals", str(ds_dir / "intervals.csv"),
            "--config", str(cfg_path),
            "--output", str(cal_summary_path),
        ],
        check=True,
    )
    val_recs_all = [r for r in core_records if not str(r["name"]).endswith("#mlkit")]
    prepared_all = cal.prepare_records(val_recs_all, session=None, oof_logits=oof_logits_map)
    baseline_prepared = None
    if args.baseline_oof_npz is not None and args.baseline_oof_npz.is_file():
        with np.load(args.baseline_oof_npz, allow_pickle=False) as bzf:
            base_logits = {k: np.asarray(bzf[k], dtype=np.float32) for k in bzf.files}
        needed_names = {str(r["name"]) for r in val_recs_all}
        if needed_names.issubset(base_logits.keys()):
            baseline_prepared = cal.prepare_records(val_recs_all, session=None, oof_logits=base_logits)
    xray_v2 = xoof.compute_post_train_xray_v2(
        prepared_all,
        neg_intervals,
        cal,
        baseline_prepared=baseline_prepared,
        baseline_label=str(args.baseline_label or "champion"),
    )
    xray_v2_path = args.out_dir / "xray_v2_report.json"
    _atomic_write_json(xray_v2_path, xray_v2)
    print("\n" + xoof.format_post_train_xray_v2(xray_v2), flush=True)

    oof_gate_path = args.out_dir / "oof_clip_gate_v22.json"
    if len(oof_gate_map) < len(oof_logits_map) and bool(cm.get("global_gatekeeper", False)):
        oof_gate_map = dvp.extract_oof_clip_gate_from_checkpoints(
            args.out_dir, core_bin, ds_dir / "verified_groups.csv", cfg_path, oof_gate_path, n_folds=5
        )
    else:
        _atomic_write_json(oof_gate_path, {"schema_version": "jumpvex_oof_clip_gate_v1", "clip_gate_prob": oof_gate_map})

    jgt_root = jumpvex_drive_root / "jgt"
    repo_var_oof = repo_dir / "training" / "experiments" / "logs" / "jgt_v13_var_oof"
    ref2_oof = jgt_root / "JGT_v13_Referee2_WristHandle_Out" / "jgt_v13_referee2_v2_oof.json"
    if not ref2_oof.is_file():
        ref2_oof = repo_var_oof / "jgt_v13_referee2_v2_oof.json"
    ref3_oof = jgt_root / "JGT_v13_Referee3_AudioWhip_Out" / "jgt_v13_referee3_oof.json"
    if not ref3_oof.is_file():
        ref3_oof = repo_var_oof / "jgt_v13_referee3_oof.json"
    dual_veto_oof = dvp.audit_oof_dual_veto(
        features_bin=core_bin,
        oof_scores_npz=oof_npz_path,
        oof_gate_json=oof_gate_path if oof_gate_path.is_file() else None,
        ref2_oof_json=ref2_oof if ref2_oof.is_file() else None,
        ref3_oof_json=ref3_oof if ref3_oof.is_file() else None,
    )
    dual_veto_path = args.out_dir / "dual_veto_audit_v22.json"
    _atomic_write_json(dual_veto_path, {"schema_version": "jumpvex_dual_veto_audit_v1", "oof": dual_veto_oof})

    cal_data = json.loads(cal_summary_path.read_text(encoding="utf-8"))
    promoted_thr, threshold_source, promoted_params = dvp.select_safe_threshold(
        cal_data, dual_veto_audit=dual_veto_oof, default_threshold=0.60
    )
    print(
        f"[{time.time() - t0:5.1f}s] Selected safe threshold={promoted_thr:.4f} (source={threshold_source})",
        flush=True,
    )
    model_meta = {
        "model_version": "v22",
        "experiment_id": str(raw_cfg["experiment_id"]),
        "studio_arch": str(cm["studio_arch"]),
        "live_arch": str(args.live_arch),
        "threshold": promoted_thr,
        "threshold_source": threshold_source,
        "active_weight": 0.65,
        "min_refractory_ms": 100.0,
        "min_kinematic_lift": float(promoted_params.get("min_kinematic_lift", 0.012)),
        "min_hip_lift": float(promoted_params.get("min_hip_lift", 0.012)),
        "min_distal_conf": float(promoted_params.get("min_distal_conf", 0.30)),
        "min_wrist_activity": float(promoted_params.get("min_wrist_activity", 0.0)),
        "shuffle_veto_score_threshold": float(promoted_params.get("shuffle_veto_score_threshold", 5.5)),
        "shuffle_veto_min_ratio": float(promoted_params.get("shuffle_veto_min_ratio", 0.35)),
        "mini_var_enabled": True,
        "mini_var_ropeless_veto_threshold": 0.18,
        "mini_var_min_eye_scale_confidence": 0.35,
        "mini_var_max_ears_for_veto": 0.35,
        "mini_var_strong_eyes_override_threshold": 0.12,
        "mini_var_strong_eyes_override_min_scale": 0.40,
        "studio_global_gate_threshold": 0.50,
        "channel_schema_sha256": tv.CHANNEL_SCHEMA_SHA256_PREFIX.hex(),
    }
    _atomic_write_json(models_out / "model_meta.json", model_meta)

    print("=== [4/5] SEQUENTIAL STUDIO -> LIVE JVX10 DISTILLATION ===", flush=True)
    jvx10_out = models_out / "live_causal_v22.jvxmodel"
    if not jvx10_out.is_file():
        live_hp = dict(hp)
        live_hp.update(
            {
                "live_arch": str(args.live_arch),
                "live_hidden": int(args.live_hidden),
                "live_layers": int(args.live_layers),
                "distill_alpha": float(args.distill_alpha),
            }
        )
        teacher_probs_map = {
            k: (1.0 / (1.0 + np.exp(-np.clip(np.asarray(v, dtype=np.float32), -30.0, 30.0)))).astype(np.float32)
            for k, v in oof_logits_map.items()
        }
        all_core_n_wins = len(tv.make_windows(tv.apply_reviewed_zero_jump_overrides(core_records), neg_intervals=neg_intervals)[0])
        all_ex_recs, all_ex_tids, all_ex_ws = [], [], []
        all_jgt = dict(jgt_core_map)
        for r, st_norm, t_id, sw, nw, canon, jgt_e in extra_items:
            if st_norm in holdout_stems:
                continue
            all_ex_recs.append(r)
            all_ex_tids.extend([t_id] * nw)
            all_ex_ws.extend([sw] * nw)
            if jgt_e is not None and canon not in all_jgt:
                all_jgt[canon] = jgt_e
        live_model, _, norm_mean, norm_std = tv.train(
            list(core_records) + all_ex_recs,
            epochs=int(args.live_epochs),
            seed=101,
            device="cuda",
            neg_intervals=neg_intervals,
            batch_size=int(ct["batch_size"]),
            live_only=True,
            groups_map=groups_map,
            teacher_probs_map=teacher_probs_map,
            jgt_distill_map=all_jgt,
            win_tier_ids=[0] * all_core_n_wins + all_ex_tids,
            win_tier_weights=[1.0] * all_core_n_wins + all_ex_ws,
            **live_hp,
        )
        local_jvx10 = tmp_root / "live_causal_v22.jvxmodel"
        tv.export_jvx10(live_model.eval().cpu(), norm_mean, norm_std, local_jvx10)
        _atomic_copy(local_jvx10, jvx10_out)
    print(
        f"[{time.time() - t0:5.1f}s] JVX10 Live model ready: {jvx10_out} ({jvx10_out.stat().st_size / 1024:.1f} KB)",
        flush=True,
    )

    print("=== [5/5] CROSS-RUNTIME VERIFY + HOLD-OUT 26 GATE + RELEASE BUNDLE ===", flush=True)
    ev.verify_v22(models_out, golden_path=None)

    ho_log = args.out_dir / "holdout26_verdict_v22.txt"
    ho_json = args.out_dir / "holdout26_verdict_v22.json"
    if _is_valid_24ch(holdout_bin, tv.NUM_CHANNELS):
        ho_cmd = [
            sys.executable,
            str(pipe_dir / "eval_holdout.py"),
            "--dataset-dir", str(ds_dir),
            "--studio-onnx", str(studio_onnx),
            "--features-bin", str(holdout_bin),
            "--session-consensus",
            "--thresh", f"{promoted_thr:.4f}",
            "--min-kinematic-lift", f"{model_meta['min_kinematic_lift']:.4f}",
            "--min-hip-lift", f"{model_meta['min_hip_lift']:.4f}",
            "--min-distal-conf", f"{model_meta['min_distal_conf']:.4f}",
            "--min-wrist-activity", f"{model_meta['min_wrist_activity']:.4f}",
            "--verbose",
        ]
        ho_proc = subprocess.run(ho_cmd, capture_output=True, text=True, check=False)
        ho_text = (ho_proc.stdout or "") + ("\n" + ho_proc.stderr if ho_proc.stderr else "")
        ho_log.write_text(ho_text, encoding="utf-8")
        print(ho_text, flush=True)
        _atomic_write_json(
            ho_json,
            {
                "returncode": int(ho_proc.returncode),
                "passed": bool(ho_proc.returncode == 0),
                "threshold": promoted_thr,
                "parameters": promoted_params,
                "cmd": ho_cmd,
            },
        )
    else:
        msg = "HOLD-OUT 26 SKIPPED: features_holdout20_24ch.jvxbin unavailable (run extract_poses on core zip)"
        ho_log.write_text(msg + "\n", encoding="utf-8")
        _atomic_write_json(ho_json, {"returncode": -1, "passed": False, "note": msg})
        print(f"[{time.time() - t0:5.1f}s] {msg}", flush=True)

    if _is_valid_24ch(holdout_bin, tv.NUM_CHANNELS):
        ho_dv = dvp.audit_holdout_dual_veto(
            dataset_dir=ds_dir,
            studio_onnx=studio_onnx,
            features_bin=holdout_bin,
            threshold=promoted_thr,
            min_kinematic_lift=model_meta["min_kinematic_lift"],
            min_hip_lift=model_meta["min_hip_lift"],
            min_distal_conf=model_meta["min_distal_conf"],
            min_wrist_activity=model_meta["min_wrist_activity"],
        )
        _atomic_write_json(
            dual_veto_path,
            {"schema_version": "jumpvex_dual_veto_audit_v1", "oof": dual_veto_oof, "holdout": ho_dv},
        )
        print(f"[{time.time() - t0:5.1f}s] Hold-Out Dual-Veto summary: {ho_dv['summary']}", flush=True)

    bundle_zip = args.out_dir / "release_bundle_v22.zip"
    local_zip = tmp_root / "release_bundle_v22.zip"
    with zipfile.ZipFile(local_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in (
            studio_onnx,
            jvx10_out,
            models_out / "model_meta.json",
            cal_summary_path,
            xray_v2_path,
            oof_gate_path,
            dual_veto_path,
            ho_log,
            ho_json,
        ):
            if fp.is_file():
                zf.write(fp, fp.name)
    _atomic_copy(local_zip, bundle_zip)
    print(f"[{time.time() - t0:5.1f}s] ALL DONE! Release bundle ready: {bundle_zip}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
