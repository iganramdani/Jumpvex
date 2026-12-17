"""1-Click Colab T4 Full 5-Fold v22 Release & Studio->Live JVX10 Distillation Runner.

Usage on Colab T4 (detached via google-colab-cli):
    python3 training/vm_pipeline/colab_cli_v22_release_pipeline.py \
        --config training/configs/exp067a_config.json \
        --live-arch jvx10_rglru \
        --out-dir /content/drive/MyDrive/Jumpvex_v22_Release_Out

Stages:
  1. GPU + Drive + Kaggle self-test & sync Core 24-ch + Unified 3,618 Extra Train (0 Hold-Out leaks).
  2. Full 5-Fold Studio OOF (v22_moderntcn / v22_moderntcn_gru + clean4) with per-fold Drive auto-resume.
  3. OOF Calibration (calibrate_ai08) + Fused 5-Fold Studio ONNX Export (studio_ensemble_v20.onnx <= 2.5 MB).
  4. Sequential Studio->Live JVX10 Distillation (--live-only, distill_alpha=0.50 -> live_causal_v22.jvxmodel).
  5. Cross-Runtime Gate (export_and_verify --version v22) + Hold-Out 26 Gate (eval_holdout.py) + release zip.
"""

from __future__ import annotations

import argparse
import base64
import csv
import json
import os
import pathlib
import re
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


def _norm_stem(name: str) -> str:
    s = pathlib.Path(str(name).strip()).stem
    return re.sub(r"#mlkit$", "", s)


def main() -> int:
    parser = argparse.ArgumentParser(description="Jumpvex v22 Full 5-Fold Studio + JVX10 Live Release Pipeline")
    parser.add_argument("--config", type=pathlib.Path, default=pathlib.Path("training/configs/exp067a_config.json"))
    parser.add_argument("--live-arch", choices=("jvx10_rglru", "jvx10_mingru"), default="jvx10_rglru")
    parser.add_argument("--live-hidden", type=int, default=48)
    parser.add_argument("--live-layers", type=int, default=3)
    parser.add_argument("--live-epochs", type=int, default=40)
    parser.add_argument("--distill-alpha", type=float, default=0.50)
    parser.add_argument("--out-dir", type=pathlib.Path, default=pathlib.Path("/content/drive/MyDrive/Jumpvex_v22_Release_Out"))
    args = parser.parse_args()

    t0 = time.time()
    print("=== [1/5] GPU + DRIVE + KAGGLE SELF-TEST ===", flush=True)
    assert torch.cuda.is_available(), "CUDA GPU required! Start session with: colab new -s jvx --gpu T4"
    drive_root = pathlib.Path("/content/drive/MyDrive")
    assert drive_root.is_dir(), "Google Drive not mounted!"
    extra_dir = drive_root / "Jumpvex_ExtraTrain_3618_Out"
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
        subprocess.run(["git", "clone", "--depth", "1", "https://github.com/iganramdani/Jumpvex.git", str(repo_dir)], check=True)
    else:
        subprocess.run(["git", "-C", str(repo_dir), "pull", "--ff-only"], check=True)

    pipe_dir = repo_dir / "training" / "vm_pipeline"
    ds_dir = repo_dir / "training" / "dataset"
    if str(pipe_dir) not in sys.path:
        sys.path.insert(0, str(pipe_dir))

    import calibrate_ai08 as cal
    import export_and_verify as ev
    import export_studio_ensemble as ese
    import train_v20 as tv

    cfg_path = args.config if args.config.is_absolute() else (repo_dir / args.config)
    raw_cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    cm, ct = raw_cfg["model"], raw_cfg["training"]
    print(f"[{time.time() - t0:5.1f}s] Config={raw_cfg['experiment_id']} studio={cm['studio_arch']} live={args.live_arch}", flush=True)

    # Fetch Core 24-ch dataset + Hold-Out 26 dataset from Kaggle via stdlib REST API
    kaggle_json = next(
        (p for p in (drive_root / "kaggle.json", drive_root / "Colab Notebooks" / "kaggle.json", pathlib.Path.home() / ".kaggle" / "kaggle.json") if p.is_file()),
        None,
    )
    assert kaggle_json is not None, "kaggle.json not found in Drive or ~/.kaggle"
    kd = json.loads(kaggle_json.read_text(encoding="utf-8"))
    k_user, k_key = str(kd["username"]).strip(), str(kd["key"]).strip()
    k_headers = {
        "Authorization": "Basic " + base64.b64encode(f"{k_user}:{k_key}".encode()).decode("ascii"),
        "User-Agent": "Mozilla/5.0 (compatible; Jumpvex-v22Release/1.0)",
    }

    def fetch_kaggle_file(slug: str, filename: str, dst: pathlib.Path) -> pathlib.Path:
        if dst.is_file():
            return dst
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
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                fh.write(chunk)
        os.replace(tmp, dst)
        return dst

    core_bin = fetch_kaggle_file("jumpvex-pose-extract-jvf8-24ch", "train_features_v20_24ch.jvxbin", tmp_root / "train_features_v20_24ch.jvxbin")
    jgt_npz = fetch_kaggle_file("jumpvex-jgt-v13-core-30hz", "jgt_v13_core_30hz_distill.npz", tmp_root / "jgt_v13_core_30hz_distill.npz")
    holdout_bin = fetch_kaggle_file("jumpvex-pose-extract-jvf8-24ch", "holdout20_features_v20_24ch.jvxbin", tmp_root / "holdout20_features_v20_24ch.jvxbin")

    # Zero-Leakage Hold-Out 26 guard
    holdout_stems: set[str] = set()
    with (ds_dir / "manifest_holdout20.tsv").open("r", encoding="utf-8") as fh:
        for row in csv.DictReader(fh, delimiter="\t"):
            holdout_stems.add(_norm_stem(row["filename"]))

    core_records = tv.load_features_v18(core_bin)
    core_records, n_ijrc = tv.filter_ijrc_records(core_records, exclude_ijrc=True)
    groups_map = tv.load_verified_groups_map(ds_dir / "verified_groups.csv")
    folds = tv.validate_training_sources(core_records, groups_map, ds_dir)
    neg_intervals = tv.load_negative_intervals_map(ds_dir / "intervals.csv")
    jgt_core_map = tv.load_jgt_distill_npz(jgt_npz, ds_dir, tier1_boost=float(ct.get("jgt_tier1_boost", 1.35)))

    extra_recs = tv.load_features_v18(extra_bin)
    extra_manifest = json.loads(extra_man.read_text(encoding="utf-8"))
    man_by_stem = {_norm_stem(c["stem"]): c for c in extra_manifest["clips"]}
    extra_npz_obj = np.load(extra_npz, allow_pickle=False)
    extra_items = []
    for r in extra_recs:
        st_norm = _norm_stem(r["name"])
        assert st_norm not in holdout_stems, f"HOLD-OUT LEAK DETECTED: {st_norm}"
        meta = man_by_stem.get(st_norm, {})
        sw = float(meta.get("sample_weight", 1.0))
        nw = int(max(1, (int(r["feats"].shape[0]) - 192) // 96 + 1))
        tier = str(meta.get("tier", "pure_hard_neg"))
        tid = 1 if tier == "gold_human" else (2 if tier == "silver_teacher" else 3)
        jgt_e = None
        if f"{st_norm}__rate" in extra_npz_obj.files:
            jgt_e = {
                "rate": np.asarray(extra_npz_obj[f"{st_norm}__rate"], dtype=np.float32),
                "amask": np.asarray(extra_npz_obj[f"{st_norm}__amask"], dtype=np.float32),
                "ss_gate": np.asarray(extra_npz_obj[f"{st_norm}__ss_gate"], dtype=np.float32),
                "weight": 1.0,
            }
        extra_items.append((r, st_norm, tid, sw, nw, tv.normalize_video_stem(r["name"]), jgt_e))
    extra_npz_obj.close()
    print(f"[{time.time() - t0:5.1f}s] Core={len(core_records)} (excl IJRC={n_ijrc}) | Extra={len(extra_items)} (0 leaks)", flush=True)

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
        "clean4_smooth_weight": float(ct.get("clean4_smooth_weight", 0.15)),
        "clean4_smooth_tau": float(ct.get("clean4_smooth_tau", 4.0)),
        "clean4_hn_weight": float(ct.get("clean4_hn_weight", 1.25)),
        "clean4_hn_topk_frac": float(ct.get("clean4_hn_topk_frac", 0.10)),
        "clean4_hn_margin": (None if ct.get("clean4_hn_margin") is None else float(ct["clean4_hn_margin"])),
        "clean4_count_weight": float(ct.get("clean4_count_weight", 0.35)),
        "clean4_count_delta": float(ct.get("clean4_count_delta", 0.5)),
    }

    print("=== [2/5] FULL 5-FOLD STUDIO OOF (WITH ATOMIC DRIVE AUTO-RESUME) ===", flush=True)
    oof_probs_map: dict[str, np.ndarray] = {}
    fold_ckpts: list[pathlib.Path] = []
    for fold_idx, (tr_idx, va_idx) in enumerate(folds):
        ckpt_p = args.out_dir / f"studio_fold{fold_idx}.pt"
        oof_p = args.out_dir / f"oof_fold_{fold_idx}.npz"
        fold_ckpts.append(ckpt_p)
        if ckpt_p.is_file() and oof_p.is_file():
            print(f"[{time.time() - t0:5.1f}s] RESUME Fold {fold_idx} from Drive", flush=True)
            with np.load(oof_p, allow_pickle=False) as zf:
                for k in zf.files:
                    oof_probs_map[k] = np.asarray(zf[k], dtype=np.float32)
            continue

        tr_core = [core_records[i] for i in tr_idx]
        va_recs = [core_records[i] for i in va_idx]
        val_stems = {_norm_stem(r["name"]) for r in va_recs}
        tr_all = list(tr_core)
        fold_jgt = dict(jgt_core_map)
        for r, st_norm, _tid, _sw, _nw, canon, jgt_e in extra_items:
            if st_norm in val_stems or st_norm in holdout_stems:
                continue
            tr_all.append(r)
            if jgt_e is not None and canon not in fold_jgt:
                fold_jgt[canon] = jgt_e

        _, fold_studio, _, _ = tv.train(
            tr_all,
            epochs=int(ct["oof_epochs"]),
            seed=42 + fold_idx,
            device="cuda",
            val_records=va_recs,
            neg_intervals=neg_intervals,
            batch_size=int(ct["batch_size"]),
            studio_only=True,
            groups_map=groups_map,
            jgt_distill_map=fold_jgt,
            telemetry_dir=args.out_dir,
            fold_index=fold_idx,
            **hp,
        )
        fold_studio = fold_studio.eval().cpu()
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
            ckpt_p,
        )
        local_probs: dict[str, np.ndarray] = {}
        with torch.no_grad():
            for vr in va_recs:
                if str(vr["name"]).endswith("#mlkit"):
                    continue
                x = torch.from_numpy(vr["feats"]).unsqueeze(0)
                logits = fold_studio(x).squeeze(0).numpy()
                probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -16.0, 16.0)))
                local_probs[str(vr["name"])] = probs.astype(np.float32)
                oof_probs_map[str(vr["name"])] = probs.astype(np.float32)
        np.savez_compressed(oof_p, **local_probs)
        print(f"[{time.time() - t0:5.1f}s] Saved Fold {fold_idx} ckpt + OOF", flush=True)

    print("=== [3/5] OOF CALIBRATION + FUSED 5-FOLD STUDIO ONNX EXPORT ===", flush=True)
    models_out = args.out_dir / "models"
    models_out.mkdir(parents=True, exist_ok=True)
    studio_onnx = models_out / "studio_ensemble_v20.onnx"
    ese.export_studio_ensemble_onnx(
        checkpoints=fold_ckpts,
        output_path=studio_onnx,
        mode="logit_avg",
        config_override=raw_cfg,
    )

    oof_npz_path = args.out_dir / "oof_studio_scores_v22.npz"
    np.savez_compressed(oof_npz_path, **oof_probs_map)
    cal_summary_path = args.out_dir / "ai08_summary_v22.json"
    subprocess.run(
        [
            sys.executable,
            str(pipe_dir / "calibrate_ai08.py"),
            "--features", str(core_bin),
            "--scores", str(oof_npz_path),
            "--out", str(cal_summary_path),
            "--exclude-ijrc",
        ],
        check=True,
    )
    cal_data = json.loads(cal_summary_path.read_text(encoding="utf-8"))
    promoted_thr = float(cal_data.get("promoted", {}).get("parameters", {}).get("threshold", 0.65))
    promoted_params = cal_data.get("promoted", {}).get("parameters", {})
    model_meta = {
        "model_version": "v22",
        "studio_arch": str(cm["studio_arch"]),
        "live_arch": str(args.live_arch),
        "threshold": promoted_thr,
        "active_weight": 0.65,
        "min_refractory_ms": 100.0,
        "min_wrist_activity": float(promoted_params.get("min_wrist_activity", 0.0)),
        "shuffle_veto_score_threshold": float(promoted_params.get("shuffle_veto_score_threshold", 5.5)),
        "shuffle_veto_min_ratio": float(promoted_params.get("shuffle_veto_min_ratio", 0.35)),
        "mini_var_enabled": True,
        "mini_var_ropeless_veto_threshold": 0.18,
        "mini_var_min_eye_scale_confidence": 0.35,
        "mini_var_max_ears_for_veto": 0.35,
        "channel_schema_sha256": tv.CHANNEL_SCHEMA_SHA256_PREFIX.hex(),
    }
    _atomic_write_json(models_out / "model_meta.json", model_meta)

    print("=== [4/5] SEQUENTIAL STUDIO -> LIVE JVX10 DISTILLATION ===", flush=True)
    live_hp = dict(hp)
    live_hp.update({
        "live_arch": str(args.live_arch),
        "live_hidden": int(args.live_hidden),
        "live_layers": int(args.live_layers),
        "distill_alpha": float(args.distill_alpha),
    })
    all_train = list(core_records) + [it[0] for it in extra_items if it[1] not in holdout_stems]
    live_model, _, norm_mean, norm_std = tv.train(
        all_train,
        epochs=int(args.live_epochs),
        seed=101,
        device="cuda",
        neg_intervals=neg_intervals,
        batch_size=int(ct["batch_size"]),
        live_only=True,
        groups_map=groups_map,
        teacher_probs_map=oof_probs_map,
        jgt_distill_map=jgt_core_map,
        **live_hp,
    )
    jvx10_out = models_out / "live_causal_v22.jvxmodel"
    tv.export_jvx10(live_model.eval().cpu(), norm_mean, norm_std, jvx10_out)
    print(f"[{time.time() - t0:5.1f}s] Exported JVX10 Live model: {jvx10_out} ({jvx10_out.stat().st_size / 1024:.1f} KB)", flush=True)

    print("=== [5/5] CROSS-RUNTIME VERIFY + HOLD-OUT 26 GATE + RELEASE BUNDLE ===", flush=True)
    ev.verify_v22(models_out, golden_path=None)
    ho_out = args.out_dir / "holdout26_verdict_v22.json"
    subprocess.run(
        [
            sys.executable,
            str(pipe_dir / "eval_holdout.py"),
            "--studio-onnx", str(studio_onnx),
            "--features-bin", str(holdout_bin),
            "--min-wrist-activity", "0.0",
            "--threshold", f"{promoted_thr:.4f}",
            "--out", str(ho_out),
        ],
        check=True,
    )
    bundle_zip = args.out_dir / "release_bundle_v22.zip"
    with zipfile.ZipFile(bundle_zip, "w", zipfile.ZIP_DEFLATED) as zf:
        for fp in (studio_onnx, jvx10_out, models_out / "model_meta.json", cal_summary_path, ho_out):
            if fp.is_file():
                zf.write(fp, fp.name)
    print(f"[{time.time() - t0:5.1f}s] ALL DONE! Release bundle ready: {bundle_zip}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
