#!/usr/bin/env python3
"""Compact Reusable Colab T4 Training Runner for Clean 4-Ref Jumpvex Experiments.

Replaces one-off copy-pasted `colab_cli_exp0XX_2fold.py` runners with a single
parameterized runner driven by CLI flags and JSON config:
  - 100% Pure Freestyle (`exclude_ijrc` respected)
  - 0% legacy 3618 / Gate 0 un-audited clips & 0% Silver tier
  - Mandatory Global AI 4-Ref VAR guard (Ref1 Pose + Ref2 Wrist Handle + Ref4 DINOv2+RAFT)
    with explicit 0-jump rope-in-hand HN allowlist (`GOLD_HN_ROPE_IN_HAND_ZERO_JUMP_VERIFIED`)
  - Optional on-the-fly Clean Master build via `kaggle_merge_extra_train_master`
  - Atomic per-fold auto-save/auto-resume, `calibrate_ai08` scoring, and Post-Train X-Ray v2
  - Fast `--dry-run` mode to verify dataset, audit gate, zero leaks, and config without GPU
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import pathlib
import re
import shutil
import sys
import time
from typing import Any

os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["PYTHONUNBUFFERED"] = "1"

import numpy as np

SCRIPT_DIR = pathlib.Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import dataset_audit as da  # noqa: E402
import kaggle_merge_extra_train_master as master_merger  # noqa: E402

TOP3_VILLAINS = ("112922_562", "071856_406", "041057_815")


def _norm_stem(s: str) -> str:
    return master_merger._norm_stem(s)


def _extract_ytid(s: str) -> str:
    return master_merger._extract_ytid(s)


def _atomic_write_json(dst: pathlib.Path, obj: dict[str, Any]) -> None:
    master_merger._atomic_write_json(dst, obj)


def _atomic_copy(src: pathlib.Path, dst: pathlib.Path) -> None:
    tmp = dst.with_name(f".{dst.name}.tmp")
    shutil.copy2(src, tmp)
    with tmp.open("rb+") as fh:
        os.fsync(fh.fileno())
    os.replace(tmp, dst)


def load_holdout_guards(repo_dir: pathlib.Path) -> tuple[set[str], set[str]]:
    """Load normalized stems and YouTube IDs from the locked Hold-Out manifest & CSV."""
    ds_dir = repo_dir / "training" / "dataset"
    stems: set[str] = set()
    ytids: set[str] = set()
    ho_tsv = ds_dir / "manifest_holdout20.tsv"
    if ho_tsv.is_file():
        for line in ho_tsv.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split("\t")
            if parts and parts[0]:
                stems.add(_norm_stem(parts[0]))
    ho_csv = ds_dir / "ground_truth_holdout20.csv"
    if ho_csv.is_file():
        with ho_csv.open("r", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                if row.get("filename"):
                    stems.add(_norm_stem(row["filename"]))
    for st in list(stems):
        yt = _extract_ytid(st)
        if yt:
            ytids.add(yt)
    return stems, ytids


def load_base_extraclean_items(
    base_dir: pathlib.Path,
    gate0_quarantine: set[str],
    holdout_stems: set[str],
    holdout_ytids: set[str],
    *,
    window_counter_fn: Any,
    tv_mod: Any,
) -> tuple[list[tuple[Any, ...]], set[str], set[str], dict[str, Any]]:
    """Load the exact exp-077a 2,959-clip Gate-0 ExtraClean base with Hold-Out leak guard."""
    extra_bin = base_dir / "extra_train_3618_jvf8_24ch.jvxbin"
    extra_npz = base_dir / "extra_train_3618_targets.npz"
    extra_man = base_dir / "extra_train_3618_manifest.json"
    for p in (extra_bin, extra_npz, extra_man):
        if not p.is_file():
            raise FileNotFoundError(f"Missing Base ExtraClean file: {p}")

    tier_map = {"GOLD_POSITIVE": 1, "SILVER_POSITIVE": 2, "GOLD_HARD_NEGATIVE": 3, "SILVER_HARD_NEGATIVE": 3}
    extra_raw_recs = tv_mod.load_features_v18(extra_bin)
    man_obj = json.loads(extra_man.read_text(encoding="utf-8"))
    extra_meta_by_stem = {_norm_stem(c["stem"]): c for c in man_obj.get("clips", []) if c.get("stem")}

    items: list[tuple[Any, ...]] = []
    seen_stems: set[str] = set()
    seen_ytids: set[str] = set()
    n_gate0 = n_pos = n_neg = n_jgt = 0

    with np.load(extra_npz, allow_pickle=False) as extra_npz_obj:
        npz_files = set(extra_npz_obj.files)
        for r in extra_raw_recs:
            st_raw = str(r["name"])
            st_norm = _norm_stem(st_raw)
            yt = _extract_ytid(st_norm)
            if st_norm in holdout_stems or (yt and yt in holdout_ytids):
                raise AssertionError(f"Hold-Out 26 leak detected in Base ExtraClean: {st_raw}")
            if st_norm in gate0_quarantine:
                n_gate0 += 1
                continue
            meta = extra_meta_by_stem.get(st_norm, {})
            gt_j = int(r["gt_jumps"])
            t_id = int(tier_map.get(str(meta.get("tier") or ""), 3 if gt_j == 0 else 2))
            sw = float(meta.get("sample_weight", 0.80))
            nw = int(window_counter_fn(r))
            jgt_e = None
            rk = f"{st_raw}__rate"
            if rk in npz_files:
                rate_arr = np.asarray(extra_npz_obj[rk], dtype=np.float32)
                if len(rate_arr) == len(r["ts"]):
                    amask_arr = (
                        np.asarray(extra_npz_obj[f"{st_raw}__amask"], dtype=np.float32)
                        if f"{st_raw}__amask" in npz_files
                        else np.ones_like(rate_arr, dtype=np.float32)
                    )
                    ss_arr = (
                        np.asarray(extra_npz_obj[f"{st_raw}__ss"], dtype=np.float32)
                        if f"{st_raw}__ss" in npz_files
                        else np.ones_like(rate_arr, dtype=np.float32)
                    )
                    jgt_e = {"rate": rate_arr, "amask": amask_arr, "ss_gate": ss_arr, "weight": 1.0}
                    n_jgt += 1
            items.append((r, st_norm, t_id, sw, nw, st_norm, jgt_e))
            seen_stems.add(st_norm)
            if yt:
                seen_ytids.add(yt)
            if gt_j > 0:
                n_pos += 1
            else:
                n_neg += 1

    stats = {
        "source_label": base_dir.name,
        "base_raw_clips": len(extra_raw_recs),
        "added_clips": len(items),
        "added_pos": n_pos,
        "added_neg": n_neg,
        "added_with_jgt": n_jgt,
        "gate0_quarantined_skipped": n_gate0,
    }
    return items, seen_stems, seen_ytids, stats


def load_clean_extra_items(
    clean_master_dir: pathlib.Path,
    holdout_stems: set[str],
    holdout_ytids: set[str],
    *,
    window_counter_fn: Any,
    source_label: str = "extra_train_clean_v1",
    seen_stems: set[str] | None = None,
    seen_ytids: set[str] | None = None,
    sample_weight: float = 1.0,
) -> tuple[list[tuple[Any, ...]], dict[str, Any], pathlib.Path]:
    """Load strictly verified 4-Ref Gold clips from a Clean Master directory.

    Enforces:
      - `silver_tier_enabled == False`
      - 0 Hold-Out 26 stem/YouTube ID leaks (raises AssertionError)
      - 0 Silver clips (raises AssertionError)
      - Mandatory Ref1 + Ref2 + Ref4 (with `GOLD_HN_ROPE_IN_HAND_ZERO_JUMP_VERIFIED` for `gt_jumps == 0`)
      - Anti-`w^2` invariant (`weight=1.0` inside `jgt_e`)
    """
    bin_path = clean_master_dir / "extra_train_master.jvxbin"
    npz_path = clean_master_dir / "extra_train_master_targets.npz"
    man_path = clean_master_dir / "extra_train_master_manifest.json"
    if not bin_path.is_file() or not man_path.is_file():
        raise FileNotFoundError(
            f"Clean master missing required files in {clean_master_dir} "
            f"(expected extra_train_master.jvxbin & extra_train_master_manifest.json)"
        )

    man_obj = json.loads(man_path.read_text(encoding="utf-8"))
    if bool(man_obj.get("silver_tier_enabled", False)):
        raise ValueError(f"Clean master '{source_label}' must have silver_tier_enabled == False (0% Silver)")

    meta_by_norm: dict[str, dict[str, Any]] = {}
    for c in man_obj.get("clips", []):
        if isinstance(c, dict):
            key = c.get("name") or c.get("stem")
            if key:
                meta_by_norm[_norm_stem(str(key))] = c

    recs = master_merger.read_jvf8_24ch(bin_path)
    items: list[tuple[Any, ...]] = []
    sw = float(sample_weight)
    if sw <= 0.0:
        raise ValueError(f"sample_weight must be > 0.0 for '{source_label}', got {sw}")
    if seen_stems is None:
        seen_stems = set()
    if seen_ytids is None:
        seen_ytids = set()
    n_pos = 0
    n_neg = 0
    n_with_jgt = 0
    n_dup = 0
    n_missing_ref = 0

    npz_ctx = np.load(npz_path, allow_pickle=False) if npz_path.is_file() else None
    try:
        npz_files = set(npz_ctx.files) if npz_ctx is not None else set()
        for r in recs:
            st_raw = str(r["name"])
            st_norm = _norm_stem(st_raw)
            yt = _extract_ytid(st_norm)
            if st_norm in holdout_stems or (yt and yt in holdout_ytids):
                raise AssertionError(f"Hold-Out 26 leak detected in '{source_label}': {st_raw}")

            if st_norm in seen_stems or (yt and yt in seen_ytids):
                n_dup += 1
                continue

            meta = meta_by_norm.get(st_norm, {})
            tier_str = str(meta.get("tier") or "")
            if "silver" in tier_str.lower():
                raise AssertionError(f"Silver tier clip forbidden in '{source_label}': {st_raw}")

            gt_j = int(r["gt_jumps"])
            ok_ref, _ = master_merger._check_mandatory_referees_meta(meta, gt_jumps=gt_j)
            if not ok_ref:
                n_missing_ref += 1
                continue

            t_id = 1 if gt_j > 0 else 3
            nw = int(window_counter_fn(r))
            jgt_e = None
            if gt_j > 0 and npz_ctx is not None:
                rate_arr: np.ndarray | None = None
                if st_raw in npz_files:
                    rate_arr = np.asarray(npz_ctx[st_raw], dtype=np.float32)
                elif f"{st_raw}__rate" in npz_files:
                    rate_arr = np.asarray(npz_ctx[f"{st_raw}__rate"], dtype=np.float32)
                if rate_arr is not None and len(rate_arr) == len(r["ts"]):
                    amask_arr = (
                        np.asarray(npz_ctx[f"{st_raw}__amask"], dtype=np.float32)
                        if f"{st_raw}__amask" in npz_files
                        else np.ones_like(rate_arr, dtype=np.float32)
                    )
                    ss_arr = (
                        np.asarray(npz_ctx[f"{st_raw}__ss"], dtype=np.float32)
                        if f"{st_raw}__ss" in npz_files
                        else np.ones_like(rate_arr, dtype=np.float32)
                    )
                    jgt_e = {"rate": rate_arr, "amask": amask_arr, "ss_gate": ss_arr, "weight": 1.0}
                    n_with_jgt += 1

            items.append((r, st_norm, t_id, sw, nw, st_norm, jgt_e))
            seen_stems.add(st_norm)
            if yt:
                seen_ytids.add(yt)
            if gt_j > 0:
                n_pos += 1
            else:
                n_neg += 1
    finally:
        if npz_ctx is not None:
            npz_ctx.close()

    stats = {
        "source_label": source_label,
        "added_clips": n_pos + n_neg,
        "added_pos": n_pos,
        "added_neg": n_neg,
        "added_with_jgt": n_with_jgt,
        "skipped_dup": n_dup,
        "skipped_missing_referee": n_missing_ref,
        "sample_weight": sw,
    }
    return items, stats, man_path


def extract_hp_from_config(raw_cfg: dict[str, Any]) -> dict[str, Any]:
    """Build the exact `train_v20.train(**hp)` hyperparameter dict from a Jumpvex JSON config."""
    cm = raw_cfg["model"]
    ct = raw_cfg["training"]
    return {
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
        "target_signal_mode": str(ct.get("target_signal_mode", "legacy_bilateral")),
        # exp-088a 1-iter EM/DP pseudo-peak relabeling (default OFF; absent
        # keys in active_config.json keep legacy targets bit-identical).
        "em_relabel_oof_dir": (str(ct["em_relabel_oof_dir"]) if ct.get("em_relabel_oof_dir") else None),
        "em_relabel_blend": float(ct.get("em_relabel_blend", 0.0)),
        "em_kinematic_alpha": float(ct.get("em_kinematic_alpha", 0.25)),
        "em_min_gap_frames": int(ct.get("em_min_gap_frames", 3)),
        # exp-089a 1D density head + exact CDF Wasserstein OT loss (default
        # OFF; absent keys keep legacy training/ONNX bit-identical, and the
        # density head is stripped from ONNX export when enabled).
        "use_density_head": bool(cm.get("use_density_head", ct.get("use_density_head", False))),
        "density_ot_weight": float(ct.get("density_ot_weight", cm.get("density_ot_weight", 0.0))),
        "density_count_weight": float(ct.get("density_count_weight", cm.get("density_count_weight", 0.5))),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Compact Reusable Jumpvex Clean 4-Ref Colab T4 Runner")
    p.add_argument("--exp-id", required=True, help="Experiment identifier, e.g. exp080a")
    p.add_argument("--config", type=pathlib.Path, default=REPO_ROOT / "training/configs/active_config.json")
    p.add_argument("--clean-master-dir", type=pathlib.Path, default=None, help="Directory with clean 4-Ref extra_train_master.*")
    p.add_argument("--base-extraclean-dir", type=pathlib.Path, default=None, help="Optional Gate-0 3618 ExtraClean base dir (exp-077a base)")
    p.add_argument("--additive-dirs", type=pathlib.Path, nargs="+", default=None, help="Optional 4-Ref Gold dirs appended with stem+YTID dedup")
    p.add_argument("--additive-weights", type=float, nargs="+", default=None, help="Optional per-dir sample weights matching --additive-dirs (default 1.0 each)")
    p.add_argument(
        "--rebuild-clean-from",
        type=pathlib.Path,
        nargs="+",
        default=None,
        help="Optional Drive directories to merge into --clean-master-dir before training (0%% legacy 3618, 0%% Silver).",
    )
    p.add_argument("--core-bin", type=pathlib.Path, default=REPO_ROOT / "training/dataset/features_v20_24ch.jvxbin")
    p.add_argument("--out-dir", type=pathlib.Path, required=True, help="Output directory on Drive for checkpoints/OOF/audit")
    p.add_argument("--folds", default="0,1", help="Comma-separated folds to run (e.g. 0,1 or 0,1,2,3,4)")
    p.add_argument("--champion-dir", type=pathlib.Path, default=None, help="Optional champion OOF dir for X-Ray v2 paired comparison")
    p.add_argument("--device", default="cuda", help="PyTorch device (default: cuda)")
    p.add_argument("--dry-run", action="store_true", help="Validate clean master, 4-Ref audit, zero leaks, and config without training")
    p.add_argument("--skip-xray", action="store_true", help="Skip Post-Train X-Ray v2")
    p.add_argument("--em-relabel-oof-dir", type=pathlib.Path, default=None,
                   help="exp-088a: dir of frozen oof_fold_*.npz for 1-iter EM/DP pseudo-peak relabeling (default OFF)")
    p.add_argument("--em-relabel-blend", type=float, default=None,
                   help="exp-088a blend in [0,1]: 0=original targets (default), 1=full DP pseudo-peaks")
    p.add_argument("--em-kinematic-alpha", type=float, default=None,
                   help="exp-088a kinematic prior weight in DP score (default 0.25)")
    p.add_argument("--em-min-gap-frames", type=int, default=None,
                   help="exp-088a minimum DP peak spacing in frames (default 3)")
    p.add_argument("--use-density-head", action=argparse.BooleanOptionalAction, default=None,
                   help="exp-089a auxiliary 1D density head (default OFF; stripped from ONNX export)")
    p.add_argument("--density-ot-weight", type=float, default=None,
                   help="exp-089a density OT loss weight (default 0.0 = OFF; requires --use-density-head)")
    p.add_argument("--density-count-weight", type=float, default=None,
                   help="exp-089a count-integral vs W1 balance inside density loss (default 0.5)")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    folds_to_run = [int(x.strip()) for x in args.folds.split(",") if x.strip()]
    if not folds_to_run:
        raise ValueError("No folds specified in --folds")

    raw_cfg = json.loads(args.config.read_text(encoding="utf-8"))
    hp = extract_hp_from_config(raw_cfg)
    # exp-088a CLI overrides config; all defaults keep relabeling OFF.
    if args.em_relabel_oof_dir is not None:
        hp["em_relabel_oof_dir"] = str(args.em_relabel_oof_dir)
    if args.em_relabel_blend is not None:
        hp["em_relabel_blend"] = float(args.em_relabel_blend)
    if args.em_kinematic_alpha is not None:
        hp["em_kinematic_alpha"] = float(args.em_kinematic_alpha)
    if args.em_min_gap_frames is not None:
        hp["em_min_gap_frames"] = int(args.em_min_gap_frames)
    if not 0.0 <= hp["em_relabel_blend"] <= 1.0:
        raise ValueError(f"em_relabel_blend must be in [0.0, 1.0], got {hp['em_relabel_blend']}")
    if not 0.0 <= hp["em_kinematic_alpha"] <= 1.0:
        raise ValueError(f"em_kinematic_alpha must be in [0.0, 1.0], got {hp['em_kinematic_alpha']}")
    if hp["em_min_gap_frames"] < 1:
        raise ValueError(f"em_min_gap_frames must be >= 1, got {hp['em_min_gap_frames']}")
    # exp-089a CLI overrides config; all defaults keep density loss OFF.
    if args.use_density_head is not None:
        hp["use_density_head"] = bool(args.use_density_head)
    if args.density_ot_weight is not None:
        hp["density_ot_weight"] = float(args.density_ot_weight)
    if args.density_count_weight is not None:
        hp["density_count_weight"] = float(args.density_count_weight)
    if not math.isfinite(hp["density_ot_weight"]) or hp["density_ot_weight"] < 0.0:
        raise ValueError(f"density_ot_weight must be finite and >= 0, got {hp['density_ot_weight']}")
    if not math.isfinite(hp["density_count_weight"]) or hp["density_count_weight"] < 0.0:
        raise ValueError(f"density_count_weight must be finite and >= 0, got {hp['density_count_weight']}")
    if hp["use_density_head"] and hp["density_ot_weight"] > 0.0:
        print(
            f"[exp-089a] density OT loss ON weight={hp['density_ot_weight']:.4f} "
            f"count_weight={hp['density_count_weight']:.4f} (density head stripped from ONNX)",
            flush=True,
        )
    elif hp["density_ot_weight"] > 0.0:
        print("[exp-089a] WARNING: density_ot_weight > 0 but use_density_head=False; "
              "density OT loss disabled", flush=True)
    if hp["em_relabel_blend"] > 0.0:
        print(
            f"[exp-088a] EM relabel ON blend={hp['em_relabel_blend']:.2f} "
            f"alpha={hp['em_kinematic_alpha']:.2f} gap={hp['em_min_gap_frames']} "
            f"oof_dir={hp['em_relabel_oof_dir']}",
            flush=True,
        )
    holdout_stems, holdout_ytids = load_holdout_guards(REPO_ROOT)

    if args.rebuild_clean_from:
        import colab_harvest_extra_v2_hn as base_h

        forbidden = base_h.load_forbidden_stems(REPO_ROOT / "training/dataset", existing_extra_manifest=None)
        merged_manifest = master_merger.merge_into_extra_train_master(
            args.rebuild_clean_from,
            args.clean_master_dir,
            forbidden_stems=forbidden,
            require_mandatory_referees=True,
            skip_legacy_3618=True,
        )
        print(
            f"[{time.time() - t0:5.1f}s] REBUILT CLEAN MASTER: total={merged_manifest['total_clips']} "
            f"(pos={merged_manifest['gold_positive_clips']}, neg={merged_manifest['gold_hard_negative_clips']}, "
            f"blocked_ref={merged_manifest['skipped_missing_referee']}, dup={merged_manifest['skipped_dup']})",
            flush=True,
        )
        if int(merged_manifest["total_clips"]) == 0:
            print("ERROR: Clean master build yielded 0 clips.", file=sys.stderr)
            return 1

    if args.dry_run:
        extra_items, extra_stats, man_path = load_clean_extra_items(
            args.clean_master_dir,
            holdout_stems,
            holdout_ytids,
            window_counter_fn=lambda r: max(1, int(round(len(r["ts"]) / 60.0))),
            source_label=args.clean_master_dir.name,
        )
        src_audit = da.audit_manifest_file(man_path, source_label=args.clean_master_dir.name, stats_override=extra_stats)
        pre_audit = da.build_pre_train_dataset_audit([], extra_items, source_audits=[src_audit])
        _atomic_write_json(args.out_dir / "pre_train_dataset_audit.json", pre_audit)
        print(da.format_pre_train_dataset_audit(pre_audit), flush=True)
        print(
            f"[DRY-RUN OK] exp_id={args.exp_id} folds={folds_to_run} arch={hp['studio_arch']} "
            f"extra_clean={len(extra_items)} (pos={extra_stats['added_pos']}, neg={extra_stats['added_neg']})",
            flush=True,
        )
        return 0 if len(extra_items) > 0 else 1

    import torch
    import calibrate_ai08 as cal
    import train_v20 as tv

    if not args.core_bin.is_file():
        raise FileNotFoundError(f"Core features binary not found: {args.core_bin}")

    ds_dir = REPO_ROOT / "training" / "dataset"
    all_core = tv.load_features_v18(args.core_bin)
    exclude_ijrc = bool(raw_cfg.get("data", {}).get("exclude_ijrc", True))
    core_records, _n_ijrc = tv.filter_ijrc_records(all_core, exclude_ijrc=exclude_ijrc)
    groups_map = tv.load_verified_groups_map(ds_dir / "verified_groups.csv")
    folds = tv.validate_training_sources(core_records, groups_map, ds_dir)
    neg_intervals = tv.load_negative_intervals_map(ds_dir / "intervals.csv")
    jgt_core_npz = ds_dir / "jgt_v12_full_30hz_distill.npz"
    core_jgt_map = tv.load_jgt_distill_npz(jgt_core_npz, ds_dir, tier1_boost=1.35) if jgt_core_npz.exists() else {}

    win_fn = lambda r: len(tv.make_windows([r], neg_intervals=None)[0])
    extra_items: list[tuple[Any, ...]] = []
    seen_stems: set[str] = set()
    seen_ytids: set[str] = set()
    source_audits: list[dict[str, Any]] = []
    base_stats: dict[str, Any] = {}
    extra_stats: dict[str, Any] = {"added_clips": 0, "added_pos": 0, "added_neg": 0, "sources": []}

    if args.base_extraclean_dir is not None:
        import extra_train_gate0_filter as g0

        g0_path = ds_dir / "extra_train_3618_gate0_quarantine.json"
        if not g0_path.is_file():
            raise FileNotFoundError(f"Missing Gate-0 quarantine registry: {g0_path}")
        g0_set = {_norm_stem(s) for s in g0.load_gate0_quarantine_stems(g0_path)}
        b_items, seen_stems, seen_ytids, base_stats = load_base_extraclean_items(
            args.base_extraclean_dir, g0_set, holdout_stems, holdout_ytids, window_counter_fn=win_fn, tv_mod=tv
        )
        extra_items.extend(b_items)
        extra_stats["sources"].append(base_stats)

    clean_entries: list[tuple[pathlib.Path, float]] = []
    if args.clean_master_dir is not None:
        clean_entries.append((args.clean_master_dir, 1.0))
    if args.additive_dirs:
        if args.additive_weights is not None:
            if len(args.additive_weights) != len(args.additive_dirs):
                raise ValueError(
                    f"--additive-weights count ({len(args.additive_weights)}) must match "
                    f"--additive-dirs count ({len(args.additive_dirs)})"
                )
            add_weights = [float(w) for w in args.additive_weights]
        else:
            add_weights = [1.0] * len(args.additive_dirs)
        for cdir, w in zip(args.additive_dirs, add_weights):
            clean_entries.append((cdir, w))
    elif args.additive_weights is not None:
        raise ValueError("--additive-weights requires --additive-dirs")

    for cdir, sw_dir in clean_entries:
        c_items, c_stats, man_path = load_clean_extra_items(
            cdir,
            holdout_stems,
            holdout_ytids,
            window_counter_fn=win_fn,
            source_label=cdir.name,
            seen_stems=seen_stems,
            seen_ytids=seen_ytids,
            sample_weight=sw_dir,
        )
        extra_items.extend(c_items)
        extra_stats["sources"].append(c_stats)
        source_audits.append(da.audit_manifest_file(man_path, source_label=cdir.name, stats_override=c_stats))

    extra_stats["added_clips"] = len(extra_items)
    extra_stats["added_pos"] = sum(1 for it in extra_items if int(it[0]["gt_jumps"]) > 0)
    extra_stats["added_neg"] = len(extra_items) - extra_stats["added_pos"]
    if not extra_items:
        print("ERROR: Extra dataset loaded 0 valid clips.", file=sys.stderr)
        return 1

    pre_audit = da.build_pre_train_dataset_audit(
        core_records, extra_items, base_stats=base_stats or None, source_audits=source_audits
    )
    _atomic_write_json(args.out_dir / "pre_train_dataset_audit.json", pre_audit)
    print("\n" + da.format_pre_train_dataset_audit(pre_audit), flush=True)

    ct = raw_cfg["training"]
    arm_out = args.out_dir / args.exp_id
    arm_out.mkdir(parents=True, exist_ok=True)
    tmp_root = pathlib.Path(f"/tmp/jvx_{args.exp_id}")
    tmp_root.mkdir(parents=True, exist_ok=True)

    arm_oof_logits: dict[str, np.ndarray] = {}
    arm_val_recs: list[dict[str, Any]] = []
    fold_val_recs: dict[int, list[dict[str, Any]]] = {}
    fold_reports: dict[str, dict[str, Any]] = {}

    for fold_idx in folds_to_run:
        tr_idx, va_idx = folds[fold_idx]
        tr_core = [core_records[i] for i in tr_idx]
        va_recs = [core_records[i] for i in va_idx]
        clean_va = [r for r in va_recs if not str(r["name"]).endswith("#mlkit")]
        fold_val_recs[fold_idx] = clean_va
        arm_val_recs.extend(clean_va)

        saved_oof = arm_out / f"oof_fold_{fold_idx}.npz"
        saved_sum = arm_out / f"fold_{fold_idx}_summary.json"
        if saved_oof.is_file() and saved_sum.is_file():
            print(f"[{time.time() - t0:5.1f}s] RESUME {args.exp_id} Fold {fold_idx} from Drive", flush=True)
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
            f"\n--- [{args.exp_id}] Fold {fold_idx} | Core={len(tr_core)} + CleanExtra={len(ex_recs_fold)} "
            f"| Val={len(va_recs)} | epochs={ct['oof_epochs']} ssl={ct['ssl_pretrain_epochs']} ---",
            flush=True,
        )
        _, fold_studio, _, _ = tv.train(
            tr_core + ex_recs_fold,
            epochs=int(ct["oof_epochs"]),
            seed=42 + fold_idx,
            device=args.device,
            val_records=va_recs,
            neg_intervals=neg_intervals,
            batch_size=int(ct["batch_size"]),
            studio_only=True,
            groups_map=groups_map,
            jgt_distill_map=jgt_fold,
            telemetry_dir=tmp_root,
            fold_index=fold_idx,
            win_tier_ids=[0] * core_n_wins + ex_tids_fold,
            win_tier_weights=[1.0] * core_n_wins + ex_ws_fold,
            **hp,
        )
        fold_studio = fold_studio.eval().cpu()

        local_ckpt = tmp_root / f"studio_fold{fold_idx}.pt"
        torch.save(
            {
                "arm": args.exp_id,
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

        local_oof = tmp_root / f"oof_fold_{fold_idx}.npz"
        np.savez_compressed(local_oof, **local_scores)
        _atomic_copy(local_oof, saved_oof)

        for fn in (f"fold_{fold_idx}_summary.json", f"oof_diag_fold_{fold_idx}.json"):
            fp = tmp_root / fn
            if fp.is_file():
                _atomic_copy(fp, arm_out / fn)
        fold_reports[f"fold_{fold_idx}"] = json.loads(saved_sum.read_text(encoding="utf-8")) if saved_sum.is_file() else {}
        print(f"[{time.time() - t0:5.1f}s] SAVED {args.exp_id} Fold {fold_idx} in {(time.time() - ft0) / 60:.2f} min", flush=True)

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

    summary_out = {
        "exp_id": args.exp_id,
        "folds": folds_to_run,
        "clean_master_dir": str(args.clean_master_dir) if args.clean_master_dir else None,
        "base_extraclean_dir": str(args.base_extraclean_dir) if args.base_extraclean_dir else None,
        "additive_dirs": [str(d) for d in (args.additive_dirs or [])],
        "extra_stats": extra_stats,
        "unconstrained_best": ub_best,
        "fp2_best": fp2_best,
        "fold_reports": fold_reports,
    }
    _atomic_write_json(arm_out / f"{args.exp_id}_summary.json", summary_out)
    print(f"[{time.time() - t0:5.1f}s] COMPLETE {args.exp_id}: ub={ub_best} fp2={fp2_best}", flush=True)

    if not args.skip_xray:
        import xray_oof as xr

        base_oof: dict[str, np.ndarray] | None = None
        base_prep = None
        base_label = "champion"
        if args.champion_dir and args.champion_dir.is_dir():
            base_label = args.champion_dir.name
            loaded_base: dict[str, np.ndarray] = {}
            for fi in folds_to_run:
                bf = args.champion_dir / f"oof_fold_{fi}.npz"
                if bf.is_file():
                    with np.load(bf, allow_pickle=False) as bz:
                        for k in bz.files:
                            loaded_base[k] = np.asarray(bz[k], dtype=np.float32)
            if loaded_base and all(str(r["name"]) in loaded_base for r in arm_val_recs):
                base_oof = loaded_base
                base_prep = cal.prepare_records(arm_val_recs, None, oof_logits=base_oof)
        cand_prep = cal.prepare_records(arm_val_recs, None, oof_logits=arm_oof_logits)
        xrep = xr.compute_post_train_xray_v2(
            cand_prep,
            neg_intervals,
            cal,
            baseline_prepared=base_prep,
            baseline_label=base_label,
            raw_oof_logits=arm_oof_logits,
            base_oof_logits=base_oof,
            dataset_dir=ds_dir,
        )
        _atomic_write_json(arm_out / "xray_v2_report.json", xrep)
        print("\n[ANDROID PARITY 0.0/0.0]\n" + xr.format_post_train_xray_v2(xrep), flush=True)
        xrep_leg = xr.compute_post_train_xray_v2(
            cand_prep,
            neg_intervals,
            cal,
            baseline_prepared=base_prep,
            baseline_label=base_label,
            raw_oof_logits=arm_oof_logits,
            base_oof_logits=base_oof,
            dataset_dir=ds_dir,
            min_kinematic_lift=0.012,
            min_hip_lift=0.008,
        )
        _atomic_write_json(arm_out / "xray_v2_legacy_012_008.json", xrep_leg)
        print("\n[LEGACY 0.012/0.008 REF]\n" + xr.format_post_train_xray_v2(xrep_leg), flush=True)
        if len(fold_val_recs) >= 2:
            ts_rep = xr.fit_cv_temperature_scaling(
                fold_val_recs,
                arm_oof_logits,
                neg_intervals,
                cal,
                baseline_prepared=base_prep,
            )
            _atomic_write_json(arm_out / "temp_scaling_report.json", ts_rep)
            for tk, tv_res in ts_rep["results"].items():
                print(
                    f"[CV-TEMP-SCALING] {args.exp_id} @{tv_res['threshold']:.2f}: "
                    f"cv={tv_res['cv_strict']:.2f}%/{tv_res['cv_vol']:.2f}%/{tv_res['cv_fp']}FP | "
                    f"T_global={tv_res['recommended_global_temperature']:.3f} "
                    f"T_med={tv_res['median_fold_temperature']:.3f} "
                    f"folds={tv_res['fold_selected_temperatures']}",
                    flush=True,
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
