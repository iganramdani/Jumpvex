#!/usr/bin/env python3
"""Isolated single-GPU Student (JVX9) arm runner for 1-Slot Dual-Arm Kaggle T4 x2 execution.

Runs one complete Student experiment arm (5-fold OOF -> refit-final -> merge_oof ->
calibrate_ai08 -> xray_oof -> export_and_verify -> export_studio_ensemble ->
optional eval_holdout -> flight_recorder) pinned to a single CUDA device
(CUDA_VISIBLE_DEVICES=<gpu_index>) with fully isolated models/output/log directories.

Designed so 1 Kaggle GPU T4 x2 slot executes:
- GPU 0: Arm A (Murni / clean control config)
- GPU 1: Arm B (Eksperimen / challenger config)
simultaneously with 0% idle GPU and zero shared mutable state.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys


def run_logged(cmd: list[str], env: dict[str, str], log_path: Path, cwd: Path) -> None:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("w", encoding="utf-8") as fh:
        proc = subprocess.run(cmd, env=env, cwd=str(cwd), stdout=fh, stderr=subprocess.STDOUT)
    if proc.returncode != 0:
        tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        print(f"[ARM ERROR] Command failed (rc={proc.returncode}): {' '.join(cmd)}", file=sys.stderr, flush=True)
        print("\n".join(tail), file=sys.stderr, flush=True)
        raise RuntimeError(f"Command failed (rc={proc.returncode}): {log_path.name}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run one isolated Student (JVX9) experiment arm on a dedicated GPU.")
    ap.add_argument("--arm", required=True, choices=("a", "b"), help="Arm identifier (a=Murni, b=Eksperimen).")
    ap.add_argument("--config", required=True, type=Path, help="Experiment config JSON path.")
    ap.add_argument("--gpu-index", required=True, type=int, help="Physical CUDA GPU index (0 or 1).")
    ap.add_argument("--features", default="training/dataset/features_v19_mixed.jvxbin", help="Features binary path.")
    ap.add_argument("--models-dir", required=True, type=Path, help="Isolated models output directory for this arm.")
    ap.add_argument("--out-root", required=True, type=Path, help="Isolated output root for this arm.")
    ap.add_argument("--log-dir", required=True, type=Path, help="Isolated subprocess log directory for this arm.")
    ap.add_argument("--jgt-distill-npz", default="", help="Optional JGT 30Hz distillation archive path.")
    ap.add_argument("--repo", default=".", help="Repository root directory.")
    args = ap.parse_args(argv)

    repo = Path(args.repo).resolve()
    cfg_path = (repo / args.config) if not args.config.is_absolute() else args.config
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    exp_id = str(cfg["experiment_id"])
    arm_tag = f"arm_{args.arm}"

    models_dir = (repo / args.models_dir) if not args.models_dir.is_absolute() else args.models_dir
    out_root = args.out_root / exp_id
    log_dir = args.log_dir
    models_dir.mkdir(parents=True, exist_ok=True)
    out_root.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["CUDA_VISIBLE_DEVICES"] = str(args.gpu_index)
    env["JUMPVEX_CONFIG_PATH"] = str(args.config)

    print(
        f"[{arm_tag.upper()}] Starting on GPU {args.gpu_index} | exp={exp_id} | "
        f"config={args.config} | models_dir={models_dir}",
        flush=True,
    )

    common_train = [
        sys.executable, "training/vm_pipeline/train_v20.py",
        "--config", str(args.config),
        "--features", str(args.features),
        "--out-dir", str(models_dir),
    ]
    if args.jgt_distill_npz:
        common_train.extend(["--jgt-distill-npz", args.jgt_distill_npz])

    # 1. Sequential 5-fold OOF on dedicated GPU (0% idle GPU across 2 arms)
    for fold in range(5):
        print(f"[{arm_tag.upper()}] GPU {args.gpu_index}: OOF fold {fold + 1}/5...", flush=True)
        run_logged(
            common_train + ["--mode", "oof-fold", "--fold-index", str(fold), "--studio-only"],
            env=env,
            log_path=log_dir / f"{arm_tag}_oof_fold_{fold}.log",
            cwd=repo,
        )

    # 2. Final refit (Studio + Live) on dedicated GPU
    print(f"[{arm_tag.upper()}] GPU {args.gpu_index}: refit-final (Studio + Live)...", flush=True)
    run_logged(
        common_train + ["--mode", "refit-final"],
        env=env,
        log_path=log_dir / f"{arm_tag}_refit_final.log",
        cwd=repo,
    )

    # 3. Merge OOF + AI-08 Calibration + X-Ray
    oof_npz = models_dir / "oof_studio_scores_v20.npz"
    studio_onnx = models_dir / "studio_temporal_v20.onnx"
    summary_json = models_dir / "ai08_grouped_cv_summary_v20.json"
    xray_out = out_root / f"xray_oof_{arm_tag}.json"

    run_logged(
        [
            sys.executable, "training/vm_pipeline/merge_oof.py",
            str(args.features), str(models_dir), str(oof_npz),
            "--config", str(args.config),
        ],
        env=env,
        log_path=log_dir / f"{arm_tag}_merge_oof.log",
        cwd=repo,
    )
    run_logged(
        [
            sys.executable, "training/vm_pipeline/calibrate_ai08.py",
            "--config", str(args.config),
            "--features", str(args.features),
            "--model", str(studio_onnx),
            "--oof-scores", str(oof_npz),
            "--output", str(summary_json),
        ],
        env=env,
        log_path=log_dir / f"{arm_tag}_calibrate_ai08.log",
        cwd=repo,
    )
    oof_diag_files = sorted(models_dir.glob("oof_diag_fold_*.json"))
    xray_cmd = [
        sys.executable, "training/vm_pipeline/xray_oof.py",
        "--oof-scores", str(oof_npz),
        "--summary-json", str(summary_json),
        "--manifest", "training/dataset/manifest_all.tsv",
        "--intervals", "training/dataset/intervals.csv",
        "--holdout-manifest", "training/dataset/manifest_holdout20.tsv",
        "--output", str(xray_out),
    ]
    if oof_diag_files:
        xray_cmd.extend(["--oof-diag", *[str(p) for p in oof_diag_files]])
    run_logged(
        xray_cmd,
        env=env,
        log_path=log_dir / f"{arm_tag}_xray_oof.log",
        cwd=repo,
    )

    # 4. Unconditional JVX9/ONNX parity + Fused 5-fold Studio ONNX ensemble
    run_logged(
        [
            sys.executable, "training/vm_pipeline/export_and_verify.py",
            "--version", "v20",
            "--models-dir", str(models_dir),
            "--golden", str(models_dir / "golden_vectors_v20.json"),
            "--check",
        ],
        env=env,
        log_path=log_dir / f"{arm_tag}_export_verify.log",
        cwd=repo,
    )
    fold_ckpts = [models_dir / f"studio_fold{i}.pt" for i in range(5)]
    if all(p.exists() for p in fold_ckpts):
        ens_out = models_dir / "studio_ensemble_v20.onnx"
        run_logged(
            [
                sys.executable, "training/vm_pipeline/export_studio_ensemble.py",
                "--checkpoints", *[str(p) for p in fold_ckpts],
                "--config", str(args.config),
                "--out", str(ens_out),
                "--mode", "logit_avg",
                "--max-mb", "2.5",
                "--max-diff", "1e-4",
            ],
            env=env,
            log_path=log_dir / f"{arm_tag}_ensemble.log",
            cwd=repo,
        )

    # 5. Hold-out release gate (strictly only if promoted)
    summary = json.loads(summary_json.read_text(encoding="utf-8"))
    promoted = summary.get("promoted")
    holdout_log = out_root / "holdout_eval.log"
    if not promoted:
        holdout_log.write_text(
            f"HOLD-OUT SKIPPED: No OOF candidate met promotion gate ({summary.get('promotion_status')})\n",
            encoding="utf-8",
        )
    else:
        p = promoted.get("parameters") or {}
        thresh = p.get("threshold", p.get("thresh"))
        if thresh is None:
            raise KeyError(f"Promoted parameters missing 'threshold'/'thresh' key: {sorted(p.keys())}")
        run_logged(
            [
                sys.executable, "training/vm_pipeline/eval_holdout.py",
                "--studio-onnx", str(studio_onnx),
                "--features-bin", "training/dataset/features_holdout20.jvxbin",
                "--session-consensus",
                "--thresh", str(thresh),
                "--min-kinematic-lift", str(p["min_kinematic_lift"]),
                "--min-hip-lift", str(p["min_hip_lift"]),
                "--min-distal-conf", str(p["min_distal_conf"]),
                "--min-wrist-activity", str(p.get("min_wrist_activity", 0.0)),
            ],
            env=env,
            log_path=holdout_log,
            cwd=repo,
        )

    # 6. Zero-Trust Flight Recorder (per-arm isolated digest)
    run_id = f"kaggle-dualarm-{args.arm}-" + datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    digest_out = out_root / f"run_digest_{arm_tag}.json"
    run_status = "COMPLETED" if summary.get("unconstrained_best") else "FAILED"
    fr_cmd = [
        sys.executable, "training/vm_pipeline/flight_recorder.py",
        "--run-id", run_id,
        "--status", run_status,
        "--config", str(args.config),
        "--summary-json", str(summary_json),
        "--model-onnx", str(studio_onnx),
        "--features-bin", str(args.features),
        "--notes", f"Kaggle 1-Slot Dual-Arm ({arm_tag}, GPU {args.gpu_index})",
        "--digest-out", str(digest_out),
        "--holdout-log", str(holdout_log),
        "--xray-json", str(xray_out),
        "--fold-telemetry-dir", str(models_dir),
    ]
    run_logged(fr_cmd, env=env, log_path=log_dir / f"{arm_tag}_flight_recorder.log", cwd=repo)

    # 7. Copy key artifacts into out_root + build consolidated arm log
    for fname in (
        "live_causal_v20.jvxmodel",
        "studio_temporal_v20.onnx",
        "studio_ensemble_v20.onnx",
        "golden_vectors_v20.json",
        "ai08_grouped_cv_summary_v20.json",
        "oof_studio_scores_v20.npz",
    ):
        src = models_dir / fname
        if src.exists():
            shutil.copy2(src, out_root / fname)
    for extra_pat in ("fold_*_summary.json", "fold_*_telemetry.jsonl", "oof_diag_fold_*.json"):
        for src in sorted(models_dir.glob(extra_pat)):
            shutil.copy2(src, out_root / src.name)

    full_log = out_root / f"kaggle_full_logs_{arm_tag}.txt"
    with full_log.open("w", encoding="utf-8") as out:
        out.write(f"=== EXPERIMENT ({arm_tag.upper()}, GPU {args.gpu_index}): {exp_id} ===\n")
        out.write("=== CONFIG JSON ===\n")
        out.write(cfg_path.read_text(encoding="utf-8").strip() + "\n\n")
        out.write("=== AI08 SUMMARY JSON ===\n")
        out.write(summary_json.read_text(encoding="utf-8").strip() + "\n\n")
        out.write("=== HOLDOUT RELEASE GATE LOG ===\n")
        out.write(holdout_log.read_text(encoding="utf-8", errors="replace").strip() + "\n\n")
        out.write("=== SUBPROCESS LOGS ===\n")
        for lf in sorted(log_dir.glob(f"{arm_tag}_*.log")):
            out.write(f"--- {lf.name} ---\n")
            out.write(lf.read_text(encoding="utf-8", errors="replace").strip() + "\n\n")

    ub_agg = (summary.get("unconstrained_best") or {}).get("aggregate") or {}
    print(
        f"[{arm_tag.upper()}] DONE on GPU {args.gpu_index} | exp={exp_id} | "
        f"StrictAcc={ub_agg.get('strict_acc')} | VolAcc={ub_agg.get('vol_acc')} | "
        f"NegFP={ub_agg.get('negative_fp')} | promo={summary.get('promotion_status')}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
