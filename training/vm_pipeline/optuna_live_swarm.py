#!/usr/bin/env python3
"""
Jumpvex AI Engine v18 — Smart & Fast 6-Core Optuna + Greedy Model Soups + SAM + Precomputed KD Swarm.

Capabilities:
1. Precomputes frozen Studio teacher probabilities once into RAM/disk (`studio_teacher_probs.pt`).
2. Profiles top-10 hardest videos for the current best Live model (`hard_videos_profile.txt`).
3. Runs Optuna TPE (multivariate Bayesian search) + SuccessiveHalvingPruner (mid-epoch pruning at ep 18/36/54)
   across 6 parallel 1-thread CPU workers sharing a SQLite WAL study.
4. Evaluates Greedy Model Soups (weight averaging best checkpoint + top recent candidates) after strong trials
   and promotes strictly better models atomically via `fcntl.flock`.
"""

import argparse
import fcntl
import json
import os
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import optuna
import torch

# Ensure sibling modules resolve cleanly
sys.path.insert(0, str(Path(__file__).resolve().parent))
import train_v18 as tv18


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def append_log(log_path: Path, msg: str) -> None:
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(f"[{utc_now()}] {msg}\n")


def _evaluate_live_bce_loss(
    model: torch.nn.Module,
    records: list[dict],
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
) -> float:
    """Evaluate comparable positive-weighted BCE loss for a Live model across records."""
    model.eval()
    pos_w = torch.ones(tv18.NUM_OUTPUTS, dtype=torch.float32)
    pos_w[0] = 3.0
    pos_w[1] = 2.5
    pos_w[2] = 2.5
    safe_std = np.maximum(norm_std, 1e-4)
    total_loss = 0.0
    count = 0
    with torch.no_grad():
        for r in records:
            x_norm = np.clip((r["feats"] - norm_mean) / safe_std, -8.0, 8.0)
            y_np = tv18.build_count_calibrated_targets(r)
            x_t = torch.tensor(x_norm, dtype=torch.float32).unsqueeze(0)
            y_t = torch.tensor(y_np, dtype=torch.float32).unsqueeze(0)
            logits = model(x_t)
            loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, y_t, pos_weight=pos_w)
            total_loss += float(loss.item())
            count += 1
    return total_loss / max(count, 1)


def precompute_teacher_and_profile(
    features_bin: Path,
    best_ckpts: Path,
    teacher_cache: Path,
    profile_out: Path,
) -> None:
    records = tv18.load_features_v18(features_bin)
    all_feats = np.concatenate([r["feats"] for r in records], axis=0)
    norm_mean = all_feats.mean(axis=0).astype(np.float32)
    norm_std = np.maximum(all_feats.std(axis=0), 1e-3).astype(np.float32)

    # 1. Precompute Studio teacher probabilities once for all sliding windows
    studio_pt = best_ckpts / "studio_onnx.pt"
    if studio_pt.exists():
        win_len, stride = 192, 96
        win_raw = []
        for r in records:
            x_raw = torch.tensor(r["feats"], dtype=torch.float32)
            t_len = x_raw.shape[0]
            for s in range(0, max(1, t_len - win_len + 1), stride):
                e = min(t_len, s + win_len)
                pad = win_len - (e - s)
                xr = torch.nn.functional.pad(x_raw[s:e], (0, 0, 0, pad)) if pad > 0 else x_raw[s:e]
                win_raw.append(xr)
        X_raw_all = torch.stack(win_raw, dim=0).contiguous()

        t_model = tv18.StudioBiGruTcn(norm_mean, norm_std, tv18.NUM_CHANNELS, tv18.NUM_OUTPUTS, hidden=48)
        t_model.load_state_dict(torch.load(studio_pt, map_location="cpu", weights_only=True))
        t_model.eval()
        with torch.no_grad():
            chunks = []
            for i in range(0, X_raw_all.shape[0], 128):
                chunks.append(torch.sigmoid(t_model(X_raw_all[i : i + 128])[:, :, :5]))
            teacher_probs = torch.cat(chunks, dim=0).contiguous()
        teacher_cache.parent.mkdir(parents=True, exist_ok=True)
        torch.save(teacher_probs, teacher_cache)
        print(f"Precomputed Studio teacher probs: {teacher_cache} shape={tuple(teacher_probs.shape)}", flush=True)

    # 2. Hard-Video Error Profiler on current best Live model
    live_pt = best_ckpts / "live_jvx8.pt"
    if live_pt.exists():
        l_model = tv18.LiveCausalMsTcn(tv18.NUM_CHANNELS, tv18.NUM_OUTPUTS, hidden=32, num_blocks=5)
        l_model.load_state_dict(torch.load(live_pt, map_location="cpu", weights_only=True))
        vol, strict, det, tot_gt, errs = tv18.evaluate_metrics(l_model, records, norm_mean, norm_std, is_live=True, thresh=0.48)
        ranked = sorted(zip(errs, records), key=lambda x: x[0], reverse=True)
        lines = [
            f"Hard-Video Error Profile ({utc_now()})",
            f"Current Live Best: Vol={vol:.2f}% ({det}/{tot_gt}), Strict={strict:.2f}%",
            "Top 10 Hardest Videos (highest relative error):",
        ]
        for rank, (err, rec) in enumerate(ranked[:10], 1):
            lines.append(f"  {rank:2d}. {rec['name']} | gt={rec['gt_jumps']} | ijrc={rec['is_ijrc']} | rel_err={err*100:.2f}%")
        profile_out.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print("\n".join(lines), flush=True)


def try_promote_or_soup(
    worker_id: int,
    trial_num: int,
    cand_pt: Path,
    cand_jvx: Path,
    cand_golden: Path,
    cand_metrics: dict,
    records: list[dict],
    norm_mean: np.ndarray,
    norm_std: np.ndarray,
    best_ckpts: Path,
    best_models: Path,
    soup_pool_dir: Path,
    lock_path: Path,
    log_path: Path,
) -> float:
    cand_score = float(cand_metrics["live_score"])
    cand_strict = float(cand_metrics["live_strict_acc"])
    cand_vol = float(cand_metrics["live_vol_acc"])
    cand_loss = float(cand_metrics["live_loss"])

    with open(lock_path, "w") as lf:
        fcntl.flock(lf, fcntl.LOCK_EX)
        try:
            best_metrics_path = best_models / "live_best_metrics.json"
            best_score = -999999.0
            if best_metrics_path.exists():
                try:
                    best_score = float(json.loads(best_metrics_path.read_text(encoding="utf-8"))["live_score"])
                except Exception as exc:
                    append_log(
                        log_path,
                        f"WARNING: Failed to read/parse {best_metrics_path} ({type(exc).__name__}: {exc}); "
                        f"skipping promotion for w{worker_id} trial#{trial_num} to avoid clobbering existing best metrics.",
                    )
                    return cand_score

            soup_pool_dir.mkdir(parents=True, exist_ok=True)
            promoted = False

            # 1. Direct promotion if single trial strictly beats best_score
            if cand_score > best_score:
                shutil.copy2(cand_pt, best_ckpts / "live_jvx8.pt")
                shutil.copy2(cand_jvx, best_models / "live_causal_v18.jvxmodel")
                shutil.copy2(cand_jvx, Path("app/src/main/assets/models/live_causal_v18.jvxmodel"))
                if cand_golden.exists():
                    shutil.copy2(cand_golden, best_models / "golden_vectors_v18.json")
                best_metrics_path.write_text(json.dumps(cand_metrics, indent=2), encoding="utf-8")
                best_score = cand_score
                promoted = True
                append_log(
                    log_path,
                    f"NEW BEST LIVE (Optuna w{worker_id} trial#{trial_num})! score={cand_score:.4f} (Strict={cand_strict:.2f}%, Vol={cand_vol:.2f}%) -> promoted!",
                )

            # 2. Save strong candidates into soup pool (within 1.0 of best_score) and test Greedy Model Soup
            if cand_score >= best_score - 1.2 and (best_ckpts / "live_jvx8.pt").exists():
                pool_item = soup_pool_dir / f"cand_t{trial_num}_{cand_score:.4f}.pt"
                shutil.copy2(cand_pt, pool_item)
                # Keep only top-4 pool checkpoints by score
                pool_files = sorted(
                    soup_pool_dir.glob("cand_*.pt"),
                    key=lambda p: float(p.stem.rsplit("_", 1)[-1]),
                    reverse=True,
                )
                for old_p in pool_files[4:]:
                    old_p.unlink(missing_ok=True)
                pool_files = pool_files[:4]

                if len(pool_files) >= 2:
                    base_sd = torch.load(best_ckpts / "live_jvx8.pt", map_location="cpu", weights_only=True)
                    cand_sd = torch.load(cand_pt, map_location="cpu", weights_only=True)
                    best_soup_sc = best_score
                    best_soup_sd = None
                    best_soup_tuple = None
                    model = tv18.LiveCausalMsTcn(tv18.NUM_CHANNELS, tv18.NUM_OUTPUTS, hidden=32, num_blocks=5)

                    # Test 2-way soups (alpha=0.70, 0.50) between current best and new strong candidate
                    for alpha in (0.70, 0.50):
                        soup_sd = {}
                        for k, v in base_sd.items():
                            if v.is_floating_point():
                                soup_sd[k] = v * alpha + cand_sd[k] * (1.0 - alpha)
                            else:
                                soup_sd[k] = v.clone()
                        model.load_state_dict(soup_sd)
                        sv, ss, sdet, sgt, _ = tv18.evaluate_metrics(model, records, norm_mean, norm_std, is_live=True, thresh=0.48)
                        soup_loss = _evaluate_live_bce_loss(model, records, norm_mean, norm_std)
                        ssc = 0.55 * ss + 0.45 * sv - 8.0 * soup_loss
                        if ssc > best_soup_sc:
                            best_soup_sc = ssc
                            best_soup_sd = soup_sd
                            best_soup_tuple = (sv, ss, sdet, sgt, alpha, soup_loss)

                    if best_soup_sd is not None and best_soup_tuple is not None:
                        sv, ss, sdet, sgt, alpha, soup_loss = best_soup_tuple
                        model.load_state_dict(best_soup_sd)
                        torch.save(best_soup_sd, best_ckpts / "live_jvx8.pt")
                        tv18.export_jvx8(model, norm_mean, norm_std, best_models / "live_causal_v18.jvxmodel")
                        shutil.copy2(best_models / "live_causal_v18.jvxmodel", Path("app/src/main/assets/models/live_causal_v18.jvxmodel"))
                        soup_metrics = dict(cand_metrics)
                        soup_metrics["live_vol_acc"] = round(sv, 4)
                        soup_metrics["live_strict_acc"] = round(ss, 4)
                        soup_metrics["live_det"] = sdet
                        soup_metrics["live_loss"] = round(soup_loss, 5)
                        soup_metrics["live_score"] = round(best_soup_sc, 4)
                        best_metrics_path.write_text(json.dumps(soup_metrics, indent=2), encoding="utf-8")
                        append_log(
                            log_path,
                            f"NEW BEST LIVE VIA GREEDY MODEL SOUP (alpha={alpha:.2f}, w{worker_id} trial#{trial_num})! score={best_soup_sc:.4f} (Strict={ss:.2f}%, Vol={sv:.2f}%) -> promoted!",
                        )
                        return best_soup_sc

            if not promoted:
                append_log(
                    log_path,
                    f"Optuna w{worker_id} trial#{trial_num} finished: score={cand_score:.4f} (Strict={cand_strict:.2f}%, Vol={cand_vol:.2f}%, best={best_score:.4f})",
                )
        finally:
            fcntl.flock(lf, fcntl.LOCK_UN)
    return cand_score


def run_worker(args: argparse.Namespace) -> None:
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    features_bin = Path(args.features_bin)
    best_ckpts = Path(args.best_ckpts)
    best_models = Path(args.best_models)
    work_dir = Path(args.work_dir) / f"w{args.worker_id}"
    soup_pool_dir = Path(args.work_dir) / "soup_pool"
    lock_path = Path(args.lock_file)
    log_path = Path(args.log_file)
    teacher_cache = Path(args.teacher_cache)

    records = tv18.load_features_v18(features_bin)
    all_feats = np.concatenate([r["feats"] for r in records], axis=0)
    norm_mean = all_feats.mean(axis=0).astype(np.float32)
    norm_std = np.maximum(all_feats.std(axis=0), 1e-3).astype(np.float32)

    storage = optuna.storages.RDBStorage(
        url=f"sqlite:///{args.db_path}",
        engine_kwargs={"connect_args": {"timeout": 30}},
    )
    sampler = optuna.samplers.TPESampler(multivariate=True, seed=1000 + args.worker_id * 37)
    pruner = optuna.pruners.SuccessiveHalvingPruner(min_resource=18, reduction_factor=2)
    study = optuna.create_study(
        study_name="jumpvex_live_v6",
        storage=storage,
        direction="maximize",
        sampler=sampler,
        pruner=pruner,
        load_if_exists=True,
    )

    def objective(trial: optuna.Trial) -> float:
        lr_scale = trial.suggest_float("lr_scale", 0.05, 0.85, log=True)
        kd_weight = trial.suggest_float("kd_weight", 0.15, 0.72)
        hem_boost = trial.suggest_float("hem_boost", 1.5, 4.8)
        focal_gamma = trial.suggest_float("focal_gamma", 0.0, 1.2)
        count_loss_weight = trial.suggest_float("count_loss_weight", 0.02, 0.18)
        ema_decay = trial.suggest_float("ema_decay", 0.990, 0.998)
        use_sam = trial.suggest_categorical("use_sam", [False, True])
        sam_rho = trial.suggest_float("sam_rho", 0.02, 0.06) if use_sam else 0.0
        augment = trial.suggest_categorical("augment", [False, True])
        weight_noise = trial.suggest_float("weight_noise", 0.0, 0.025)

        if work_dir.exists():
            shutil.rmtree(work_dir)
        (work_dir / "ckpts").mkdir(parents=True, exist_ok=True)
        (work_dir / "models").mkdir(parents=True, exist_ok=True)

        with open(lock_path, "w") as lf:
            fcntl.flock(lf, fcntl.LOCK_SH)
            try:
                if (best_ckpts / "live_jvx8.pt").exists():
                    shutil.copy2(best_ckpts / "live_jvx8.pt", work_dir / "ckpts" / "live_jvx8.pt")
                if (best_ckpts / "studio_onnx.pt").exists():
                    shutil.copy2(best_ckpts / "studio_onnx.pt", work_dir / "ckpts" / "studio_onnx.pt")
            finally:
                fcntl.flock(lf, fcntl.LOCK_UN)

        metrics = tv18.train_models(
            records=records,
            epochs=args.epochs,
            out_dir=work_dir / "models",
            golden_path=work_dir / "golden_vectors_v18.json",
            ckpt_dir=work_dir / "ckpts",
            seed=70000 + trial.number * 137 + args.worker_id * 19,
            lr_scale=lr_scale,
            target="live",
            batch_size=64,
            ema_decay=ema_decay,
            augment=augment,
            teacher_studio_pt=work_dir / "ckpts" / "studio_onnx.pt",
            hard_example_mining=True,
            focal_gamma=focal_gamma,
            count_loss_weight=count_loss_weight,
            hem_boost=hem_boost,
            weight_noise=weight_noise,
            kd_weight=kd_weight,
            use_sam=use_sam,
            sam_rho=sam_rho,
            teacher_probs_cache=teacher_cache,
            use_compile=args.compile,
            optuna_trial=trial,
        )

        return try_promote_or_soup(
            worker_id=args.worker_id,
            trial_num=trial.number,
            cand_pt=work_dir / "ckpts" / "live_jvx8.pt",
            cand_jvx=work_dir / "models" / "live_causal_v18.jvxmodel",
            cand_golden=work_dir / "golden_vectors_v18.json",
            cand_metrics=metrics,
            records=records,
            norm_mean=norm_mean,
            norm_std=norm_std,
            best_ckpts=best_ckpts,
            best_models=best_models,
            soup_pool_dir=soup_pool_dir,
            lock_path=lock_path,
            log_path=log_path,
        )

    while True:
        try:
            study.optimize(objective, n_trials=args.n_trials if args.n_trials > 0 else 100000, catch=(RuntimeError,))
            if args.n_trials > 0:
                break
        except KeyboardInterrupt:
            break
        except Exception as exc:
            append_log(log_path, f"Worker w{args.worker_id} recovered from error: {exc}")
            time.sleep(2)


def main() -> int:
    parser = argparse.ArgumentParser(description="Jumpvex Optuna + Model Soups + SAM Live Swarm")
    parser.add_argument("--mode", choices=["prepare", "worker"], required=True)
    parser.add_argument("--worker-id", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=72)
    parser.add_argument("--n-trials", type=int, default=0, help="0 = infinite loop")
    parser.add_argument("--features-bin", default="training/dataset/features_v18.jvxbin")
    parser.add_argument("--best-ckpts", default="/root/jumpvex_train/best_ckpts_115")
    parser.add_argument("--best-models", default="/root/jumpvex_train/best_models_115")
    parser.add_argument("--work-dir", default="/root/jumpvex_train/work_optuna_live")
    parser.add_argument("--teacher-cache", default="/root/jumpvex_train/best_ckpts_115/studio_teacher_probs.pt")
    parser.add_argument("--profile-out", default="/root/jumpvex_train/hard_videos_profile.txt")
    parser.add_argument("--db-path", default="/root/jumpvex_train/optuna_live.db")
    parser.add_argument("--lock-file", default="/root/jumpvex_train/promote.lock")
    parser.add_argument("--log-file", default="/root/jumpvex_train/optuna_live.log")
    parser.add_argument("--compile", action="store_true")
    args = parser.parse_args()

    if args.mode == "prepare":
        precompute_teacher_and_profile(
            Path(args.features_bin),
            Path(args.best_ckpts),
            Path(args.teacher_cache),
            Path(args.profile_out),
        )
    else:
        run_worker(args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
