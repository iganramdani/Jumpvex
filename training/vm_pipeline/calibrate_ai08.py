#!/usr/bin/env python3
"""Calibrate the fixed Studio decoder on grouped training-video CV only.

The model is already trained; these folds isolate threshold evaluation, not model
training. Counts from the feature cache include pseudo labels for newer videos.
Reviewed negative intervals provide local false-peak labels, not full-video labels.
No hold-out manifest, ground truth, or feature cache is read by this module.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import find_peaks

from ai08_calibration import (build_grouped_kfold_splits,
                              load_negative_intervals_map,
                              load_verified_groups_map)
from eval_holdout import (aggregate_jump_scores, decode_offline_rust_ssot, decode_session_peaks,
                           elapsed_refractory_peaks, passes_peak_consensus_gate, run_studio_onnx_chunked,
                           select_decoder_peak_indices, split_session_ranges, standard_peak_candidates,
                           studio_session_ranges)
from train_v18 import REVIEWED_ZERO_JUMP_PATH, apply_reviewed_zero_jump_overrides, load_features_v18


DATASET = Path(__file__).resolve().parents[1] / "dataset"
MODEL = Path(__file__).resolve().parents[2] / "app/src/main/assets/models/studio_temporal_v18.onnx"
DEFAULT_OUTPUT = Path(__file__).resolve().with_name("ai08_grouped_cv_summary.json")


@dataclass(frozen=True)
class Candidate:
    threshold: float
    min_kinematic_lift: float
    min_hip_lift: float
    min_distal_conf: float
    min_wrist_activity: float = 0.0


@dataclass
class PreparedRecord:
    name: str
    gt_jumps: int
    is_ijrc: bool
    timestamps: Any
    features: Any
    sessions: list[tuple[int, int, Any]]  # start, end, per-frame model scores

    session_logits: list[tuple[int, int, Any]] = field(default_factory=list, repr=False)
    peak_cache: dict = field(default_factory=dict, repr=False)
    empty_interval_cache: dict = field(default_factory=dict, repr=False)


def candidate_grid(use_rust_ssot: bool = False) -> list[Candidate]:
    if use_rust_ssot:
        # [SSOT-06] Pure Freestyle zero-heuristic Rust SSoT sweeps only threshold & distal confidence.
        return [Candidate(thr, 0.0, 0.0, dc, 0.0) for thr, dc in itertools.product(
            (0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80, 0.85, 0.90),
            (0.0, 0.30, 0.40),
        )]
    baseline = [Candidate(*values) for values in itertools.product(
        (0.45, 0.50, 0.54, 0.60, 0.70, 0.80),
        (0.012, 0.020, 0.030),
        (0.008, 0.012, 0.020),
        (0.30, 0.40, 0.50),
        (0.0, 0.015, 0.030, 0.050),
    )]
    # Probe beyond the initial upper edge; keep thresholds below the degenerate
    # all-rejected value of 1.0 so a zero-FP winner still has detection capacity.
    stricter = [Candidate(*values) for values in itertools.product(
        (0.85, 0.90, 0.95, 0.98, 0.995),
        (0.030, 0.050),
        (0.012, 0.025),
        (0.40, 0.65),
        (0.0, 0.020, 0.040),
    )]
    return baseline + stricter


def prepare_records(records: list[dict[str, Any]], session: Any,
                    oof_logits: dict[str, Any] | None = None,
                    *, use_rust_ssot: bool = False) -> list[PreparedRecord]:
    """Run the fixed training model (or load true out-of-fold logits) once per session."""
    input_name = session.get_inputs()[0].name if session is not None else None
    prepared = []
    for rec in apply_reviewed_zero_jump_overrides(records):
        features = np.asarray(rec["feats"], dtype=np.float32)
        timestamps = rec["ts"]
        if features.ndim != 2 or features.shape[1] < 18 or len(features) != len(timestamps):
            raise ValueError(f"Invalid feature shape or timestamps: {rec['name']}")
        rec_name = str(rec["name"])
        full_oof = None
        if oof_logits is not None:
            if rec_name not in oof_logits:
                raise ValueError(f"Missing out-of-fold logits for training video: {rec_name}")
            full_oof = np.asarray(oof_logits[rec_name], dtype=np.float32)
            if full_oof.shape != (len(features), 19):
                raise ValueError(f"Unexpected OOF logit shape for {rec_name}: {full_oof.shape}")
        sessions = []
        session_logits = []
        for lo, hi in studio_session_ranges(timestamps, features=features):
            if hi - lo < 3:
                continue
            if full_oof is not None:
                logits = full_oof[lo:hi]
            elif use_rust_ssot:
                logits, _ = run_studio_onnx_chunked(session, input_name, features[lo:hi])
            else:
                logits = np.asarray(session.run(None, {input_name: features[None, lo:hi, :]})[0][0])
            if logits.shape != (hi - lo, 19):
                raise ValueError(f"Unexpected model output shape: {rec_name}: {logits.shape}")
            score = aggregate_jump_scores(logits, bool(rec.get("is_ijrc", 0)))
            sessions.append((lo, hi, score))
            session_logits.append((lo, hi, logits))
        prepared.append(PreparedRecord(rec_name, int(rec["gt_jumps"]),
                                       bool(rec.get("is_ijrc", 0)), timestamps, features, sessions,
                                       session_logits=session_logits))
    return prepared


def accepted_peaks(rec: PreparedRecord, candidate: Candidate,
                   *, use_rust_ssot: bool = False, rust_module: Any = None) -> list[int]:
    """Return accepted global frame indices using the shared hold-out/calibration decoder."""
    if use_rust_ssot and not rec.is_ijrc:
        if not rec.session_logits:
            raise ValueError(f"PreparedRecord {rec.name} missing session_logits for --rust-ssot decoding")
        accepted = []
        feats = np.asarray(rec.features, dtype=np.float32)
        for start, end, logits in rec.session_logits:
            distal_conf = feats[start:end, 16] if feats.ndim == 2 and feats.shape[1] > 16 else None
            local_peaks = decode_offline_rust_ssot(
                logits,
                rec.timestamps[start:end],
                threshold=float(candidate.threshold),
                min_distal_conf=float(candidate.min_distal_conf),
                distal_conf=distal_conf,
                rust_module=rust_module,
            )
            accepted.extend(start + int(idx) for idx in local_peaks)
        return accepted
    accepted = []
    for start, end, scores in rec.sessions:
        distance = 3 if rec.is_ijrc else 5
        key = (start, candidate.threshold)
        if key not in rec.peak_cache:
            rec.peak_cache[key] = (find_peaks(scores, height=candidate.threshold, distance=distance)[0]
                                   if rec.is_ijrc else standard_peak_candidates(scores, candidate.threshold))
        session_accepted, _ = decode_session_peaks(
            scores, rec.features, rec.timestamps, start, end,
            is_ijrc=rec.is_ijrc,
            threshold=candidate.threshold,
            min_kinematic_lift=candidate.min_kinematic_lift,
            min_hip_lift=candidate.min_hip_lift,
            min_distal_conf=candidate.min_distal_conf,
            min_wrist_activity=candidate.min_wrist_activity,
            session_consensus=True,
            candidate_peaks=rec.peak_cache[key],
            consensus_fn=passes_peak_consensus_gate,
        )
        accepted.extend(session_accepted)
    return accepted


def count_accuracies(total_gt: int, total_pred: int, total_abs_err: int) -> tuple[float, float]:
    if total_gt:
        strict = max(0.0, 100.0 * (1.0 - total_abs_err / total_gt))
        volume = max(0.0, 100.0 * (1.0 - abs(total_pred - total_gt) / total_gt))
    else:
        strict = 100.0 if total_abs_err == 0 else 0.0
        volume = 100.0 if total_pred == 0 else 0.0
    return strict, volume


def score_records(prepared: list[PreparedRecord], indices: list[int], candidate: Candidate,
                  negatives: dict[str, list[tuple[int, int]]],
                  active: dict[str, list[tuple[int, int]]] | None = None,
                  *, use_rust_ssot: bool = False, rust_module: Any = None) -> dict[str, Any]:
    """Score only the supplied validation indices, with half-open negative windows."""
    total_gt = total_pred = total_abs_err = negative_fp = 0
    negative_intervals = negative_intervals_without_frames = active_peaks = 0
    offenders = []
    video_errors = []
    for index in indices:
        rec = prepared[index]
        peaks = accepted_peaks(rec, candidate, use_rust_ssot=use_rust_ssot, rust_module=rust_module)
        prediction = len(peaks)
        err = abs(prediction - rec.gt_jumps)
        total_gt += rec.gt_jumps
        total_pred += prediction
        total_abs_err += err
        base = rec.name.removesuffix("#mlkit")
        if err > 0:
            video_errors.append(dict(filename=base, gt=rec.gt_jumps, pred=prediction, abs_err=err))
        windows = negatives.get(base, [])
        active_windows = active.get(base, ()) if active else ()
        negative_intervals += len(windows)
        for start, end in windows:
            interval = (start, end)
            if interval not in rec.empty_interval_cache:
                rec.empty_interval_cache[interval] = not any(start <= int(t) < end for t in rec.timestamps)
            negative_intervals_without_frames += rec.empty_interval_cache[interval]
        for start, end in windows:
            hits = sum(start <= int(rec.timestamps[p]) < end for p in peaks)
            if hits:
                offenders.append(dict(filename=base, start_ms=start, end_ms=end, false_peaks=hits))
        for peak in peaks:
            timestamp = int(rec.timestamps[peak])
            if active_windows and any(start <= timestamp < end for start, end in active_windows):
                active_peaks += 1
            if any(start <= timestamp < end for start, end in windows):
                negative_fp += 1  # One false peak even if malformed windows overlap.
    strict, volume = count_accuracies(total_gt, total_pred, total_abs_err)
    result = {"videos": len(indices), "total_gt": total_gt, "total_pred": total_pred,
            "total_abs_err": total_abs_err, "strict_acc": round(strict, 4),
            "vol_acc": round(volume, 4), "negative_intervals": negative_intervals,
            "negative_intervals_without_frames": negative_intervals_without_frames,
            "negative_fp": negative_fp, "offending_intervals": offenders,
            "video_errors": video_errors}
    if active is not None:
        result["reviewed_active_peaks"] = active_peaks
    return result


_POOL_STATE: tuple[Any, Any, Any, bool] | None = None


def _eval_candidate_worker(candidate: Candidate) -> list[dict[str, Any]]:
    assert _POOL_STATE is not None
    prepared, folds, negatives, use_rust_ssot = _POOL_STATE
    return [score_records(prepared, val, candidate, negatives, use_rust_ssot=use_rust_ssot) for _, val in folds]


def _evaluate_candidates(
    prepared: list[PreparedRecord],
    folds: list[tuple[list[int], list[int]]],
    candidates: list[Candidate],
    negatives: dict[str, list[tuple[int, int]]],
    *,
    use_rust_ssot: bool = False,
    rust_module: Any = None,
) -> list[list[dict[str, Any]]]:
    import concurrent.futures
    import os

    workers = min(os.cpu_count() or 1, 8)
    if workers > 1 and len(candidates) >= 16 and rust_module is None:
        global _POOL_STATE
        _POOL_STATE = (prepared, folds, negatives, use_rust_ssot)
        try:
            with concurrent.futures.ProcessPoolExecutor(max_workers=workers) as pool:
                return list(pool.map(_eval_candidate_worker, candidates, chunksize=max(1, len(candidates) // (workers * 4))))
        finally:
            _POOL_STATE = None
    return [
        [score_records(prepared, val, candidate, negatives, use_rust_ssot=use_rust_ssot, rust_module=rust_module)
         for _, val in folds]
        for candidate in candidates
    ]


def select_best(prepared: list[PreparedRecord], groups: dict[str, str],
                negatives: dict[str, list[tuple[int, int]]],
                candidates: list[Candidate] | None = None,
                *, use_rust_ssot: bool = False, rust_module: Any = None) -> dict[str, Any]:
    """Use five disjoint group folds; minimize reviewed FP, then maximize strict."""
    folds = build_grouped_kfold_splits([{"name": rec.name} for rec in prepared], groups, n_splits=5)
    candidates = candidate_grid(use_rust_ssot=use_rust_ssot) if candidates is None else candidates
    if not candidates:
        raise ValueError("No calibration candidates")
    for candidate in candidates:
        if (not all(math.isfinite(v) for v in candidate.__dict__.values())
                or not 0 <= candidate.threshold <= 1
                or min(candidate.min_kinematic_lift, candidate.min_hip_lift,
                       candidate.min_distal_conf, candidate.min_wrist_activity) < 0):
            raise ValueError(f"Invalid candidate: {candidate}")

    def group_of(index: int) -> str:
        name = prepared[index].name
        return groups.get(name) or groups[name.removesuffix("#mlkit")]

    fold_groups = []
    for train, val in folds:
        train_groups = {group_of(i) for i in train}
        val_groups = {group_of(i) for i in val}
        if (set(train) & set(val) or train_groups & val_groups
                or set(train) | set(val) != set(range(len(prepared)))):
            raise ValueError("Grouped fold leakage")
        fold_groups.append({"train_groups": len(train_groups), "val_groups": sorted(val_groups),
                            "train_videos": len(train), "val_videos": len(val)})

    min_strict_acc = 80.0
    max_promoted_neg_fp = 20
    max_promoted_threshold = 0.80
    best_key = best = None
    promoted_key = promoted = None
    unconstrained_key = unconstrained = None
    pareto = {}
    all_metrics = _evaluate_candidates(prepared, folds, candidates, negatives,
                                       use_rust_ssot=use_rust_ssot, rust_module=rust_module)
    for candidate, metrics in zip(candidates, all_metrics):
        gt = sum(m["total_gt"] for m in metrics)
        pred = sum(m["total_pred"] for m in metrics)
        abs_err = sum(m["total_abs_err"] for m in metrics)
        fp = sum(m["negative_fp"] for m in metrics)
        strict, volume = count_accuracies(gt, pred, abs_err)
        # Sort without rounding; stable numeric parameter order resolves exact ties.
        key = (fp, -strict, -volume, candidate.threshold,
               candidate.min_kinematic_lift, candidate.min_hip_lift,
               candidate.min_distal_conf, candidate.min_wrist_activity)
        empty_neg = sum(m["negative_intervals_without_frames"] for m in metrics)
        entry = {"parameters": candidate.__dict__,
                 "aggregate": {"videos": len(prepared), "total_gt": gt, "total_pred": pred,
                               "total_abs_err": abs_err, "strict_acc": round(strict, 4),
                               "vol_acc": round(volume, 4), "negative_fp": fp,
                               "negative_intervals": sum(m["negative_intervals"] for m in metrics),
                               "negative_intervals_without_frames": empty_neg},
                 "folds": [{**fold_groups[i], **metrics[i]} for i in range(5)]}
        u_key = (-strict, fp, -volume, candidate.threshold)
        if unconstrained_key is None or u_key < unconstrained_key:
            unconstrained_key = u_key
            u_errs = [row for metric in metrics for row in metric.get("video_errors", [])]
            u_offs = [row for metric in metrics for row in metric.get("offending_intervals", [])]
            unconstrained = {
                "parameters": candidate.__dict__,
                "aggregate": entry["aggregate"],
                "top_error_videos": sorted(u_errs, key=lambda r: -r["abs_err"])[:10],
                "top_offending_intervals": sorted(u_offs, key=lambda r: -r["false_peaks"])[:10],
            }
        for budget in (0, 1, 3, 5, 10, 15, 20):
            rank = (-strict, fp, *key[2:])
            if fp <= budget and (budget not in pareto or rank < pareto[budget][0]):
                offenders = [row for metric in metrics for row in metric.get("offending_intervals", [])]
                pareto[budget] = rank, {"parameters": candidate.__dict__, "aggregate": entry["aggregate"],
                                        "top_offending_intervals": sorted(offenders, key=lambda r: -r["false_peaks"])[:10]}
        if best_key is None or key < best_key:
            best_key = key
            best = entry
        if (empty_neg == 0 and fp <= max_promoted_neg_fp and strict >= min_strict_acc
                and candidate.threshold <= max_promoted_threshold
                and (promoted_key is None or key < promoted_key)):
            promoted_key = key
            promoted = entry
    return {"method": "grouped_5fold_fixed_model_session_consensus",
            "selection": "minimum reviewed-negative FP, maximum strict, maximum volume, ascending parameters",
            "unconstrained_best": unconstrained,
            "best_strict_by_fp_budget": {str(n): pareto[n][1] if n in pareto else None for n in (0, 1, 3, 5, 10, 15, 20)},
            "promotion_floor_strict_acc": min_strict_acc,
            "promotion_max_neg_fp": max_promoted_neg_fp,
            "promotion_max_threshold": max_promoted_threshold,
            "eligible_for_promotion": promoted is not None,
            "promotion_status": "promoted" if promoted is not None else "no_eligible_candidate",
            "promoted": promoted,
            "label_note": "Cached video counts include pseudo labels; reviewed negatives label only the listed intervals.",
            "candidate_count": len(candidates), "groups": len({group_of(i) for i in range(len(prepared))}),
            "best": best,
            "release_note": ("No eligible candidate met <= 20 FP, full negative-interval coverage, threshold <= 0.80, and >= 80.0% grouped-CV strict accuracy; "
                             "diagnostic best is not release-ready."
                             if promoted is None else
                             "Grouped CV does not establish hold-out release performance.")}


def filter_records_by_backbone(records: list[dict[str, Any]], backbone: str = "mediapipe") -> list[dict[str, Any]]:
    if backbone == "both":
        return list(records)
    if backbone == "mlkit":
        return [rec for rec in records if str(rec["name"]).endswith("#mlkit")]
    if backbone == "mediapipe":
        return [rec for rec in records if not str(rec["name"]).endswith("#mlkit")]
    raise ValueError(f"Unsupported backbone filter: {backbone}")


def resolve_exclude_ijrc(cli_flag: bool | None, config_path: Path | None) -> bool:
    if cli_flag is not None:
        return bool(cli_flag)
    if config_path is not None:
        raw_cfg = json.loads(config_path.read_text(encoding="utf-8"))
        return bool((raw_cfg.get("training") or {}).get("exclude_ijrc", False))
    return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features", type=Path, default=DATASET / "features_v18.jvxbin")
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--oof-scores", type=Path, default=None,
                        help="Optional .npz archive of true out-of-fold Studio logits per video name")
    parser.add_argument("--groups", type=Path, default=DATASET / "verified_groups.csv")
    parser.add_argument("--intervals", type=Path, default=DATASET / "intervals.csv")
    parser.add_argument("--backbone", choices=("mediapipe", "mlkit", "both"), default="mediapipe",
                        help="Filter calibration records by pose backbone (mediapipe, mlkit, or both)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--config", type=Path, default=None,
                        help="Optional experiment config JSON (reads training.exclude_ijrc if present)")
    parser.add_argument("--exclude-ijrc", action=argparse.BooleanOptionalAction, default=None,
                        help="Exclude IJRC sprint videos (is_ijrc==1) from grouped CV calibration")
    parser.add_argument("--rust-ssot", action="store_true", default=False,
                        help="Use chunked 900/60 ONNX + zero-heuristic Rust py_decode_offline_viterbi_dp SSoT")
    args = parser.parse_args(argv)
    inputs = (args.features, args.model, args.groups, args.intervals, REVIEWED_ZERO_JUMP_PATH)
    if args.output.resolve() in {path.resolve() for path in inputs}:
        parser.error("Output cannot overwrite an input")

    exclude_ijrc = resolve_exclude_ijrc(args.exclude_ijrc, args.config)

    # This whitelist is built only from training annotations; no hold-out path is opened.
    groups = load_verified_groups_map(args.groups)
    negatives = load_negative_intervals_map(args.intervals)
    if not groups or not negatives:
        raise ValueError("Missing verified groups or reviewed negative intervals")
    records = filter_records_by_backbone(load_features_v18(args.features), args.backbone)
    if exclude_ijrc:
        kept_records = [rec for rec in records if int(rec.get("is_ijrc") or 0) != 1]
        excluded_ijrc = len(records) - len(kept_records)
        records = kept_records
        kept_base_names = {str(rec["name"]).removesuffix("#mlkit") for rec in records}
        groups = {k: v for k, v in groups.items() if k.removesuffix("#mlkit") in kept_base_names}
        negatives = {k: v for k, v in negatives.items() if k.removesuffix("#mlkit") in kept_base_names}
        print(f"[ai08] Excluded {excluded_ijrc} IJRC videos (is_ijrc==1); evaluating {len(records)} Pure Freestyle videos",
              flush=True)
    names = [str(rec["name"]) for rec in records]
    base_names = {name.removesuffix("#mlkit") for name in names}
    expected_groups = {name.removesuffix("#mlkit") for name in groups}
    if len(names) != len(set(names)) or base_names != expected_groups:
        raise ValueError("Feature records must match verified training-video names exactly")
    if set(negatives) - base_names:
        raise ValueError("Reviewed negative interval missing from feature cache")

    if args.oof_scores is not None:
        with np.load(args.oof_scores) as npz:
            oof_logits = {k: npz[k] for k in npz.files}
        prepared = prepare_records(records, session=None, oof_logits=oof_logits, use_rust_ssot=bool(args.rust_ssot))
    else:
        import onnxruntime as ort
        session = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"])
        prepared = prepare_records(records, session, use_rust_ssot=bool(args.rust_ssot))
    summary = select_best(prepared, groups, negatives, use_rust_ssot=bool(args.rust_ssot))
    summary["decoder_backend"] = "rust_ssot" if args.rust_ssot else "python_legacy"
    eval_mode = "true_out_of_fold" if args.oof_scores is not None else "fixed_model"
    summary["uncovered_negative_intervals"] = [
        {"filename": rec.name, "start_ms": start, "end_ms": end}
        for rec in prepared for (start, end), empty in rec.empty_interval_cache.items() if empty
    ]
    summary["evaluation_mode"] = eval_mode
    summary["method"] = f"grouped_5fold_{eval_mode}_session_consensus"
    if eval_mode != "true_out_of_fold":
        summary["eligible_for_promotion"] = False
        summary["promotion_status"] = "diagnostic_fixed_model_only"
        summary["promoted"] = None
    summary["input_sha256"] = {name: hashlib.sha256(path.read_bytes()).hexdigest()
                               for name, path in zip(("features", "model", "groups", "intervals", "reviewed_zero_jump"), inputs)
                               if path.exists()}
    if args.oof_scores is not None:
        summary["input_sha256"]["oof_scores"] = hashlib.sha256(args.oof_scores.read_bytes()).hexdigest()
    args.output.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"GROUPED CV {summary['promotion_status']}: {summary['candidate_count']} candidates, "
          f"{summary['groups']} groups, {summary['best']['aggregate']}")
    print(f"Summary: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
