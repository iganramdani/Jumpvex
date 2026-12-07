"""Train five independent Studio models and score each on unseen training sources."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import onnxruntime as ort

from ai08_calibration import build_grouped_kfold_splits, load_negative_intervals_map, load_verified_groups_map
from calibrate_ai08 import DATASET, Candidate, count_accuracies, prepare_records, score_records
from train_v18 import load_features_v18, train_models


def score_fold(validation, model_path, negatives, active, training=None):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    session = ort.InferenceSession(str(model_path), opts, providers=["CPUExecutionProvider"])
    records = prepare_records(validation, session)
    indices = list(range(len(records)))
    fixed = Candidate(0.54, 0.020, 0.012, 0.40)
    result = score_records(records, indices, fixed, negatives, active)
    if training is None:
        return result

    fit = prepare_records(training, session)
    fit_indices = list(range(len(fit)))
    def rank(candidate):
        metrics = score_records(fit, fit_indices, candidate, negatives)
        return (metrics["negative_fp"], metrics["total_abs_err"],
                abs(metrics["total_pred"] - metrics["total_gt"]), candidate.threshold)

    thresholds = (0.45, 0.50, 0.54, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.995)
    selected = min((Candidate(t, fixed.min_kinematic_lift, fixed.min_hip_lift, fixed.min_distal_conf)
                    for t in thresholds), key=rank)
    result["train_selected_threshold"] = selected.threshold
    result["calibrated_validation"] = score_records(records, indices, selected, negatives, active)
    return result


def training_inputs():
    records = load_features_v18(DATASET / "features_v18.jvxbin")
    groups = load_verified_groups_map(DATASET / "verified_groups.csv")
    names = {r["name"] for r in records}
    if len(names) != len(records) or names != {n for n in groups if not n.endswith("#mlkit")}:
        raise ValueError("Expected exactly the verified base training videos")
    negatives = load_negative_intervals_map(DATASET / "intervals.csv")
    active = {}
    with (DATASET / "intervals.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["label"] == "active":
                active.setdefault(row["filename"], []).append((int(row["start_ms"]), int(row["end_ms"])))
    return records, build_grouped_kfold_splits(records, groups), negatives, active


def aggregate(folds):
    totals = {key: sum(f[key] for f in folds) for key in (
        "videos", "total_gt", "total_pred", "total_abs_err", "negative_fp",
        "negative_intervals", "negative_intervals_without_frames", "reviewed_active_peaks",
    )}
    strict, volume = count_accuracies(totals["total_gt"], totals["total_pred"], totals["total_abs_err"])
    totals["strict_acc"] = round(strict, 4)
    totals["vol_acc"] = round(volume, 4)
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--calibrate-threshold", action="store_true",
                        help="Also evaluate a threshold selected exclusively on each fold's fitting sources")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    records, splits, negatives, active = training_inputs()
    folds = []
    for train, val in splits:
        with TemporaryDirectory() as tmp:
            out = Path(tmp)
            # The historical mining model saw all source groups. Exclude its peaks.
            fit_records = [records[i] for i in train]
            train_models(fit_records, args.epochs, out, out / "golden.json",
                         target="studio", mixed_backbone=True, focal_gamma=1.5,
                         count_loss_weight=0.15, use_mined_peaks=False)
            folds.append(score_fold([records[i] for i in val], out / "studio_temporal_v18.onnx",
                                    negatives, active, fit_records if args.calibrate_threshold else None))
    result = {"epochs": args.epochs, "seed": 42,
              "folds": folds, "aggregate": aggregate(folds)}
    if args.calibrate_threshold:
        result["calibrated_aggregate"] = aggregate([f["calibrated_validation"] for f in folds])
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
