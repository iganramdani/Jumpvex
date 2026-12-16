"""Training-only cross-fit of a small peak verifier using reviewed windows.

Active-window peaks are weak positives. Report the count cost of rejecting peaks
on unseen source groups before considering deployment.
"""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import onnxruntime as ort
from scipy.optimize import minimize
from scipy.special import expit

from calibrate_ai08 import (DATASET, Candidate, accepted_peaks, build_grouped_kfold_splits,
                            load_features_v18, load_verified_groups_map, prepare_records)


def run(model):
    groups = load_verified_groups_map(DATASET / "verified_groups.csv")
    raw = load_features_v18(DATASET / "features_v18.jvxbin")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    prepared = prepare_records(raw, ort.InferenceSession(str(model), opts, providers=["CPUExecutionProvider"]))
    windows = {}
    with (DATASET / "intervals.csv").open() as stream:
        for row in csv.DictReader(stream):
            windows.setdefault(row["filename"], []).append((int(row["start_ms"]), int(row["end_ms"]), row["label"]))
    rows, labels, owners = [], [], []
    for i, rec in enumerate(prepared):
        peaks = set(accepted_peaks(rec, Candidate(.54, .020, .012, .40)))
        for start, end, scores in rec.sessions:
            for p in sorted(k for k in peaks if start <= k < end):
                w = rec.features[max(start, p-7):min(end, p+8)]
                rows.append([scores[p-start], *np.ptp(w[:, [0, 2, 3]], axis=0),
                             np.mean(w[:, 15]), np.max(w[:, 16]), np.max(w[:, 17])])
                ts = rec.timestamps[p]
                labels.append(next((int(label == "active") for a,b,label in windows.get(rec.name, [])
                                    if a <= ts < b), -1))
                owners.append(i)
    x, y, owner = np.asarray(rows), np.asarray(labels), np.asarray(owners)
    keep = np.zeros(len(y), dtype=bool)
    folds = []
    for tr, va in build_grouped_kfold_splits(raw, groups):
        train = np.isin(owner, tr) & (y >= 0)
        val = np.isin(owner, va)
        if not np.any(train):
            keep[val] = True
            folds.append(int(np.sum(val & keep & (y == 0))))
            continue
        target = y[train]
        class_counts = np.bincount(target, minlength=2)
        if class_counts[0] == 0 or class_counts[1] == 0:
            keep[val] = bool(class_counts[1] > 0)
            folds.append(int(np.sum(val & keep & (y == 0))))
            continue
        mean, std = x[train].mean(0), np.maximum(x[train].std(0), .001)
        z = np.column_stack([np.ones(len(y)), (x-mean)/std])
        # Balance the two interval classes in the training groups only.
        weights = .5 / class_counts[target]
        def objective(beta):
            logits = z[train] @ beta
            return np.dot(weights, np.logaddexp(0, logits)-target*logits) + .05*np.dot(beta[1:], beta[1:])
        beta = minimize(objective, np.zeros(z.shape[1]), method="BFGS").x
        keep[val] = expit(z[val] @ beta) >= .5
        folds.append(int(np.sum(val & keep & (y == 0))))
    gt = np.array([r.gt_jumps for r in prepared])
    def metrics(mask):
        counts = np.bincount(owner[mask], minlength=len(gt))
        return dict(strict=round(100*(1-np.abs(counts-gt).sum()/gt.sum()), 4),
                    volume=round(100*(1-abs(counts.sum()-gt.sum())/gt.sum()), 4),
                    negative_fp=int(np.sum(mask & (y == 0))), active_peaks=int(np.sum(mask & (y == 1))))
    neg_scores = x[y == 0, 0] if len(x) > 0 else np.array([], dtype=float)
    neg_quantiles = np.quantile(neg_scores, [0, .5, .9, 1]).tolist() if neg_scores.size > 0 else []
    return dict(baseline=metrics(np.ones(len(y), bool)), cross_fit=metrics(keep),
                fold_negative_fp=folds, negative_score_quantiles=neg_quantiles)


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
