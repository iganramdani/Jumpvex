#!/usr/bin/env python3
"""Mine Studio raw-score peaks inside reviewed training-only negative intervals."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import find_peaks

from eval_holdout import passes_kinematic_jump_gate, split_session_ranges
from extract_poses import read_verified_groups
from train_v18 import load_features_v18
from validate_annotations import read_intervals, validate


def mine_record(rec, scores, intervals, threshold=.54, distance=5):
    ts = np.asarray(rec['ts'])
    scores = np.asarray(scores)
    if scores.ndim != 1 or len(scores) != len(ts) or not np.isfinite(scores).all():
        raise ValueError('Scores must be finite and aligned to timestamps')
    if not np.isfinite(threshold) or not 0 <= threshold <= 1 or distance < 1:
        raise ValueError('Invalid mining threshold or peak distance')
    peaks = []
    for lo, hi in split_session_ranges(ts):
        indexes, _ = find_peaks(scores[lo:hi], height=threshold, distance=distance)
        for p in indexes + lo:
            t = int(ts[p])
            for interval in intervals:
                if interval['label'] == 'negative' and interval['start_ms'] <= t < interval['end_ms']:
                    peaks.append({'frame_index': int(p), 'timestamp_ms': t, 'score': float(scores[p]),
                                  'interval_start_ms': interval['start_ms'],
                                  'interval_end_ms': interval['end_ms']})
                    break
    return peaks


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_feature_names(names, durations, reserved):
    if len(names) != len(set(names)):
        raise ValueError('Duplicate feature records')
    for name in names:
        canonical = name.removesuffix('#mlkit')
        if canonical in reserved or canonical not in durations:
            raise ValueError(f'Non-training or reserved feature record: {name}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-dir', type=Path, default=Path('training/dataset'))
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--groups', type=Path, required=True)
    parser.add_argument('--intervals', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=.54)
    args = parser.parse_args()
    if args.output.resolve() in {x.resolve() for x in (args.features, args.model, args.groups, args.intervals)}:
        parser.error('Output cannot overwrite an input')
    summary = validate(args.dataset_dir, args.groups, args.intervals)
    reserved = {line.split('\t')[1] for line in (args.dataset_dir / 'manifest_holdout20.tsv').read_text().splitlines() if line.strip()}
    durations = {c[1]: float(c[6]) * 1000 for c in (line.split('\t') for line in (args.dataset_dir / 'manifest_all.tsv').read_text().splitlines() if line.strip())}
    with args.groups.open(newline='') as f:
        groups = read_verified_groups(f, reserved)
    with args.intervals.open(newline='') as f:
        intervals = read_intervals(f, durations, groups)
    by_name = defaultdict(list)
    for row in intervals:
        if row['label'] == 'negative':
            by_name[row['filename']].append(row)
    records = load_features_v18(args.features)
    names = [r['name'] for r in records]
    validate_feature_names(names, durations, reserved)
    import onnxruntime as ort
    sess = ort.InferenceSession(str(args.model), providers=['CPUExecutionProvider'])
    in_name = sess.get_inputs()[0].name
    results = []
    coverage = []
    for rec in records:
        canonical = rec['name'].removesuffix('#mlkit')
        if canonical not in by_name:
            continue
        x = np.asarray(rec['feats'], dtype=np.float32)
        ts = np.asarray(rec['ts'])
        if len(x) != len(ts) or not np.isfinite(x).all():
            raise ValueError(f'Invalid features: {rec["name"]}')
        scores = np.zeros(len(x), dtype=np.float32)
        for lo, hi in split_session_ranges(ts):
            if hi - lo < 3:
                continue
            logits = sess.run(None, {in_name: x[None, lo:hi, :]})[0][0]
            probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -16, 16)))
            scores[lo:hi] = (np.maximum(probs[:, 1], probs[:, 2]) * (.30 + .70 * probs[:, 3])
                             if rec['is_ijrc'] else probs[:, 0] * (.35 + .65 * probs[:, 3]))
        for row in by_name[canonical]:
            coverage.append({'filename': rec['name'], 'interval_start_ms': row['start_ms'],
                             'interval_end_ms': row['end_ms'],
                             'cached_frames': int(np.count_nonzero((ts >= row['start_ms']) & (ts < row['end_ms'])))})
        found = mine_record(rec, scores, by_name[canonical], args.threshold, 3 if rec['is_ijrc'] else 5)
        for item in found:
            index = item['frame_index']
            lo, hi = next((a, b) for a, b in split_session_ranges(ts) if a <= index < b)
            window = x[max(lo, index - 7):min(hi, index + 8)]
            results.append({'filename': rec['name'], 'source_group': groups[canonical],
                            'baseline_gate_pass': bool(passes_kinematic_jump_gate(window)), **item})
    missing = sorted(set(by_name) - {n.removesuffix('#mlkit') for n in names})
    if missing:
        raise ValueError(f'Reviewed negative videos missing from feature cache: {missing}')
    report = {'method': 'raw_score_peaks_in_reviewed_negatives', 'threshold': args.threshold,
              'note': 'Candidates are raw model peaks, not gated false jumps or verified training labels.',
              'sha256': {k: sha256(p) for k, p in [('features', args.features), ('model', args.model),
                          ('groups', args.groups), ('intervals', args.intervals)]},
              'annotation_summary': summary, 'coverage': coverage, 'candidates': results}
    args.output.write_text(json.dumps(report, indent=2) + '\n')
    print(f'MINING PASS: {len(results)} raw peaks; {len(coverage)} reviewed negative intervals; '
          f'{sum(c["cached_frames"] == 0 for c in coverage)} intervals have no cached frames')


if __name__ == '__main__':
    main()
