"""Inspect training-only reviewed negative intervals under the fixed consensus decoder."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

import onnxruntime as ort

from calibrate_ai08 import Candidate, DATASET, accepted_peaks, filter_records_by_backbone, prepare_records
from train_v18 import load_features_v18


def inspect(prepared, intervals, candidate):
    names = {rec.name.removesuffix("#mlkit") for rec in prepared}
    missing = sorted(set(intervals) - names)
    if missing:
        raise ValueError(f"Reviewed negative videos missing from feature cache: {missing}")
    output = []
    for rec in prepared:
        peaks = accepted_peaks(rec, candidate)
        for start_ms, end_ms in intervals.get(rec.name.removesuffix('#mlkit'), ()):
            cached = sum(start_ms <= int(t) < end_ms for t in rec.timestamps)
            hits = []
            for peak in peaks:
                timestamp = int(rec.timestamps[peak])
                if not start_ms <= timestamp < end_ms:
                    continue
                session_start, session_end, scores = next(
                    (start, end, score) for start, end, score in rec.sessions if start <= peak < end
                )
                window = rec.features[max(session_start, peak - 7):min(session_end, peak + 8)]
                left = [float(row[2]) for row in window]
                right = [float(row[3]) for row in window]
                hip = [float(row[0]) for row in window]
                hits.append({
                    'timestamp_ms': timestamp,
                    'score': round(float(scores[peak - session_start]), 6),
                    'hip_range': round(max(hip) - min(hip), 6),
                    'left_ankle_range': round(max(left) - min(left), 6),
                    'right_ankle_range': round(max(right) - min(right), 6),
                    'mean_distal_conf': round(sum(float(row[15]) for row in window) / len(window), 6),
                    'audio_support_frames': sum(float(row[16]) >= .60 and float(row[17]) >= 1.50 for row in window),
                    'audio_clipped_frames': sum(float(row[16]) >= 2.0 and float(row[17]) >= 6.0 for row in window),
                    'frames_from_session_edge': min(peak - session_start, session_end - peak - 1),
                })
            output.append({'video': rec.name, 'start_ms': start_ms, 'end_ms': end_ms,
                           'cached_frames': cached, 'false_peaks': hits})
    return sorted(output, key=lambda row: (row['video'], row['start_ms']))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--features', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--intervals', type=Path, default=DATASET / 'intervals.csv')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--threshold', type=float, default=.50)
    parser.add_argument('--backbone', choices=('mediapipe', 'mlkit', 'both'), default='mediapipe')
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or not 0 <= args.threshold <= 1:
        parser.error('threshold must be finite and between 0 and 1')
    intervals = {}
    active = {}
    with args.intervals.open(newline='') as stream:
        for row in csv.DictReader(stream):
            if row['label'] == 'negative':
                intervals.setdefault(row['filename'], []).append((int(row['start_ms']), int(row['end_ms'])))
            elif row['label'] == 'active':
                active.setdefault(row['filename'], []).append((int(row['start_ms']), int(row['end_ms'])))
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    session = ort.InferenceSession(str(args.model), options, providers=['CPUExecutionProvider'])
    records = prepare_records(filter_records_by_backbone(load_features_v18(args.features), args.backbone), session)
    details = inspect(records, intervals, Candidate(args.threshold, .020, .012, .40))
    active_total = active_clipped = 0
    candidate = Candidate(args.threshold, .020, .012, .40)
    for rec in records:
        for peak in accepted_peaks(rec, candidate):
            timestamp = int(rec.timestamps[peak])
            if any(start <= timestamp < end for start, end in active.get(rec.name.removesuffix('#mlkit'), ())):
                active_total += 1
                session_start, session_end, _ = next(
                    (start, end, scores) for start, end, scores in rec.sessions if start <= peak < end
                )
                window = rec.features[max(session_start, peak - 7):min(session_end, peak + 8)]
                active_clipped += any(float(row[16]) >= 2.0 and float(row[17]) >= 6.0 for row in window)
    negative_hits = [peak for row in details for peak in row['false_peaks']]
    result = {'input_sha256': {key: hashlib.sha256(path.read_bytes()).hexdigest()
                               for key, path in (('features', args.features), ('model', args.model),
                                                 ('intervals', args.intervals))},
              'threshold': args.threshold, 'reviewed_intervals': len(details),
              'intervals_without_cached_frames': sum(row['cached_frames'] == 0 for row in details),
              'false_peaks': len(negative_hits),
              'negative_peaks_with_clipped_audio': sum(peak['audio_clipped_frames'] > 0 for peak in negative_hits),
              'negative_peaks_within_seven_session_frames': sum(peak['frames_from_session_edge'] <= 7 for peak in negative_hits),
              'reviewed_active_peaks': active_total,
              'reviewed_active_peaks_with_clipped_audio': active_clipped,
              'intervals_with_false_peaks': [row for row in details if row['false_peaks']]}
    args.output.write_text(json.dumps(result, indent=2) + '\n')


if __name__ == '__main__':
    main()
