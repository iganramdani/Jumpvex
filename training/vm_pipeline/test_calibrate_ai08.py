import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

import calibrate_ai08 as cv


def record(name, score, gt=1):
    hip = [0, -.02, -.05, -.08, -.09, -.07, -.04, -.01, 0]
    ankle = [0, -.03, -.07, -.11, -.12, -.09, -.05, -.01, 0]
    rows = np.zeros((9, 20), dtype=np.float32)
    rows[:, 0] = hip
    rows[:, 2] = ankle
    rows[:, 3] = ankle
    rows[:, 15] = .9
    scores = np.array([.1, .2, .3, .4, score, .4, .3, .2, .1])
    return cv.PreparedRecord(name, gt, False, np.arange(9) * 33, rows, [(0, 9, scores)])


class TestGroupedCalibration(unittest.TestCase):
    def test_standard_refractory_uses_elapsed_time_after_gate(self):
        rec = record("test", .9)
        scores = np.array([0, .7, .7, 0, .95, 0, .8, 0, 0])
        rec.timestamps = [0, 20, 40, 70, 150, 180, 205, 230, 270]
        rec.sessions = [(0, 9, scores)]
        c = cv.Candidate(.5, .02, .012, .4)
        with patch.object(cv, "passes_peak_consensus_gate", return_value=True):
            self.assertEqual(cv.accepted_peaks(rec, c), [2, 6])
        with patch.object(cv, "passes_peak_consensus_gate", side_effect=lambda _, score, **kw: score > .9):
            self.assertEqual(cv.accepted_peaks(rec, c), [4])

    def test_each_video_scores_once_in_disjoint_group_validation(self):
        prepared = [record("a.mp4", .8), record("a-copy.mp4", .8),
                    record("b.mp4", .8), record("c.mp4", .8),
                    record("d.mp4", .8), record("e.mp4", .8)]
        groups = {"a.mp4": "same", "a-copy.mp4": "same", "b.mp4": "b",
                  "c.mp4": "c", "d.mp4": "d", "e.mp4": "e"}
        candidate = cv.Candidate(.5, .02, .012, .4)
        with patch.object(cv, "accepted_peaks", wraps=cv.accepted_peaks) as spy:
            result = cv.select_best(prepared, groups, {}, [candidate])
        self.assertEqual(spy.call_count, 6)
        folds = result["best"]["folds"]
        self.assertEqual(sum(f["val_videos"] for f in folds), 6)
        self.assertEqual(sum(f["total_gt"] for f in folds), 6)
        self.assertEqual(result["best"]["aggregate"]["strict_acc"], 100.0)
        self.assertEqual(sum("same" in f["val_groups"] for f in folds), 1)
        self.assertEqual(len(set(sum((f["val_groups"] for f in folds), []))), 5)
        self.assertTrue(all(f["train_groups"] == 4 for f in folds))

    def test_negative_fp_counts_peak_timestamp_in_half_open_interval(self):
        prepared = [record("negative.mp4", .8, gt=0)]
        candidate = cv.Candidate(.5, .02, .012, .4)
        outside = cv.score_records(prepared, [0], candidate, {"negative.mp4": [(100, 132)]})
        inside = cv.score_records(prepared, [0], candidate, {"negative.mp4": [(132, 133)]})
        duplicated = cv.score_records(prepared, [0], candidate,
                                      {"negative.mp4": [(132, 133), (130, 140)]})
        self.assertEqual(outside["negative_fp"], 0)
        self.assertEqual(outside["negative_intervals_without_frames"], 1)
        self.assertEqual(inside["negative_fp"], 1)
        self.assertEqual(inside["negative_intervals_without_frames"], 0)
        self.assertEqual(duplicated["negative_fp"], 1)
        self.assertEqual(inside["negative_intervals"], 1)
        self.assertEqual(inside["strict_acc"], 0.0)

    def test_zero_fp_priority_then_strict_then_stable_parameter_tie(self):
        prepared = [record("negative.mp4", .60, gt=0), record("a.mp4", .8),
                    record("b.mp4", .55), record("c.mp4", .8), record("d.mp4", .8)]
        groups = {rec.name: rec.name for rec in prepared}
        negatives = {"negative.mp4": [(132, 133)]}
        candidates = [cv.Candidate(t, .02, .012, .4) for t in (.90, .70, .50, .65)]
        first = cv.select_best(prepared, groups, negatives, candidates)
        reverse = cv.select_best(prepared, groups, negatives, list(reversed(candidates)))
        self.assertEqual(first, reverse)
        self.assertEqual(first["best"]["parameters"]["threshold"], .65)
        self.assertEqual(first["best"]["aggregate"]["negative_fp"], 0)
        self.assertEqual(first["best"]["aggregate"]["strict_acc"], 75.0)
        self.assertEqual(first["best"]["aggregate"]["vol_acc"], 75.0)

    def test_session_inference_follows_training_only_session_ranges(self):
        class FakeSession:
            def __init__(self):
                self.lengths = []

            def get_inputs(self):
                return [type("Input", (), {"name": "features"})()]

            def run(self, _, feed):
                length = feed["features"].shape[1]
                self.lengths.append(length)
                return [np.zeros((1, length, 19), dtype=np.float32)]

        features = np.zeros((8, 20), dtype=np.float32)
        features[:, 15] = .9
        features[:, 0] = np.arange(8) * .02
        features[:, 2] = np.arange(8) * .02
        features[:, 3] = np.arange(8) * .02
        ts = [0, 33, 66, 99, 2000, 2033, 2066, 2099]
        fake = FakeSession()
        result = cv.prepare_records([{"name": "train.mp4", "feats": features,
                                      "ts": ts, "gt_jumps": 0, "is_ijrc": 0}], fake)
        self.assertEqual(fake.lengths, [4, 4])
        self.assertEqual([(a, b) for a, b, _ in result[0].sessions], [(0, 4), (4, 8)])

    def test_main_rejects_unverified_feature_before_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            groups = root / "groups.csv"
            groups.write_text("filename,athlete_group\ntrain.mp4,train-group\n")
            intervals = root / "intervals.csv"
            intervals.write_text("filename,start_ms,end_ms,label,reviewer\n"
                                 "train.mp4,0,10,negative,human\n")
            with patch.object(cv, "load_features_v18", return_value=[{"name": "unverified.mp4"}]):
                with self.assertRaisesRegex(ValueError, "verified training-video names"):
                    cv.main(["--features", str(root / "features.jvxbin"), "--model", str(root / "model.onnx"),
                             "--groups", str(groups), "--intervals", str(intervals),
                             "--output", str(root / "result.json")])
            self.assertFalse((root / "result.json").exists())


if __name__ == "__main__":
    unittest.main()
