import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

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
    def test_gap_and_low_confidence_reset_inference_sessions(self):
        features = np.zeros((42, 20), dtype=np.float32)
        features[:, 15] = .9
        features[10:25, 15] = .1
        ts = np.arange(42) * 33
        ts[30:] += 2000
        session = Mock()
        session.get_inputs.return_value = [Mock(name="features")]
        session.get_inputs.return_value[0].name = "features"
        session.run.side_effect = lambda _, feed: [np.zeros((1, feed["features"].shape[1], 19))]
        rec, = cv.prepare_records([{"name": "clip.mp4", "feats": features,
                                    "ts": ts, "gt_jumps": 0}], session)
        self.assertEqual([(lo, hi) for lo, hi, _ in rec.sessions], [(0, 10), (25, 30), (30, 42)])

    def test_consensus_rejects_standing_twirl_and_walk_up_peaks(self):
        candidate = cv.Candidate(.5, .02, .012, .4)
        for motion in ("standing_twirl", "walk_up"):
            rec = record(motion, .99, gt=0)
            if motion == "standing_twirl":
                rec.features[:, 0] = 0
                rec.features[:, 2:4] = 0
            else:
                rec.features[:, 0] = np.linspace(0, -.1, 9)
                rec.features[:, 2] = np.linspace(0, -.1, 9)
                rec.features[:, 3] = 0
            self.assertEqual(cv.accepted_peaks(rec, candidate), [], motion)

    def test_grouped_fit_trains_only_on_complement_and_excludes_external_miner(self):
        import json
        import fit_grouped_studio as fit

        records = [{"name": str(i)} for i in range(5)]
        splits = [([j for j in range(5) if j != i], [i]) for i in range(5)]
        fold_scores = {"videos": 1, "total_gt": 2, "total_pred": 1, "total_abs_err": 1,
                       "negative_fp": 0, "negative_intervals": 1,
                       "negative_intervals_without_frames": 0, "reviewed_active_peaks": 1}
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / "cv.json"
            with (patch.object(fit, "training_inputs", return_value=(records, splits, {}, {})),
                  patch.object(fit, "train_models") as train,
                  patch.object(fit, "score_fold", return_value=fold_scores) as score,
                  patch.object(sys, "argv", ["fit", "--epochs", "1", "--output", str(output)])):
                fit.main()
            for i in range(5):
                self.assertEqual(train.call_args_list[i].args[0], [r for r in records if r != records[i]])
                self.assertFalse(train.call_args_list[i].kwargs["use_mined_peaks"])
                self.assertEqual(score.call_args_list[i].args[0], [records[i]])
            self.assertEqual(json.loads(output.read_text())["aggregate"]["strict_acc"], 50.0)

    def test_fold_calibration_selects_threshold_using_only_fitting_sources(self):
        import fit_grouped_studio as fit

        training, validation = ["training"], ["validation"]
        val_thresholds = []

        def score(records, indices, candidate, negatives, active=None):
            if records is validation:
                val_thresholds.append(candidate.threshold)
                return {"negative_fp": 0}
            self.assertIs(records, training)
            return {"negative_fp": int(candidate.threshold < .7), "total_gt": 100,
                    "total_pred": 100, "total_abs_err": int(candidate.threshold * 100)}

        with (patch.object(fit.ort, "InferenceSession"),
              patch.object(fit, "prepare_records", side_effect=lambda rows, _: rows),
              patch.object(fit, "score_records", side_effect=score)):
            result = fit.score_fold(validation, "model", {}, {}, training)
        self.assertEqual(result["train_selected_threshold"], .7)
        self.assertEqual(val_thresholds, [.54, .7])

    def test_reviewed_zero_count_used_in_cv(self):
        rec = {"name": "VID_20261128_111930_145.mp4", "gt_jumps": 30,
               "feats": np.zeros((2, 20)), "ts": [0, 33]}
        session = Mock()
        session.get_inputs.return_value = [Mock()]
        prepared, = cv.prepare_records([rec], session)
        self.assertEqual(prepared.gt_jumps, 0)
        self.assertEqual(rec["gt_jumps"], 30)
        session.run.assert_not_called()

    def test_standard_refractory_uses_elapsed_time_after_gate(self):
        rec = record("test", .9)
        scores = np.array([0, .7, .7, 0, .95, 0, 0, .8, 0, 0])
        rec.timestamps = [0, 40, 80, 120, 160, 200, 240, 280, 320, 360]
        rec.features = np.vstack([rec.features, rec.features[-1:]])
        rec.sessions = [(0, 10, scores)]
        c = cv.Candidate(.5, .02, .012, .4)
        with patch.object(cv, "passes_peak_consensus_gate", return_value=True):
            self.assertEqual(cv.accepted_peaks(rec, c), [2, 7])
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
        self.assertEqual(first["promotion_floor_strict_acc"], 80.0)
        self.assertEqual(first["promotion_max_neg_fp"], 20)
        self.assertEqual(first["promotion_max_threshold"], 0.80)
        self.assertIn("20", first["best_strict_by_fp_budget"])
        self.assertIsNone(first["promoted"])  # 75.0% < 80.0%

    def test_promotion_gate_accepts_80_strict_and_up_to_5_fp(self):
        prepared = [record("negative.mp4", .60, gt=0), record("a.mp4", .8),
                    record("b.mp4", .8), record("c.mp4", .8), record("d.mp4", .8), record("e.mp4", .8)]
        groups = {rec.name: rec.name for rec in prepared}
        negatives = {"negative.mp4": [(132, 133)]}
        candidates = [cv.Candidate(.50, .02, .012, .4)]
        out = cv.select_best(prepared, groups, negatives, candidates)
        self.assertTrue(out["eligible_for_promotion"])
        self.assertEqual(out["promotion_status"], "promoted")
        self.assertEqual(out["promoted"]["aggregate"]["negative_fp"], 1)
        self.assertGreaterEqual(out["promoted"]["aggregate"]["strict_acc"], 80.0)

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
