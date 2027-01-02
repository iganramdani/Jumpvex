import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parents[1]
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


    def test_calibrate_and_xray_rust_ssot_route_to_viterbi_dp_and_chunked_onnx(self):
        from types import SimpleNamespace
        import xray_oof as xo

        grid = cv.candidate_grid(use_rust_ssot=True)
        self.assertTrue(len(grid) > 0)
        for cand in grid:
            self.assertEqual(cand.min_kinematic_lift, 0.0)
            self.assertEqual(cand.min_hip_lift, 0.0)
            self.assertEqual(cand.min_wrist_activity, 0.0)

        class FakeChunkSession:
            def __init__(self):
                self.chunk_lens = []
            def get_inputs(self):
                return [SimpleNamespace(name="x")]
            def run(self, _outputs, inputs):
                arr = inputs["x"]
                self.chunk_lens.append(int(arr.shape[1]))
                return [np.zeros((1, arr.shape[1], 19), dtype=np.float32)]

        feats = np.zeros((950, 20), dtype=np.float32)
        feats[:, 0] = np.arange(950, dtype=np.float32) * 0.02
        feats[:, 2] = np.arange(950, dtype=np.float32) * 0.02
        feats[:, 3] = np.arange(950, dtype=np.float32) * 0.02
        feats[:, 15] = 0.9
        feats[:, 16] = 0.85
        ts = [i * 33 for i in range(950)]
        sess = FakeChunkSession()
        prepped = cv.prepare_records(
            [{"name": "long_freestyle.mp4", "feats": feats, "ts": ts, "gt_jumps": 2, "is_ijrc": 0}],
            sess,
            use_rust_ssot=True,
        )
        # 950 frames MUST be split into 900-frame + trailing overlap chunk (SSOT-03/06)
        self.assertEqual(sess.chunk_lens, [900, 170])

        calls = []
        class FakeRust:
            def py_decode_offline_viterbi_dp(self, ts_i64, p_jump, p_active, p_trip,
                                             zeros_f32, dc_f32, flags_u8, thr, active_w,
                                             min_refr, kin_lift, hip_lift, min_dc, trip_thr, split_gap):
                calls.append((len(ts_i64), int(np.max(flags_u8)), float(kin_lift), float(hip_lift), float(thr)))
                return [10, 42]

        cand = cv.Candidate(0.65, 0.0, 0.0, 0.30, 0.0)
        peaks = cv.accepted_peaks(prepped[0], cand, use_rust_ssot=True, rust_module=FakeRust())
        self.assertEqual(peaks, [10, 42])
        self.assertEqual(calls, [(950, 0, 0.0, 0.0, 0.65)])

        rows = xo._eval_per_video_metrics(prepped, cand, {}, cv, use_rust_ssot=True, rust_module=FakeRust())
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["pred"], 2)

    def test_train_v20_pareto_validator_rust_ssot_delegates_to_rust(self):
        import torch
        import train_v20 as tv

        class FakeStudio:
            def forward_diagnostics(self, x):
                t = int(x.shape[1])
                return {
                    "final_logits": torch.zeros((1, t, 19), dtype=torch.float32),
                    "gate_prob": torch.full((1, 1), 0.95, dtype=torch.float32),
                    "gate_bias": torch.zeros((1, 1), dtype=torch.float32),
                }

        rust_calls = []
        class FakeRust:
            def py_decode_offline_viterbi_dp(self, ts_i64, *args):
                rust_calls.append(len(ts_i64))
                return [5, 15, 25]

        feats = np.zeros((40, 20), dtype=np.float32)
        feats[:, 0] = np.arange(40, dtype=np.float32) * 0.02
        feats[:, 2] = np.arange(40, dtype=np.float32) * 0.02
        feats[:, 3] = np.arange(40, dtype=np.float32) * 0.02
        feats[:, 15] = 0.9
        feats[:, 16] = 0.9
        recs = [{"name": "val_clip.mp4", "feats": feats, "ts": [i * 33 for i in range(40)], "gt_jumps": 3, "is_ijrc": 0}]
        out = tv._fr_eval_val_pareto_and_gate(
            FakeStudio(), recs, {}, torch.device("cpu"),
            thresholds=(0.65,), use_rust_ssot=True, rust_module=FakeRust(),
        )
        self.assertTrue(out["evaluated"])
        self.assertEqual(out["decoder_backend"], "rust_ssot")
        self.assertEqual(rust_calls, [40])
        self.assertEqual(out["thresholds"]["0.65"]["strict_acc"], 100.0)

    def test_jgt_referee2_delegates_scale_conf_and_topk_to_rust(self):
        import jgt_referee2_wrist_handle as r2

        called = {}
        class FakeRust:
            def py_compute_resolution_aware_eye_scale_confidence(self, torso_px, frame_h, min_dim, crop_px):
                called["scale"] = (torso_px, frame_h, min_dim, crop_px)
                return 0.777
            def py_top_k_mean_prob(self, vals, top_k_frac=0.35, min_k=2):
                called["topk"] = (len(vals), top_k_frac, min_k)
                return 0.888

        sc = r2.compute_scale_confidence(
            32.0, torso_px=120.0, frame_height_px=720.0, raw_bitmap_min_dim_px=720, rust_module=FakeRust()
        )
        self.assertAlmostEqual(sc, 0.777, places=5)
        self.assertEqual(called["scale"], (120.0, 720.0, 720, 32.0))

        class FakeBagSess:
            def run(self, _names, _inp):
                return [np.array([[0.1], [0.9], [0.8], [0.2]], dtype=np.float32)]

        crops = np.zeros((4, 96, 96, 3), dtype=np.uint8)
        tk, mp = r2._score_video_bag_onnx(FakeBagSess(), crops, topk_frac=0.35, topk_min=2, rust_module=FakeRust())
        self.assertAlmostEqual(tk, 0.888, places=5)
        self.assertAlmostEqual(mp, 0.5, places=5)
        self.assertEqual(called["topk"], (4, 0.35, 2))

if __name__ == "__main__":
    unittest.main()
