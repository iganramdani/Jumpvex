import sys
import unittest
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))


class TestAi04StrictHoldoutGate(unittest.TestCase):
    def test_session_ranges_split_timestamp_gaps_and_keep_boundaries(self) -> None:
        import eval_holdout

        timestamps = [0, 33, 66, 99, 2_000, 2_033, 2_066, 7_500]
        self.assertEqual(
            eval_holdout.split_session_ranges(timestamps, max_gap_ms=500),
            [(0, 4), (4, 7), (7, 8)],
        )

    def test_consensus_gate_rejects_single_ankle_noise_without_audio_support(self) -> None:
        import eval_holdout

        win = []
        for i in range(9):
            row = [0.0] * 20
            row[0] = [0.0, -0.02, -0.05, -0.08, -0.09, -0.07, -0.04, -0.01, 0.0][i]
            row[2] = [0.0, -0.03, -0.07, -0.11, -0.12, -0.09, -0.05, -0.01, 0.0][i]
            row[3] = 0.0
            row[15] = 0.90
            row[16] = 0.0
            row[17] = 0.0
            win.append(row)

        self.assertFalse(
            eval_holdout.passes_peak_consensus_gate(win, model_score=0.90),
            "A one-ankle kinematic spike without audio or bilateral support must be rejected",
        )
        win[4][16], win[4][17] = 1.0, 2.0
        self.assertFalse(
            eval_holdout.passes_peak_consensus_gate(win, model_score=0.90),
            "Loud audio must NOT bypass bilateral ankle symmetry on a one-ankle spike",
        )
        win[4][16] = 0.0
        win[3][16] = 1.0
        self.assertFalse(eval_holdout.passes_peak_consensus_gate(win, model_score=0.90))
        for row in win:
            row[3] = row[2]
        self.assertTrue(eval_holdout.passes_peak_consensus_gate(win, model_score=0.90))
        self.assertFalse(
            eval_holdout.passes_peak_consensus_gate(win, model_score=0.90, min_wrist_activity=0.020),
            "Silent bilateral bounce with static wrists must be rejected when min_wrist_activity > 0",
        )
        win[4][10] = 0.030
        self.assertTrue(eval_holdout.passes_peak_consensus_gate(win, model_score=0.90, min_wrist_activity=0.020))
        win[4][10] = float("nan")
        self.assertFalse(eval_holdout.passes_peak_consensus_gate(win, model_score=0.90, min_wrist_activity=0.020))
        win[4][10] = 0.0
        self.assertFalse(eval_holdout.passes_peak_consensus_gate(win, model_score=float("nan")))
        win[4][2] = float("inf")
        self.assertFalse(eval_holdout.passes_peak_consensus_gate(win, model_score=0.90))

    def test_session_ranges_handle_empty_duplicate_and_reset_timestamps(self) -> None:
        import eval_holdout

        self.assertEqual(eval_holdout.split_session_ranges([]), [])
        self.assertEqual(eval_holdout.split_session_ranges([0, 33, 33, 0, 33]),
                         [(0, 2), (2, 3), (3, 5)])
        with self.assertRaises(ValueError):
            eval_holdout.split_session_ranges([0, 33], max_gap_ms=0)

    def test_inference_resets_at_capture_gaps_only_when_enabled(self) -> None:
        import tempfile
        from unittest.mock import patch
        import numpy as np
        import eval_holdout

        features = np.zeros((8, 20), dtype=np.float32)
        record = {"name": "session.mp4", "ts": [0, 33, 66, 99, 2000, 2033, 2066, 2099],
                  "feats": features, "is_ijrc": 0}
        calls = []

        class FakeSession:
            def get_inputs(self):
                from types import SimpleNamespace
                return [SimpleNamespace(name="features")]

            def run(self, outputs, inputs):
                length = inputs["features"].shape[1]
                calls.append(length)
                return [np.full((1, length, 19), -16.0, dtype=np.float32)]

        with tempfile.TemporaryDirectory() as tmp, patch(
            "train_v18.load_features_v18", return_value=[record]
        ), patch("onnxruntime.InferenceSession", return_value=FakeSession()):
            args = dict(features_bin=Path(tmp) / "features.bin", studio_onnx=Path(tmp) / "model.onnx",
                        entries=[{"filename": "session.mp4", "gt_jumps": 0}])
            self.assertEqual(eval_holdout.run_onnx_holdout_inference(**args)[0]["pred_jumps"], 0)
            self.assertEqual(calls, [8])
            calls.clear()
            self.assertEqual(eval_holdout.run_onnx_holdout_inference(
                **args, session_consensus=True)[0]["pred_jumps"], 0)
            self.assertEqual(calls, [4, 4])

    def test_holdout_zero_data_leakage(self) -> None:
        import eval_holdout

        dataset_dir = PIPELINE_DIR.parent / "dataset"
        leaks = eval_holdout.verify_zero_leakage(dataset_dir)
        self.assertEqual(leaks, [], f"Hold-out videos leaked into training manifests: {leaks}")

    def test_holdout_manifest_and_gt_parity(self) -> None:
        import eval_holdout

        dataset_dir = PIPELINE_DIR.parent / "dataset"
        entries = eval_holdout.load_holdout_entries(dataset_dir)
        self.assertGreaterEqual(len(entries), 15, "Hold-out set must contain at least 15 videos")
        negatives = [e for e in entries if e["gt_jumps"] == 0]
        self.assertGreaterEqual(len(negatives), 1, "Hold-out set must include >= 1 negative (0-jump) clip")

    def test_holdout_release_gate_rejects_low_strict_or_ghost_jumps(self) -> None:
        import eval_holdout

        passing = [
            {"filename": "pos1.mp4", "gt_jumps": 50, "pred_jumps": 46},
            {"filename": "pos2.mp4", "gt_jumps": 50, "pred_jumps": 44},
            {"filename": "neg1.mp4", "gt_jumps": 0, "pred_jumps": 2},
            {"filename": "neg2.mp4", "gt_jumps": 0, "pred_jumps": 1},
        ]
        ok_res = eval_holdout.evaluate_release_gate(passing)
        self.assertTrue(ok_res["passed"], f"Expected gate pass, got: {ok_res}")
        self.assertGreaterEqual(ok_res["strict_acc"], 85.0)
        self.assertEqual(ok_res["max_negative_fp"], 2)
        self.assertEqual(ok_res["total_negative_fp"], 3)

        low_strict = [
            {"filename": "pos1.mp4", "gt_jumps": 50, "pred_jumps": 40},
            {"filename": "neg1.mp4", "gt_jumps": 0, "pred_jumps": 0},
        ]
        low_res = eval_holdout.evaluate_release_gate(low_strict)
        self.assertFalse(low_res["passed"], "Gate must fail when strict_acc < 85.0%")

        ghost_jump_total = [
            {"filename": "pos1.mp4", "gt_jumps": 100, "pred_jumps": 100},
            {"filename": "neg1.mp4", "gt_jumps": 0, "pred_jumps": 4},
            {"filename": "neg2.mp4", "gt_jumps": 0, "pred_jumps": 5},
            {"filename": "neg3.mp4", "gt_jumps": 0, "pred_jumps": 4},
        ]
        ghost_res = eval_holdout.evaluate_release_gate(ghost_jump_total)
        self.assertFalse(ghost_res["passed"], "Gate must fail when total negative FP exceeds 12")

        ghost_jump_single = [
            {"filename": "pos1.mp4", "gt_jumps": 100, "pred_jumps": 100},
            {"filename": "neg1.mp4", "gt_jumps": 0, "pred_jumps": 6},
        ]
        single_res = eval_holdout.evaluate_release_gate(ghost_jump_single)
        self.assertFalse(single_res["passed"], "Gate must fail when a single negative video exceeds 5 FP")

    def test_kinematic_jump_gate_rejects_monotonic_walk_and_twirl_accepts_ballistic_jump(self) -> None:
        import eval_holdout

        def _make_win(hip_vals: list[float], l_ank: list[float], r_ank: list[float], conf: float) -> list[list[float]]:
            win = []
            for h, la, ra in zip(hip_vals, l_ank, r_ank):
                row = [0.0] * 20
                row[0] = h
                row[2] = la
                row[3] = ra
                row[15] = conf
                win.append(row)
            return win

        # 1. Monotonic walk-up / bend-down ramp (hip & ankle drift 0.12 linearly -> NO bounce reversal)
        walk_win = _make_win(
            [0.015 * i for i in range(9)],
            [0.0175 * i for i in range(9)],
            [0.0175 * i for i in range(9)],
            0.90,
        )
        self.assertFalse(
            eval_holdout.passes_kinematic_jump_gate(walk_win),
            "Monotonic camera walk-up / bend-down drift must be rejected by bidirectional bounce gate",
        )

        # 2. Standing rope twirl / mic release micro-bob (hip bounce 0.008 < min_hip_lift)
        twirl_win = _make_win(
            [0.0, 0.002, 0.005, 0.008, 0.008, 0.005, 0.002, 0.0, 0.0],
            [0.0, 0.005, 0.010, 0.015, 0.015, 0.010, 0.005, 0.0, 0.0],
            [0.0, 0.0, 0.003, 0.006, 0.006, 0.003, 0.0, 0.0, 0.0],
            0.88,
        )
        self.assertFalse(
            eval_holdout.passes_kinematic_jump_gate(twirl_win),
            "Standing rope twirl without ballistic hip bounce must be rejected",
        )

        # 3. Efficient 160 BPM boxer-step jump (hip prominence 0.018, ankle prominence 0.026)
        efficient_jump_win = _make_win(
            [0.0, -0.004, -0.010, -0.015, -0.018, -0.014, -0.009, -0.003, 0.0],
            [0.0, -0.006, -0.014, -0.022, -0.026, -0.020, -0.012, -0.004, 0.0],
            [0.0, -0.004, -0.010, -0.016, -0.018, -0.014, -0.008, -0.003, 0.0],
            0.85,
        )
        self.assertTrue(
            eval_holdout.passes_kinematic_jump_gate(efficient_jump_win),
            "Efficient 160 BPM jump with 0.018 hip & 0.026 ankle prominence must pass",
        )

        # 4. Real ballistic jump (upward rise + downward landing around apex)
        jump_win = _make_win(
            [0.0, -0.02, -0.05, -0.08, -0.09, -0.07, -0.04, -0.01, 0.0],
            [0.0, -0.03, -0.07, -0.11, -0.12, -0.09, -0.05, -0.01, 0.0],
            [0.0, -0.03, -0.06, -0.10, -0.11, -0.08, -0.04, -0.01, 0.0],
            0.85,
        )
        self.assertTrue(
            eval_holdout.passes_kinematic_jump_gate(jump_win),
            "Real ballistic jump with bidirectional hip & ankle prominence must pass",
        )

    def test_session_ranges_split_on_low_pose_confidence_and_sustained_idle(self) -> None:
        import eval_holdout

        def _active_row(i: int, conf: float = 0.90) -> list[float]:
            row = [0.0] * 20
            # Oscillating ballistic hip & ankle motion
            wave = 0.05 if (i % 2 == 0) else -0.05
            row[0] = wave * 0.6
            row[2] = wave
            row[3] = wave
            row[15] = conf
            return row

        # 1. Low pose confidence / NaN dropout run (>= 15 frames) splits active sessions
        ts_conf = [i * 33 for i in range(35)]
        feats_conf = [_active_row(i, 0.90) for i in range(10)]
        feats_conf += [_active_row(i, float("nan") if i == 12 else 0.05) for i in range(10, 25)]
        feats_conf += [_active_row(i, 0.90) for i in range(25, 35)]
        self.assertEqual(
            eval_holdout.split_session_ranges(
                ts_conf,
                features=feats_conf,
                min_pose_conf=0.30,
                min_low_conf_frames=15,
            ),
            [(0, 10), (25, 35)],
        )

        # 2. Sustained idle run (>= 30 frames of zero motion) splits active sessions
        ts_idle = [i * 33 for i in range(60)]
        feats_idle = [_active_row(i, 0.90) for i in range(15)]
        feats_idle += [[0.0] * 15 + [0.90] + [0.0] * 4 for _ in range(30)]
        feats_idle += [_active_row(i, 0.90) for i in range(45, 60)]
        self.assertEqual(
            eval_holdout.split_session_ranges(
                ts_idle,
                features=feats_idle,
                min_activity_delta=0.008,
                min_idle_frames=30,
            ),
            [(0, 15), (45, 60)],
        )

        # 3. Mismatched feature length must raise ValueError
        with self.assertRaises(ValueError):
            eval_holdout.split_session_ranges([0, 33, 66], features=[[0.0] * 20])

    def test_run_studio_onnx_chunked_matches_android_overlap_add(self):
        import numpy as np
        import eval_holdout

        class _FakeSess:
            def __init__(self):
                self.chunk_lens = []

            def run(self, _outs, feed):
                x = next(iter(feed.values()))
                t = int(x.shape[1])
                self.chunk_lens.append(t)
                # Return constant channel 0 = 1.0, channel 1 = chunk_index
                logits = np.zeros((1, t, 2), dtype=np.float32)
                logits[0, :, 0] = 1.0
                logits[0, :, 1] = float(len(self.chunk_lens))
                gate = np.array([[0.8 if len(self.chunk_lens) == 1 else 0.4]], dtype=np.float32)
                return [logits, gate]

        sess = _FakeSess()
        x = np.zeros((1200, 24), dtype=np.float32)
        merged, gate_prob = eval_holdout.run_studio_onnx_chunked(
            sess, "features", x, chunk_frames=900, overlap_frames=60
        )
        self.assertEqual(sess.chunk_lens, [900, 420])
        self.assertEqual(merged.shape, (1200, 2))
        self.assertTrue(np.allclose(merged[:, 0], 1.0, atol=1e-5))
        # Overlap zone [780..900) must blend chunk 1 and chunk 2 smoothly (strictly between 1 and 2)
        self.assertGreater(float(merged[840, 1]), 1.1)
        self.assertLess(float(merged[840, 1]), 1.9)
        # Frame-length weighted gate prob: (0.8*900 + 0.4*420) / (900 + 420)
        expected_gate = (0.8 * 900.0 + 0.4 * 420.0) / 1320.0
        self.assertAlmostEqual(gate_prob, expected_gate, places=6)

    def test_decode_offline_rust_ssot_enforces_zero_heuristics(self):
        import numpy as np
        import eval_holdout

        captured = {}

        class _FakeRust:
            def py_decode_offline_viterbi_dp(
                self, ts, pj, pa, pt, lift, dc, flags,
                thr, active_w, min_refr, min_kin, min_hip, min_dc, leg_mm, split_gap
            ):
                captured["flags_sum"] = int(np.sum(flags))
                captured["lift_sum"] = float(np.sum(lift))
                captured["min_kin"] = float(min_kin)
                captured["min_hip"] = float(min_hip)
                captured["thr"] = float(thr)
                captured["active_w"] = float(active_w)
                return [5, 15]

        logits = np.zeros((20, 5), dtype=np.float32)
        ts = np.arange(20, dtype=np.int64) * 33
        peaks = eval_holdout.decode_offline_rust_ssot(
            logits, ts, threshold=0.65, active_weight=0.65, rust_module=_FakeRust()
        )
        self.assertEqual(peaks, [5, 15])
        self.assertEqual(captured["flags_sum"], 0)
        self.assertEqual(captured["lift_sum"], 0.0)
        self.assertEqual(captured["min_kin"], 0.0)
        self.assertEqual(captured["min_hip"], 0.0)
        self.assertAlmostEqual(captured["thr"], 0.65, places=6)


if __name__ == "__main__":
    unittest.main()
