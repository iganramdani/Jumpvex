import sys
import unittest
import warnings
from pathlib import Path

import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))


class TestAi08Calibration(unittest.TestCase):
    def test_conflicting_alias_groups_cannot_split_one_source(self) -> None:
        import ai08_calibration

        records = [{"name": "a.mp4"}, {"name": "a.mp4#mlkit"}] + [
            {"name": f"{i}.mp4"} for i in range(4)]
        groups = {"a.mp4": "source-a", "a.mp4#mlkit": "source-b"}
        groups.update({f"{i}.mp4": f"source-{i}" for i in range(4)})
        with self.assertRaisesRegex(ValueError, "conflicting|source"):
            ai08_calibration.build_grouped_kfold_splits(records, groups)

    def test_grouped_kfold_splits_have_zero_group_leakage_and_pair_mlkit(self) -> None:
        import ai08_calibration

        records = [
            {"name": "v1.mp4"},
            {"name": "v1.mp4#mlkit"},
            {"name": "v2.mp4"},
            {"name": "v3.mp4"},
            {"name": "v4.mp4"},
            {"name": "v5.mp4"},
            {"name": "v6.mp4"},
        ]
        groups = {
            "v1.mp4": "g1",
            "v1.mp4#mlkit": "g1",
            "v2.mp4": "g1",
            "v3.mp4": "g2",
            "v4.mp4": "g3",
            "v5.mp4": "g4",
            "v6.mp4": "g5",
        }
        folds = ai08_calibration.build_grouped_kfold_splits(records, groups, n_splits=5)
        self.assertEqual(len(folds), 5)
        seen_val = set()
        for train_idx, val_idx in folds:
            self.assertTrue(set(train_idx).isdisjoint(set(val_idx)))
            self.assertEqual(len(train_idx) + len(val_idx), len(records))
            train_groups = {groups[records[i]["name"]] for i in train_idx}
            val_groups = {groups[records[i]["name"]] for i in val_idx}
            self.assertTrue(train_groups.isdisjoint(val_groups), "Group leaked between train and val")
            seen_val.update(val_idx)
        self.assertEqual(seen_val, set(range(len(records))))

        # Missing group must raise ValueError
        with self.assertRaises(ValueError):
            ai08_calibration.build_grouped_kfold_splits([{"name": "unknown.mp4"}], groups, n_splits=2)

        # Invalid n_splits must raise ValueError
        with self.assertRaises(ValueError):
            ai08_calibration.build_grouped_kfold_splits(records, groups, n_splits=1)

    def test_negative_interval_mask_zeros_targets_and_boosts_mined_windows(self) -> None:
        import ai08_calibration

        ts = np.array([0, 500, 1000, 1500, 2000, 2500, 3000], dtype=np.int64)
        y = np.ones((len(ts), 19), dtype=np.float32)
        neg_intervals = {"clip.mp4": [(1000, 2500)]}

        masked = ai08_calibration.mask_negative_interval_targets("clip.mp4#mlkit", ts, y, neg_intervals)
        # Frames at 1000, 1500, 2000 are inside half-open [1000, 2500) -> ch 0..3 zeroed
        self.assertTrue(np.all(masked[2:5, 0:4] == 0.0))
        # Boundary frame at 2500 and earlier frames remain untouched
        self.assertTrue(np.all(masked[0:2, 0:4] == 1.0))
        self.assertTrue(np.all(masked[5:, 0:4] == 1.0))

        # Mined negative peak boost applies only to windows overlapping a mined peak timestamp
        mined_ts = {"clip.mp4": [1500]}
        boost = ai08_calibration.compute_mined_negative_window_boost(
            "clip.mp4#mlkit", ts, start_idx=0, end_idx=4, mined_peaks_by_video=mined_ts, boost_factor=2.5
        )
        self.assertAlmostEqual(boost, 2.5, places=5)
        no_boost = ai08_calibration.compute_mined_negative_window_boost(
            "clip.mp4#mlkit", ts, start_idx=5, end_idx=7, mined_peaks_by_video=mined_ts, boost_factor=2.5
        )
        self.assertAlmostEqual(no_boost, 1.0, places=5)

    def test_real_dataset_115_videos_build_leak_free_5fold_cv_and_load_mined_negatives(self) -> None:
        import ai08_calibration

        dataset_dir = PIPELINE_DIR.parent / "dataset"
        groups = ai08_calibration.load_verified_groups_map(dataset_dir / "verified_groups.csv")
        neg_intervals = ai08_calibration.load_negative_intervals_map(dataset_dir / "intervals.csv")
        mined = ai08_calibration.load_mined_negative_peaks_map(dataset_dir / "mined_negatives_ai08.json")

        self.assertGreaterEqual(len(groups), 115)
        self.assertGreaterEqual(len(neg_intervals), 1)
        self.assertGreaterEqual(sum(len(v) for v in mined.values()), 1)

        base_records = [{"name": fn} for fn in sorted(k for k in groups if not k.endswith("#mlkit"))]
        folds = ai08_calibration.build_grouped_kfold_splits(base_records, groups, n_splits=5)
        self.assertEqual(len(folds), 5)
        for tr, va in folds:
            tr_g = {groups[base_records[i]["name"]] for i in tr}
            va_g = {groups[base_records[i]["name"]] for i in va}
            self.assertTrue(tr_g.isdisjoint(va_g))

    def test_build_negative_frame_weights_default_is_one_x_for_negative_intervals_and_mined_peaks(self) -> None:
        import ai08_calibration

        ts = np.array([0, 500, 1000, 1400, 1500, 1600, 2000, 2500, 3000], dtype=np.int64)
        neg_intervals = {"clip.mp4": [(1000, 2500)]}
        mined_peaks = {"clip.mp4": [1500]}

        fw = ai08_calibration.build_negative_frame_weights(
            "clip.mp4#mlkit",
            ts,
            neg_intervals,
            mined_peaks,
            peak_radius_ms=150,
        )
        self.assertEqual(fw.shape, (len(ts),))
        self.assertEqual(fw.dtype, np.float32)
        # Outside negative interval -> 1.0
        self.assertAlmostEqual(float(fw[0]), 1.0, places=5)
        self.assertAlmostEqual(float(fw[1]), 1.0, places=5)
        self.assertAlmostEqual(float(fw[7]), 1.0, places=5)  # half-open boundary 2500
        self.assertAlmostEqual(float(fw[8]), 1.0, places=5)
        self.assertTrue(np.allclose(fw, 1.0))

    def test_negative_weights_are_finite_for_empty_bad_and_non_monotonic_timestamps(self) -> None:
        import ai08_calibration

        intervals = {"clip.mp4": [(100, 300)]}
        peaks = {"clip.mp4": [200]}
        for ts in (
            np.array([], dtype=np.float32),
            np.array([np.nan, np.inf, -np.inf, 200.0], dtype=np.float32),
            np.array([200, 100, 200, 50], dtype=np.int64),
        ):
            with self.subTest(timestamps=ts):
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    fw = ai08_calibration.build_negative_frame_weights("clip.mp4", ts, intervals, peaks)
                self.assertEqual(caught, [], "timestamp sanitization must not emit cast warnings")
                self.assertEqual(fw.shape, (len(ts),))
                self.assertTrue(np.isfinite(fw).all())
                self.assertTrue(np.allclose(fw, 1.0))

    def test_nonfinite_timestamps_preserve_target_and_kd_masks(self) -> None:
        import ai08_calibration

        ts = np.array([np.nan, 100.0, np.inf, 250.0], dtype=np.float32)
        targets = np.ones((4, 19), dtype=np.float32)
        intervals = {"clip.mp4": [(100, 250)]}
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            masked = ai08_calibration.mask_negative_interval_targets("clip.mp4", ts, targets, intervals)
            mask = ai08_calibration.build_reviewed_negative_mask("clip.mp4", ts, intervals)
        self.assertEqual(caught, [], "timestamp sanitization must not emit cast warnings")
        self.assertTrue(np.all(masked[1, 0:4] == 0.0))
        self.assertTrue(np.all(masked[[0, 2, 3], 0:4] == 1.0))
        self.assertEqual(mask.tolist(), [0.0, 1.0, 0.0, 0.0])

    def test_reviewed_negative_mask_suppresses_kd_at_unit_weight(self) -> None:
        from ai08_calibration import build_negative_frame_weights, build_reviewed_negative_mask

        ts = np.array([500, 1000, 1500, 2500], dtype=np.int64)
        neg_map = {"clip_a.mp4": [(1000, 2500)]}
        fw = build_negative_frame_weights("clip_a.mp4#mlkit", ts, neg_map, {})
        neg_mask = build_reviewed_negative_mask("clip_a.mp4#mlkit", ts, neg_map)
        kd_ev_allow = 1.0 - neg_mask
        # Frame weights are 1.0x everywhere, yet KD event supervision is suppressed inside [1000, 2500)
        self.assertTrue(np.allclose(fw, 1.0))
        self.assertEqual(kd_ev_allow.tolist(), [1.0, 0.0, 0.0, 1.0])


if __name__ == "__main__":
    unittest.main()
