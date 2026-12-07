import unittest
import numpy as np

from mine_negatives import mine_record, validate_feature_names


class MineNegativesTest(unittest.TestCase):
    def test_feature_cache_rejects_reserved_alias_and_unknown_records(self):
        training = {'train.mp4': 1000}
        reserved = {'held.mp4'}
        validate_feature_names(['train.mp4', 'train.mp4#mlkit'], training, reserved)
        for names in (['held.mp4#mlkit'], ['unknown.mp4'], ['train.mp4', 'train.mp4']):
            with self.subTest(names=names), self.assertRaises(ValueError):
                validate_feature_names(names, training, reserved)

    def test_only_reviewed_half_open_negative_peaks_are_mined(self):
        rec = {'name': 'a.mp4', 'ts': np.arange(10) * 30,
               'feats': np.zeros((10, 20)), 'is_ijrc': 0}
        scores = np.array([0, .9, 0, .9, 0, .9, 0, .9, 0, 0])
        intervals = [{'start_ms': 90, 'end_ms': 210, 'label': 'negative'},
                     {'start_ms': 210, 'end_ms': 270, 'label': 'active'}]
        found = mine_record(rec, scores, intervals, threshold=.5, distance=1)
        self.assertEqual([r['timestamp_ms'] for r in found], [90, 150])

    def test_gap_and_bad_scores_do_not_create_false_peaks(self):
        rec = {'name': 'a.mp4', 'ts': np.array([0, 30, 60, 2000, 2030, 2060]),
               'feats': np.zeros((6, 20)), 'is_ijrc': 0}
        intervals = [{'start_ms': 0, 'end_ms': 2100, 'label': 'negative'}]
        self.assertEqual(mine_record(rec, np.array([0, 0, .9, .9, 0, 0]), intervals, .5, 1), [])
        with self.assertRaises(ValueError):
            mine_record(rec, np.array([0, 0, np.nan, 0, 0, 0]), intervals, .5, 1)

    def test_peak_at_boundary_without_context_is_not_invented(self):
        rec = {'name': 'a.mp4', 'ts': np.array([0, 30, 60]),
               'feats': np.zeros((3, 20)), 'is_ijrc': 0}
        intervals = [{'start_ms': 30, 'end_ms': 60, 'label': 'negative'}]
        self.assertEqual([r['timestamp_ms'] for r in mine_record(rec, np.array([0, .9, 0]), intervals, .5, 1)], [30])

    def test_reset_timestamps_keep_distinct_frame_indexes(self):
        rec = {'name': 'a.mp4', 'ts': np.array([0, 30, 60, 0, 30, 60]),
               'feats': np.zeros((6, 20)), 'is_ijrc': 0}
        intervals = [{'start_ms': 0, 'end_ms': 90, 'label': 'negative'}]
        found = mine_record(rec, np.array([0, .9, 0, 0, .8, 0]), intervals, .5, 1)
        self.assertEqual([r['frame_index'] for r in found], [1, 4])

if __name__ == '__main__':
    unittest.main()
