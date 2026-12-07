import unittest
from unittest.mock import patch

import numpy as np

from calibrate_ai08 import Candidate, PreparedRecord
from diagnose_ai08_negatives import inspect
from eval_holdout import split_session_ranges


class NegativeDiagnosisTest(unittest.TestCase):
    def test_half_open_interval_and_session_edge(self):
        features = np.zeros((9, 20), dtype=np.float32)
        features[:, 15] = .9
        rec = PreparedRecord('clip.mp4', 1, False, np.arange(9) * 33, features,
                             [(0, 9, np.array([0, .1, .2, .3, .9, .3, .2, .1, 0]))])
        with patch('diagnose_ai08_negatives.accepted_peaks', return_value=[4]):
            result = inspect([rec], {'clip.mp4': [(132, 133), (0, 132)]}, Candidate(.5, .02, .012, .4))
        self.assertEqual(sum(len(row['false_peaks']) for row in result), 1)
        self.assertEqual(result[1]['false_peaks'][0]['frames_from_session_edge'], 4)

    def test_missing_reviewed_video_fails_closed(self):
        with self.assertRaises(ValueError):
            inspect([], {'missing.mp4': [(0, 100)]}, Candidate(.5, .02, .012, .4))

    def test_session_boundaries_and_nonfinite_channels(self):
        features = np.zeros((8, 20), dtype=np.float32)
        features[:, 15] = .9
        timestamps = np.array([0, 33, 66, 66, 1200, 1233, 1266, 1299])
        self.assertEqual(split_session_ranges(timestamps, features=features), [(0, 3), (3, 4), (4, 8)])
        features[5, 16] = np.inf
        self.assertFalse(np.isfinite(features[5, 16]))
        self.assertEqual(split_session_ranges(timestamps, features=features)[-1], (4, 8))
