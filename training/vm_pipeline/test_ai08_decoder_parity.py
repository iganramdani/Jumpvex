import sys
import unittest
from pathlib import Path

import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))


class TestAi08DecoderParity(unittest.TestCase):
    def test_golden_peak_indices_match_elapsed_refractory_and_session_resets(self):
        from eval_holdout import select_decoder_peak_indices

        cases = [
            # Flat summit selects the last sample; 100 ms permits 600 SPM.
            ([.1, .8, .8, .1, .1, .9, .1], [0, 33, 66, 99, 132, 166, 199], [2, 5]),
            # Candidates closer than 100 ms collapse to the first candidate.
            ([.1, .9, .1, .8, .1, .7, .1], [0, 20, 40, 60, 80, 100, 120], [1]),
            # A capture gap resets refractory state.
            ([.1, .9, .1, .1, .1, .8, .1], [0, 20, 40, 60, 200, 220, 240], [1, 5]),
            # Non-increasing timestamps also reset the session.
            ([.1, .9, .1, .1, .8, .1], [0, 20, 40, 40, 60, 80], [1, 4]),
            # NaN/Inf do not create candidates.
            ([.1, np.nan, .1, .9, .1, np.inf, .1], [0, 33, 66, 99, 132, 165, 198], [3]),
            # Sustained idle/negative scores produce no peaks.
            ([.1] * 8, list(range(0, 264, 33)), []),
        ]
        for scores, timestamps, expected in cases:
            actual = select_decoder_peak_indices(np.asarray(scores, dtype=np.float32), timestamps, .5)
            self.assertEqual(actual, expected, (scores, timestamps))

    def test_decoder_rejects_invalid_inputs(self):
        from eval_holdout import select_decoder_peak_indices

        with self.assertRaises(ValueError):
            select_decoder_peak_indices([.1, .9], [0], .5)
        self.assertEqual(select_decoder_peak_indices([.1, .9], [0, 33], .5), [])
        self.assertEqual(select_decoder_peak_indices([.1, .9, .1], [0, 33, 66], np.nan), [])


if __name__ == "__main__":
    unittest.main()
