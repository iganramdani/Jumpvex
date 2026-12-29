import sys
import unittest
from pathlib import Path

import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))


class TestAi08DecoderParity(unittest.TestCase):
    def test_hard_negatives_and_nonfinite_consensus(self):
        from eval_holdout import passes_peak_consensus_gate

        def bounce():
            rows = np.zeros((9, 20), dtype=np.float32)
            rows[:, 0] = [0, -.02, -.05, -.08, -.09, -.07, -.04, -.01, 0]
            rows[:, 2] = [0, -.03, -.07, -.11, -.12, -.09, -.05, -.01, 0]
            rows[:, 3] = rows[:, 2]
            rows[:, 15] = .9
            return rows

        self.assertTrue(passes_peak_consensus_gate(bounce(), .9))
        for name, change in (
            ("standing twirl", lambda x: x.__setitem__((slice(None), 0), 0)),
            ("camera walk-up", lambda x: x.__setitem__((slice(None), 2), 0)),
            ("rope untangling", lambda x: x.__setitem__((slice(None), 3), 0)),
        ):
            rows = bounce()
            change(rows)
            with self.subTest(name=name):
                self.assertFalse(passes_peak_consensus_gate(rows, .9))
        for value in (np.nan, np.inf, -np.inf):
            rows = bounce()
            rows[4, 15] = value
            self.assertFalse(passes_peak_consensus_gate(rows, .9))

    def test_multisession_gap_and_confidence_reset(self):
        from eval_holdout import split_session_ranges

        rows = np.zeros((40, 20), dtype=np.float32)
        rows[:, 15] = .9
        rows[:, 0] = np.arange(40) % 2 * .05
        rows[:, 2] = rows[:, 0]
        rows[:, 3] = rows[:, 0]
        rows[12:27, 15] = .1
        timestamps = np.arange(40) * 33
        timestamps[30:] += 2000
        self.assertEqual(split_session_ranges(timestamps, features=rows), [(0, 12), (27, 30), (30, 40)])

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
