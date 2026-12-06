import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_poses  # noqa: E402


class TestV19PipelineAI06(unittest.TestCase):
    def test_ai06_subband_hpss_parity_and_coincidence_guard(self):
        n = 128
        imp = [0.02] * n
        who = [0.01] * n
        imp[20] = 1.40  # pure bass kick (no whoosh)
        who[50] = 1.10  # rope whoosh
        imp[55] = 1.30  # shoe landing 25ms later (5 frames @ 200Hz)
        who[100] = 1.60  # pure scream (no bass)

        out_imp, out_who, out_gated = extract_poses.hpss_subband_isolate(
            imp,
            who,
            hpss_window=11,
            coincidence_window=9,
            min_impact_perc=0.02,
            min_whoosh_perc=0.02,
        )
        self.assertEqual(len(out_gated), n)
        self.assertAlmostEqual(out_gated[20], 0.0, places=5)
        self.assertGreater(out_gated[50], 0.5)
        self.assertAlmostEqual(out_gated[100], 0.0, places=5)
        self.assertGreater(out_imp[55], 0.5)
        self.assertGreater(out_who[50], 0.5)

        # Window clamping & NaN safety
        nan_imp, nan_who, nan_gated = extract_poses.hpss_subband_isolate(
            [float("nan"), 0.5, float("inf"), 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            [0.5, float("nan"), 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            hpss_window=99,
            coincidence_window=9,
            min_impact_perc=0.02,
            min_whoosh_perc=0.02,
        )
        self.assertEqual(len(nan_gated), 10)
        self.assertTrue(all(x == x for x in nan_imp))
        self.assertTrue(all(x == x for x in nan_who))
        self.assertTrue(all(x == x for x in nan_gated))


if __name__ == "__main__":
    unittest.main()
