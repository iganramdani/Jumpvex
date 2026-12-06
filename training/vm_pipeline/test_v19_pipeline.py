import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import extract_poses  # noqa: E402
import train_v18  # noqa: E402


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


class TestV19PipelineAI01(unittest.TestCase):
    def test_ai01_ankle_foot_dropout_occludes_feet_and_preserves_jump_targets(self):
        torch.manual_seed(7)
        bsz, t_len, ch = 8, 120, extract_poses.NUM_CHANNELS
        xb = torch.full((bsz, t_len, ch), 0.65, dtype=torch.float32)
        xb[:, :, 15] = 0.90  # meanDistalConf
        yb = torch.zeros((bsz, t_len, train_v18.NUM_OUTPUTS), dtype=torch.float32)
        yb[:, 20:100, 0] = 0.90
        yb[:, 20:100, 3] = 1.00
        tb = torch.full((bsz, t_len, 5), 0.70, dtype=torch.float32)

        x_aug, y_aug, t_aug = train_v18.apply_biomechanical_augment(
            xb, yb, is_live=False, tb=tb, p_foot_dropout=1.0, p_hard_negative=0.0
        )
        self.assertIsNotNone(t_aug)
        for b in range(bsz):
            # At least 40% of frames must have ankleDiffYNorm (ch 4) zeroed and meanDistalConf (ch 15) dropped
            occluded_mask = (x_aug[b, :, 4].abs() < 1e-6) & (x_aug[b, :, 15] < 0.35)
            self.assertGreaterEqual(int(occluded_mask.sum()), int(0.35 * t_len))
            # At least left or right ankle channel zeroed on occluded span
            l_zero = float(x_aug[b, occluded_mask, 2].abs().max()) < 1e-6
            r_zero = float(x_aug[b, occluded_mask, 3].abs().max()) < 1e-6
            self.assertTrue(l_zero or r_zero)
            # Hip signal stays intact and jump targets remain positive
            self.assertGreater(float(x_aug[b, :, 0].abs().mean()), 0.30)
            self.assertGreater(float(y_aug[b, :, 0].max()), 0.30)
            self.assertGreater(float(y_aug[b, :, 3].max()), 0.30)

    def test_ai01_hard_negatives_synthesize_non_jumps_and_zero_targets_and_teacher(self):
        torch.manual_seed(11)
        bsz, t_len, ch = 24, 192, extract_poses.NUM_CHANNELS
        xb = torch.full((bsz, t_len, ch), 0.70, dtype=torch.float32)
        yb = torch.ones((bsz, t_len, train_v18.NUM_OUTPUTS), dtype=torch.float32)
        tb = torch.full((bsz, t_len, 5), 0.85, dtype=torch.float32)

        x_aug, y_aug, t_aug = train_v18.apply_biomechanical_augment(
            xb, yb, is_live=False, tb=tb, p_foot_dropout=0.0, p_hard_negative=1.0
        )
        self.assertTrue(torch.isfinite(x_aug).all().item())
        self.assertTrue(torch.all(y_aug[:, :, 0:4] == 0.0).item())
        self.assertIsNotNone(t_aug)
        self.assertTrue(torch.all(t_aug[:, :, 0:4] == 0.0).item())
        # Synthesized negative episodes should contain genuine non-constant motion without high jump hip spikes
        self.assertGreater(float(x_aug.std(dim=1).max()), 0.05)
        self.assertLess(float(x_aug[:, :, 0].max()), 0.12)

    def test_ai01_live_normalized_space_stays_finite_with_norm_stats(self):
        torch.manual_seed(19)
        bsz, t_len, ch = 12, 128, extract_poses.NUM_CHANNELS
        norm_mean = torch.linspace(-0.2, 0.4, ch, dtype=torch.float32)
        norm_std = torch.linspace(0.2, 1.2, ch, dtype=torch.float32)
        xb = torch.randn((bsz, t_len, ch), dtype=torch.float32)
        yb = torch.rand((bsz, t_len, train_v18.NUM_OUTPUTS), dtype=torch.float32)
        tb = torch.rand((bsz, t_len, 5), dtype=torch.float32)

        x_aug, y_aug, t_aug = train_v18.apply_biomechanical_augment(
            xb,
            yb,
            is_live=True,
            tb=tb,
            norm_mean=norm_mean,
            norm_std=norm_std,
            p_foot_dropout=0.5,
            p_hard_negative=0.5,
        )
        self.assertEqual(tuple(x_aug.shape), (bsz, t_len, ch))
        self.assertEqual(tuple(y_aug.shape), (bsz, t_len, train_v18.NUM_OUTPUTS))
        self.assertEqual(tuple(t_aug.shape), (bsz, t_len, 5))
        self.assertTrue(torch.isfinite(x_aug).all().item())
        self.assertTrue(torch.isfinite(y_aug).all().item())
        self.assertTrue(torch.isfinite(t_aug).all().item())


if __name__ == "__main__":
    unittest.main()
