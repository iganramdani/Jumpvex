import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import eval_holdout
import train_v20


class TestV20AuditParity(unittest.TestCase):
    def test_session_split_tolerates_vfr_jitter(self):
        # VFR frame drops under 1000 ms (120 ms, 450 ms, 850 ms) must stay in 1 session
        timestamps = [0, 33, 153, 186, 636, 669, 1519, 1552]
        features = np.zeros((len(timestamps), train_v20.NUM_CHANNELS), dtype=np.float32)
        features[:, 15] = 0.9
        features[0::2, 0] = 0.05
        features[0::2, 2] = 0.08
        features[0::2, 3] = 0.08
        sessions = eval_holdout.studio_session_ranges(
            timestamps,
            features=features,
        )
        self.assertEqual(sessions, [(0, len(timestamps))])

    def test_studio_multiscale_gru_resilient_to_modality_dropout(self):
        torch.manual_seed(0)
        model = train_v20.StudioMultiScaleGru()
        model.eval()
        x = torch.randn(2, 64, train_v20.NUM_CHANNELS)
        # Zero out audio (16:18) and optical (18:20) channels (muted / dark)
        x_muted = x.clone()
        x_muted[..., 16:20] = 0.0
        with torch.no_grad():
            out, shuffle_logits = model.forward_with_shuffle(x_muted)
        self.assertEqual(out.shape, (2, 64, 19))
        self.assertEqual(shuffle_logits.shape, (2, 64, 1))
        self.assertTrue(torch.isfinite(out).all().item())
        self.assertTrue(torch.isfinite(shuffle_logits).all().item())

    def test_studio_only_validation_does_not_crash(self):
        rng = np.random.default_rng(7)
        feat = rng.normal(0.0, 0.2, size=(200, train_v20.NUM_CHANNELS)).astype(np.float32)
        feat[:, 15] = 0.9
        rec = {
            "name": "synthetic_pos.mp4",
            "feats": feat,
            "ts": np.arange(200, dtype=np.int64) * 33,
            "gt_jumps": 5,
            "is_ijrc": 0,
            "mode": "STANDARD",
        }
        neg_feat = rng.normal(0.0, 0.1, size=(200, train_v20.NUM_CHANNELS)).astype(np.float32)
        neg_feat[:, 15] = 0.9
        neg_rec = {
            "name": "synthetic_neg.mp4",
            "feats": neg_feat,
            "ts": np.arange(200, dtype=np.int64) * 33,
            "gt_jumps": 0,
            "is_ijrc": 0,
            "mode": "STANDARD",
        }
        live, studio, mean, std = train_v20.train(
            [rec, neg_rec],
            val_records=[rec],
            epochs=1,
            batch_size=2,
            device=torch.device("cpu"),
            studio_only=True,
            use_ema=False,
        )
        self.assertIsNone(live)
        self.assertIsNotNone(studio)
        self.assertEqual(mean.shape, (train_v20.NUM_CHANNELS,))
        self.assertEqual(std.shape, (train_v20.NUM_CHANNELS,))

    def test_aggregate_jump_scores_and_backbone_filter(self):
        import calibrate_ai08

        logits = np.zeros((4, 19), dtype=np.float32)
        logits[:, 0] = 4.0
        logits[:, 3] = 4.0
        std_scores = eval_holdout.aggregate_jump_scores(logits, is_ijrc=False)
        ijrc_scores = eval_holdout.aggregate_jump_scores(logits, is_ijrc=True)
        self.assertTrue(np.all(std_scores > 0.9))
        self.assertTrue(np.all(ijrc_scores < 0.6))

        recs = [{"name": "a.mp4"}, {"name": "a.mp4#mlkit"}, {"name": "b.mp4"}]
        self.assertEqual(len(calibrate_ai08.filter_records_by_backbone(recs, "mediapipe")), 2)
        self.assertEqual(len(calibrate_ai08.filter_records_by_backbone(recs, "mlkit")), 1)
        self.assertEqual(len(calibrate_ai08.filter_records_by_backbone(recs, "both")), 3)


if __name__ == "__main__":
    unittest.main()
