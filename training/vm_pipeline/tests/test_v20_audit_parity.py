import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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

    def test_kinematic_coupling_skew_parity_wrist_at_hip_and_opt_rope_leg_diff(self):
        # Training-serving skew guard: z-space wrist_at_hip must match physical ch20=0.10+/-0.40
        # under PF train stats (mean=0.3607, std=0.3865) and remain shift-invariant, while
        # Lens #21 (opt_rope_leg_diff) must reflect constructive z_ch19 - z_ch18 contrast.
        mean = torch.zeros(train_v20.NUM_CHANNELS)
        std = torch.ones(train_v20.NUM_CHANNELS)
        mean[20] = 0.3607
        std[20] = 0.3865
        studio = train_v20.StudioMultiScaleGru(hidden=16).eval()
        studio.norm_mean.copy_(mean)
        studio.norm_std.copy_(std)

        x = torch.zeros(1, 64, train_v20.NUM_CHANNELS)
        x[0, :, 20] = 0.10  # physical hip-parked wrist center
        x[0, :, 19] = 1.25
        normed = (x - studio.norm_mean) / studio.norm_std
        coup = studio._kinematic_coupling(normed)
        self.assertGreater(float(coup[0, 32, 29]), 0.999)
        self.assertAlmostEqual(float(coup[0, 32, 21]), 1.25, places=4)

        # Increasing ch18 (opticalKneeAnkleEnergy) by +4.0 must reduce Lens #21 (z_ch19 - z_ch18) to -2.75
        x_ch18 = x.clone()
        x_ch18[0, :, 18] = 4.0
        coup_ch18 = studio._kinematic_coupling((x_ch18 - studio.norm_mean) / studio.norm_std)
        self.assertAlmostEqual(float(coup_ch18[0, 32, 21]), -2.75, places=4)

        # Shifting both raw ch20 and norm_mean[20] by +50.0 must yield identical studio output
        studio_shift = train_v20.StudioMultiScaleGru(hidden=16).eval()
        studio_shift.load_state_dict(studio.state_dict())
        studio_shift.norm_mean[20] += 50.0
        x_shift = x.clone()
        x_shift[0, :, 20] += 50.0
        with torch.no_grad():
            self.assertTrue(torch.allclose(studio(x), studio_shift(x_shift), atol=1e-4))

    def test_extract_poses_sanitizes_nan_wrist_z_and_distal_conf(self):
        import tempfile
        import extract_poses

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pose_tsv = tmp_dir / "pose.tsv"
            missing_wav = tmp_dir / "missing.wav"
            rows = ["ts_ms\tlandmarks"]
            for i in range(4):
                ts = i * 33
                rows.append(
                    f"{ts}\tL_SH:300,350,0.95,0.0\tR_SH:420,350,0.95,0.0"
                    f"\tL_WR:260,620,0.90,nan\tR_WR:460,620,0.90,0.05"
                    f"\tL_HIP:320,650,0.95,0.0\tR_HIP:400,650,0.95,0.0"
                    f"\tL_KNEE:320,880,0.90,0.0\tR_KNEE:400,880,0.90,0.0"
                    f"\tL_ANK:320,1120,nan,0.0\tR_ANK:400,1120,0.90,0.0"
                )
            pose_tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
            ts_arr, feats = extract_poses.extract_20ch_from_pose_tsv(pose_tsv, missing_wav, 720, 1280)
            self.assertEqual(ts_arr.shape, (4,))
            self.assertEqual(feats.shape, (4, train_v20.NUM_CHANNELS))
            self.assertTrue(np.isfinite(feats).all(), f"Non-finite features found: {feats}")
            self.assertTrue(np.all(feats[:, 12] == 0.0))
            self.assertTrue(np.all((feats[:, 15] >= 0.0) & (feats[:, 15] <= 1.0)))

    def test_export_jvx9_and_verify_v20_hardening(self):
        import inspect
        import tempfile
        import export_and_verify

        torch.manual_seed(7)
        live = train_v20.LiveCausalJvx9(in_ch=train_v20.NUM_CHANNELS, hidden=16, num_blocks=2).eval()
        studio = train_v20.StudioMultiScaleGru(in_ch=train_v20.NUM_CHANNELS, hidden=16).eval()
        mean = np.zeros(train_v20.NUM_CHANNELS, dtype=np.float32)
        std = np.ones(train_v20.NUM_CHANNELS, dtype=np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            jvx9_path = tmp_dir / "live_causal_v20.jvxmodel"
            onnx_path = tmp_dir / "studio_temporal_v20.onnx"
            train_v20.export_jvx9(live, mean, std, jvx9_path)
            studio.norm_mean.copy_(torch.from_numpy(mean))
            studio.norm_std.copy_(torch.from_numpy(std))
            _onnx_kw = {"dynamo": False} if "dynamo" in inspect.signature(torch.onnx.export).parameters else {}
            torch.onnx.export(
                studio,
                torch.zeros(1, 16, train_v20.NUM_CHANNELS),
                str(onnx_path),
                input_names=["features"],
                output_names=["logits"],
                dynamic_axes={"features": {1: "T"}, "logits": {1: "T"}},
                opset_version=17,
                **_onnx_kw,
            )
            # Valid artifacts must pass verify_v20 (including T=1 dynamic shape and exact byte length)
            self.assertEqual(export_and_verify.verify_v20(tmp_dir), 0)

            # Truncated JVX9 payload must be rejected
            bad_dir = tmp_dir / "bad_trunc"
            bad_dir.mkdir()
            (bad_dir / "live_causal_v20.jvxmodel").write_bytes(jvx9_path.read_bytes()[:-4])
            (bad_dir / "studio_temporal_v20.onnx").write_bytes(onnx_path.read_bytes())
            with self.assertRaises(AssertionError):
                export_and_verify.verify_v20(bad_dir)

            # Non-finite stats or weights must fail fast in export_jvx9
            bad_std = std.copy()
            bad_std[0] = float("nan")
            with self.assertRaises(ValueError):
                train_v20.export_jvx9(live, mean, bad_std, tmp_dir / "bad.jvxmodel")


if __name__ == "__main__":
    unittest.main()
