import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import extract_poses  # noqa: E402
import train_v18  # noqa: E402


class TestVerifiedGroups(unittest.TestCase):
    def test_pairs_share_group_and_holdout_alias_is_rejected(self):
        import io
        groups = extract_poses.read_verified_groups(io.StringIO(
            "filename,athlete_group\na.mp4,athlete-a\n"), {"reserved.mp4"})
        self.assertEqual(groups["a.mp4"], groups["a.mp4#mlkit"])
        with self.assertRaises(ValueError):
            extract_poses.read_verified_groups(io.StringIO(
                "filename,athlete_group\nreserved.mp4#mlkit,athlete-a\n"), {"reserved.mp4"})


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

    def test_p2r02_audio_ch16_ch17_strict_causality_and_no_future_leakage(self):
        import tempfile
        import wave
        import numpy as np

        # Part 1: Direct hpss_subband_isolate_causal zero-future-leakage check
        n = 128
        imp_a = [0.02] * n
        who_a = [0.01] * n
        imp_a[20] = 1.40
        who_a[50] = 1.10
        imp_a[55] = 1.30
        imp_b = list(imp_a)
        who_b = list(who_a)
        for i in range(61, n):
            imp_b[i] = 4.50
            who_b[i] = 3.80
        oi_a, ow_a, og_a = extract_poses.hpss_subband_isolate_causal(
            imp_a, who_a, hpss_window=11, coincidence_window=9, min_impact_perc=0.02, min_whoosh_perc=0.02
        )
        oi_b, ow_b, og_b = extract_poses.hpss_subband_isolate_causal(
            imp_b, who_b, hpss_window=11, coincidence_window=9, min_impact_perc=0.02, min_whoosh_perc=0.02
        )
        self.assertTrue(np.array_equal(oi_a[:61], oi_b[:61]))
        self.assertTrue(np.array_equal(ow_a[:61], ow_b[:61]))
        self.assertTrue(np.array_equal(og_a[:61], og_b[:61]))
        self.assertAlmostEqual(float(og_a[20]), 0.0, places=5)
        self.assertGreater(float(og_a[55]), 0.5)

        # Part 2: End-to-end WAV ch16/ch17 strict causality (identical 0..1.5s, divergent 1.5..3.0s)
        sr = 16000
        total_n = sr * 3
        t = np.arange(total_n, dtype=np.float64) / sr
        sig_a = np.zeros(total_n, dtype=np.float64)
        for center in (0.40, 0.95):
            w_env = np.exp(-0.5 * ((t - center) / 0.008) ** 2)
            i_env = np.exp(-0.5 * ((t - (center + 0.015)) / 0.012) ** 2)
            sig_a += 0.55 * w_env * np.sin(2.0 * np.pi * 4200.0 * t)
            sig_a += 0.55 * i_env * np.sin(2.0 * np.pi * 130.0 * t)
        sig_b = sig_a.copy()
        rng = np.random.default_rng(42)
        split = int(1.50 * sr)
        sig_b[split:] += 0.70 * rng.standard_normal(total_n - split)

        def write_wav(path: Path, samples: np.ndarray) -> None:
            pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(pcm.tobytes())

        with tempfile.TemporaryDirectory() as td:
            wa = Path(td) / "a.wav"
            wb = Path(td) / "b.wav"
            write_wav(wa, sig_a)
            write_wav(wb, sig_b)
            ts_a, whip_a, mad_a = extract_poses.compute_audio_200hz_features(wa)
            ts_b, whip_b, mad_b = extract_poses.compute_audio_200hz_features(wb)
            self.assertTrue(np.array_equal(ts_a, ts_b))
            # All STFT frames whose 256-sample window (16ms) finishes strictly before 1.50s
            mask = ts_a <= 1450.0
            self.assertGreater(int(mask.sum()), 200)
            self.assertEqual(float(np.max(np.abs(whip_a[mask] - whip_b[mask]))), 0.0)
            self.assertEqual(float(np.max(np.abs(mad_a[mask] - mad_b[mask]))), 0.0)
            self.assertGreater(float(whip_a[mask].max()), 0.1)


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


class TestV19PipelineAI05(unittest.TestCase):
    def test_ai05_mlkit_domain_projection_masks_3d_z_and_preserves_20ch_schema(self):
        import numpy as np

        t_len = 90
        ts = np.arange(t_len, dtype=np.int64) * 33
        feats = np.zeros((t_len, extract_poses.NUM_CHANNELS), dtype=np.float32)
        phase = np.linspace(0.0, 6.0 * np.pi, t_len, dtype=np.float32)
        feats[:, 0] = 0.25 * np.maximum(0.0, np.sin(phase))
        feats[:, 2] = 0.22 * np.maximum(0.0, np.sin(phase))
        feats[:, 3] = 0.22 * np.maximum(0.0, np.sin(phase))
        feats[:, 12] = 0.65 * np.cos(phase)  # non-zero MediaPipe 3D wrist Z delta
        feats[:, 15] = 0.82

        mlkit_feats = extract_poses.synthesize_mlkit_domain_features(ts, feats, seed=42)
        self.assertEqual(mlkit_feats.shape, (t_len, extract_poses.NUM_CHANNELS))
        self.assertTrue(np.isfinite(mlkit_feats).all())
        self.assertAlmostEqual(float(np.abs(mlkit_feats[:, 12]).max()), 0.0, places=6)
        self.assertGreaterEqual(float(mlkit_feats[:, 15].min()), 0.0)
        self.assertLessEqual(float(mlkit_feats[:, 15].max()), 1.0)

    def test_ai05_jvf8_mixed_backbone_roundtrip_preserves_has_3d_flag(self):
        import tempfile
        import numpy as np

        with tempfile.TemporaryDirectory() as tmp:
            bin_path = Path(tmp) / "mixed.jvxbin"
            ts = np.arange(32, dtype=np.int64) * 33
            f_mp = np.ones((32, extract_poses.NUM_CHANNELS), dtype=np.float32) * 0.2
            f_ml = f_mp.copy()
            f_ml[:, 12] = 0.0
            records = [
                {"name": "clip1.mp4", "ts": ts, "feats": f_mp, "gt_jumps": 4, "is_ijrc": 0, "has_3d": 1},
                {"name": "clip1.mp4#mlkit", "ts": ts, "feats": f_ml, "gt_jumps": 4, "is_ijrc": 0, "has_3d": 0},
            ]
            extract_poses.write_features_v18_jvxbin(bin_path, records)
            loaded = train_v18.load_features_v18(bin_path)
            self.assertEqual(len(loaded), 2)
            self.assertIs(loaded[0]["has_3d"], True)
            self.assertIs(loaded[1]["has_3d"], False)
            self.assertEqual(loaded[1]["name"], "clip1.mp4#mlkit")

    def test_ai05_train_mixed_backbone_smoke_and_split_metrics(self):
        import json
        import tempfile
        import numpy as np
        import export_and_verify

        t_len = 120
        ts = np.arange(t_len, dtype=np.int64) * 33
        phase = np.linspace(0.0, 12.0 * np.pi, t_len, dtype=np.float32)
        base = np.zeros((t_len, extract_poses.NUM_CHANNELS), dtype=np.float32)
        base[:, 0] = 0.30 * np.maximum(0.0, np.sin(phase))
        base[:, 2] = 0.25 * np.maximum(0.0, np.sin(phase))
        base[:, 3] = 0.25 * np.maximum(0.0, np.sin(phase))
        base[:, 12] = 0.45 * np.sin(phase)
        base[:, 13] = 0.65
        base[:, 14] = 0.30
        base[:, 15] = 0.90
        base[:, 16] = 0.25 * np.maximum(0.0, np.sin(phase))
        base[:, 17] = 1.20 * np.maximum(0.0, np.sin(phase))

        ml_feats = extract_poses.synthesize_mlkit_domain_features(ts, base, seed=7)
        records = [
            {"name": "v1.mp4", "ts": ts, "feats": base.copy(), "gt_jumps": 6, "is_ijrc": 0, "has_3d": True},
            {"name": "v2.mp4", "ts": ts, "feats": base.copy(), "gt_jumps": 6, "is_ijrc": 0, "has_3d": True},
            {"name": "v1.mp4#mlkit", "ts": ts, "feats": ml_feats.copy(), "gt_jumps": 6, "is_ijrc": 0, "has_3d": False},
            {"name": "v2.mp4#mlkit", "ts": ts, "feats": ml_feats.copy(), "gt_jumps": 6, "is_ijrc": 0, "has_3d": False},
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_dir = tmp_dir / "models"
            golden_path = tmp_dir / "golden_vectors_v18.json"
            ckpt_dir = tmp_dir / "ckpt"
            metrics = train_v18.train_models(
                records=records,
                epochs=1,
                out_dir=out_dir,
                golden_path=golden_path,
                ckpt_dir=ckpt_dir,
                batch_size=4,
                mixed_backbone=True,
            )
            metrics_file = ckpt_dir / "last_metrics.json"
            self.assertTrue(metrics_file.exists())
            parsed = json.loads(metrics_file.read_text(encoding="utf-8"))
            for key in ("live_vol_acc", "studio_vol_acc", "mlkit_live_vol_acc", "mlkit_studio_vol_acc"):
                self.assertIn(key, metrics)
                self.assertIn(key, parsed)
            self.assertEqual(export_and_verify.verify(out_dir, golden_path), 0)



class TestAnkleStanceWidthNormCh19(unittest.TestCase):
    def test_ch19_schema_name_and_calculation(self):
        import tempfile

        self.assertEqual(extract_poses.NUM_CHANNELS, 24)
        self.assertEqual(extract_poses.CHANNEL_NAMES[19], "ankleStanceWidthNorm")

        # Row 0: normal stance |120 - 200| / 100 = 0.8
        # Row 1: extreme stance |0 - 800| / 100 = 8.0 -> clipped to 6.0
        # Row 2..4: NaN left ankle; dropout hold covers 2 frames (rows 2, 3), expires at row 4 -> 0.0
        rows = [
            "0\tOPT:50.0\tLEFT_SHOULDER:140,100,0.95,0\tRIGHT_SHOULDER:180,100,0.95,0"
            "\tLEFT_HIP:145,200,0.95,0\tRIGHT_HIP:175,200,0.95,0"
            "\tLEFT_ANKLE:120,340,0.95,0\tRIGHT_ANKLE:200,340,0.95,0",
            "33\tOPT:50.0\tLEFT_SHOULDER:140,100,0.95,0\tRIGHT_SHOULDER:180,100,0.95,0"
            "\tLEFT_HIP:145,200,0.95,0\tRIGHT_HIP:175,200,0.95,0"
            "\tLEFT_ANKLE:0,340,0.95,0\tRIGHT_ANKLE:800,340,0.95,0",
            "66\tOPT:50.0\tLEFT_SHOULDER:140,100,0.95,0\tRIGHT_SHOULDER:180,100,0.95,0"
            "\tLEFT_HIP:145,200,0.95,0\tRIGHT_HIP:175,200,0.95,0"
            "\tLEFT_ANKLE:nan,340,0.95,0\tRIGHT_ANKLE:200,340,0.95,0",
            "99\tOPT:50.0\tLEFT_SHOULDER:140,100,0.95,0\tRIGHT_SHOULDER:180,100,0.95,0"
            "\tLEFT_HIP:145,200,0.95,0\tRIGHT_HIP:175,200,0.95,0"
            "\tLEFT_ANKLE:nan,340,0.95,0\tRIGHT_ANKLE:200,340,0.95,0",
            "132\tOPT:50.0\tLEFT_SHOULDER:140,100,0.95,0\tRIGHT_SHOULDER:180,100,0.95,0"
            "\tLEFT_HIP:145,200,0.95,0\tRIGHT_HIP:175,200,0.95,0"
            "\tLEFT_ANKLE:nan,340,0.95,0\tRIGHT_ANKLE:200,340,0.95,0",
        ]
        # Also test frame-0 missing ankle directly -> 0.0 immediately
        missing_rows = [
            "0\tOPT:50.0\tLEFT_SHOULDER:140,100,0.95,0\tRIGHT_SHOULDER:180,100,0.95,0"
            "\tLEFT_HIP:145,200,0.95,0\tRIGHT_HIP:175,200,0.95,0"
            "\tLEFT_ANKLE:nan,340,0.95,0\tRIGHT_ANKLE:200,340,0.95,0",
        ]

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            pose_tsv = tmp_dir / "stance.tsv"
            pose_tsv.write_text("\n".join(rows) + "\n", encoding="utf-8")
            missing_tsv = tmp_dir / "missing.tsv"
            missing_tsv.write_text("\n".join(missing_rows) + "\n", encoding="utf-8")
            dummy_wav = tmp_dir / "none.wav"

            ts, feats = extract_poses.extract_20ch_from_pose_tsv(pose_tsv, dummy_wav, 640, 480)
            self.assertEqual(len(ts), 5)
            self.assertAlmostEqual(float(feats[0, 19]), 0.8, places=5)
            self.assertAlmostEqual(float(feats[1, 19]), 6.0, places=5)
            self.assertAlmostEqual(float(feats[4, 19]), 0.0, places=5)

            ts_m, feats_m = extract_poses.extract_20ch_from_pose_tsv(missing_tsv, dummy_wav, 640, 480)
            self.assertEqual(len(ts_m), 1)
            self.assertAlmostEqual(float(feats_m[0, 19]), 0.0, places=5)


if __name__ == "__main__":
    unittest.main()
