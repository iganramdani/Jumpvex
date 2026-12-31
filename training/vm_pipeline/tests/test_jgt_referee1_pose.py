#!/usr/bin/env python3
"""Unit tests for JGT-v13 Referee 1 (Pose & Body Rhythm, 37-ch) loader and feature extractor."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import unittest

import numpy as np
import torch

PIPE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))

import jgt_referee1_pose as ref1


class TestJgtReferee1Pose(unittest.TestCase):
    def test_count_to_pose_prob_matches_oof_calibration(self) -> None:
        self.assertEqual(ref1.count_to_pose_prob(0.0), 0.0)
        self.assertAlmostEqual(ref1.count_to_pose_prob(0.0062, tau=2.0), 0.003095, places=5)
        self.assertGreater(ref1.count_to_pose_prob(10.0, tau=2.0), 0.99)

    def test_extract_37ch_and_ensemble_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            tsv = tmp / "sample.tsv"
            lines = ["# Jumpvex 17-landmark pose TSV\n"]
            for i in range(60):
                ts_ms = int(round(i * 1000.0 / 30.0))
                y_off = 0.05 * np.sin(2.0 * np.pi * i / 12.0)
                toks = [f"{ts_ms}"]
                for lm in ref1.JUMPVEX_17_LANDMARKS:
                    base_y = 0.3 if "SHOULDER" in lm or lm == "NOSE" else (0.55 if "HIP" in lm else 0.85)
                    toks.append(f"{lm}:0.5000,{base_y + y_off:.4f},0.95")
                lines.append("\t".join(toks) + "\n")
            tsv.write_text("".join(lines), encoding="utf-8")

            feats = ref1.extract_clip_features_37ch(tsv, wav_path=None, dur_s=2.0)
            self.assertEqual(feats.shape, (61, ref1.FEATURE_DIM))
            self.assertTrue(np.all(np.isfinite(feats)))

            # Save synthetic 2-fold checkpoint bundle and verify load + inference
            m0 = ref1.JumpvexTeacherNet(in_dim=ref1.FEATURE_DIM).eval()
            ckpt_file = tmp / "jgt_v13_full1656_checkpoints.pt"
            torch.save(
                {
                    "folds": [
                        {
                            "fold": 0,
                            "state_dict": m0.state_dict(),
                            "mean": np.zeros(ref1.FEATURE_DIM, dtype=np.float32),
                            "std": np.ones(ref1.FEATURE_DIM, dtype=np.float32),
                        },
                        {
                            "fold": 1,
                            "state_dict": m0.state_dict(),
                            "mean": np.zeros(ref1.FEATURE_DIM, dtype=np.float32),
                            "std": np.ones(ref1.FEATURE_DIM, dtype=np.float32),
                        },
                    ]
                },
                ckpt_file,
            )
            ens = ref1.load_ref1_ensemble(ckpt_file, device="cpu")
            self.assertEqual(len(ens), 2)
            out = ref1.predict_ref1_ensemble(ens, feats)
            self.assertEqual(out["num_folds"], 2)
            self.assertEqual(out["pred_rate_30hz"].shape, (61,))
            self.assertTrue(0.0 <= out["pose_prob"] <= 1.0)

    def test_pixel_tsv_auto_normalizes_to_match_unit_tsv(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            tsv_norm = tmp / "norm.tsv"
            tsv_px = tmp / "px.tsv"
            w, h = 720, 1280
            lines_norm = ["# Jumpvex 17-landmark pose TSV\n"]
            lines_px = ["# Jumpvex 17-landmark pose TSV\n"]
            for i in range(60):
                ts_ms = int(round(i * 1000.0 / 30.0))
                y_off = 0.04 * np.sin(2.0 * np.pi * i / 12.0)
                x_off = 0.02 * np.cos(2.0 * np.pi * i / 15.0)
                toks_n = [f"{ts_ms}"]
                toks_p = [f"{ts_ms}"]
                for lm in ref1.JUMPVEX_17_LANDMARKS:
                    base_x = 0.45 if "LEFT" in lm else (0.55 if "RIGHT" in lm else 0.50)
                    base_y = 0.25 if "SHOULDER" in lm or lm == "NOSE" else (0.50 if "HIP" in lm else 0.80)
                    nx = base_x + x_off
                    ny = base_y + y_off
                    toks_n.append(f"{lm}:{nx:.6f},{ny:.6f},0.950")
                    toks_p.append(f"{lm}:{nx * w:.4f},{ny * h:.4f},0.950,0.00")
                lines_norm.append("\t".join(toks_n) + "\n")
                lines_px.append("\t".join(toks_p) + "\n")
            tsv_norm.write_text("".join(lines_norm), encoding="utf-8")
            tsv_px.write_text("".join(lines_px), encoding="utf-8")

            f_norm = ref1.extract_clip_features_37ch(tsv_norm, wav_path=None, dur_s=2.0)
            f_px = ref1.extract_clip_features_37ch(tsv_px, wav_path=None, dur_s=2.0, frame_size=(w, h))
            np.testing.assert_allclose(f_px, f_norm, atol=1e-4, rtol=1e-4)
            # Also confirm fallback when frame_size=None avoids 1,000x explosion (hip_y/ank_y stay near f_norm).
            f_px_fallback = ref1.extract_clip_features_37ch(tsv_px, wav_path=None, dur_s=2.0)
            self.assertTrue(np.all(np.isfinite(f_px_fallback)))
            np.testing.assert_allclose(f_px_fallback[:, 0], f_norm[:, 0], atol=1e-2)
            np.testing.assert_allclose(f_px_fallback[:, 2], f_norm[:, 2], atol=1e-2)


if __name__ == "__main__":
    unittest.main()
