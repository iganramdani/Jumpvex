#!/usr/bin/env python3
"""Unit and chaos tests for JGT-v13 Stage 5 Referee 4 (DINOv2-Small + RAFT-Small)."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import torch

PIPE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))

import jgt_referee4_dinoraft as ref4


class TestJgtReferee4DinoRaft(unittest.TestCase):
    def test_raft_physics_stats_shape_and_finiteness(self) -> None:
        rng = np.random.default_rng(42)
        raft = np.abs(rng.normal(0.5, 0.2, size=(120, 4))).astype(np.float32)
        stats = ref4.extract_raft_physics_stats(raft)
        self.assertEqual(stats.shape, (ref4.RAFT_STATS_DIM,))
        self.assertTrue(np.all(np.isfinite(stats)))

    def test_chaos_nan_inf_and_empty_inputs(self) -> None:
        bad_raft = np.array([[np.nan, np.inf, -np.inf, 0.0]], dtype=np.float32)
        stats_bad = ref4.extract_raft_physics_stats(bad_raft)
        self.assertEqual(stats_bad.shape, (ref4.RAFT_STATS_DIM,))
        self.assertTrue(np.all(np.isfinite(stats_bad)))

        empty_stats = ref4.extract_raft_physics_stats(np.zeros((0, 4), dtype=np.float32))
        self.assertEqual(empty_stats.shape, (ref4.RAFT_STATS_DIM,))
        self.assertTrue(np.all(empty_stats == 0.0))

        seq, length = ref4.sanitize_sequence(
            np.full((500, ref4.DINO_DIM), np.nan, dtype=np.float32),
            ref4.DINO_DIM,
            max_len=64,
        )
        self.assertEqual(seq.shape, (64, ref4.DINO_DIM))
        self.assertEqual(length, 64)
        self.assertTrue(np.all(np.isfinite(seq)))

    def test_fusion_net_forward_and_backward(self) -> None:
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        dino_seqs = [rng.normal(size=(15, ref4.DINO_DIM)).astype(np.float32), rng.normal(size=(40, ref4.DINO_DIM)).astype(np.float32)]
        raft_seqs = [rng.normal(size=(30, ref4.RAFT_CHANNELS)).astype(np.float32), rng.normal(size=(90, ref4.RAFT_CHANNELS)).astype(np.float32)]
        stats = np.stack([ref4.extract_raft_physics_stats(r) for r in raft_seqs], axis=0)

        d_t, d_m = ref4.pad_batch_sequences(dino_seqs, ref4.DINO_DIM, max_len=64)
        r_t, r_m = ref4.pad_batch_sequences(raft_seqs, ref4.RAFT_CHANNELS, max_len=128)
        s_t = torch.from_numpy(stats)

        model = ref4.DinoRaftFusionNet()
        out = model(d_t, d_m, r_t, r_m, s_t)
        self.assertEqual(out["fused_logit"].shape, (2,))
        self.assertEqual(out["dino_logit"].shape, (2,))
        self.assertEqual(out["raft_logit"].shape, (2,))
        loss = out["fused_logit"].sum() + out["dino_logit"].sum() + out["raft_logit"].sum()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.all(torch.isfinite(p.grad)))

    def test_roc_auc_and_temperature_calibration(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        z = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=np.float32)
        self.assertAlmostEqual(ref4.compute_roc_auc(y, z), 1.0, places=6)
        t = ref4.calibrate_temperature(z, y)
        self.assertGreaterEqual(t, 0.5)
        self.assertLessEqual(t, 3.0)

    def test_decode_sampled_frames_timestamp_accumulator_fps_rates(self) -> None:
        from unittest import mock
        import cv2
        import extract_jgt_sym108_raft_dino as sym_ex

        class _FakeCap:
            def __init__(self, fps: float, dur_s: float = 10.0) -> None:
                self.fps = fps
                self.total = int(round(fps * dur_s))
                self.idx = -1
                self.grab_calls = 0
                self.retrieve_calls = 0
                self._frame = np.zeros((64, 64, 3), dtype=np.uint8)
                self._frame[:, :, 0] = 10   # B
                self._frame[:, :, 1] = 20   # G
                self._frame[:, :, 2] = 200  # R

            def isOpened(self) -> bool:
                return True

            def get(self, prop: int) -> float:
                if prop == cv2.CAP_PROP_FPS:
                    return self.fps
                return 0.0

            def grab(self) -> bool:
                self.idx += 1
                self.grab_calls += 1
                return self.idx < self.total

            def retrieve(self) -> tuple[bool, np.ndarray]:
                self.retrieve_calls += 1
                return True, self._frame

            def release(self) -> None:
                pass

        for src_fps in (24.0, 25.0, 30.0, 50.0, 60.0):
            fake = _FakeCap(fps=src_fps, dur_s=10.0)
            with mock.patch.object(cv2, "VideoCapture", return_value=fake):
                r_frames, r_times, d_frames = sym_ex.decode_sampled_frames(
                    pathlib.Path("dummy.mp4"),
                    raft_fps=15.0,
                    raft_size=256,
                    dino_fps=5.0,
                    dino_size=224,
                )
            # 10s @ 15 FPS -> ~150 RAFT frames, 5 FPS -> ~50 DINO frames (exact 150/50 on 30/50/60/25/24)
            self.assertAlmostEqual(len(r_frames) / 10.0, 15.0, delta=0.5, msg=f"src_fps={src_fps}")
            self.assertAlmostEqual(len(d_frames) / 10.0, 5.0, delta=0.3, msg=f"src_fps={src_fps}")
            self.assertEqual(len(r_frames), len(r_times))
            self.assertEqual(r_frames[0].shape, (256, 256, 3))
            self.assertEqual(d_frames[0].shape, (224, 224, 3))
            # Verify BGR->RGB conversion preserved R=200 at channel 0
            self.assertEqual(int(r_frames[0][0, 0, 0]), 200)
            self.assertEqual(int(r_frames[0][0, 0, 2]), 10)
            # Verify grab/retrieve skipped unneeded frames (retrieve_calls < total)
            self.assertLess(fake.retrieve_calls, fake.total)


if __name__ == "__main__":
    unittest.main()
