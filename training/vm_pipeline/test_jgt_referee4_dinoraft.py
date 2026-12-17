#!/usr/bin/env python3
"""Unit and chaos tests for JGT-v13 Stage 5 Referee 4 (DINOv2-Small + RAFT-Small)."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import torch

PIPE_DIR = pathlib.Path(__file__).resolve().parent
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

    def test_colab_runner_compiles_cleanly(self) -> None:
        runner_path = PIPE_DIR / "colab_cli_jgt_referee4_dinoraft.py"
        src = runner_path.read_text(encoding="utf-8")
        compile(src, str(runner_path), "exec")


if __name__ == "__main__":
    unittest.main()
