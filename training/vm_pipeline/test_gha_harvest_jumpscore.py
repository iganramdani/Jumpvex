#!/usr/bin/env python3
"""Unit tests for GHA 20-Job CPU Swarm Full 4-Referee VAR JumpScore Harvester."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

VM_DIR = Path(__file__).resolve().parent
REPO_ROOT = VM_DIR.parents[1]
if str(VM_DIR) not in sys.path:
    sys.path.insert(0, str(VM_DIR))

import gha_harvest_jumpscore_4ref_shard as js_mod  # noqa: E402
import jgt_v13_var_4referee_panel as var4_mod  # noqa: E402


class TestGhaHarvestJumpScore4Ref(unittest.TestCase):
    def test_parse_jumpscore_timestamps_and_max_filter(self) -> None:
        raw = "[0.28, 4.44, 5.0, 12.5, 99.8]"
        ts_all = js_mod.parse_jumpscore_timestamps(raw)
        self.assertEqual(ts_all, [0.28, 4.44, 5.0, 12.5, 99.8])

        ts_clipped = js_mod.parse_jumpscore_timestamps(raw, max_time_s=20.0)
        self.assertEqual(ts_clipped, [0.28, 4.44, 5.0, 12.5])

        self.assertEqual(js_mod.parse_jumpscore_timestamps(""), [])

    def test_build_timestamp_targets_peaks_align_exact(self) -> None:
        ts_ms = np.arange(0, 3000, 33, dtype=np.int64)
        targets = js_mod.build_timestamp_targets(ts_ms, [0.50, 1.50, 2.50], sigma_ms=65.0)
        self.assertEqual(targets.shape, (len(ts_ms),))
        self.assertGreaterEqual(float(np.min(targets)), 0.0)
        self.assertLessEqual(float(np.max(targets)), 1.0)
        # Peak near 1500 ms should be close to 1.0
        idx_1500 = int(np.argmin(np.abs(ts_ms - 1500)))
        self.assertGreater(float(targets[idx_1500]), 0.95)
        # Midpoint 1000 ms (500 ms away from peaks) should be near 0.0
        idx_1000 = int(np.argmin(np.abs(ts_ms - 1000)))
        self.assertLess(float(targets[idx_1000]), 0.01)

    def test_jumpscore_binary_gate_enforces_full_4ref(self) -> None:
        dec_pos = var4_mod.evaluate_clip_4ref(
            pose_prob=0.90, handle_prob=0.92, scale_confidence=0.90,
            whip_prob=0.85, audio_confidence=0.80, dinoraft_prob=0.94,
        )
        ok, reason = js_mod.evaluate_jumpscore_binary_gate(dec_pos, dinoraft_prob=0.94, valid_gt_count=12)
        self.assertTrue(ok, reason)
        self.assertEqual(reason, "GOLD_POSITIVE_4REF_JUMPSCORE_VERIFIED")

        # Missing Ref4 -> rejected
        ok_miss, reason_miss = js_mod.evaluate_jumpscore_binary_gate(dec_pos, dinoraft_prob=None, valid_gt_count=12)
        self.assertFalse(ok_miss)
        self.assertEqual(reason_miss, "REF4_DINORAFT_MISSING")

        # Too few verified jump timestamps -> rejected
        ok_few, reason_few = js_mod.evaluate_jumpscore_binary_gate(dec_pos, dinoraft_prob=0.94, valid_gt_count=2)
        self.assertFalse(ok_few)
        self.assertIn("TOO_FEW_GT_TIMESTAMPS", reason_few)

        # Ambiguous QUARANTINE verdict -> rejected (0% Silver)
        dec_amb = var4_mod.evaluate_clip_4ref(
            pose_prob=0.55, handle_prob=0.45, scale_confidence=0.80,
            whip_prob=0.45, audio_confidence=0.60, dinoraft_prob=0.45,
        )
        ok_amb, reason_amb = js_mod.evaluate_jumpscore_binary_gate(dec_amb, dinoraft_prob=0.45, valid_gt_count=12)
        self.assertFalse(ok_amb)
        self.assertIn("VAR_", reason_amb)

    def test_workflow_yaml_contains_20_parallel_swarm_and_3_jobs(self) -> None:
        wf = REPO_ROOT / ".github/workflows/harvest-4ref-swarm-20x.yml"
        self.assertTrue(wf.is_file())
        txt = wf.read_text(encoding="utf-8")
        for needle in ("fetch-ref4:", "harvest:", "merge:", "max-parallel: 20", "kaggle_merge_extra_train_master.py"):
            self.assertIn(needle, txt)



    def test_extract_matching_members_from_zip_handles_nested_paths(self) -> None:
        import tempfile, zipfile
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            zp = td_p / "videos.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("JumpScore/videos/aaa111.mp4", b"video-a")
                zf.writestr("videos/bbb222.mp4", b"video-b")
                zf.writestr("videos/ccc333.mp4", b"video-c")
            got = js_mod.extract_matching_members_from_zip(
                zp, ["videos/aaa111.mp4", "videos/ccc333.mp4"], td_p / "out"
            )
            self.assertEqual(set(got.keys()), {"videos/aaa111.mp4", "videos/ccc333.mp4"})
            self.assertEqual(got["videos/aaa111.mp4"].read_bytes(), b"video-a")
            self.assertEqual(got["videos/ccc333.mp4"].read_bytes(), b"video-c")

if __name__ == "__main__":
    unittest.main()
