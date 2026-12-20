#!/usr/bin/env python3
"""Unit tests + synthetic ffmpeg dry-run for gha_harvest_jumpscore_gaps_4ref_shard.py."""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gha_harvest_jumpscore_gaps_4ref_shard as mod


class TestJumpScoreGapHarvester(unittest.TestCase):
    def test_find_zero_jump_gap_segments_leading_interior_trailing(self) -> None:
        # Mimics real JumpScore video 4cc39ce825a87c97d628 with 8.24s lead, 4.08s mid gap, and 5.0s tail
        ts = [8.24, 8.76, 9.24, 10.0, 15.0, 15.5, 16.0]
        segs = mod.find_zero_jump_gap_segments(
            ts,
            duration_s=22.0,
            buffer_s=0.75,
            min_gap_s=3.0,
            max_seg_s=15.0,
            max_segments_per_video=4,
        )
        self.assertEqual(segs, [(0.0, 7.49), (10.75, 14.25), (16.75, 22.0)])

    def test_find_zero_jump_gap_segments_respects_buffer_and_max_len(self) -> None:
        # Interior gap 1.0..25.0 -> buffered 1.75..24.25 (22.5s) -> centered 15.0s slice = 5.5..20.5
        segs = mod.find_zero_jump_gap_segments(
            [1.0, 25.0],
            duration_s=26.0,
            buffer_s=0.75,
            min_gap_s=3.0,
            max_seg_s=15.0,
            max_segments_per_video=4,
        )
        self.assertEqual(len(segs), 1)
        self.assertAlmostEqual(segs[0][1] - segs[0][0], 15.0, places=3)
        self.assertGreaterEqual(segs[0][0], 1.75)
        self.assertLessEqual(segs[0][1], 24.25)

    def test_find_zero_jump_gap_segments_rejects_short_gaps(self) -> None:
        ts = [1.0, 2.0, 3.0, 4.0, 5.0]
        segs = mod.find_zero_jump_gap_segments(ts, duration_s=6.0, buffer_s=0.75, min_gap_s=3.0)
        self.assertEqual(segs, [])

    def test_find_zero_jump_gap_segments_caps_longest_and_sorts_chronologically(self) -> None:
        # 5 gaps of lengths 4.5s, 3.5s, 8.5s, 5.5s, 6.5s -> keep top 2 longest (8.5s, 6.5s) sorted by start
        ts = [5.25, 10.25, 20.25, 27.25, 35.25]
        segs = mod.find_zero_jump_gap_segments(
            ts, duration_s=36.0, buffer_s=0.75, min_gap_s=3.0, max_seg_s=15.0, max_segments_per_video=2
        )
        self.assertEqual(segs, [(11.0, 19.5), (28.0, 34.5)])

    def test_gate_accepts_rope_in_hand_zero_jump(self) -> None:
        ok, reason = mod.evaluate_rope_in_hand_zero_jump_gate(
            phys={"est_jumps": 0, "pose_prob": 0.08},
            dinoraft_prob=0.92,  # Real rope present! Must PASS.
            n_valid=120,
            valid_ratio=0.95,
        )
        self.assertTrue(ok)
        self.assertEqual(reason, "GOLD_HN_ROPE_IN_HAND_ZERO_JUMP_VERIFIED")

    def test_gate_rejects_hidden_jump_or_low_visibility_or_missing_ref4(self) -> None:
        ok1, r1 = mod.evaluate_rope_in_hand_zero_jump_gate(
            phys={"est_jumps": 1, "pose_prob": 0.12}, dinoraft_prob=0.80, n_valid=120, valid_ratio=0.95
        )
        self.assertFalse(ok1)
        self.assertIn("HIDDEN_JUMP_DETECTED", r1)

        ok2, r2 = mod.evaluate_rope_in_hand_zero_jump_gate(
            phys={"est_jumps": 0, "pose_prob": 0.45}, dinoraft_prob=0.80, n_valid=120, valid_ratio=0.95
        )
        self.assertFalse(ok2)
        self.assertIn("HIGH_POSE_JUMP_PROB", r2)

        ok3, r3 = mod.evaluate_rope_in_hand_zero_jump_gate(
            phys={"est_jumps": 0, "pose_prob": 0.05}, dinoraft_prob=0.80, n_valid=120, valid_ratio=0.40
        )
        self.assertFalse(ok3)
        self.assertIn("LOW_HUMAN_VISIBILITY", r3)

        ok4, r4 = mod.evaluate_rope_in_hand_zero_jump_gate(
            phys={"est_jumps": 0, "pose_prob": 0.05}, dinoraft_prob=None, n_valid=120, valid_ratio=0.95
        )
        self.assertFalse(ok4)
        self.assertEqual(r4, "REF4_DINORAFT_MISSING")

    def test_deterministic_clip_stem_uniqueness(self) -> None:
        s0 = mod.make_jumpscore_gap_clip_stem("00d77a68b4938f4e8761", "videos/a.mp4", 0, 1.0, 5.0)
        s1 = mod.make_jumpscore_gap_clip_stem("00d77a68b4938f4e8761", "videos/a.mp4", 1, 8.0, 12.0)
        self.assertNotEqual(s0, s1)
        self.assertTrue(s0.startswith("hn_jumpscore_gap_"))
        self.assertTrue(s0.isascii())

    def test_synthetic_ffmpeg_probe_and_trim_dry_run(self) -> None:
        if not shutil.which("ffmpeg"):
            self.skipTest("ffmpeg not installed in local sandbox")
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "synthetic.mp4"
            dst = Path(td) / "trimmed.mp4"
            cmd = [
                "ffmpeg",
                "-y",
                "-hide_banner",
                "-loglevel",
                "error",
                "-f",
                "lavfi",
                "-i",
                "testsrc=duration=6:size=180x320:rate=30",
                "-f",
                "lavfi",
                "-i",
                "anullsrc=r=16000:cl=mono",
                "-t",
                "6",
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                str(src),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, msg=res.stderr)

            dur = mod.probe_video_duration_s(src)
            self.assertAlmostEqual(dur, 6.0, delta=0.5)

            ok = mod.trim_video_segment(src, dst, 1.0, 4.5)
            self.assertTrue(ok)
            trimmed_dur = mod.probe_video_duration_s(dst)
            self.assertAlmostEqual(trimmed_dur, 3.5, delta=0.5)


if __name__ == "__main__":
    unittest.main()
