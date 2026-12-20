#!/usr/bin/env python3
"""Unit tests for Wave 3 Pos Harvester (Kinetics-700-2020 + UCF-101 + wan_skipping_rope)."""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from training.vm_pipeline import gha_harvest_pos_wave3_k700_ucf_4ref_shard as w3


class TestWave3PosK700UcfHarvester(unittest.TestCase):
    def test_extract_youtube_id_handles_kinetics_and_prefix(self) -> None:
        self.assertEqual(w3.extract_youtube_id("skipping rope/E7_D6tah4EU_000036_000046.mp4"), "E7_D6tah4EU")
        self.assertEqual(w3.extract_youtube_id("v_9MHjWwTRBGY_cut1.mp4"), "9MHjWwTRBGY")
        self.assertIsNone(w3.extract_youtube_id("v_JumpRope_g08_c05.avi"))

    def test_4layer_anti_duplicate_blocks_k600_countix_intra_and_leak(self) -> None:
        k700_rows_by_split = [
            (
                "train",
                "https://s3.amazonaws.com/kinetics/700_2020/train/k700_train_549.tar.gz",
                [
                    {"youtube_id": "K600DUP1234", "time_start": "10", "time_end": "20"},
                    {"youtube_id": "CNTXDUP5678", "time_start": "5", "time_end": "15"},
                    {"youtube_id": "NEWCLIP0001", "time_start": "12", "time_end": "22"},
                    {"youtube_id": "NEWCLIP0001", "time_start": "30", "time_end": "40"},  # intra-split dup
                ],
            ),
            (
                "val",
                "https://s3.amazonaws.com/kinetics/700_2020/val/k700_val_549.tar.gz",
                [
                    {"youtube_id": "NEWCLIP0001", "time_start": "12", "time_end": "22"},  # cross-split dup
                    {"youtube_id": "NEWVAL00002", "time_start": "1", "time_end": "11"},
                ],
            ),
        ]
        ucf_members = [
            "UCF-101/JumpRope/v_JumpRope_g01_c01.avi",
            "UCF-101/JumpRope/v_JumpRope_g02_c02.avi",
        ]
        wan_files = ["0.mp4", "1.mp4"]

        tasks, stats = w3.filter_and_dedup_wave3_tasks(
            k700_rows_by_split=k700_rows_by_split,
            ucf101_members=ucf_members,
            wan_files=wan_files,
            forbidden_yt_ids={"K600DUP1234", "CNTXDUP5678"},
            forbidden_stems={"v_JumpRope_g01_c01"},
        )
        self.assertEqual(stats["k700_kept"], 2)
        self.assertEqual(stats["k700_skipped_dup_or_leak"], 4)
        self.assertEqual(stats["ucf101_kept"], 1)
        self.assertEqual(stats["ucf101_skipped_dup_or_leak"], 1)
        self.assertEqual(stats["wan_kept"], 2)
        self.assertEqual(len(tasks), 5)
        stems = [t["clip_stem"] for t in tasks]
        self.assertEqual(len(stems), len(set(stems)))
        for s in stems:
            self.assertTrue(s.isascii())

    def test_content_sha256_detects_identical_bytes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p1 = Path(td) / "a.mp4"
            p2 = Path(td) / "b.mp4"
            p3 = Path(td) / "c.mp4"
            p1.write_bytes(b"identical-video-payload")
            p2.write_bytes(b"identical-video-payload")
            p3.write_bytes(b"different-video-payload")
            self.assertEqual(w3.compute_file_sha256(p1), w3.compute_file_sha256(p2))
            self.assertNotEqual(w3.compute_file_sha256(p1), w3.compute_file_sha256(p3))


if __name__ == "__main__":
    unittest.main()
