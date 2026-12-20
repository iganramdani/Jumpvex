#!/usr/bin/env python3
"""Unit tests for gha_harvest_commercial_portrait_hn_4ref_shard.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gha_harvest_commercial_portrait_hn_4ref_shard as mod


class TestCommercialPortraitHNHarvester(unittest.TestCase):
    def test_commercial_safe_license_filter(self) -> None:
        self.assertTrue(mod.is_commercial_safe_license("CC0"))
        self.assertTrue(mod.is_commercial_safe_license("Public domain"))
        self.assertTrue(mod.is_commercial_safe_license("PD-USGov"))
        self.assertTrue(mod.is_commercial_safe_license("CC BY 4.0"))
        self.assertTrue(mod.is_commercial_safe_license("CC BY-SA 3.0"))

        self.assertFalse(mod.is_commercial_safe_license("CC BY-NC 4.0"))
        self.assertFalse(mod.is_commercial_safe_license("CC BY-NC-SA 4.0"))
        self.assertFalse(mod.is_commercial_safe_license("NonCommercial 2.0"))
        self.assertFalse(mod.is_commercial_safe_license("Fair use"))
        self.assertFalse(mod.is_commercial_safe_license("All rights reserved"))
        self.assertFalse(mod.is_commercial_safe_license(""))

    def test_parse_k600_tar_url_index(self) -> None:
        sample = (
            "https://s3.amazonaws.com/kinetics/600/val/aerobics.tar.gz\n"
            "https://s3.amazonaws.com/kinetics/600/val/punching%20person%20%28boxing%29.tar.gz\n"
            "https://s3.amazonaws.com/kinetics/600/val/hula%20hooping.tar.gz\n"
        )
        idx = mod.parse_k600_tar_url_index(sample)
        self.assertEqual(idx["aerobics"], "https://s3.amazonaws.com/kinetics/600/val/aerobics.tar.gz")
        self.assertEqual(
            idx["punching person (boxing)"],
            "https://s3.amazonaws.com/kinetics/600/val/punching%20person%20%28boxing%29.tar.gz",
        )
        self.assertIn("hula hooping", idx)

    def test_extract_youtube_id_and_clip_stem(self) -> None:
        self.assertEqual(mod.extract_youtube_id("abc123XYZ_-000010_000020.mp4"), "")
        self.assertEqual(mod.extract_youtube_id("abc123XYZ_-_000010_000020.mp4"), "abc123XYZ_-")
        s1 = mod.make_commercial_hn_clip_stem("k600p_aerobics", "abc123XYZ_-_000010_000020.mp4")
        s2 = mod.make_commercial_hn_clip_stem("k600p_aerobics", "def456UVW_-_000010_000020.mp4")
        self.assertNotEqual(s1, s2)
        self.assertTrue(s1.startswith("hn_"))
        self.assertTrue(s1.isascii())


if __name__ == "__main__":
    unittest.main()
