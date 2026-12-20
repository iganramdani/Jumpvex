#!/usr/bin/env python3
"""Unit tests for gha_harvest_pexels_portrait_hn_4ref_shard.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gha_harvest_pexels_portrait_hn_4ref_shard as mod


class TestPexelsPortraitHNHarvester(unittest.TestCase):
    def test_select_best_portrait_video_file_prefers_960p_and_rejects_landscape_or_slowmo(self) -> None:
        files = [
            {"file_type": "video/mp4", "width": 1920, "height": 1080, "fps": 30, "link": "https://cdn/land.mp4"},
            {"file_type": "video/mp4", "width": 1080, "height": 1920, "fps": 120, "link": "https://cdn/slowmo.mp4"},
            {"file_type": "video/mp4", "width": 2160, "height": 3840, "fps": 30, "link": "https://cdn/4k.mp4"},
            {"file_type": "video/mp4", "width": 540, "height": 960, "fps": 30, "link": "https://cdn/960p.mp4"},
            {"file_type": "video/mp4", "width": 1080, "height": 1920, "fps": 30, "link": "https://cdn/1080p.mp4"},
        ]
        chosen = mod.select_best_portrait_video_file(files)
        self.assertIsNotNone(chosen)
        self.assertEqual(chosen["link"], "https://cdn/960p.mp4")

    def test_select_best_portrait_video_file_returns_none_if_only_landscape(self) -> None:
        files = [
            {"file_type": "video/mp4", "width": 1280, "height": 720, "fps": 30, "link": "https://cdn/land.mp4"},
        ]
        self.assertIsNone(mod.select_best_portrait_video_file(files))

    def test_rope_slug_filter_catches_jump_rope_urls(self) -> None:
        self.assertIsNotNone(mod.ROPE_SLUG_RE.search("https://www.pexels.com/video/man-doing-jump-rope-123/"))
        self.assertIsNotNone(mod.ROPE_SLUG_RE.search("https://www.pexels.com/video/woman-skipping-rope-456/"))
        self.assertIsNone(mod.ROPE_SLUG_RE.search("https://www.pexels.com/video/boxer-shadow-boxing-789/"))

    def test_deterministic_clip_stem(self) -> None:
        a = mod.make_pexels_hn_clip_stem("pexels_hn_shadow_boxing", 4626456)
        b = mod.make_pexels_hn_clip_stem("pexels_hn_shadow_boxing", 4626456)
        c = mod.make_pexels_hn_clip_stem("pexels_hn_shadow_boxing", 4626457)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)
        self.assertTrue(a.startswith("hn_"))
        self.assertTrue(a.isascii())


if __name__ == "__main__":
    unittest.main()
