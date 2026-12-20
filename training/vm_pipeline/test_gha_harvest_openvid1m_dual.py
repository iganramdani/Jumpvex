#!/usr/bin/env python3
"""Unit tests for gha_harvest_openvid1m_dual_4ref_shard.py."""

from __future__ import annotations

import csv
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gha_harvest_openvid1m_dual_4ref_shard as mod


class TestOpenVid1mDualHarvester(unittest.TestCase):
    def test_dual_classifier_routes_pos_and_hn_and_rejects_noise(self) -> None:
        self.assertEqual(
            mod.classify_dual_caption("A woman doing jump rope in a sunny park."),
            ("pos", "ov1m_pos_jump_rope"),
        )
        self.assertEqual(
            mod.classify_dual_caption("An athlete practicing skipping rope with fast footwork."),
            ("pos", "ov1m_pos_jump_rope"),
        )
        self.assertEqual(
            mod.classify_dual_caption("A man shadow boxing in front of a mirror."),
            ("hn", "ov1m_hn_shadow_boxing"),
        )
        self.assertEqual(
            mod.classify_dual_caption("A fitness trainer doing jumping jacks in a studio."),
            ("hn", "ov1m_hn_jumping_jacks"),
        )
        self.assertIsNone(
            mod.classify_dual_caption("Two boxers fighting each other in a boxing ring with a referee.")
        )
        self.assertIsNone(
            mod.classify_dual_caption("An animated 3D cartoon character doing jump rope.")
        )

    def test_build_dual_target_map_filters_duration_and_fps(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            c_path = Path(td) / "sample.csv"
            with open(c_path, "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["video", "caption", "aesthetic score", "motion score", "temporal consistency score", "camera motion", "frame", "fps", "seconds"])
                w.writerow(["p1.mp4", "A woman doing jump rope outdoors", "5.0", "4.0", "0.9", "static", "240", "30", "8.0"])
                w.writerow(["h1.mp4", "A man shadow boxing in a gym", "5.0", "4.0", "0.9", "static", "240", "30", "8.0"])
                w.writerow(["short.mp4", "A man doing jump rope", "5.0", "4.0", "0.9", "static", "60", "30", "2.0"])
                w.writerow(["lowfps.mp4", "A man doing jumping jacks", "5.0", "4.0", "0.9", "static", "100", "12", "8.3"])

            mp = mod.build_dual_target_map_from_csvs([c_path])
            self.assertEqual(set(mp.keys()), {"p1.mp4", "h1.mp4"})
            self.assertEqual(mp["p1.mp4"]["mode"], "pos")
            self.assertEqual(mp["h1.mp4"]["mode"], "hn")
            self.assertEqual(mp["p1.mp4"]["priority"], 3)

    def test_clip_stems_distinct_and_ascii(self) -> None:
        sp = mod.make_dual_clip_stem("pos", "ov1m_pos_jump_rope", "clip_1.mp4")
        sh = mod.make_dual_clip_stem("hn", "ov1m_hn_shadow_boxing", "clip_1.mp4")
        self.assertTrue(sp.startswith("pos_") and sp.isascii())
        self.assertTrue(sh.startswith("hn_") and sh.isascii())
        self.assertNotEqual(sp, sh)


if __name__ == "__main__":
    unittest.main()
