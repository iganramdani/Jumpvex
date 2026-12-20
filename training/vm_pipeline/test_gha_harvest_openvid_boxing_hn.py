#!/usr/bin/env python3
"""Unit tests for gha_harvest_openvid_boxing_hn_4ref_shard.py."""

from __future__ import annotations

import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gha_harvest_openvid_boxing_hn_4ref_shard as mod


class TestOpenVidBoxingHnHarvester(unittest.TestCase):
    def test_caption_classifier_accepts_batch_a_and_rejects_rope_and_crowd(self) -> None:
        self.assertEqual(
            mod.classify_batch_a_caption("A man is shadow boxing in a bright gym with static camera."),
            "openvid_hn_shadow_boxing",
        )
        self.assertEqual(
            mod.classify_batch_a_caption("A woman hitting a punching bag during a solo workout."),
            "openvid_hn_punching_bag",
        )
        self.assertEqual(
            mod.classify_batch_a_caption("An athlete doing jumping jacks in a living room."),
            "openvid_hn_jumping_jacks",
        )
        self.assertIsNone(
            mod.classify_batch_a_caption("A boxer doing jump rope training before shadow boxing.")
        )
        self.assertIsNone(
            mod.classify_batch_a_caption("Two boxers fighting each other inside a boxing ring with a crowd.")
        )
        self.assertIsNone(
            mod.classify_batch_a_caption("An animated 3D character doing jumping jacks.")
        )

    def test_parse_part_map_respects_unsplit_parts_only(self) -> None:
        payload = [
            {"part1": ["a.mp4", "b.mp4"]},
            {"part14": ["c.mp4"]},
            {"part15": ["d.mp4"]},
        ]
        mp = mod.parse_openvid_part_map(payload)
        self.assertEqual(mp, {"a.mp4": 1, "b.mp4": 1, "c.mp4": 14})

    def test_build_index_prioritizes_static_and_balances_archetypes(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            td_path = Path(td)
            j_path = td_path / "OpenVidHD.json"
            c_path = td_path / "OpenVidHD.csv"
            j_path.write_text(
                json.dumps([{"part1": ["v1.mp4", "v2.mp4", "v3.mp4", "v4.mp4", "v5.mp4"]}]),
                encoding="utf-8",
            )
            with open(c_path, "w", encoding="utf-8", newline="") as fh:
                w = csv.writer(fh)
                w.writerow(["video", "caption", "aesthetic score", "motion score", "temporal consistency score", "camera motion", "frame", "fps", "seconds"])
                w.writerow(["v1.mp4", "A man shadow boxing outdoors", "5.0", "4.0", "0.9", "panning", "240", "30", "8.0"])
                w.writerow(["v2.mp4", "A woman shadow boxing indoors", "5.0", "3.0", "0.9", "static", "240", "30", "8.0"])
                w.writerow(["v3.mp4", "A man doing jumping jacks", "5.0", "5.0", "0.9", "static", "240", "30", "8.0"])
                w.writerow(["v4.mp4", "A man doing jump rope and shadow boxing", "5.0", "5.0", "0.9", "static", "240", "30", "8.0"])
                w.writerow(["v5.mp4", "A woman hitting a punching bag", "5.0", "2.0", "0.9", "static", "60", "30", "2.0"])

            rows = mod.build_openvid_batch_a_index(j_path, c_path, max_total_clips=10)
            vids = [r["video"] for r in rows]
            # v4 rejected (jump rope), v5 rejected (< 4s), v2 prioritized before v1 (static > panning)
            self.assertEqual(set(vids), {"v1.mp4", "v2.mp4", "v3.mp4"})
            self.assertLess(vids.index("v2.mp4"), vids.index("v1.mp4"))

    def test_clip_stem_deterministic_ascii(self) -> None:
        s1 = mod.make_openvid_hn_clip_stem("openvid_hn_shadow_boxing", "clip_123.mp4")
        s2 = mod.make_openvid_hn_clip_stem("openvid_hn_shadow_boxing", "clip_123.mp4")
        self.assertEqual(s1, s2)
        self.assertTrue(s1.isascii())
        self.assertTrue(s1.startswith("hn_openvid_hn_shadow_boxing_"))


if __name__ == "__main__":
    unittest.main()
