#!/usr/bin/env python3
"""Unit tests for Pre-Train Dataset & Global AI 4-Referee Audit module."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import sys
_VM_PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(_VM_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(_VM_PIPELINE_DIR))

import dataset_audit as da


class TestDatasetAudit(unittest.TestCase):
    def test_audit_manifest_and_summary_table(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            man_path = Path(td) / "extra_train_master_manifest.json"
            man_path.write_text(
                json.dumps(
                    {
                        "silver_tier_enabled": False,
                        "clips": [
                            {
                                "name": "clip_pos_ok.mp4",
                                "gt_jumps": 12,
                                "var_audit": {
                                    "eff_w": 720,
                                    "eff_h": 1280,
                                    "pose_prob": 0.95,
                                    "ref2_handle_prob": 0.88,
                                    "ref3_whip_prob": 0.72,
                                    "ref4_dinoraft_prob": 0.94,
                                    "var_prob": 0.91,
                                },
                            },
                            {
                                "name": "clip_pos_no_ref2.mp4",
                                "gt_jumps": 10,
                                "var_audit": {
                                    "eff_w": 1280,
                                    "eff_h": 720,
                                    "pose_prob": 0.93,
                                    "ref2_handle_prob": None,
                                    "ref3_whip_prob": None,
                                    "ref4_dinoraft_prob": 0.92,
                                    "var_prob": 0.90,
                                },
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            src_audit = da.audit_manifest_file(
                man_path,
                source_label="wave3_pos",
                stats_override={"added_clips": 1, "skipped_dup": 0, "skipped_missing_referee": 1},
            )
            self.assertEqual(src_audit["pos"], 2)
            self.assertEqual(src_audit["neg"], 0)
            self.assertEqual(src_audit["orientation"]["portrait"], 1)
            self.assertEqual(src_audit["orientation"]["landscape"], 1)
            self.assertEqual(src_audit["referee_coverage"]["ref2_handle_ok"], 1)
            self.assertEqual(src_audit["referee_coverage"]["ref2_handle_pct"], 50.0)

            core = [{"name": "c1.mp4", "gt_jumps": 30}, {"name": "c2.mp4", "gt_jumps": 0}]
            extra = [
                ({"name": "clip_pos_ok.mp4", "gt_jumps": 12}, "clip_pos_ok", 1, 1.0, 4, "clip_pos_ok", {"rate": [0.1]}),
                ({"name": "hn_1.mp4", "gt_jumps": 0}, "hn_1", 3, 0.8, 10, "hn_1", None),
            ]
            full = da.build_pre_train_dataset_audit(
                core, extra, source_audits=[src_audit], core_window_counts=[2, 2]
            )
            self.assertEqual(full["totals"]["grand_total"], 4)
            self.assertEqual(full["totals"]["grand_pos"], 2)
            self.assertEqual(full["totals"]["grand_neg"], 2)
            self.assertEqual(full["guards"]["skipped_missing_referee_total"], 1)
            ew = full["effective_windows"]
            self.assertEqual(ew["grand_pos_windows"], 6)
            self.assertEqual(ew["grand_neg_windows"], 12)
            self.assertAlmostEqual(ew["grand_pos_weighted_windows"], 6.0, places=2)
            self.assertAlmostEqual(ew["grand_neg_weighted_windows"], 10.0, places=2)
            self.assertAlmostEqual(ew["effective_neg_to_pos_ratio"], 1.667, places=3)

            rendered = da.format_pre_train_dataset_audit(full)
            self.assertIn("PRE-TRAIN DATASET & GLOBAL AI 4-REF AUDIT", rendered)
            self.assertIn("Effective Windows (weighted):", rendered)
            self.assertIn("BlockedMissingRef=1", rendered)
            self.assertIn("Ref2= 50.0%", rendered)


if __name__ == "__main__":
    unittest.main()
