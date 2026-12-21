#!/usr/bin/env python3
"""Unit, AST symbol-integrity, and end-to-end synthetic merge tests for gha_merge_unified_extra_master.py."""

from __future__ import annotations

import ast
import importlib
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_poses as ep
import gha_merge_unified_extra_master as umerge
import kaggle_merge_extra_train_master as master_merge


class TestGhaMergeUnifiedExtraMaster(unittest.TestCase):
    def test_select_latest_valid_artifact_skips_expired_and_picks_newest(self) -> None:
        arts = [
            {"id": 1, "name": "jumpvex-jumpscore-4ref-master", "expired": True, "created_at": "2026-12-20T00:00:00Z", "archive_download_url": "https://a/1"},
            {"id": 2, "name": "jumpvex-jumpscore-4ref-master", "expired": False, "created_at": "2026-12-18T00:00:00Z", "archive_download_url": "https://a/2"},
            {"id": 3, "name": "jumpvex-jumpscore-4ref-master", "expired": False, "created_at": "2026-12-19T12:00:00Z", "archive_download_url": "https://a/3"},
        ]
        chosen = umerge.select_latest_valid_artifact(arts, "jumpvex-jumpscore-4ref-master")
        self.assertEqual(chosen["id"], 3)

        with self.assertRaises(FileNotFoundError):
            umerge.select_latest_valid_artifact(arts, "nonexistent-artifact")

    def test_end_to_end_synthetic_5source_merge_dedup_and_zero_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td) / "inputs"
            out_dir = Path(td) / "out"
            (root / "src_pos").mkdir(parents=True)
            (root / "src_neg").mkdir(parents=True)

            t = np.arange(60, dtype=np.int64) * 33
            f = np.zeros((60, ep.NUM_CHANNELS), dtype=np.float32)

            pos_recs = [
                {"name": "pos_clip_1", "ts": t, "feats": f, "gt_jumps": 10, "is_ijrc": 0, "has_3d": 0},
                {"name": "holdout_leak_clip", "ts": t, "feats": f, "gt_jumps": 8, "is_ijrc": 0, "has_3d": 0},
            ]
            ep.write_features_v18_jvxbin(root / "src_pos" / "extra_train_master.jvxbin", pos_recs)
            (root / "src_pos" / "extra_train_master_manifest.json").write_text(
                json.dumps({"clips": [
                    {"name": "pos_clip_1", "var_audit": {"pose_prob": 0.92, "ref2_handle_prob": 0.87, "ref4_dinoraft_prob": 0.91, "verdict": "GOLD_POSITIVE"}},
                    {"name": "holdout_leak_clip", "var_audit": {"pose_prob": 0.90, "ref2_handle_prob": 0.84, "ref4_dinoraft_prob": 0.90, "verdict": "GOLD_POSITIVE"}},
                ]}),
                encoding="utf-8",
            )
            np.savez_compressed(
                root / "src_pos" / "extra_train_master_targets.npz",
                pos_clip_1=np.ones(60, dtype=np.float32) * 0.5,
                holdout_leak_clip=np.ones(60, dtype=np.float32) * 0.5,
            )

            neg_recs = [
                {"name": "hn_clip_1", "ts": t, "feats": f, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 0},
                {"name": "pos_clip_1", "ts": t, "feats": f, "gt_jumps": 10, "is_ijrc": 0, "has_3d": 0},  # dup!
            ]
            ep.write_features_v18_jvxbin(root / "src_neg" / "extra_train_v2_hn_jvf8_24ch.jvxbin", neg_recs)
            (root / "src_neg" / "extra_train_v2_hn_manifest.json").write_text(
                json.dumps({"clips": [
                    {"stem": "hn_clip_1", "ref1_pose_prob": 0.15, "ref2_handle_prob": 0.05, "ref4_dinoraft_prob": 0.06, "var_verdict": "GOLD_HARD_NEGATIVE"},
                    {"stem": "pos_clip_1", "ref1_pose_prob": 0.92, "ref2_handle_prob": 0.87, "ref4_dinoraft_prob": 0.91, "var_verdict": "GOLD_POSITIVE"},
                ]}),
                encoding="utf-8",
            )
            np.savez_compressed(
                root / "src_neg" / "extra_train_v2_hn_targets.npz",
                hn_clip_1=np.zeros(60, dtype=np.float32),
            )

            manifest = master_merge.merge_into_extra_train_master(
                root, out_dir, forbidden_stems={"holdout_leak_clip"}
            )
            self.assertEqual(manifest["total_clips"], 2)
            self.assertEqual(manifest["gold_positive_clips"], 1)
            self.assertEqual(manifest["gold_hard_negative_clips"], 1)
            self.assertEqual(manifest["skipped_dup"], 1)
            self.assertEqual(manifest["skipped_leak"], 1)
            self.assertFalse(manifest["silver_tier_enabled"])
            self.assertTrue((out_dir / "extra_train_master.jvxbin").is_file())
            self.assertTrue((out_dir / "extra_train_master_targets.npz").is_file())
            with np.load(out_dir / "extra_train_master_targets.npz", allow_pickle=False) as z:
                self.assertIn("pos_clip_1", z.files)
                self.assertIn("hn_clip_1", z.files)
                self.assertAlmostEqual(float(z["pos_clip_1"].mean()), 0.5, places=5)
                self.assertAlmostEqual(float(z["hn_clip_1"].mean()), 0.0, places=5)

    def test_ast_cross_module_symbol_integrity(self) -> None:
        src_path = SCRIPT_DIR / "gha_merge_unified_extra_master.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        local_modules = {
            "colab_harvest_extra_v2_hn",
            "gha_harvest_jumpscore_4ref_shard",
            "kaggle_merge_extra_train_master",
        }
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in local_modules:
                        aliases[a.asname or a.name] = a.name
        self.assertEqual(len(aliases), 3)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in aliases:
                    mod = importlib.import_module(aliases[node.value.id])
                    self.assertTrue(hasattr(mod, node.attr), f"Missing {aliases[node.value.id]}.{node.attr}")


if __name__ == "__main__":
    unittest.main()
