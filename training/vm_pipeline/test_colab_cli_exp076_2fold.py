#!/usr/bin/env python3
"""Unit, AST symbol-integrity, schema, and synthetic loader tests for colab_cli_exp076_2fold.py."""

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
REPO_ROOT = SCRIPT_DIR.parents[1]
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import colab_cli_exp076_2fold as exp076
import extract_poses as ep


class _FakeTrainV20:
    @staticmethod
    def load_features_v18(path: Path):
        import kaggle_merge_extra_train_master as mm

        return mm.read_jvf8_24ch(path)

    @staticmethod
    def make_windows(recs, neg_intervals=None):
        return ([np.zeros((1, 1), dtype=np.float32)] * len(recs),)

    @staticmethod
    def normalize_video_stem(s: str) -> str:
        return Path(s).stem.lower()


class TestColabCliExp076(unittest.TestCase):
    def test_config_parity_and_governance_fields(self) -> None:
        active = json.loads((REPO_ROOT / "training/configs/active_config.json").read_text(encoding="utf-8"))
        exp_cfg = json.loads((REPO_ROOT / "training/configs/exp076a_config.json").read_text(encoding="utf-8"))
        self.assertEqual(active, exp_cfg)
        self.assertEqual(active["experiment_id"], "exp-076a")
        self.assertEqual(active["parent_run_id"], "exp-075a")
        self.assertTrue(active["training"]["exclude_ijrc"])
        self.assertGreaterEqual(len(active["hypothesis"]), 25)

    def test_load_extra_master_items_gold_only_and_leak_guard(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            t = np.arange(60, dtype=np.int64) * 33
            f = np.zeros((60, ep.NUM_CHANNELS), dtype=np.float32)
            recs = [
                {"name": "pos_jumpscore_001", "ts": t, "feats": f, "gt_jumps": 18, "is_ijrc": 0, "has_3d": 0},
                {"name": "hn2_workout_001", "ts": t, "feats": f, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 0},
            ]
            bin_p = d / "extra_train_master.jvxbin"
            npz_p = d / "extra_train_master_targets.npz"
            man_p = d / "extra_train_master_manifest.json"

            ep.write_features_v18_jvxbin(bin_p, recs)
            np.savez_compressed(
                npz_p,
                pos_jumpscore_001=np.ones(60, dtype=np.float32) * 0.4,
                hn2_workout_001=np.zeros(60, dtype=np.float32),
            )
            man_p.write_text(
                json.dumps(
                    {
                        "schema_version": "jumpvex_extra_train_master_jvf8_v1",
                        "silver_tier_enabled": False,
                        "clips": [
                            {"name": "pos_jumpscore_001", "tier": "GOLD_POSITIVE", "gt_jumps": 18},
                            {"name": "hn2_workout_001", "tier": "GOLD_HARD_NEGATIVE", "gt_jumps": 0},
                        ],
                    }
                ),
                encoding="utf-8",
            )

            items, stats = exp076.load_extra_master_items(bin_p, npz_p, man_p, set(), set(), _FakeTrainV20())
            self.assertEqual(stats["total_clips"], 2)
            self.assertEqual(stats["gold_positive"], 1)
            self.assertEqual(stats["gold_hard_negative"], 1)
            self.assertEqual(stats["with_jgt_targets"], 2)
            self.assertEqual(items[0][2], 1)
            self.assertEqual(items[1][2], 3)
            self.assertAlmostEqual(float(items[0][6]["rate"].mean()), 0.4, places=5)

            with self.assertRaises(AssertionError):
                exp076.load_extra_master_items(bin_p, npz_p, man_p, {"pos_jumpscore_001"}, set(), _FakeTrainV20())

            man_p.write_text(json.dumps({"silver_tier_enabled": True, "clips": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                exp076.load_extra_master_items(bin_p, npz_p, man_p, set(), set(), _FakeTrainV20())

    def test_ast_cross_module_symbol_integrity(self) -> None:
        src_path = SCRIPT_DIR / "colab_cli_exp076_2fold.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        local_modules = {"calibrate_ai08", "train_v20"}
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in local_modules:
                        aliases[a.asname or a.name] = a.name
        self.assertEqual(len(aliases), 2)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in aliases:
                    mod_name = aliases[node.value.id]
                    # Inspect target module AST directly so torch is not required in CPU sandbox
                    target_tree = ast.parse((SCRIPT_DIR / f"{mod_name}.py").read_text(encoding="utf-8"))
                    defined = set()
                    for tn in target_tree.body:
                        if isinstance(tn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            defined.add(tn.name)
                        elif isinstance(tn, ast.Assign):
                            for tgt in tn.targets:
                                if isinstance(tgt, ast.Name):
                                    defined.add(tgt.id)
                        elif isinstance(tn, ast.AnnAssign) and isinstance(tn.target, ast.Name):
                            defined.add(tn.target.id)
                        elif isinstance(tn, (ast.Import, ast.ImportFrom)):
                            for a in tn.names:
                                defined.add(a.asname or a.name)
                    self.assertIn(node.attr, defined, f"Missing {mod_name}.{node.attr}")


if __name__ == "__main__":
    unittest.main()
