#!/usr/bin/env python3
"""Unit, AST symbol-integrity, hyperparameter-parity, and synthetic loader tests for colab_cli_exp077_2fold.py."""

from __future__ import annotations

import ast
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

import colab_cli_exp077_2fold as exp077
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


class TestColabCliExp077(unittest.TestCase):
    def test_config_parity_and_governance_fields(self) -> None:
        active = json.loads((REPO_ROOT / "training/configs/active_config.json").read_text(encoding="utf-8"))
        exp077_cfg = json.loads((REPO_ROOT / "training/configs/exp077a_config.json").read_text(encoding="utf-8"))
        exp075_cfg = json.loads((REPO_ROOT / "training/configs/exp075a_config.json").read_text(encoding="utf-8"))

        self.assertEqual(active, exp077_cfg)
        self.assertEqual(active["experiment_id"], "exp-077a")
        self.assertEqual(active["parent_run_id"], "exp-075a")
        self.assertTrue(active["training"]["exclude_ijrc"])
        self.assertGreaterEqual(len(active["hypothesis"]), 25)
        # Strict single-variable control: identical model & training hyperparams to exp-075a
        self.assertEqual(exp077_cfg["model"], exp075_cfg["model"])
        self.assertEqual(exp077_cfg["training"], exp075_cfg["training"])

    def test_load_base_and_merge_additive_hn_contract(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            t = np.arange(60, dtype=np.int64) * 33
            f = np.zeros((60, ep.NUM_CHANNELS), dtype=np.float32)

            # Base 3 clips (1 quarantined by Gate 0 -> 2 clean base clips)
            base_recs = [
                {"name": "base_pos_001", "ts": t, "feats": f, "gt_jumps": 15, "is_ijrc": 0, "has_3d": 0},
                {"name": "base_hn_001", "ts": t, "feats": f, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 0},
                {"name": "base_bad_quarantined", "ts": t, "feats": f, "gt_jumps": 10, "is_ijrc": 0, "has_3d": 0},
            ]
            base_bin = d / "base.jvxbin"
            base_npz = d / "base_targets.npz"
            base_man = d / "base_manifest.json"
            ep.write_features_v18_jvxbin(base_bin, base_recs)
            np.savez_compressed(base_npz, **{"base_pos_001__rate": np.ones(60, dtype=np.float32) * 0.5})
            base_man.write_text(
                json.dumps(
                    {
                        "clips": [
                            {"stem": "base_pos_001", "tier": "tier_3a_gold_human", "sample_weight": 1.0},
                            {"stem": "base_hn_001", "tier": "tier_3c_pure_hard_neg", "sample_weight": 0.9},
                        ]
                    }
                ),
                encoding="utf-8",
            )

            base_items, seen, base_stats = exp077.load_base_extraclean_items(
                base_bin,
                base_npz,
                base_man,
                gate0_quarantine={"base_bad_quarantined"},
                holdout_stems=set(),
                holdout_ytids=set(),
                tv_mod=_FakeTrainV20(),
            )
            self.assertEqual(base_stats["base_clean_clips"], 2)
            self.assertEqual(base_stats["gate0_quarantined_skipped"], 1)
            self.assertEqual(seen, {"base_pos_001", "base_hn_001"})

            # Additive 3 clips: 2 new rope-in-hand HN + 1 duplicate of base_hn_001
            add_recs = [
                {"name": "jumpscore_gap_hn_001", "ts": t, "feats": f, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 0},
                {"name": "jumpscore_gap_hn_002", "ts": t, "feats": f, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 0},
                {"name": "base_hn_001", "ts": t, "feats": f, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 0},
            ]
            add_bin = d / "add.jvxbin"
            add_man = d / "add_manifest.json"
            ep.write_features_v18_jvxbin(add_bin, add_recs)
            add_man.write_text(json.dumps({"silver_tier_enabled": False, "clips": []}), encoding="utf-8")

            merged, updated_seen, add_stats = exp077.merge_additive_hard_neg_items(
                base_items,
                seen,
                add_bin,
                add_man,
                holdout_stems=set(),
                holdout_ytids=set(),
                tv_mod=_FakeTrainV20(),
                source_label="jumpscore_gaps_hn",
            )
            self.assertEqual(add_stats["added_clips"], 2)
            self.assertEqual(add_stats["skipped_dup"], 1)
            self.assertEqual(add_stats["total_after_merge"], 4)
            self.assertEqual(len(merged), 4)
            self.assertEqual(len(updated_seen), 4)
            # Check exact tuple contract for appended Gold HN clips: t_id=3, sw=1.0, jgt_e=None
            for item in merged[2:]:
                self.assertEqual(item[2], 3)
                self.assertEqual(item[3], 1.0)
                self.assertIsNone(item[6])

    def test_merge_additive_guards_leak_silver_and_positive(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            t = np.arange(60, dtype=np.int64) * 33
            f = np.zeros((60, ep.NUM_CHANNELS), dtype=np.float32)

            add_bin = d / "add.jvxbin"
            add_man = d / "add_manifest.json"
            ep.write_features_v18_jvxbin(
                add_bin,
                [{"name": "clip_dQw4w9WgXcQ_000010", "ts": t, "feats": f, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 0}],
            )
            add_man.write_text(json.dumps({"silver_tier_enabled": False}), encoding="utf-8")

            # Hold-Out stem leak
            with self.assertRaises(AssertionError):
                exp077.merge_additive_hard_neg_items([], set(), add_bin, add_man, {"clip_dqw4w9wgxcq_000010"}, set(), _FakeTrainV20())

            # Hold-Out YouTube ID leak
            with self.assertRaises(AssertionError):
                exp077.merge_additive_hard_neg_items([], set(), add_bin, add_man, set(), {"dqw4w9wgxcq"}, _FakeTrainV20())

            # Silver enabled forbidden
            add_man.write_text(json.dumps({"silver_tier_enabled": True}), encoding="utf-8")
            with self.assertRaises(ValueError):
                exp077.merge_additive_hard_neg_items([], set(), add_bin, add_man, set(), set(), _FakeTrainV20())

            # Positive clip forbidden inside additive HN vaccine
            add_man.write_text(json.dumps({"silver_tier_enabled": False}), encoding="utf-8")
            ep.write_features_v18_jvxbin(
                add_bin,
                [{"name": "sneaky_pos", "ts": t, "feats": f, "gt_jumps": 5, "is_ijrc": 0, "has_3d": 0}],
            )
            with self.assertRaises(AssertionError):
                exp077.merge_additive_hard_neg_items([], set(), add_bin, add_man, set(), set(), _FakeTrainV20())

    def test_ast_cross_module_symbol_integrity(self) -> None:
        src_path = SCRIPT_DIR / "colab_cli_exp077_2fold.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        local_modules = {"calibrate_ai08", "extra_train_gate0_filter", "train_v20", "xray_oof"}
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in local_modules:
                        aliases[a.asname or a.name] = a.name
        self.assertEqual(len(aliases), 4)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in aliases:
                    mod_name = aliases[node.value.id]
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
