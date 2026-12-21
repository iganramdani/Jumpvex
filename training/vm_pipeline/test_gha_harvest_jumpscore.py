#!/usr/bin/env python3
"""Unit tests for GHA 20-Job CPU Swarm Full 4-Referee VAR JumpScore Harvester."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

VM_DIR = Path(__file__).resolve().parent
REPO_ROOT = VM_DIR.parents[1]
if str(VM_DIR) not in sys.path:
    sys.path.insert(0, str(VM_DIR))

import gha_harvest_jumpscore_4ref_shard as js_mod  # noqa: E402
import jgt_v13_var_4referee_panel as var4_mod  # noqa: E402


class TestGhaHarvestJumpScore4Ref(unittest.TestCase):
    def test_parse_jumpscore_timestamps_and_max_filter(self) -> None:
        raw = "[0.28, 4.44, 5.0, 12.5, 99.8]"
        ts_all = js_mod.parse_jumpscore_timestamps(raw)
        self.assertEqual(ts_all, [0.28, 4.44, 5.0, 12.5, 99.8])

        ts_clipped = js_mod.parse_jumpscore_timestamps(raw, max_time_s=20.0)
        self.assertEqual(ts_clipped, [0.28, 4.44, 5.0, 12.5])

        self.assertEqual(js_mod.parse_jumpscore_timestamps(""), [])

    def test_build_timestamp_targets_peaks_align_exact(self) -> None:
        ts_ms = np.arange(0, 3000, 33, dtype=np.int64)
        targets = js_mod.build_timestamp_targets(ts_ms, [0.50, 1.50, 2.50], sigma_ms=65.0)
        self.assertEqual(targets.shape, (len(ts_ms),))
        self.assertGreaterEqual(float(np.min(targets)), 0.0)
        self.assertLessEqual(float(np.max(targets)), 1.0)
        # Peak near 1500 ms should be close to 1.0
        idx_1500 = int(np.argmin(np.abs(ts_ms - 1500)))
        self.assertGreater(float(targets[idx_1500]), 0.95)
        # Midpoint 1000 ms (500 ms away from peaks) should be near 0.0
        idx_1000 = int(np.argmin(np.abs(ts_ms - 1000)))
        self.assertLess(float(targets[idx_1000]), 0.01)

    def test_jumpscore_binary_gate_enforces_full_4ref(self) -> None:
        dec_pos = var4_mod.evaluate_clip_4ref(
            pose_prob=0.90, handle_prob=0.92, scale_confidence=0.90,
            whip_prob=0.85, audio_confidence=0.80, dinoraft_prob=0.94,
        )
        ok, reason = js_mod.evaluate_jumpscore_binary_gate(dec_pos, dinoraft_prob=0.94, valid_gt_count=12)
        self.assertTrue(ok, reason)
        self.assertEqual(reason, "GOLD_POSITIVE_4REF_JUMPSCORE_VERIFIED")

        # Missing Ref4 -> rejected
        ok_miss, reason_miss = js_mod.evaluate_jumpscore_binary_gate(dec_pos, dinoraft_prob=None, valid_gt_count=12)
        self.assertFalse(ok_miss)
        self.assertEqual(reason_miss, "REF4_DINORAFT_MISSING")

        # Too few verified jump timestamps -> rejected
        ok_few, reason_few = js_mod.evaluate_jumpscore_binary_gate(dec_pos, dinoraft_prob=0.94, valid_gt_count=2)
        self.assertFalse(ok_few)
        self.assertIn("TOO_FEW_GT_TIMESTAMPS", reason_few)

        # Ambiguous QUARANTINE verdict -> rejected (0% Silver)
        dec_amb = var4_mod.evaluate_clip_4ref(
            pose_prob=0.55, handle_prob=0.45, scale_confidence=0.80,
            whip_prob=0.45, audio_confidence=0.60, dinoraft_prob=0.45,
        )
        ok_amb, reason_amb = js_mod.evaluate_jumpscore_binary_gate(dec_amb, dinoraft_prob=0.45, valid_gt_count=12)
        self.assertFalse(ok_amb)
        self.assertIn("VAR_", reason_amb)

    def test_workflow_yaml_contains_20_parallel_swarm_and_3_jobs(self) -> None:
        wf = REPO_ROOT / ".github/workflows/harvest-4ref-hn-wave3-swarm.yml"
        self.assertTrue(wf.is_file())
        txt = wf.read_text(encoding="utf-8")
        for needle in ("fetch-ref4:", "harvest:", "merge-master:", "max-parallel: 20", "kaggle_merge_extra_train_master.py"):
            self.assertIn(needle, txt)



    def test_extract_matching_members_from_zip_handles_nested_paths(self) -> None:
        import tempfile, zipfile
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            zp = td_p / "videos.zip"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("JumpScore/videos/aaa111.mp4", b"video-a")
                zf.writestr("videos/bbb222.mp4", b"video-b")
                zf.writestr("videos/ccc333.mp4", b"video-c")
            got = js_mod.extract_matching_members_from_zip(
                zp, ["videos/aaa111.mp4", "videos/ccc333.mp4"], td_p / "out"
            )
            self.assertEqual(set(got.keys()), {"videos/aaa111.mp4", "videos/ccc333.mp4"})
            self.assertEqual(got["videos/aaa111.mp4"].read_bytes(), b"video-a")
            self.assertEqual(got["videos/ccc333.mp4"].read_bytes(), b"video-c")

if __name__ == "__main__":
    unittest.main()


class TestCrossModuleHarvestContracts(unittest.TestCase):
    def test_all_harvest_scripts_have_zero_missing_module_attributes(self) -> None:
        import ast

        vm_dir = Path(__file__).resolve().parent
        exports: dict[str, set[str]] = {}
        for py_file in vm_dir.glob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            names: set[str] = set()
            for node in tree.body:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    names.add(node.name)
                elif isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            names.add(target.id)
                elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                    names.add(node.target.id)
                elif isinstance(node, ast.ImportFrom):
                    for alias in node.names:
                        names.add(alias.asname or alias.name)
                elif isinstance(node, ast.Import):
                    for alias in node.names:
                        names.add(alias.asname or alias.name.split(".")[0])
            exports[py_file.stem] = names

        targets = [
            "gha_harvest_jumpscore_4ref_shard.py",
            "gha_harvest_hn_wave3_4ref_shard.py",
            "kaggle_harvest_gold_pos_var_shard.py",
            "kaggle_harvest_extra_v2_hn_shard.py",
            "kaggle_merge_extra_train_master.py",
            "jvx_train_runner.py",
        ]
        missing: list[str] = []
        for fname in targets:
            tree = ast.parse((vm_dir / fname).read_text(encoding="utf-8"))
            alias_to_mod: dict[str, str] = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        if alias.name in exports:
                            alias_to_mod[alias.asname or alias.name] = alias.name
                elif isinstance(node, ast.ImportFrom) and node.module in exports:
                    for alias in node.names:
                        if alias.name not in exports[node.module]:
                            missing.append(f"{fname}:{node.lineno} from {node.module} import {alias.name}")
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                    mod = alias_to_mod.get(node.value.id)
                    if mod and node.attr not in exports[mod]:
                        missing.append(f"{fname}:{node.lineno} {node.value.id}.{node.attr} ({mod})")
        self.assertEqual(missing, [], f"Missing cross-module symbols: {missing}")

    def test_ref4_dinoraft_constants_and_inference_contract(self) -> None:
        import jgt_referee4_dinoraft as r4_mod
        import jgt_v13_var_4referee_panel as var4_mod
        import torch

        self.assertEqual(r4_mod.MAX_DINO_FRAMES, 256)
        self.assertEqual(r4_mod.MAX_RAFT_FRAMES, 768)

        dino_arr = np.random.default_rng(0).standard_normal((12, r4_mod.DINO_DIM)).astype(np.float32)
        raft_arr = np.abs(np.random.default_rng(1).standard_normal((36, r4_mod.RAFT_CHANNELS))).astype(np.float32)
        dino_clean, d_len = r4_mod.sanitize_sequence(dino_arr, r4_mod.DINO_DIM, r4_mod.MAX_DINO_FRAMES)
        raft_clean, r_len = r4_mod.sanitize_sequence(raft_arr, r4_mod.RAFT_CHANNELS, r4_mod.MAX_RAFT_FRAMES)
        r_stats = r4_mod.extract_raft_physics_stats(raft_clean[:r_len])

        model = r4_mod.DinoRaftFusionNet().eval()
        with torch.no_grad():
            out = model(
                torch.from_numpy(dino_clean[:d_len]).unsqueeze(0),
                torch.ones((1, d_len), dtype=torch.bool),
                torch.from_numpy(raft_clean[:r_len]).unsqueeze(0),
                torch.ones((1, r_len), dtype=torch.bool),
                torch.from_numpy(r_stats).unsqueeze(0),
            )
        prob = float(torch.sigmoid(out["fused_logit"]).item())
        self.assertTrue(0.0 <= prob <= 1.0)

        dec = var4_mod.evaluate_clip_4ref(
            pose_prob=0.95,
            handle_prob=0.90,
            scale_confidence=1.0,
            whip_prob=0.80,
            audio_confidence=1.0,
            dinoraft_prob=prob,
        )
        self.assertIn(dec.verdict, {"GOLD_POSITIVE", "GOLD_HARD_NEGATIVE", "QUARANTINE"})
