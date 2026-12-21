#!/usr/bin/env python3
"""Unit and end-to-end tests for 4-Referee VAR Gold Positive Harvester and Unified 1-Master Merger."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import extract_poses as ep  # noqa: E402
import jgt_v13_var_4referee_panel as var4_mod  # noqa: E402
import kaggle_harvest_extra_v2_hn_merge as hn_merge  # noqa: E402
import kaggle_harvest_gold_pos_var_shard as pos_shard  # noqa: E402
import kaggle_merge_extra_train_master as master_merge  # noqa: E402
import termux_kaggle_gold_pos_master as pos_cli  # noqa: E402
import termux_kaggle_harvest_v2_hn as hn_cli  # noqa: E402


class TestGoldPosVarAndMasterMerger(unittest.TestCase):
    def test_positive_path_filter_and_nested_discovery(self) -> None:
        self.assertTrue(pos_shard.is_positive_jump_rope_path("/kaggle/input/datasets/matthewjansen/ucf101-action-recognition/train/JumpRope/v_JumpRope_g01_c01.avi"))
        self.assertTrue(pos_shard.is_positive_jump_rope_path("/kaggle/input/datasets/rohanmallick/kinetics-train-5per/skipping rope/clip_01.mp4"))
        self.assertFalse(pos_shard.is_positive_jump_rope_path("/kaggle/input/datasets/matthewjansen/ucf101-action-recognition/train/JumpingJack/v_JumpingJack_g01_c01.avi"))
        self.assertFalse(pos_shard.is_positive_jump_rope_path("/kaggle/input/datasets/matthewjansen/ucf101-action-recognition/train/BoxingPunchingBag/v_01.avi"))

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            p_ok = root / "datasets" / "matthewjansen" / "ucf101-action-recognition" / "train" / "JumpRope" / "v1.avi"
            p_no = root / "datasets" / "matthewjansen" / "ucf101-action-recognition" / "train" / "JumpingJack" / "v2.avi"
            p_k = root / "datasets" / "rohanmallick" / "kinetics-train-5per" / "k400" / "skipping rope" / "k1.mp4"
            for p in (p_ok, p_no, p_k):
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(b"0")
            tasks = pos_shard.discover_positive_tasks(root, max_per_dataset=50)
            tags = {t for t, _ in tasks}
            names = {vp.name for _, vp in tasks}
            self.assertEqual(tags, {"ucf101_jumprope_pos", "kinetics_skipping_pos"})
            self.assertEqual(names, {"v1.avi", "k1.mp4"})

    def test_physics_jump_counter_and_binary_gold_gate(self) -> None:
        # Synthetic 30 Hz rhythmic jumping signal (6 jumps at ~2 Hz = 15 frames apart)
        t_len = 120
        ts = np.arange(t_len, dtype=np.int64) * 33
        feats = np.zeros((t_len, ep.NUM_CHANNELS), dtype=np.float32)
        feats[:, 15] = 0.90  # high distal confidence
        t_sec = ts / 1000.0
        wave = np.maximum(0.0, np.sin(2.0 * np.pi * 2.0 * t_sec)) * 0.25
        feats[:, 0] = wave * 0.9   # hip lift
        feats[:, 2] = wave * 1.1   # left ankle lift
        feats[:, 3] = wave * 1.1   # right ankle lift

        phys = pos_shard.estimate_physics_jumps_and_targets(ts, feats)
        self.assertGreaterEqual(phys["est_jumps"], 6)
        self.assertTrue(phys["count_consistent"])
        self.assertLessEqual(phys["cadence_cv"], 0.20)
        self.assertGreater(phys["pose_prob"], 0.80)
        self.assertAlmostEqual(float(np.max(phys["target_probs"])), 1.0, places=3)

        # Pass through 4-Referee VAR panel -> GOLD_POSITIVE passes binary gate
        dec_gold = var4_mod.evaluate_clip_4ref(
            pose_prob=phys["pose_prob"],
            handle_prob=0.92,
            scale_confidence=1.0,
            whip_prob=0.80,
            audio_confidence=0.9,
            dinoraft_prob=0.95,
        )
        ok, _ = pos_shard.evaluate_gold_positive_binary_gate(dec_gold, phys)
        self.assertTrue(ok)

        # Ropeless veto (high pose, low eyes + low Ref4) MUST fail binary gate (0% Silver!)
        dec_veto = var4_mod.evaluate_clip_4ref(
            pose_prob=phys["pose_prob"],
            handle_prob=0.10,
            scale_confidence=1.0,
            whip_prob=0.15,
            audio_confidence=0.8,
            dinoraft_prob=0.08,
        )
        ok_veto, reason = pos_shard.evaluate_gold_positive_binary_gate(dec_veto, phys)
        self.assertFalse(ok_veto)
        self.assertIn("VAR_", reason)

        # Missing Ref2 (wrist handle) MUST fail binary gate even if Ref1 + Ref4 are high
        dec_no_ref2 = var4_mod.evaluate_clip_4ref(
            pose_prob=phys["pose_prob"],
            handle_prob=None,
            scale_confidence=0.0,
            whip_prob=0.80,
            audio_confidence=0.9,
            dinoraft_prob=0.95,
        )
        ok_no_ref2, reason_no_ref2 = pos_shard.evaluate_gold_positive_binary_gate(dec_no_ref2, phys)
        self.assertFalse(ok_no_ref2)
        self.assertIn("MISSING_MANDATORY_REFEREE(ref2_handle)", reason_no_ref2)

    def test_unified_master_append_merge_dedup_and_zero_leak(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            inp = Path(td) / "kaggle_input"
            out = Path(td) / "kaggle_working"
            hn_dir = inp / "jumpvex-hn2-cpu-merge"
            pos_dir = inp / "jumpvex-pos-var-cpu-s0"
            hn_dir.mkdir(parents=True)
            pos_dir.mkdir(parents=True)

            ts = np.arange(50, dtype=np.int64) * 33
            feats = np.zeros((50, ep.NUM_CHANNELS), dtype=np.float32)

            # 2 HN clips (1 clean, 1 leaky holdout stem)
            ep.write_features_v18_jvxbin(
                hn_dir / "extra_train_v2_hn_jvf8_24ch.jvxbin",
                [
                    {"name": "dance_footwork_hn__c1.mp4", "ts": ts, "feats": feats, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 1},
                    {"name": "holdout_secret.mp4", "ts": ts, "feats": feats, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 1},
                ],
            )
            (hn_dir / "extra_train_v2_hn_manifest.json").write_text(
                json.dumps({"clips": [
                    {"stem": "dance_footwork_hn__c1.mp4", "ref1_pose_prob": 0.12, "ref2_handle_prob": 0.08, "ref4_dinoraft_prob": 0.05, "var_verdict": "GOLD_HARD_NEGATIVE"},
                    {"stem": "holdout_secret.mp4", "ref1_pose_prob": 0.10, "ref2_handle_prob": 0.05, "ref4_dinoraft_prob": 0.04, "var_verdict": "GOLD_HARD_NEGATIVE"},
                ]}),
                encoding="utf-8",
            )
            (hn_dir / "extra_train_v2_hn_quarantine.json").write_text(
                json.dumps({"clips": [{"name": "workoutfitness_hn__q1.mp4", "reason": "REF2_EYES"}]}),
                encoding="utf-8",
            )

            # 2 Gold Pos clips (1 clean, 1 duplicate of HN name)
            ep.write_features_v18_jvxbin(
                pos_dir / "pos_shard_0_jvf8_24ch.jvxbin",
                [
                    {"name": "ucf101_jumprope_pos__g1.avi", "ts": ts, "feats": feats, "gt_jumps": 14, "is_ijrc": 0, "has_3d": 1},
                    {"name": "dance_footwork_hn__c1.mp4", "ts": ts, "feats": feats, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 1},
                    {"name": "k700_bad_no_ref2.mp4", "ts": ts, "feats": feats, "gt_jumps": 15, "is_ijrc": 0, "has_3d": 1},
                ],
            )
            (pos_dir / "pos_shard_0_manifest.json").write_text(
                json.dumps({"clips": [
                    {"name": "ucf101_jumprope_pos__g1.avi", "var_audit": {"pose_prob": 0.94, "ref2_handle_prob": 0.89, "ref4_dinoraft_prob": 0.93, "verdict": "GOLD_POSITIVE"}},
                    {"name": "dance_footwork_hn__c1.mp4", "var_audit": {"pose_prob": 0.12, "ref2_handle_prob": 0.08, "ref4_dinoraft_prob": 0.05, "verdict": "GOLD_HARD_NEGATIVE"}},
                    {"name": "k700_bad_no_ref2.mp4", "var_audit": {"pose_prob": 0.95, "ref2_handle_prob": None, "ref4_dinoraft_prob": 0.92, "verdict": "GOLD_POSITIVE"}},
                ]}),
                encoding="utf-8",
            )
            np.savez_compressed(
                pos_dir / "pos_shard_0_targets.npz",
                **{"ucf101_jumprope_pos__g1.avi": np.full(50, 0.5, dtype=np.float32)},
            )

            mf = master_merge.merge_into_extra_train_master(inp, out, forbidden_stems={"holdout_secret"})
            self.assertFalse(mf["silver_tier_enabled"])
            self.assertEqual(mf["total_clips"], 2)
            self.assertEqual(mf["gold_positive_clips"], 1)
            self.assertEqual(mf["gold_hard_negative_clips"], 1)
            self.assertEqual(mf["skipped_dup"], 1)
            self.assertEqual(mf["skipped_leak"], 1)
            self.assertEqual(mf["skipped_missing_referee"], 1)
            self.assertEqual(mf["quarantined_total"], 2)

            recs = master_merge.read_jvf8_24ch(out / "extra_train_master.jvxbin")
            self.assertEqual(len(recs), 2)
            by_name = {r["name"]: r for r in recs}
            self.assertEqual(by_name["ucf101_jumprope_pos__g1.avi"]["gt_jumps"], 14)
            self.assertEqual(by_name["dance_footwork_hn__c1.mp4"]["gt_jumps"], 0)

    def test_kaggle_payload_slug_parity_cpu_only_and_sources(self) -> None:
        for s in range(pos_cli.NUM_SHARDS):
            p = pos_cli.build_pos_shard_payload("iganramdani", s)
            self.assertFalse(p["enableGpu"])
            self.assertEqual(p["slug"].split("/", 1)[1], pos_cli.kebab_title(p["newTitle"]))
            self.assertIn("iganramdani/jumpvex-ref4-dinoraft-train", p["kernelDataSources"])
            self.assertIn("matthewjansen/ucf101-action-recognition", p["datasetDataSources"])

        m = pos_cli.build_master_merge_payload("iganramdani")
        self.assertFalse(m["enableGpu"])
        self.assertEqual(m["slug"].split("/", 1)[1], pos_cli.kebab_title(m["newTitle"]))
        self.assertIn("iganramdani/jumpvex-hn2-cpu-merge", m["kernelDataSources"])
        self.assertEqual(len(m["kernelDataSources"]), 6)


if __name__ == "__main__":
    unittest.main()
