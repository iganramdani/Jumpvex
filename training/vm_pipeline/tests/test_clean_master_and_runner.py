#!/usr/bin/env python3
"""Unit tests for upgraded Clean 4-Ref Master Merger and Compact Reusable Runner."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

VM_PIPELINE_DIR = pathlib.Path(__file__).resolve().parents[1]
REPO_ROOT = VM_PIPELINE_DIR.parents[1]
if str(VM_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(VM_PIPELINE_DIR))

import extract_poses as ep  # noqa: E402
import jvx_train_runner as runner  # noqa: E402
import kaggle_merge_extra_train_master as merger  # noqa: E402


def _make_rec(name: str, gt_jumps: int, n_frames: int = 90) -> dict:
    ts = np.arange(n_frames, dtype=np.int64) * 33
    feats = np.zeros((n_frames, ep.NUM_CHANNELS), dtype=np.float32)
    return {
        "name": name,
        "ts": ts,
        "feats": feats,
        "gt_jumps": gt_jumps,
        "is_ijrc": 0,
        "has_3d": 1,
    }


class TestCleanMasterAndRunner(unittest.TestCase):
    def test_rope_in_hand_zero_jump_hn_allowlist_and_guards(self) -> None:
        meta_ok = {
            "var_audit": {
                "pose_prob": 0.05,
                "ref2_handle_prob": 0.91,
                "ref4_dinoraft_prob": 0.12,
                "verdict": "QUARANTINE",
                "gate_reason": merger.ROPE_IN_HAND_ZERO_JUMP_GATE,
            }
        }
        ok, reason = merger._check_mandatory_referees_meta(meta_ok, gt_jumps=0)
        self.assertTrue(ok, reason)

        ok_pos, _ = merger._check_mandatory_referees_meta(meta_ok, gt_jumps=5)
        self.assertFalse(ok_pos)

        meta_missing_r2 = {
            "var_audit": {
                "pose_prob": 0.05,
                "ref2_handle_prob": None,
                "ref4_dinoraft_prob": 0.12,
                "verdict": "QUARANTINE",
                "gate_reason": merger.ROPE_IN_HAND_ZERO_JUMP_GATE,
            }
        }
        ok_r2, _ = merger._check_mandatory_referees_meta(meta_missing_r2, gt_jumps=0)
        self.assertFalse(ok_r2)

    def test_merge_normalizes_flat_audit_skips_3618_preserves_aux_and_dedups_ytid(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            src_good = root / "ExtraTrain_Good"
            src_gaps = root / "ExtraTrain_JumpScore_Gaps"
            src_legacy = root / "Jumpvex_ExtraTrain_3618_Out"
            out_dir = root / "ExtraTrain_Clean_V1"
            for d in (src_good, src_gaps, src_legacy):
                d.mkdir(parents=True)

            r_pos = _make_rec("k700__abc12345678", gt_jumps=12, n_frames=90)
            r_dup = _make_rec("ucf__abc12345678", gt_jumps=12, n_frames=90)
            r_bad = _make_rec("missing_ref2_clip", gt_jumps=8, n_frames=90)
            ep.write_features_v18_jvxbin(src_good / "wave3_jvf8_24ch.jvxbin", [r_pos, r_dup, r_bad])
            np.savez_compressed(
                src_good / "wave3_targets.npz",
                **{
                    "k700__abc12345678": np.ones(90, dtype=np.float32) * 0.2,
                    "k700__abc12345678__amask": np.ones(90, dtype=np.float32),
                    "k700__abc12345678__ss": np.zeros(90, dtype=np.float32),
                },
            )
            (src_good / "wave3_manifest.json").write_text(
                json.dumps(
                    {
                        "silver_tier_enabled": False,
                        "clips": [
                            {
                                "name": "k700__abc12345678",
                                "tier": "GOLD_POSITIVE",
                                "ref1_pose_prob": 0.92,
                                "ref2_handle_prob": 0.88,
                                "ref4_dinoraft_prob": 0.95,
                                "var_verdict": "GOLD_POSITIVE",
                            },
                            {
                                "name": "ucf__abc12345678",
                                "tier": "GOLD_POSITIVE",
                                "ref1_pose_prob": 0.90,
                                "ref2_handle_prob": 0.85,
                                "ref4_dinoraft_prob": 0.91,
                                "var_verdict": "GOLD_POSITIVE",
                            },
                            {
                                "name": "missing_ref2_clip",
                                "tier": "GOLD_POSITIVE",
                                "ref1_pose_prob": 0.90,
                                "ref2_handle_prob": None,
                                "ref4_dinoraft_prob": 0.91,
                                "var_verdict": "GOLD_POSITIVE",
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )

            r_hn = _make_rec("gaps__rope_in_hand_01", gt_jumps=0, n_frames=60)
            ep.write_features_v18_jvxbin(src_gaps / "gaps_jvf8_24ch.jvxbin", [r_hn])
            (src_gaps / "gaps_manifest.json").write_text(
                json.dumps(
                    {
                        "silver_tier_enabled": False,
                        "clips": [
                            {
                                "name": "gaps__rope_in_hand_01",
                                "tier": "GOLD_HARD_NEGATIVE",
                                "var_audit": {
                                    "pose_prob": 0.04,
                                    "ref2_handle_prob": 0.87,
                                    "ref4_dinoraft_prob": 0.09,
                                    "verdict": "QUARANTINE",
                                    "gate_reason": merger.ROPE_IN_HAND_ZERO_JUMP_GATE,
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            ep.write_features_v18_jvxbin(
                src_legacy / "extra_train_master.jvxbin",
                [_make_rec("legacy_poison_01", gt_jumps=5, n_frames=60)],
            )

            mf = merger.merge_into_extra_train_master(root, out_dir, forbidden_stems=set())
            self.assertEqual(mf["total_clips"], 2)
            self.assertEqual(mf["gold_positive_clips"], 1)
            self.assertEqual(mf["gold_hard_negative_clips"], 1)
            self.assertEqual(mf["skipped_dup"], 1)
            self.assertEqual(mf["skipped_missing_referee"], 1)

            pos_row = next(c for c in mf["clips"] if c["name"] == "k700__abc12345678")
            self.assertIsInstance(pos_row["var_audit"], dict)
            self.assertAlmostEqual(pos_row["var_audit"]["ref2_handle_prob"], 0.88)

            with np.load(out_dir / "extra_train_master_targets.npz", allow_pickle=False) as zf:
                self.assertIn("k700__abc12345678__amask", zf.files)
                self.assertIn("k700__abc12345678__ss", zf.files)

            run_out = root / "run_out"
            rc = runner.main(
                [
                    "--exp-id",
                    "exp080_test",
                    "--config",
                    str(REPO_ROOT / "training/configs/active_config.json"),
                    "--clean-master-dir",
                    str(out_dir),
                    "--out-dir",
                    str(run_out),
                    "--folds",
                    "0,1",
                    "--dry-run",
                ]
            )
            self.assertEqual(rc, 0)
            audit_json = json.loads((run_out / "pre_train_dataset_audit.json").read_text(encoding="utf-8"))
            self.assertEqual(audit_json["totals"]["extra_total"], 2)
            self.assertEqual(audit_json["totals"]["extra_pos"], 1)
            self.assertEqual(audit_json["totals"]["extra_neg"], 1)
            self.assertEqual(audit_json["totals"]["extra_with_jgt"], 1)

    def test_runner_blocks_holdout_leak_and_fail_if_empty(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            empty_in = root / "empty_in"
            empty_out = root / "empty_out"
            empty_in.mkdir()
            rc_empty = merger.main(["--input-root", str(empty_in), "--out-dir", str(empty_out), "--fail-if-empty"])
            self.assertEqual(rc_empty, 1)

            leak_dir = root / "leak_master"
            leak_dir.mkdir()
            ep.write_features_v18_jvxbin(
                leak_dir / "extra_train_master.jvxbin",
                [_make_rec("ho_secret_clip", gt_jumps=5, n_frames=60)],
            )
            (leak_dir / "extra_train_master_manifest.json").write_text(
                json.dumps(
                    {
                        "silver_tier_enabled": False,
                        "clips": [
                            {
                                "name": "ho_secret_clip",
                                "tier": "GOLD_POSITIVE",
                                "var_audit": {
                                    "pose_prob": 0.9,
                                    "ref2_handle_prob": 0.9,
                                    "ref4_dinoraft_prob": 0.9,
                                    "verdict": "GOLD_POSITIVE",
                                },
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaises(AssertionError):
                runner.load_clean_extra_items(
                    leak_dir,
                    holdout_stems={"ho_secret_clip"},
                    holdout_ytids=set(),
                    window_counter_fn=lambda r: 2,
                )


if __name__ == "__main__":
    unittest.main()
