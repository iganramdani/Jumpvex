"""Unit tests for colab_cli_exp079_2fold additive Gold Pos + Gold HN merging and guards."""

from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest

import numpy as np

PIPE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))

import colab_cli_exp079_2fold as mod


class _FakeTV:
    def __init__(self, recs: list[dict]):
        self._recs = recs

    def load_features_v18(self, _path: pathlib.Path):
        return list(self._recs)

    def make_windows(self, recs, neg_intervals=None):
        return ([[0]] * len(recs),)

    def normalize_video_stem(self, s: str) -> str:
        return s.strip().lower()


def _make_rec(name: str, gt_jumps: int, n_frames: int = 90) -> dict:
    return {
        "name": name,
        "gt_jumps": gt_jumps,
        "ts": np.linspace(0.0, 3.0, n_frames, dtype=np.float32),
        "feats": np.zeros((n_frames, 24), dtype=np.float32),
    }


class TestColabCliExp079(unittest.TestCase):
    def test_merge_pos_and_neg_with_dedup_and_jgt_targets(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            pos_bin = root / "pos.jvxbin"
            pos_bin.write_bytes(b"placeholder")
            pos_npz = root / "pos_targets.npz"
            pos_man = root / "pos_manifest.json"
            pos_man.write_text(
                json.dumps(
                    {
                        "silver_tier_enabled": False,
                        "clips": [
                            {
                                "name": "k700_skipping_pos__abc12345678",
                                "tier": "GOLD_POSITIVE",
                                "var_audit": {"pose_prob": 0.94, "ref2_handle_prob": 0.88, "ref4_dinoraft_prob": 0.92, "verdict": "GOLD_POSITIVE"},
                            },
                            {
                                "name": "ucf101_jumprope_pos__v_JumpRope_g01_c01",
                                "tier": "GOLD_POSITIVE",
                                "var_audit": {"pose_prob": 0.91, "ref2_handle_prob": 0.85, "ref4_dinoraft_prob": 0.90, "verdict": "GOLD_POSITIVE"},
                            },
                            {
                                "name": "dup_yt__existing123",
                                "tier": "GOLD_POSITIVE",
                                "var_audit": {"pose_prob": 0.90, "ref2_handle_prob": 0.80, "ref4_dinoraft_prob": 0.89, "verdict": "GOLD_POSITIVE"},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            np.savez_compressed(
                pos_npz,
                **{
                    "k700_skipping_pos__abc12345678": np.full(90, 0.25, dtype=np.float32),
                    "ucf101_jumprope_pos__v_JumpRope_g01_c01": np.full(90, 0.30, dtype=np.float32),
                },
            )
            tv = _FakeTV(
                [
                    _make_rec("k700_skipping_pos__abc12345678", gt_jumps=18),
                    _make_rec("ucf101_jumprope_pos__v_JumpRope_g01_c01", gt_jumps=12),
                    _make_rec("dup_yt__existing123", gt_jumps=10),
                ]
            )
            merged, seen, ytids, stats = mod.merge_additive_gold_master_items(
                base_items=[],
                seen_stems={"old_clip"},
                seen_ytids={"existing123"},
                additive_bin=pos_bin,
                additive_npz=pos_npz,
                additive_man=pos_man,
                holdout_stems=set(),
                holdout_ytids=set(),
                tv_mod=tv,
                source_label="wave3_pos",
                expected_polarity="pos_only",
            )
            self.assertEqual(stats["added_pos"], 2)
            self.assertEqual(stats["added_neg"], 0)
            self.assertEqual(stats["added_with_jgt"], 2)
            self.assertEqual(stats["skipped_dup"], 1)
            self.assertEqual(len(merged), 2)
            self.assertEqual(merged[0][2], 1)
            self.assertEqual(merged[0][6]["weight"], 1.0)
            self.assertIn("abc12345678", ytids)

            neg_man = root / "neg_manifest.json"
            neg_man.write_text(
                json.dumps({
                    "silver_tier_enabled": False,
                    "clips": [{
                        "name": "ov1m_hn__001",
                        "tier": "GOLD_HARD_NEGATIVE",
                        "var_audit": {"pose_prob": 0.12, "ref2_handle_prob": 0.08, "ref4_dinoraft_prob": 0.05, "verdict": "GOLD_HARD_NEGATIVE"},
                    }],
                }),
                encoding="utf-8",
            )
            tv_neg = _FakeTV([_make_rec("ov1m_hn__001", gt_jumps=0)])
            merged2, _, _, stats2 = mod.merge_additive_gold_master_items(
                base_items=merged,
                seen_stems=seen,
                seen_ytids=ytids,
                additive_bin=pos_bin,
                additive_npz=None,
                additive_man=neg_man,
                holdout_stems=set(),
                holdout_ytids=set(),
                tv_mod=tv_neg,
                source_label="ov1m_hn",
                expected_polarity="neg_only",
            )
            self.assertEqual(stats2["added_neg"], 1)
            self.assertEqual(merged2[-1][2], 3)
            self.assertIsNone(merged2[-1][6])

    def test_guards_reject_silver_leak_and_wrong_polarity(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            b = root / "x.jvxbin"
            b.write_bytes(b"placeholder")

            m_silver = root / "silver.json"
            m_silver.write_text(json.dumps({"silver_tier_enabled": True, "clips": []}), encoding="utf-8")
            with self.assertRaises(ValueError):
                mod.merge_additive_gold_master_items(
                    [], set(), set(), b, None, m_silver, set(), set(), _FakeTV([]), expected_polarity="any"
                )

            m_clean = root / "clean.json"
            m_clean.write_text(json.dumps({"silver_tier_enabled": False, "clips": []}), encoding="utf-8")
            with self.assertRaises(AssertionError):
                mod.merge_additive_gold_master_items(
                    [],
                    set(),
                    set(),
                    b,
                    None,
                    m_clean,
                    {"secret_holdout"},
                    set(),
                    _FakeTV([_make_rec("secret_holdout", gt_jumps=10)]),
                    expected_polarity="pos_only",
                )

            with self.assertRaises(AssertionError):
                mod.merge_additive_gold_master_items(
                    [],
                    set(),
                    set(),
                    b,
                    None,
                    m_clean,
                    set(),
                    set(),
                    _FakeTV([_make_rec("bad_neg", gt_jumps=5)]),
                    expected_polarity="neg_only",
                )


    def test_fail_closed_blocks_missing_var_audit_ref2_and_non_gold_verdict(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            b = root / "x.jvxbin"
            b.write_bytes(b"placeholder")
            man = root / "man.json"
            man.write_text(
                json.dumps(
                    {
                        "silver_tier_enabled": False,
                        "clips": [
                            {"name": "no_var_audit_clip", "tier": "GOLD_POSITIVE"},
                            {
                                "name": "missing_ref2_clip",
                                "tier": "GOLD_POSITIVE",
                                "var_audit": {"pose_prob": 0.95, "ref2_handle_prob": None, "ref4_dinoraft_prob": 0.91, "verdict": "GOLD_POSITIVE"},
                            },
                            {
                                "name": "quarantined_verdict_clip",
                                "tier": "GOLD_POSITIVE",
                                "var_audit": {"pose_prob": 0.95, "ref2_handle_prob": 0.85, "ref4_dinoraft_prob": 0.91, "verdict": "QUARANTINE"},
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            tv = _FakeTV([
                _make_rec("no_var_audit_clip", gt_jumps=10),
                _make_rec("missing_ref2_clip", gt_jumps=12),
                _make_rec("quarantined_verdict_clip", gt_jumps=14),
            ])
            merged, _, _, stats = mod.merge_additive_gold_master_items(
                [], set(), set(), b, None, man, set(), set(), tv, source_label="strict_check", expected_polarity="pos_only"
            )
            self.assertEqual(len(merged), 0)
            self.assertEqual(stats["added_clips"], 0)
            self.assertEqual(stats["skipped_missing_referee"], 3)


    def test_rope_in_hand_zero_jump_hn_exception_requires_all_refs(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            b = root / "x.jvxbin"
            b.write_bytes(b"placeholder")
            man = root / "gaps.json"
            man.write_text(
                json.dumps(
                    {
                        "silver_tier_enabled": False,
                        "clips": [
                            {
                                "name": "gap_ok",
                                "tier": "GOLD_HARD_NEGATIVE",
                                "var_audit": {
                                    "pose_prob": 0.08,
                                    "ref2_handle_prob": 0.91,
                                    "ref4_dinoraft_prob": 0.88,
                                    "verdict": "QUARANTINE",
                                    "gate_reason": "GOLD_HN_ROPE_IN_HAND_ZERO_JUMP_VERIFIED",
                                },
                            },
                            {
                                "name": "gap_missing_ref2",
                                "tier": "GOLD_HARD_NEGATIVE",
                                "var_audit": {
                                    "pose_prob": 0.08,
                                    "ref2_handle_prob": None,
                                    "ref4_dinoraft_prob": 0.88,
                                    "verdict": "QUARANTINE",
                                    "gate_reason": "GOLD_HN_ROPE_IN_HAND_ZERO_JUMP_VERIFIED",
                                },
                            },
                        ],
                    }
                ),
                encoding="utf-8",
            )
            tv = _FakeTV([
                _make_rec("gap_ok", gt_jumps=0),
                _make_rec("gap_missing_ref2", gt_jumps=0),
            ])
            merged, _, _, stats = mod.merge_additive_gold_master_items(
                [], set(), set(), b, None, man, set(), set(), tv, source_label="gaps", expected_polarity="neg_only"
            )
            self.assertEqual(len(merged), 1)
            self.assertEqual(stats["added_neg"], 1)
            self.assertEqual(stats["skipped_missing_referee"], 1)


if __name__ == "__main__":
    unittest.main()
