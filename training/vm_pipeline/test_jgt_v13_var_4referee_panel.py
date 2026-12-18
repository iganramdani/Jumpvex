#!/usr/bin/env python3
"""Unit tests for JGT-v13 Full 4-Referee Cloud VAR Panel."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

from jgt_v13_var_4referee_panel import (
    audit_4ref_oof,
    evaluate_clip_4ref,
    load_4ref_config,
)


class TestJgtV13Var4RefereePanel(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_4ref_config()

    def test_4ref_strong_positive_consensus(self) -> None:
        dec = evaluate_clip_4ref(
            pose_prob=0.92,
            handle_prob=0.89,
            scale_confidence=0.85,
            whip_prob=0.82,
            audio_confidence=0.70,
            dinoraft_prob=0.95,
            config=self.cfg,
        )
        self.assertEqual(dec.verdict, "GOLD_POSITIVE")
        self.assertFalse(dec.ropeless_veto)
        self.assertEqual(dec.active_referees, 4)
        self.assertGreater(dec.var_prob, 0.85)

    def test_dual_vision_ropeless_veto_blocks_pose_false_positive(self) -> None:
        dec = evaluate_clip_4ref(
            pose_prob=0.95,
            handle_prob=0.18,
            scale_confidence=0.45,  # medium shot, below close-up 0.70 threshold
            whip_prob=0.10,
            audio_confidence=0.0,   # mute / BGM
            dinoraft_prob=0.06,     # Referee 4 confirms no rope
            config=self.cfg,
        )
        self.assertTrue(dec.ropeless_veto)
        self.assertEqual(dec.verdict, "GOLD_HARD_NEGATIVE")
        self.assertEqual(dec.reason, "ropeless_veto_dual_vision_no_rope")
        self.assertLessEqual(dec.var_prob, 0.20)

    def test_strong_dinoraft_overrides_single_close_eyes_miss(self) -> None:
        dec = evaluate_clip_4ref(
            pose_prob=0.90,
            handle_prob=0.12,       # blurred/occluded wrist handle
            scale_confidence=0.80,
            whip_prob=None,
            audio_confidence=0.0,
            dinoraft_prob=0.94,     # full-frame clearly sees rope arc
            config=self.cfg,
        )
        self.assertFalse(dec.ropeless_veto)
        self.assertNotEqual(dec.verdict, "GOLD_HARD_NEGATIVE")

    def test_graceful_fallback_when_all_missing(self) -> None:
        dec = evaluate_clip_4ref(config=self.cfg)
        self.assertEqual(dec.verdict, "QUARANTINE")
        self.assertEqual(dec.active_referees, 0)

    def test_synthetic_audit_4ref_oof_and_flip_tracking(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            ref2_dir = root / "ref23"
            ref2_dir.mkdir()
            (ref2_dir / "fold_0_oof.json").write_text(
                json.dumps(
                    {
                        "val_predictions": [
                            {"stem": "pos_1", "label": 1, "handle_prob": 0.90, "scale_confidence": 0.85},
                            {"stem": "pos_2", "label": 1, "handle_prob": 0.55, "scale_confidence": 0.50},
                            {"stem": "neg_1", "label": 0, "handle_prob": 0.20, "scale_confidence": 0.40},
                            {"stem": "neg_2", "label": 0, "handle_prob": 0.65, "scale_confidence": 0.30},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            (ref2_dir / "ref3_audio_oof.json").write_text(
                json.dumps(
                    [
                        {"stem": "pos_1", "whip_prob": 0.85, "audio_confidence": 0.80},
                        {"stem": "neg_1", "whip_prob": 0.15, "audio_confidence": 0.10},
                    ]
                ),
                encoding="utf-8",
            )
            ref4_path = root / "jgt_v13_referee4_oof.json"
            ref4_path.write_text(
                json.dumps(
                    {
                        "predictions": [
                            {"stem": "pos_1", "label": 1, "dinoraft_prob": 0.96},
                            {"stem": "pos_2", "label": 1, "dinoraft_prob": 0.94},
                            {"stem": "neg_1", "label": 0, "dinoraft_prob": 0.04},
                            {"stem": "neg_2", "label": 0, "dinoraft_prob": 0.05},
                        ]
                    }
                ),
                encoding="utf-8",
            )
            summary = audit_4ref_oof(ref4_oof_path=ref4_path, ref2_dir=ref2_dir)
            self.assertEqual(summary["coverage"]["total_videos"], 4)
            self.assertEqual(summary["full_pool_comparison"]["var_4ref_upgraded"]["auroc"], 1.0)
            self.assertGreaterEqual(summary["flip_audit"]["positive_flips_count"], 1)
            self.assertEqual(summary["flip_audit"]["negative_flips_count"], 0)


if __name__ == "__main__":
    unittest.main()
