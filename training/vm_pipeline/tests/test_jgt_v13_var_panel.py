#!/usr/bin/env python3
"""Unit and chaos tests for JGT-v13 3-Referee VAR Panel."""

from __future__ import annotations

import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import jgt_v13_var_3referee_panel as panel


def test_clear_positive_consensus() -> None:
    d = panel.evaluate_clip(pose_prob=0.95, handle_prob=0.92, scale_confidence=0.95, whip_prob=0.88, audio_confidence=0.90)
    assert d.verdict == "GOLD_POSITIVE"
    assert not d.ropeless_veto
    assert d.var_prob >= 0.90
    assert d.active_referees == 3


def test_ropeless_villain_veto_overrides_fooled_pose() -> None:
    # Pose is fooled by realistic ropeless jumping (0.92), but close-up Eyes see no handle (0.04) and Ears hear no whip
    d = panel.evaluate_clip(pose_prob=0.92, handle_prob=0.04, scale_confidence=0.95, whip_prob=0.12, audio_confidence=0.80)
    assert d.ropeless_veto is True
    assert d.verdict == "GOLD_HARD_NEGATIVE"
    assert d.var_prob <= 0.20


def test_wide_shot_protected_from_false_veto() -> None:
    # Camera far away (scale_confidence=0.25): Eyes uncertain/low, but Pose & Ears confirm real jump rope
    d = panel.evaluate_clip(pose_prob=0.96, handle_prob=0.10, scale_confidence=0.25, whip_prob=0.85, audio_confidence=0.80)
    assert d.ropeless_veto is False
    assert d.verdict == "GOLD_POSITIVE"
    assert d.var_prob >= 0.75


def test_loud_bgm_silences_audio_referee() -> None:
    # Loud BGM sets audio_confidence=0.0 so a wrong audio score (0.02) cannot drag down Pose + Eyes
    d = panel.evaluate_clip(pose_prob=0.92, handle_prob=0.90, scale_confidence=0.90, whip_prob=0.02, audio_confidence=0.0)
    assert d.eff_weights["ears"] == 0.0
    assert d.verdict == "GOLD_POSITIVE"


def test_ambiguous_clip_goes_to_quarantine() -> None:
    d = panel.evaluate_clip(pose_prob=0.55, handle_prob=0.45, scale_confidence=0.60, whip_prob=0.50, audio_confidence=0.50)
    assert d.verdict == "QUARANTINE"


def test_chaos_nan_and_missing_inputs() -> None:
    d_empty = panel.evaluate_clip(pose_prob=None, handle_prob=None, whip_prob=None)
    assert d_empty.verdict == "QUARANTINE" and math.isfinite(d_empty.var_prob)
    d_nan = panel.evaluate_clip(pose_prob=float("nan"), handle_prob=0.90, scale_confidence=float("inf"), whip_prob=float("-inf"), audio_confidence=float("nan"))
    assert math.isfinite(d_nan.var_prob) and 0.0 <= d_nan.var_prob <= 1.0


if __name__ == "__main__":
    for fn in (
        test_clear_positive_consensus,
        test_ropeless_villain_veto_overrides_fooled_pose,
        test_wide_shot_protected_from_false_veto,
        test_loud_bgm_silences_audio_referee,
        test_ambiguous_clip_goes_to_quarantine,
        test_chaos_nan_and_missing_inputs,
    ):
        fn()
    print("ALL 6 VAR 3-REFEREE PANEL UNIT + CHAOS TESTS PASSED!")
