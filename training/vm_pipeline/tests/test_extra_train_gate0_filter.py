#!/usr/bin/env python3
"""Unit tests for Gate 0 Data-Centric Extra Train 3618 filter."""

from __future__ import annotations

import pathlib
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import extra_train_gate0_filter as g0


class _DummyNpz:
    def __init__(self, mapping: dict[str, np.ndarray]) -> None:
        self._m = mapping
        self.files = list(mapping.keys())

    def __getitem__(self, key: str) -> np.ndarray:
        return self._m[key]


def test_quarantines_flipped_pos_to_neg_unless_4ref_certified() -> None:
    manifest = {
        "schema_version": "test_v1",
        "clips": [
            {
                "stem": "ds8_kag_ucf101_pos_v_JumpRope_g01_c02",
                "tier": "tier_3c_pure_hard_neg",
                "source": "jgt_v13_rescued_neg",
            },
            {
                "stem": "k400_certified_neg",
                "tier": "tier_3c_pure_hard_neg",
                "source": "jgt_v13_rescued_neg",
            },
            {
                "stem": "hn_pb_01e83deb_knee_to_chest",
                "tier": "tier_3c_pure_hard_neg",
                "source": "rhythmic_bounce_hardneg",
            },
        ],
    }
    rep = g0.audit_extra_train_manifest(
        manifest=manifest,
        var4_verdicts={"k400_certified_neg": "GOLD_HARD_NEGATIVE"},
    )
    q = set(rep["quarantined_stems"])
    assert "ds8_kag_ucf101_pos_v_JumpRope_g01_c02" in q
    assert "k400_certified_neg" not in q
    assert "hn_pb_01e83deb_knee_to_chest" not in q
    assert rep["summary"]["clean_neg"] == 2
    assert rep["summary"]["bucket_counts"]["CONTRA_ACTIVE"] == 1


def test_quarantines_high_cv_mismatch_dead_amask_and_leakage() -> None:
    manifest = {
        "schema_version": "test_v1",
        "clips": [
            {"stem": "silver_ok", "tier": "tier_3b_silver_teacher", "cv": 0.12, "gt_count": 10.0},
            {"stem": "silver_noisy_cv", "tier": "tier_3b_silver_teacher", "cv": 0.31, "gt_count": 10.0},
            {"stem": "silver_mismatch", "tier": "tier_3b_silver_teacher", "cv": 0.08, "gt_count": 20.0},
            {"stem": "gold_dead_amask", "tier": "tier_3a_gold_human", "gt_count": 5.0},
            {"stem": "ho_leak_clip", "tier": "tier_3a_gold_human", "gt_count": 10.0},
        ],
    }
    npz = _DummyNpz(
        {
            "silver_ok__rate": np.full(300, 1.0, dtype=np.float32),  # 10.0 jumps
            "silver_ok__amask": np.ones(300, dtype=np.float32),
            "silver_noisy_cv__rate": np.full(300, 1.0, dtype=np.float32),
            "silver_noisy_cv__amask": np.ones(300, dtype=np.float32),
            "silver_mismatch__rate": np.full(300, 0.9, dtype=np.float32),  # 9.0 vs 20.0 -> 0.45 ratio
            "silver_mismatch__amask": np.ones(300, dtype=np.float32),
            "gold_dead_amask__rate": np.full(300, 0.5, dtype=np.float32),  # 5.0 jumps
            "gold_dead_amask__amask": np.zeros(300, dtype=np.float32),  # dead amask
            "ho_leak_clip__rate": np.full(300, 1.0, dtype=np.float32),
            "ho_leak_clip__amask": np.ones(300, dtype=np.float32),
        }
    )
    rep = g0.audit_extra_train_manifest(
        manifest=manifest,
        targets_npz=npz,
        holdout_stems={"ho_leak_clip"},
    )
    q = set(rep["quarantined_stems"])
    assert "silver_ok" not in q
    assert "silver_noisy_cv" in q
    assert "silver_mismatch" in q
    assert "gold_dead_amask" in q
    assert "ho_leak_clip" in q
    assert rep["summary"]["clean_pos"] == 1


def test_load_gate0_quarantine_stems_roundtrip() -> None:
    with tempfile.TemporaryDirectory() as td:
        p = pathlib.Path(td) / "q.json"
        p.write_text('{"quarantined_stems": ["a", "b"]}', encoding="utf-8")
        assert g0.load_gate0_quarantine_stems(p) == {"a", "b"}
        assert g0.load_gate0_quarantine_stems(pathlib.Path(td) / "missing.json") == set()


if __name__ == "__main__":
    test_quarantines_flipped_pos_to_neg_unless_4ref_certified()
    test_quarantines_high_cv_mismatch_dead_amask_and_leakage()
    test_load_gate0_quarantine_stems_roundtrip()
    print("ALL 3 GATE 0 EXTRA TRAIN FILTER UNIT TESTS PASSED!")
