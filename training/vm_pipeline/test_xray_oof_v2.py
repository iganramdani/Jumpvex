#!/usr/bin/env python3
"""Unit tests for Big-Tech Post-Train X-Ray v2 (multi-threshold sweep, slices, margin, paired bootstrap)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import calibrate_ai08 as cal
import xray_oof


class _FakePrepared:
    def __init__(self, name: str, gt_jumps: int, scores: np.ndarray, timestamps: np.ndarray):
        self.name = name
        self.gt_jumps = gt_jumps
        self.is_ijrc = False
        self.timestamps = timestamps
        self.features = np.zeros((len(timestamps), 24), dtype=np.float32)
        self.sessions = [(0, len(timestamps), scores)]
        self.peak_cache = {}
        self.empty_interval_cache = {}


class _FakeCalMod:
    Candidate = cal.Candidate
    count_accuracies = staticmethod(cal.count_accuracies)

    @staticmethod
    def accepted_peaks(rec, cand):
        scores = rec.sessions[0][2]
        return [int(i) for i in range(len(scores)) if float(scores[i]) >= float(cand.threshold)]

    @staticmethod
    def score_records(prepared, indices, cand, negatives):
        total_gt = total_pred = total_abs_err = neg_fp = 0
        for idx in indices:
            rec = prepared[idx]
            pks = _FakeCalMod.accepted_peaks(rec, cand)
            total_gt += rec.gt_jumps
            total_pred += len(pks)
            total_abs_err += abs(len(pks) - rec.gt_jumps)
            wins = negatives.get(rec.name, [])
            for pk in pks:
                ts = int(rec.timestamps[pk])
                if any(s <= ts < e for s, e in wins):
                    neg_fp += 1
        strict, vol = cal.count_accuracies(total_gt, total_pred, total_abs_err)
        return {
            "strict_acc": round(strict, 4),
            "vol_acc": round(vol, 4),
            "negative_fp": neg_fp,
        }


class TestPostTrainXrayV2(unittest.TestCase):
    def test_paired_bootstrap_detects_significant_win_and_noise_tie(self) -> None:
        gt = np.array([40, 50, 30, 60, 45, 55, 35, 25, 0, 0], dtype=np.float64)
        err_base = np.array([10, 12, 8, 14, 9, 11, 7, 6, 4, 3], dtype=np.float64)
        err_new = np.array([2, 3, 2, 4, 2, 3, 1, 1, 0, 0], dtype=np.float64)
        fp_base = np.array([0, 0, 0, 0, 0, 0, 0, 0, 4, 3], dtype=np.float64)
        fp_new = np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0], dtype=np.float64)

        win_res = xray_oof.paired_bootstrap_compare(gt, err_base, err_new, fp_base, fp_new, n_bootstrap=1000, n_perm=1000)
        self.assertEqual(win_res["stat_verdict"], "SIGNIFICANT_WIN")
        self.assertGreater(win_res["delta_strict_pp"], 10.0)
        self.assertGreater(win_res["delta_strict_ci95"][0], 0.0)
        self.assertLess(win_res["perm_p_value"], 0.05)
        self.assertEqual(win_res["delta_fp"], -7)
        self.assertEqual(win_res["video_wtl"], {"wins": 10, "ties": 0, "losses": 0})

        tie_res = xray_oof.paired_bootstrap_compare(gt, err_base, err_base.copy(), fp_base, fp_base.copy(), n_bootstrap=500, n_perm=500)
        self.assertEqual(tie_res["stat_verdict"], "NOISE_TIE")
        self.assertEqual(tie_res["delta_strict_pp"], 0.0)
        self.assertEqual(tie_res["perm_p_value"], 1.0)

    def test_compute_and_format_post_train_xray_v2(self) -> None:
        ts = np.arange(50, dtype=np.int64) * 100
        # 1 high-vol pos (gt=40), 1 dead pos (gt=25, pred=0), 1 zero-jump neg
        sc_high = np.array([0.85] * 40 + [0.10] * 10, dtype=np.float32)
        sc_dead = np.full(50, 0.05, dtype=np.float32)
        sc_neg_base = np.array([0.80] * 5 + [0.10] * 45, dtype=np.float32)
        sc_neg_new = np.full(50, 0.10, dtype=np.float32)

        base_prep = [
            _FakePrepared("pos_high.mp4", 40, sc_high, ts),
            _FakePrepared("pos_dead.mp4", 25, sc_dead, ts),
            _FakePrepared("neg_zero.mp4", 0, sc_neg_base, ts),
        ]
        new_prep = [
            _FakePrepared("pos_high.mp4", 40, sc_high, ts),
            _FakePrepared("pos_dead.mp4", 25, sc_dead, ts),
            _FakePrepared("neg_zero.mp4", 0, sc_neg_new, ts),
        ]
        neg_iv = {"neg_zero.mp4": [(0, 5000)]}

        rep = xray_oof.compute_post_train_xray_v2(
            new_prep,
            neg_iv,
            _FakeCalMod(),
            baseline_prepared=base_prep,
            baseline_label="exp075a",
            n_bootstrap=400,
        )
        self.assertEqual(rep["schema_version"], "xray_v2.0")
        self.assertEqual(len(rep["threshold_sweep"]), 6)
        self.assertEqual(rep["domain_slices"]["positive_all"]["dead_positives_gt20"], 1)
        self.assertEqual(rep["domain_slices"]["zero_jump_neg_all"]["total_fp"], 0)
        self.assertEqual(rep["domain_slices"]["zero_jump_neg_all"]["zero_fp_rate_pct"], 100.0)
        self.assertEqual(rep["top_offenders_delta_at_focus"][0]["filename"], "neg_zero.mp4")
        self.assertEqual(rep["top_offenders_delta_at_focus"][0]["delta_fp"], -5)

        # Test channel p0/p3 diagnostics + metadata-driven negative category classification
        raw_new = {
            "pos_high.mp4": np.tile(np.array([2.0, -2.0, -2.0, 2.5], dtype=np.float32), (50, 1)),
            "pos_dead.mp4": np.tile(np.array([-2.0, -2.0, -2.0, -2.0], dtype=np.float32), (50, 1)),
            "neg_zero.mp4": np.tile(np.array([-1.5, -2.0, -2.0, -1.8], dtype=np.float32), (50, 1)),
        }
        raw_base = {
            "pos_high.mp4": np.tile(np.array([1.5, -2.0, -2.0, 2.0], dtype=np.float32), (50, 1)),
            "pos_dead.mp4": np.tile(np.array([-2.0, -2.0, -2.0, -2.0], dtype=np.float32), (50, 1)),
            "neg_zero.mp4": np.tile(np.array([0.5, -2.0, -2.0, 0.2], dtype=np.float32), (50, 1)),
        }
        rep_ch = xray_oof.compute_post_train_xray_v2(
            new_prep,
            neg_iv,
            _FakeCalMod(),
            baseline_prepared=base_prep,
            baseline_label="exp075a",
            raw_oof_logits=raw_new,
            base_oof_logits=raw_base,
            n_bootstrap=200,
        )
        ch = rep_ch["channel_logit_diagnostics"]
        self.assertIsNotNone(ch)
        self.assertGreater(ch["delta_vs_baseline"]["positive_all"]["delta_p0_p95_med"], 0.0)
        self.assertLess(ch["delta_vs_baseline"]["zero_jump_neg_all"]["delta_p3_p50_med"], 0.0)

        meta = xray_oof._load_neg_category_metadata()
        self.assertEqual(xray_oof._classify_neg_video_category("CA4qlPSnJ-e_0jump.mp4", meta_map=meta), "shuffle_dance")
        self.assertEqual(xray_oof._classify_neg_video_category("VID_20261211_105456_950.mp4", meta_map=meta), "boxing_or_footwork")
        self.assertEqual(xray_oof._classify_neg_video_category("VID_20261213_071856_406.mp4", meta_map=meta), "cardio_or_warmup")

        txt = xray_oof.format_post_train_xray_v2(rep_ch)
        self.assertIn("MANDATORY POST-TRAIN X-RAY v2", txt)
        self.assertIn("PAIRED BOOTSTRAP @0.75 vs exp075a", txt)
        self.assertIn("CHANNEL P0/P3 SHIFT vs exp075a", txt)
        self.assertIn("neg_zero.mp4", txt)


if __name__ == "__main__":
    unittest.main()
