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

    def test_android_parity_default_and_cv_temperature_scaling(self) -> None:
        ts = np.arange(40, dtype=np.int64) * 100
        # Raw logits at +0.6 produce sigmoid ~0.646 (below 0.75); at T=0.40 -> +1.5 -> sigmoid ~0.818 (above 0.75)
        pos_logits = np.full((40, 4), -4.0, dtype=np.float32)
        pos_logits[:10, 0] = 0.6
        pos_logits[:10, 3] = 2.0
        neg_logits = np.full((40, 4), -4.0, dtype=np.float32)

        fold_recs = {
            0: [
                {"name": "f0_pos.mp4", "gt_jumps": 10, "ts": ts, "feats": np.zeros((40, 24), dtype=np.float32)},
                {"name": "f0_neg.mp4", "gt_jumps": 0, "ts": ts, "feats": np.zeros((40, 24), dtype=np.float32)},
            ],
            1: [
                {"name": "f1_pos.mp4", "gt_jumps": 10, "ts": ts, "feats": np.zeros((40, 24), dtype=np.float32)},
                {"name": "f1_neg.mp4", "gt_jumps": 0, "ts": ts, "feats": np.zeros((40, 24), dtype=np.float32)},
            ],
        }
        oof_logits = {
            "f0_pos.mp4": pos_logits,
            "f0_neg.mp4": neg_logits,
            "f1_pos.mp4": pos_logits,
            "f1_neg.mp4": neg_logits,
        }
        neg_iv = {"f0_neg.mp4": [(0, 4000)], "f1_neg.mp4": [(0, 4000)]}

        class _LogitCalMod(_FakeCalMod):
            @staticmethod
            def prepare_records(recs, _session=None, oof_logits=None):
                out = []
                for r in recs:
                    lg = oof_logits[r["name"]]
                    p0 = 1.0 / (1.0 + np.exp(-lg[:, 0]))
                    p3 = 1.0 / (1.0 + np.exp(-lg[:, 3]))
                    scores = (p0 * (0.35 + 0.65 * p3)).astype(np.float32)
                    out.append(_FakePrepared(r["name"], int(r["gt_jumps"]), scores, r["ts"]))
                return out

        prep_raw = _LogitCalMod.prepare_records(fold_recs[0] + fold_recs[1], None, oof_logits)
        rep = xray_oof.compute_post_train_xray_v2(prep_raw, neg_iv, _LogitCalMod(), n_bootstrap=100)
        self.assertEqual(rep["decoder_min_kinematic_lift"], 0.0)
        self.assertEqual(rep["decoder_min_hip_lift"], 0.0)

        ts_res = xray_oof.fit_cv_temperature_scaling(
            fold_recs,
            oof_logits,
            neg_iv,
            _LogitCalMod(),
            baseline_prepared=prep_raw,
            thresholds=(0.75,),
            temp_grid=(0.40, 1.00),
            n_bootstrap=200,
        )
        r75 = ts_res["results"]["thr_0.75"]
        self.assertEqual(r75["recommended_global_temperature"], 0.4)
        self.assertEqual(r75["fold_selected_temperatures"], {"fold_0": 0.4, "fold_1": 0.4})
        self.assertEqual(r75["cv_strict"], 100.0)
        self.assertEqual(r75["cv_fp"], 0)
        self.assertGreater(r75["paired_bootstrap_vs_baseline"]["delta_strict_pp"], 50.0)

    def test_freestyle_max_ank_target_recovers_alternating_single_leg_peaks(self) -> None:
        import train_v18 as tv18

        t = 120
        feats = np.zeros((t, 24), dtype=np.float32)
        # Simulate alternating single-leg footwork: left ankle lifts at even peaks, right at odd peaks (min_ank == 0)
        for idx, frame in enumerate(range(10, 110, 10)):
            feats[frame, 0] = 0.025  # modest hip lift
            feats[frame, 1 if idx % 2 == 0 else 2] = 0.09  # single-leg ankle lift
        rec_base = {"name": "alt_footwork.mp4", "gt_jumps": 10, "is_ijrc": False, "feats": feats}
        tgt_leg = tv18.build_count_calibrated_targets({**rec_base, "target_signal_mode": "legacy_bilateral"})
        tgt_max = tv18.build_count_calibrated_targets({**rec_base, "target_signal_mode": "freestyle_max_ank"})
        self.assertEqual(tgt_max.shape, (t, tv18.NUM_OUTPUTS))
        self.assertGreater(float(tgt_max[:, 0].sum()), float(tgt_leg[:, 0].sum()))


if __name__ == "__main__":
    unittest.main()
