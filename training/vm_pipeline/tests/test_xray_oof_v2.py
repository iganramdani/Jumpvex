#!/usr/bin/env python3
"""Unit tests for Big-Tech Post-Train X-Ray v2 (multi-threshold sweep, slices, margin, paired bootstrap)."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parents[1]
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


def _spike_probs(n_frames: int, peaks: list[tuple[int, float]]) -> np.ndarray:
    probs = np.zeros(n_frames, dtype=np.float64)
    for idx, val in peaks:
        probs[idx] = val
    return probs


class TestHysteresisBoutDecoder(unittest.TestCase):
    def test_isolated_spikes_rejected_when_min_bout_jumps_3(self) -> None:
        one = _spike_probs(50, [(10, 0.90)])
        two = _spike_probs(50, [(10, 0.90), (15, 0.90)])
        self.assertEqual(xray_oof.decode_hysteresis_bout_peaks(one, min_bout_jumps=3).tolist(), [])
        self.assertEqual(xray_oof.decode_hysteresis_bout_peaks(two, min_bout_jumps=3).tolist(), [])
        # Control: the same spikes are real peaks once the bout minimum allows them.
        self.assertEqual(xray_oof.decode_hysteresis_bout_peaks(one, min_bout_jumps=1).tolist(), [10])
        self.assertEqual(xray_oof.decode_hysteresis_bout_peaks(two, min_bout_jumps=2).tolist(), [10, 15])

    def test_valid_bout_rescues_weak_rhythmic_peaks(self) -> None:
        probs = _spike_probs(60, [(10, 0.90), (15, 0.60), (20, 0.55), (25, 0.60)])
        peaks = xray_oof.decode_hysteresis_bout_peaks(
            probs, thr_enter=0.75, thr_stay=0.50, max_gap_frames=10, min_bout_jumps=3
        )
        self.assertEqual(peaks.tolist(), [10, 15, 20, 25])
        # Without an enter peak, the same weak peaks never open a bout.
        weak_only = _spike_probs(60, [(10, 0.60), (15, 0.60), (20, 0.60), (25, 0.60)])
        self.assertEqual(xray_oof.decode_hysteresis_bout_peaks(weak_only, min_bout_jumps=1).tolist(), [])

    def test_gap_closes_bout_and_weak_peak_does_not_retrigger(self) -> None:
        # Gap of exactly max_gap_frames stays inside the bout; gap+1 closes it.
        boundary = _spike_probs(80, [(10, 0.90), (15, 0.90), (20, 0.90), (30, 0.60)])
        self.assertEqual(
            xray_oof.decode_hysteresis_bout_peaks(boundary, max_gap_frames=10).tolist(),
            [10, 15, 20, 30],
        )
        closed = _spike_probs(90, [(10, 0.90), (15, 0.90), (20, 0.90), (31, 0.60), (36, 0.60), (41, 0.60)])
        self.assertEqual(
            xray_oof.decode_hysteresis_bout_peaks(closed, max_gap_frames=10).tolist(),
            [10, 15, 20],
        )
        # A strong peak after the gap opens a fresh bout.
        reopened = _spike_probs(90, [(10, 0.90), (15, 0.90), (20, 0.90), (40, 0.90), (45, 0.60), (50, 0.60)])
        self.assertEqual(
            xray_oof.decode_hysteresis_bout_peaks(reopened, max_gap_frames=10).tolist(),
            [10, 15, 20, 40, 45, 50],
        )

    def test_degenerate_and_nonfinite_inputs(self) -> None:
        self.assertEqual(xray_oof.decode_hysteresis_bout_peaks(np.array([])).tolist(), [])
        self.assertEqual(xray_oof.decode_hysteresis_bout_peaks(np.zeros(40)).tolist(), [])
        # Constant signal has no local maximum under the Android-parity peak rule.
        self.assertEqual(xray_oof.decode_hysteresis_bout_peaks(np.ones(40)).tolist(), [])
        # T < 3 has no interior frame; T < min_peak_dist can still hold one peak.
        self.assertEqual(xray_oof.decode_hysteresis_bout_peaks(np.array([0.0, 0.95])).tolist(), [])
        self.assertEqual(
            xray_oof.decode_hysteresis_bout_peaks(np.array([0.0, 0.95, 0.0, 0.0]), min_bout_jumps=1).tolist(),
            [1],
        )
        # NaN/Inf fail closed instead of becoming peaks or crashing.
        dirty = np.array([0.0, np.nan, 0.0, np.inf, 0.0, -np.inf, 0.0])
        self.assertEqual(xray_oof.decode_hysteresis_bout_peaks(dirty, min_bout_jumps=1).tolist(), [])
        with self.assertRaises(ValueError):
            xray_oof.decode_hysteresis_bout_peaks(np.zeros(10), thr_enter=0.50, thr_stay=0.75)
        with self.assertRaises(ValueError):
            xray_oof.decode_hysteresis_bout_peaks(np.zeros((4, 4)))

    def test_min_peak_dist_strongest_first_suppression(self) -> None:
        # Weak peak 2 frames before the strong enter peak must not block the bout;
        # a peak exactly min_peak_dist away is allowed.
        probs = _spike_probs(60, [(10, 0.60), (12, 0.95), (15, 0.60), (20, 0.60)])
        peaks = xray_oof.decode_hysteresis_bout_peaks(probs, min_peak_dist=3, min_bout_jumps=3)
        self.assertEqual(peaks.tolist(), [12, 15, 20])

    def test_kinematic_lift_gate_requires_features_and_filters(self) -> None:
        probs = _spike_probs(60, [(10, 0.90), (20, 0.90), (30, 0.90)])
        with self.assertRaises(ValueError):
            xray_oof.decode_hysteresis_bout_peaks(probs, min_kinematic_lift=0.02, min_hip_lift=0.012)
        flat_feats = np.zeros((60, 24), dtype=np.float32)
        self.assertEqual(
            xray_oof.decode_hysteresis_bout_peaks(
                probs, features=flat_feats, min_kinematic_lift=0.02, min_hip_lift=0.012
            ).tolist(),
            [],
        )
        lift_feats = np.zeros((60, 24), dtype=np.float32)
        for idx in (10, 20, 30):
            lift_feats[idx, 0] = 0.03  # hip lift
            lift_feats[idx, 2] = 0.05  # ankle lift
        self.assertEqual(
            xray_oof.decode_hysteresis_bout_peaks(
                probs, features=lift_feats, min_kinematic_lift=0.02, min_hip_lift=0.012
            ).tolist(),
            [10, 20, 30],
        )
        # Default 0.0/0.0 lifts ignore features entirely (Android parity).
        self.assertEqual(
            xray_oof.decode_hysteresis_bout_peaks(probs, features=flat_feats).tolist(),
            [10, 20, 30],
        )


class TestHysteresisNestedCvSweep(unittest.TestCase):
    def _fold_prepared(self, gt_override: dict[int, int] | None = None):
        # 5 folds x (1 positive with 1 strong + 3 weak peaks, 1 negative with an
        # isolated strong spike). Native-rate spacing: peaks 17 frames apart.
        ts = np.arange(120, dtype=np.int64) * 33
        prepared = []
        neg_iv: dict[str, list[tuple[int, int]]] = {}
        for fold in range(5):
            pos_scores = _spike_probs(120, [(10, 0.94), (27, 0.59), (44, 0.59), (61, 0.59)]).astype(np.float32)
            neg_scores = _spike_probs(120, [(50, 0.94)]).astype(np.float32)
            pos_gt = (gt_override or {}).get(2 * fold, 4)
            neg_gt = (gt_override or {}).get(2 * fold + 1, 0)
            prepared.append(_FakePrepared(f"f{fold}_pos.mp4", pos_gt, pos_scores, ts))
            prepared.append(_FakePrepared(f"f{fold}_neg.mp4", neg_gt, neg_scores, ts))
            neg_iv[f"f{fold}_neg.mp4"] = [(0, 120 * 33)]
        folds = [[2 * fold, 2 * fold + 1] for fold in range(5)]
        return prepared, folds, neg_iv

    def test_nested_cv_rescues_weak_peaks_and_rejects_isolated_fp(self) -> None:
        prepared, folds, neg_iv = self._fold_prepared()
        report = xray_oof.run_hysteresis_nested_cv(prepared, folds, neg_iv, _FakeCalMod())
        self.assertEqual(report["videos_scored"], 10)
        self.assertEqual(report["folds"], 5)
        self.assertEqual(report["grid_size"], 81)
        # Standard fixed@0.75 sees only the strong peak (pos pred=1, neg pred=1).
        self.assertEqual(report["standard"]["strict_acc"], 0.0)
        self.assertEqual(report["standard"]["total_fp"], 5)
        self.assertEqual(report["standard"]["max_single_neg_fp"], 1)
        # Nested-CV hysteresis rescues weak peaks and discards isolated bouts.
        self.assertEqual(report["hysteresis_nested_cv"]["strict_acc"], 100.0)
        self.assertEqual(report["hysteresis_nested_cv"]["vol_acc"], 100.0)
        self.assertEqual(report["hysteresis_nested_cv"]["total_fp"], 0)
        self.assertEqual(report["hysteresis_nested_cv"]["max_single_neg_fp"], 0)
        for fold in report["per_fold"]:
            self.assertEqual(
                fold["selected_params"],
                {"thr_enter": 0.75, "thr_stay": 0.50, "max_gap_frames": 30, "min_bout_jumps": 3},
            )
        table = xray_oof.format_hysteresis_sweep_table(report)
        self.assertIn("HYSTERESIS NESTED-CV SWEEP (5 folds, 10 vids, grid=81", table)
        self.assertIn("Nested-CV hysteresis", table)
        self.assertIn("Max Single Neg FP", table)

    def test_fold_selection_ignores_held_out_labels(self) -> None:
        prepared, folds, neg_iv = self._fold_prepared()
        baseline = xray_oof.run_hysteresis_nested_cv(prepared, folds, neg_iv, _FakeCalMod())
        # Corrupting fold 0 ground truth must not change fold 0 parameter
        # selection, because it is fit strictly on folds 1-4.
        corrupted, _, _ = self._fold_prepared(gt_override={0: 99, 1: 50})
        rerun = xray_oof.run_hysteresis_nested_cv(corrupted, folds, neg_iv, _FakeCalMod())
        self.assertEqual(
            rerun["per_fold"][0]["selected_params"],
            baseline["per_fold"][0]["selected_params"],
        )
        with self.assertRaises(ValueError):
            xray_oof.run_hysteresis_nested_cv(prepared, [[0, 1], [2, 3]], neg_iv, _FakeCalMod())

    def test_cli_hysteresis_sweep_default_off_and_end_to_end(self) -> None:
        import contextlib
        import io
        import json
        import struct
        import tempfile

        self.assertFalse(xray_oof._build_parser().parse_args([]).hysteresis_sweep)
        with contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                xray_oof.main([])

        from extract_poses import CHANNEL_SCHEMA_SHA256_PREFIX, NUM_CHANNELS

        n_frames = 120
        ts = np.arange(n_frames, dtype=np.int64) * 33

        def _feats() -> np.ndarray:
            feats = np.zeros((n_frames, NUM_CHANNELS), dtype=np.float32)
            feats[:, 0] = (np.arange(n_frames) % 2) * 0.02  # keep session active
            feats[:, 15] = 1.0  # pose confidence
            return feats

        def _logits(peaks: list[tuple[int, float]]) -> np.ndarray:
            logits = np.full((n_frames, 19), -4.0, dtype=np.float32)
            logits[:, 3] = 4.0
            for idx, p0_logit in peaks:
                logits[idx, 0] = p0_logit
            return logits

        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            records = []
            for fold in range(5):
                pos_name, neg_name = f"f{fold}_pos.mp4", f"f{fold}_neg.mp4"
                records.extend([(pos_name, 4), (neg_name, 0)])
                np.savez_compressed(
                    tmp_path / f"oof_fold_{fold}.npz",
                    **{
                        pos_name: _logits([(10, 3.0), (27, 0.4), (44, 0.4), (61, 0.4)]),
                        neg_name: _logits([(50, 3.0)]),
                    },
                )
            with (tmp_path / "features.jvxbin").open("wb") as fh:
                fh.write(b"JVF8")
                fh.write(struct.pack("<HHI", 2, NUM_CHANNELS, len(records)))
                fh.write(CHANNEL_SCHEMA_SHA256_PREFIX)
                for name, gt in records:
                    encoded = name.encode("utf-8")
                    fh.write(struct.pack("<H", len(encoded)))
                    fh.write(encoded)
                    fh.write(struct.pack("<IIIB", n_frames, gt, 0, 0))
                    fh.write(ts.astype("<i8").tobytes())
                    fh.write(_feats().astype("<f4").tobytes())
            intervals = tmp_path / "intervals.csv"
            intervals.write_text(
                "filename,label,start_ms,end_ms\n"
                + "".join(f"f{fold}_neg.mp4,negative,0,{n_frames * 33}\n" for fold in range(5)),
                encoding="utf-8",
            )
            output = tmp_path / "sweep.json"
            stdout = io.StringIO()
            with contextlib.redirect_stdout(stdout):
                xray_oof.main(
                    [
                        "--hysteresis-sweep",
                        "--oof-fold-dir", str(tmp_path),
                        "--features", str(tmp_path / "features.jvxbin"),
                        "--intervals", str(intervals),
                        "--holdout-manifest", str(tmp_path / "no_holdout.tsv"),
                        "--output", str(output),
                    ]
                )
            self.assertIn("HYSTERESIS NESTED-CV SWEEP (5 folds, 10 vids, grid=81", stdout.getvalue())
            report = json.loads(output.read_text(encoding="utf-8"))
            self.assertEqual(report["hysteresis_nested_cv"]["strict_acc"], 100.0)
            self.assertEqual(report["hysteresis_nested_cv"]["total_fp"], 0)
            self.assertLess(report["standard"]["strict_acc"], 100.0)


if __name__ == "__main__":
    unittest.main()
