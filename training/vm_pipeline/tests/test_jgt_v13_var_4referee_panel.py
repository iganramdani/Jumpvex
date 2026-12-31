#!/usr/bin/env python3
"""Unit tests for JGT-v13 Full 4-Referee Cloud VAR Panel."""

from __future__ import annotations

import json
import pathlib
import tempfile
import unittest

import sys
_VM_PIPELINE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(_VM_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(_VM_PIPELINE_DIR))

from jgt_v13_var_4referee_panel import (
    audit_4ref_oof,
    evaluate_clip_4ref,
    load_4ref_config,
)


class TestJgtV13Var4RefereePanel(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = load_4ref_config()
        self.legacy_4ref_cfg = json.loads(json.dumps(self.cfg))
        self.legacy_4ref_cfg["referees"]["ref2_eyes"]["base_weight"] = 0.27
        self.legacy_4ref_cfg["referees"]["ref2_eyes"]["min_confidence_floor"] = 0.25
        self.legacy_4ref_cfg["referees"]["ref2_eyes"]["use_topk_prob"] = False
        self.legacy_4ref_cfg["referees"]["ref3_ears"]["base_weight"] = 0.08
        self.legacy_4ref_cfg["ref2_temporal_consistency"]["enabled"] = True
        self.legacy_4ref_cfg["supermajority_positive_rescue"]["enabled"] = True
        self.legacy_4ref_cfg["ropeless_veto_guard"]["enabled"] = True
        self.legacy_4ref_cfg["verdict_thresholds"]["gold_positive_min"] = 0.75
        self.legacy_4ref_cfg["verdict_thresholds"]["gold_positive_pose_min"] = 0.0
        self.legacy_4ref_cfg["verdict_thresholds"]["gold_hard_negative_max"] = 0.25

    def test_4ref_strong_positive_consensus(self) -> None:
        dec = evaluate_clip_4ref(
            pose_prob=0.92,
            handle_prob=0.89,
            scale_confidence=0.85,
            whip_prob=0.82,
            audio_confidence=0.70,
            dinoraft_prob=0.95,
            config=self.legacy_4ref_cfg,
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
            config=self.legacy_4ref_cfg,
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
            config=self.legacy_4ref_cfg,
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


    def test_ref2_temporal_consistency_downweights_inconsistent_eyes(self) -> None:
        consistent = evaluate_clip_4ref(
            pose_prob=0.10,
            handle_prob=0.55,
            handle_topk_prob=0.56,
            scale_confidence=0.90,
            whip_prob=0.12,
            audio_confidence=0.80,
            dinoraft_prob=0.15,
            config=self.legacy_4ref_cfg,
        )
        inconsistent = evaluate_clip_4ref(
            pose_prob=0.10,
            handle_prob=0.55,
            handle_topk_prob=0.95,  # large temporal gap -> erratic false-alarm spikes
            scale_confidence=0.90,
            whip_prob=0.12,
            audio_confidence=0.80,
            dinoraft_prob=0.15,
            config=self.legacy_4ref_cfg,
        )
        self.assertLess(inconsistent.eff_weights["eyes"], consistent.eff_weights["eyes"])
        self.assertLess(inconsistent.var_prob, consistent.var_prob)
        self.assertEqual(inconsistent.verdict, "GOLD_HARD_NEGATIVE")

    def test_supermajority_3of4_rescues_single_referee_blindspot(self) -> None:
        dec = evaluate_clip_4ref(
            pose_prob=0.99,
            handle_prob=0.95,
            scale_confidence=0.90,
            whip_prob=0.92,
            audio_confidence=0.80,
            dinoraft_prob=0.12,  # single referee miss pulls weighted average into quarantine
            config=self.legacy_4ref_cfg,
        )
        self.assertFalse(dec.ropeless_veto)
        self.assertEqual(dec.verdict, "GOLD_POSITIVE")
        self.assertEqual(dec.reason, "supermajority_3of4_positive_consensus")
        self.assertGreaterEqual(dec.var_prob, 0.76)

    def test_supermajority_does_not_promote_with_only_2_strong_votes(self) -> None:
        dec = evaluate_clip_4ref(
            pose_prob=0.92,
            handle_prob=0.90,
            scale_confidence=0.80,
            whip_prob=0.40,
            audio_confidence=0.80,
            dinoraft_prob=0.20,
            config=self.legacy_4ref_cfg,
        )
        self.assertEqual(dec.verdict, "QUARANTINE")
        self.assertEqual(dec.reason, "ambiguous_or_referee_disagreement")

    def test_ropeless_veto_overrides_supermajority_guard(self) -> None:
        dec = evaluate_clip_4ref(
            pose_prob=0.98,
            handle_prob=0.10,
            scale_confidence=0.85,
            whip_prob=0.20,
            audio_confidence=0.50,
            dinoraft_prob=0.10,
            config=self.legacy_4ref_cfg,
        )
        self.assertTrue(dec.ropeless_veto)
        self.assertEqual(dec.verdict, "GOLD_HARD_NEGATIVE")


    def test_require_mandatory_referees_quarantines_missing_ref2_handle(self) -> None:
        dec = evaluate_clip_4ref(
            pose_prob=0.98,
            handle_prob=None,
            scale_confidence=0.0,
            whip_prob=0.90,
            audio_confidence=0.80,
            dinoraft_prob=0.97,
            config=self.cfg,
            require_mandatory_referees=True,
        )
        self.assertEqual(dec.verdict, "QUARANTINE")
        self.assertIn("missing_mandatory_referee:ref2_handle", dec.reason)


    def test_supermajority_blocked_when_ref2_eyes_near_zero(self) -> None:
        # Boxing/footwork hard negative: Ref2 Eyes clearly sees no handle (0.001)
        dec = evaluate_clip_4ref(
            pose_prob=0.980,
            handle_prob=0.001,
            scale_confidence=1.0,
            whip_prob=0.947,
            audio_confidence=1.0,
            dinoraft_prob=0.947,
            config=self.legacy_4ref_cfg,
        )
        self.assertEqual(dec.verdict, "QUARANTINE")
        self.assertEqual(dec.reason, "supermajority_blocked_by_vision_floor")

    def test_supermajority_blocked_when_ref4_dinoraft_near_zero(self) -> None:
        # Shuffle dance hard negative: Ref4 Full-Frame sees no rope motion (0.034)
        dec = evaluate_clip_4ref(
            pose_prob=0.992,
            handle_prob=0.991,
            scale_confidence=1.0,
            whip_prob=0.953,
            audio_confidence=1.0,
            dinoraft_prob=0.034,
            config=self.legacy_4ref_cfg,
        )
        self.assertEqual(dec.verdict, "QUARANTINE")
        self.assertEqual(dec.reason, "supermajority_blocked_by_vision_floor")


    def test_3ref_topk_default_config_ignores_ref3_audio_and_uses_topk(self) -> None:
        # Group B real skipping witness: occluded mean handle_prob (0.171), clear topk (0.271),
        # noisy/low Ref 3 audio must have zero effect (w3 = 0.0).
        dec = evaluate_clip_4ref(
            pose_prob=1.000,
            handle_prob=0.171,
            handle_topk_prob=0.271,
            scale_confidence=0.80,
            whip_prob=0.0,
            audio_confidence=1.0,
            dinoraft_prob=0.969,
            config=self.cfg,
            require_mandatory_referees=True,
        )
        self.assertEqual(dec.verdict, "GOLD_POSITIVE")
        self.assertEqual(dec.reason, "high_confidence_3ref_topk_consensus_positive")
        self.assertEqual(dec.active_referees, 3)
        self.assertEqual(dec.eff_weights["ears"], 0.0)
        self.assertAlmostEqual(dec.var_prob, 0.35 * 1.0 + 0.35 * 0.271 + 0.30 * 0.969, places=5)

    def test_3ref_topk_pose_temporal_floor_blocks_capcut_slowmo_poison(self) -> None:
        # Group A CapCut/slowmo witness: Ref 1 Pose fails (0.278 < 0.50) even though R2/R4 are high.
        dec = evaluate_clip_4ref(
            pose_prob=0.278,
            handle_prob=0.993,
            handle_topk_prob=0.996,
            scale_confidence=1.0,
            whip_prob=0.980,
            audio_confidence=1.0,
            dinoraft_prob=0.978,
            config=self.cfg,
            require_mandatory_referees=True,
        )
        self.assertEqual(dec.verdict, "QUARANTINE")
        self.assertEqual(dec.reason, "positive_blocked_by_pose_temporal_floor")

    def test_3ref_topk_blocks_boxing_plyo_false_positive(self) -> None:
        # Boxing/plyo hard negative witness (23thboxing): high R1/R4 but low R2_topk -> QUARANTINE.
        dec = evaluate_clip_4ref(
            pose_prob=0.961,
            handle_prob=0.184,
            handle_topk_prob=0.248,
            scale_confidence=0.90,
            whip_prob=0.911,
            audio_confidence=1.0,
            dinoraft_prob=0.947,
            config=self.cfg,
            require_mandatory_referees=True,
        )
        self.assertEqual(dec.verdict, "QUARANTINE")
        self.assertLess(dec.var_prob, 0.72)

    def test_3ref_topk_hard_negative_cutoff_024(self) -> None:
        hn = evaluate_clip_4ref(
            pose_prob=0.0,
            handle_prob=0.10,
            handle_topk_prob=0.20,
            scale_confidence=0.9,
            whip_prob=0.99,
            audio_confidence=1.0,
            dinoraft_prob=0.50,
            config=self.cfg,
        )
        self.assertEqual(hn.verdict, "GOLD_HARD_NEGATIVE")
        self.assertEqual(hn.reason, "high_confidence_3ref_topk_consensus_negative")
        self.assertLessEqual(hn.var_prob, 0.24)

        borderline = evaluate_clip_4ref(
            pose_prob=0.0,
            handle_prob=0.10,
            handle_topk_prob=0.30,
            scale_confidence=0.9,
            whip_prob=0.0,
            audio_confidence=1.0,
            dinoraft_prob=0.50,
            config=self.cfg,
        )
        self.assertEqual(borderline.verdict, "QUARANTINE")


class TestJgtReferee3AudioWhip(unittest.TestCase):
    @staticmethod
    def _write_mono_wav(path: pathlib.Path, samples_f32: "np.ndarray", sr: int = 16000) -> None:
        import wave
        import numpy as np

        pcm = np.clip(samples_f32 * 32767.0, -32768.0, 32767.0).astype(np.int16)
        with wave.open(str(path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())

    def test_silent_window_gate_and_dense_stride_cap_240(self) -> None:
        import tempfile
        import numpy as np
        import jgt_referee3_audio_whip as ref3

        sr = ref3.AUDIO_SR
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            # 12s clip: [0..4s] silent, [4..8s] loud percussive tone, [8..12s] silent
            wav = np.zeros(12 * sr, dtype=np.float32)
            t = np.arange(4 * sr, dtype=np.float32) / float(sr)
            wav[4 * sr : 8 * sr] = 0.25 * np.sin(2.0 * np.pi * 1200.0 * t)
            self._write_mono_wav(tmp / "clip_sil.wav", wav, sr=sr)

            res = ref3.extract_audio_windows_for_video(tmp / "clip_sil.mp4", wavs_dir=tmp)
            # Total 0.5s-stride 2.0s windows in 12s is 21; silent intro [0..2s] and outro [10..12s] must be skipped.
            self.assertGreater(res.valid_count, 0)
            self.assertLess(res.valid_count, 21)
            self.assertEqual(res.specs.shape, (res.valid_count, 2, ref3.N_MELS, ref3.SPEC_TIME_BINS))
            self.assertTrue(np.all(np.isfinite(res.specs)))

            # 140s loud clip must cap cleanly at MAX_WINDOWS_PER_VIDEO = 240
            long_wav = 0.15 * np.sin(2.0 * np.pi * 800.0 * (np.arange(140 * sr, dtype=np.float32) / float(sr)))
            self._write_mono_wav(tmp / "clip_long.wav", long_wav, sr=sr)
            res_long = ref3.extract_audio_windows_for_video(tmp / "clip_long.mp4", wavs_dir=tmp)
            self.assertEqual(res_long.valid_count, ref3.MAX_WINDOWS_PER_VIDEO)

    def test_pose_audio_alignment_and_fallback_and_p75_percussive(self) -> None:
        import tempfile
        import numpy as np
        import jgt_referee3_audio_whip as ref3

        sr = ref3.AUDIO_SR
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            # 10s clip: first 6s steady low-transient hum, last 4s sharp rhythmic impulses
            wav = np.zeros(10 * sr, dtype=np.float32)
            t_all = np.arange(10 * sr, dtype=np.float32) / float(sr)
            wav[: 6 * sr] = 0.10 * np.sin(2.0 * np.pi * 400.0 * t_all[: 6 * sr])
            # Sharp impulses every 0.3s in [6s..10s]
            wav[6 * sr :] = 0.02 * np.sin(2.0 * np.pi * 400.0 * t_all[6 * sr :])
            for k in range(int(6.1 * sr), int(9.9 * sr), int(0.3 * sr)):
                wav[k : k + 64] = 0.70
            self._write_mono_wav(tmp / "clip_align.wav", wav, sr=sr)

            res_all = ref3.extract_audio_windows_for_video(tmp / "clip_align.mp4", wavs_dir=tmp)
            # 10s -> (10 - 2) / 0.5 + 1 = 17 audible windows
            self.assertEqual(res_all.valid_count, 17)

            # Pose timestamps only in [5.5s..9.5s] -> filters to aligned windows (>= 4)
            pose_ts = [5.5 + 0.1 * i for i in range(41)]
            res_aligned = ref3.extract_audio_windows_for_video(
                tmp / "clip_align.mp4", wavs_dir=tmp, active_pose_ts_s=pose_ts
            )
            self.assertGreaterEqual(res_aligned.valid_count, 4)
            self.assertLess(res_aligned.valid_count, res_all.valid_count)

            # Sparse pose timestamp far away -> < 4 aligned windows -> fallback to all 17 audible windows
            res_fallback = ref3.extract_audio_windows_for_video(
                tmp / "clip_align.mp4", wavs_dir=tmp, active_pose_ts_s=[50.0]
            )
            self.assertEqual(res_fallback.valid_count, res_all.valid_count)

            # Verify p75 percussive_ratio exceeds median on mixed steady + impulsive clip
            percs = []
            wav_hpf = ref3.sosfilt(ref3._HPF_SOS, wav).astype(np.float32)
            for s in range(0, len(wav_hpf) - ref3.WINDOW_SAMPLES + 1, ref3.WINDOW_STRIDE_SAMPLES):
                _, pr = ref3._compute_dual_spec(wav_hpf[s : s + ref3.WINDOW_SAMPLES])
                percs.append(pr)
            self.assertAlmostEqual(res_all.percussive_ratio, round(float(np.percentile(percs, 75)), 4), places=4)
            self.assertGreater(res_all.percussive_ratio, float(np.median(percs)))


if __name__ == "__main__":
    unittest.main()
