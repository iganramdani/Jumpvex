#!/usr/bin/env python3
"""Unit & parity catching tests for eval_dual_veto_parity.py (Android Mini-VAR + global_gatekeeper)."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

PIPE_DIR = Path(__file__).resolve().parents[1]
if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))

import eval_dual_veto_parity as dvp
import export_studio_ensemble as ese
import train_v20 as tv


class TestEvalDualVetoParity(unittest.TestCase):
    def test_select_safe_threshold_blocks_degenerate_098_poisoning(self) -> None:
        # Exact exp-075a failure mode: pose-only calibrate_ai08 returns promoted=None and best.threshold=0.98
        cal_data = {
            "promoted": None,
            "best": {"parameters": {"threshold": 0.98, "min_kinematic_lift": 0.012}},
        }
        # Without dual_veto_audit: must fall back to safe default 0.60, NEVER 0.98
        thr, src, params = dvp.select_safe_threshold(cal_data, dual_veto_audit=None)
        self.assertEqual(thr, 0.60)
        self.assertEqual(src, "safe_default_fallback")
        self.assertEqual(params["threshold"], 0.60)

        # With dual_veto_audit: picks dual_veto_calibrated threshold
        dv_audit = {"recommended_threshold": 0.55, "recommended_parameters": {"threshold": 0.55}}
        thr2, src2, _ = dvp.select_safe_threshold(cal_data, dual_veto_audit=dv_audit)
        self.assertEqual(thr2, 0.55)
        self.assertEqual(src2, "dual_veto_calibrated")

        # When pose-only promoted is valid (<= 0.85), promoted takes priority
        cal_promoted = {"promoted": {"parameters": {"threshold": 0.70}}}
        thr3, src3, _ = dvp.select_safe_threshold(cal_promoted, dual_veto_audit=dv_audit)
        self.assertEqual(thr3, 0.70)
        self.assertEqual(src3, "pose_only_promoted")

    def test_mini_var_dual_veto_kotlin_parity_and_complementarity(self) -> None:
        # 1. Handle-holding non-jump (julia.the.skiing.rabbit): Ref2 sees handle (0.95), but global_gatekeeper vetoes (0.2714 < 0.50)
        v_handle = dvp.evaluate_mini_var_dual_veto(
            pose_prob=0.80,
            handle_prob=0.95,
            eye_scale_confidence=0.85,
            whip_prob=0.10,
            audio_confidence=0.60,
            global_gate_prob=0.2714,
        )
        self.assertTrue(v_handle["ropeless_veto"])
        self.assertTrue(v_handle["global_gate_veto"])
        self.assertFalse(v_handle["eyes_veto"])
        self.assertEqual(v_handle["reason"], "global_gate_veto")

        # 2. Ropeless boxing (VID_20261211_115633_422): global_gatekeeper fooled (0.9293), but Strong-Eyes vetoes (0.04 <= 0.12)
        v_boxing = dvp.evaluate_mini_var_dual_veto(
            pose_prob=0.90,
            handle_prob=0.04,
            eye_scale_confidence=0.75,
            whip_prob=0.60,  # noisy audio overridden by strong close-up eyes
            audio_confidence=0.50,
            global_gate_prob=0.9293,
        )
        self.assertTrue(v_boxing["ropeless_veto"])
        self.assertFalse(v_boxing["global_gate_veto"])
        self.assertTrue(v_boxing["eyes_veto"])
        self.assertEqual(v_boxing["reason"], "eyes_strong_override")

        # 3. Real jump-rope positive: both global_gatekeeper (0.95) and eyes (0.92) confirm active jump rope
        v_pos = dvp.evaluate_mini_var_dual_veto(
            pose_prob=0.91,
            handle_prob=0.92,
            eye_scale_confidence=0.80,
            whip_prob=0.85,
            audio_confidence=0.70,
            global_gate_prob=0.95,
        )
        self.assertFalse(v_pos["ropeless_veto"])
        self.assertEqual(v_pos["reason"], "")

        # 4. Non-finite inputs must sanitize safely without raising or NaN output
        v_nan = dvp.evaluate_mini_var_dual_veto(
            pose_prob=float("nan"),
            handle_prob=float("nan"),
            global_gate_prob=float("nan"),
        )
        self.assertFalse(v_nan["ropeless_veto"])
        self.assertTrue(math.isfinite(v_nan["fused_prob"]))

    def test_aggregate_chunk_gate_prob_and_onnx_two_output_extraction(self) -> None:
        self.assertIsNone(dvp.aggregate_chunk_gate_prob(0.0, 0))
        self.assertAlmostEqual(dvp.aggregate_chunk_gate_prob(0.9 * 900 + 0.1 * 100, 1000), 0.82, places=6)

        # Real PyTorch -> ONNX 2-output export and run_studio_onnx_with_gate verification
        torch.manual_seed(7)
        m = tv.StudioMultiScaleGru(
            in_ch=tv.NUM_CHANNELS,
            out_ch=tv.NUM_OUTPUTS,
            hidden=16,
            global_gatekeeper=True,
            gate_bias_scale=0.0,
        ).eval()
        with tempfile.TemporaryDirectory() as td:
            onnx_path = Path(td) / "studio_test_2out.onnx"
            ese.export_fused_ensemble_onnx([m, m], onnx_path, mode="logit_avg", verify=False, max_mb=5.0)
            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            x = np.zeros((32, tv.NUM_CHANNELS), dtype=np.float32)
            logits, gate_prob = dvp.run_studio_onnx_with_gate(sess, x)
            self.assertEqual(logits.shape, (32, tv.NUM_OUTPUTS))
            self.assertIsNotNone(gate_prob)
            self.assertGreaterEqual(gate_prob, 0.0)
            self.assertLessEqual(gate_prob, 1.0)


    def test_strong_eyes_positive_shield_protects_borderline_positive_only(self) -> None:
        cfg = dvp.DualVetoConfig(mini_var_strong_eyes_positive_shield=0.85)
        # Borderline global_gate (0.4546) + strong Ref2 handle (0.9715) -> shielded (NOT vetoed)
        v_saved = dvp.evaluate_mini_var_dual_veto(
            pose_prob=0.82,
            handle_prob=0.9715,
            eye_scale_confidence=1.0,
            global_gate_prob=0.4546,
            cfg=cfg,
        )
        self.assertFalse(v_saved["ropeless_veto"])
        self.assertFalse(v_saved["global_gate_veto"])

        # Very low global_gate (0.20 < 0.30 floor) + handle (0.95) -> STILL vetoed (non-jumping holder)
        v_holder = dvp.evaluate_mini_var_dual_veto(
            pose_prob=0.80,
            handle_prob=0.95,
            eye_scale_confidence=1.0,
            global_gate_prob=0.20,
            cfg=cfg,
        )
        self.assertTrue(v_holder["ropeless_veto"])
        self.assertTrue(v_holder["global_gate_veto"])

    def test_ref2_eyes_topk_mean_parity_with_redmi_note9_traces(self) -> None:
        # Exact same 4 Redmi Note 9 traces as MiniVarPanelTest.kt
        traces = [
            (
                [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.947,
                 0.000, 0.000, 0.000, 0.006, 0.000, 0.000, 0.257, 0.000],
                0.201667,
            ),
            (
                [0.910, 1.000, 0.891, 0.991, 0.000, 1.000, 0.001, 0.982,
                 1.000, 0.002, 0.001, 0.000, 0.022, 0.000, 0.000, 1.000],
                0.995500,
            ),
            (
                [0.000, 0.144, 0.156, 0.001, 1.000, 0.001, 0.241, 0.015,
                 0.004, 0.207, 0.000, 0.002, 0.000, 0.030, 0.000, 1.000],
                0.458000,
            ),
            (
                [0.000, 0.000, 0.000, 0.000, 0.000, 0.000, 0.001, 0.109,
                 0.015, 0.000, 0.000, 0.012, 0.000, 0.110, 0.000, 0.000],
                0.041167,
            ),
        ]
        pooled = []
        for crops, expected in traces:
            val = dvp.top_k_mean_prob(crops)
            self.assertIsNotNone(val)
            self.assertAlmostEqual(val, expected, places=4)
            pooled.append(val)

        # End-to-end check without mocked handle_prob
        cfg = dvp.DualVetoConfig(mini_var_strong_eyes_positive_shield=0.85)
        v_shield = dvp.evaluate_mini_var_dual_veto(
            pose_prob=0.85,
            handle_prob=pooled[1],
            eye_scale_confidence=0.80,
            global_gate_prob=0.45,
            cfg=cfg,
        )
        self.assertFalse(v_shield["ropeless_veto"])

        v_neg = dvp.evaluate_mini_var_dual_veto(
            pose_prob=0.85,
            handle_prob=pooled[3],
            eye_scale_confidence=0.80,
            whip_prob=0.012,
            audio_confidence=0.50,
            global_gate_prob=0.65,
            cfg=cfg,
        )
        self.assertTrue(v_neg["ropeless_veto"])

        # Anti-rubber-stamp metamorphic invariant + edge cases
        two_sightings = [1.0 if i in (4, 15) else 0.0 for i in range(16)]
        self.assertGreaterEqual(dvp.top_k_mean_prob(two_sightings), 0.30)
        self.assertIsNone(dvp.top_k_mean_prob([]))
        self.assertIsNone(dvp.top_k_mean_prob([float("nan"), float("inf")]))

    def test_trimmed_mean_and_rust_pyo3_parity(self) -> None:
        vals = [0.0, 0.1, 0.2, 0.3, 0.4, 1.0]
        self.assertAlmostEqual(dvp.trimmed_mean_prob(vals), 0.25, places=5)
        self.assertIsNone(dvp.trimmed_mean_prob([]))
        if dvp._jumpvex_core is not None:
            self.assertAlmostEqual(
                dvp.top_k_mean_prob(vals),
                dvp._top_k_mean_prob_py(vals),
                places=5,
            )
            self.assertAlmostEqual(
                dvp.trimmed_mean_prob(vals),
                dvp._trimmed_mean_prob_py(vals),
                places=5,
            )
            self.assertAlmostEqual(
                dvp.aggregate_chunk_gate_prob(450.0, 500),
                dvp._aggregate_chunk_gate_prob_py(450.0, 500),
                places=5,
            )
            cfg = dvp.DualVetoConfig(mini_var_strong_eyes_positive_shield=0.85)
            rs_res = dvp.evaluate_mini_var_dual_veto(0.90, 0.9955, 0.85, 0.20, 0.40, 0.40, cfg=cfg)
            py_res = dvp._evaluate_mini_var_dual_veto_py(0.90, 0.9955, 0.85, 0.20, 0.40, 0.40, cfg=cfg)
            self.assertEqual(rs_res, py_res)


    def test_wave2_ref3_log_mel_and_audio_conf_parity(self):
        import numpy as np
        from training.vm_pipeline import jgt_referee3_audio_whip as ref3

        # Deterministic 2.0s synthetic whip-burst audio (16 kHz)
        idx = np.arange(ref3.WINDOW_SAMPLES, dtype=np.float32)
        env = np.where((idx % 8000) < 400, 0.8, 0.02).astype(np.float32)
        wav = env * np.sin(2.0 * np.pi * 3200.0 * idx / float(ref3.AUDIO_SR)).astype(np.float32)

        spec, perc = ref3._compute_dual_spec(wav)
        self.assertEqual(spec.shape, (2, 64, 64))
        self.assertTrue(np.all(np.isfinite(spec)))
        self.assertGreater(perc, 0.0)

        # Catching tests: short clip (< N_FFT=512) must not OOB-read, and NaN audio_conf must return 0.0
        short_spec, short_perc = ref3._compute_dual_spec_py(np.zeros(256, dtype=np.float32))
        self.assertEqual(short_spec.shape, (2, 64, 64))
        self.assertTrue(np.all(np.isfinite(short_spec)))
        self.assertTrue(np.isfinite(short_perc))
        self.assertEqual(ref3.compute_audio_confidence_py(float("nan"), 0.8), 0.0)
        self.assertEqual(ref3.compute_audio_confidence_py(-20.0, float("inf")), 0.0)

        self.assertEqual(ref3.compute_audio_confidence(-60.0, 0.9), 0.0)
        self.assertAlmostEqual(ref3.compute_audio_confidence(-20.0, 0.10), 0.25, places=4)
        self.assertAlmostEqual(ref3.compute_audio_confidence(-20.0, 0.80), 1.0, places=4)

        import os as _os
        if _os.environ.get("JUMPVEX_REQUIRE_RUST") == "1":
            self.assertIsNotNone(ref3._jumpvex_core, "JUMPVEX_REQUIRE_RUST=1 set but jumpvex_core is not loaded")

        # When compiled Rust jumpvex_core is available (CI), verify strict Rust-vs-NumPy parity
        if ref3._jumpvex_core is not None and hasattr(ref3._jumpvex_core, "py_compute_ref3_log_mel_2ch"):
            spec_py, perc_py = ref3._compute_dual_spec_py(wav)
            self.assertAlmostEqual(perc, perc_py, places=3)
            self.assertLess(float(np.max(np.abs(spec - spec_py))), 2e-2)
            for rms_db, pr in [(-60.0, 0.9), (-35.0, 0.4), (-20.0, 0.1), (-15.0, 0.8)]:
                self.assertAlmostEqual(
                    ref3.compute_audio_confidence(rms_db, pr),
                    ref3.compute_audio_confidence_py(rms_db, pr),
                    places=4,
                )


    def test_android_parity_zero_lift_defaults_and_cli_flags(self) -> None:
        import inspect
        import json

        for fn in (dvp.audit_oof_dual_veto, dvp.audit_holdout_dual_veto):
            sig = inspect.signature(fn)
            self.assertEqual(sig.parameters["min_kinematic_lift"].default, 0.0)
            self.assertEqual(sig.parameters["min_hip_lift"].default, 0.0)

        meta_path = PIPE_DIR.parents[1] / "app" / "src" / "main" / "assets" / "models" / "model_meta.json"
        if meta_path.is_file():
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            self.assertEqual(float(meta.get("min_kinematic_lift", -1.0)), 0.0)
            self.assertEqual(float(meta.get("min_hip_lift", -1.0)), 0.0)

        with tempfile.TemporaryDirectory() as td:
            out_json = Path(td) / "empty_report.json"
            rc = dvp.main(["--min-kinematic-lift", "0.0", "--min-hip-lift", "0.0", "--output", str(out_json)])
            self.assertEqual(rc, 0)
            rep = json.loads(out_json.read_text(encoding="utf-8"))
            self.assertEqual(rep["min_kinematic_lift"], 0.0)
            self.assertEqual(rep["min_hip_lift"], 0.0)

if __name__ == "__main__":
    unittest.main()
