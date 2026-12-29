#!/usr/bin/env python3
"""Unit tests for Helio-G85-safe fused Studio multi-fold ONNX ensemble exporter."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))

from export_studio_ensemble import (
    DEFAULT_IN_CHANNELS,
    DEFAULT_MAX_PARITY_DIFF,
    DEFAULT_MAX_SIZE_MB,
    DEFAULT_OUT_CHANNELS,
    HAS_TORCH,
    StudioEnsembleWrapper,
    benchmark_oof_ensembles,
    build_arg_parser,
    combine_fold_logits,
    combine_fold_probs,
    export_fused_ensemble_onnx,
    infer_moderntcn_arch_from_state_dict,
    infer_studio_arch_from_state_dict,
    load_studio_fold_model,
    main,
    normalize_ensemble_weights,
    stable_logit,
    stable_sigmoid,
    verify_ensemble_budget,
)


class TestPureNumpyEnsembleCombiners(unittest.TestCase):
    """Tests for pure-NumPy fold logit/probability combiners (no PyTorch required)."""

    def test_equal_weight_logit_and_prob_averaging_2d_and_3d(self) -> None:
        rng = np.random.default_rng(7)
        for shape in ((16, 5), (2, 16, 5), (12, 19), (1, 12, 19)):
            folds_logits = [rng.normal(0.0, 2.0, size=shape).astype(np.float32) for _ in range(3)]
            fused_logits = combine_fold_logits(folds_logits, mode="logit_avg")
            expected_logits = np.mean(np.stack(folds_logits, axis=0), axis=0)
            self.assertEqual(fused_logits.shape, shape)
            self.assertEqual(fused_logits.dtype, np.float32)
            np.testing.assert_allclose(fused_logits, expected_logits, atol=1e-5, rtol=1e-5)

            folds_probs = [stable_sigmoid(arr) for arr in folds_logits]
            fused_probs = combine_fold_probs(folds_probs)
            expected_probs = np.mean(np.stack(folds_probs, axis=0), axis=0)
            self.assertEqual(fused_probs.shape, shape)
            self.assertEqual(fused_probs.dtype, np.float32)
            np.testing.assert_allclose(fused_probs, expected_probs, atol=1e-6)

            # prob_avg mode in combine_fold_logits matches stable_logit(combine_fold_probs)
            fused_prob_logits = combine_fold_logits(folds_logits, mode="prob_avg")
            np.testing.assert_allclose(
                stable_sigmoid(fused_prob_logits),
                fused_probs,
                atol=1e-5,
            )

    def test_custom_validation_weights_normalization(self) -> None:
        f0 = np.full((4, 5), 1.0, dtype=np.float32)
        f1 = np.full((4, 5), 3.0, dtype=np.float32)
        f2 = np.full((4, 5), 5.0, dtype=np.float32)
        weights = [0.70, 0.20, 0.10]
        fused = combine_fold_logits([f0, f1, f2], weights=weights, mode="logit_avg")
        expected = 0.70 * 1.0 + 0.20 * 3.0 + 0.10 * 5.0
        np.testing.assert_allclose(fused, expected, atol=1e-6)

        # Unnormalized positive weights must auto-normalize identically.
        fused_unnorm = combine_fold_logits([f0, f1, f2], weights=[7.0, 2.0, 1.0], mode="logit_avg")
        np.testing.assert_allclose(fused_unnorm, expected, atol=1e-6)

        p0 = np.full((1, 4, 5), 0.10, dtype=np.float32)
        p1 = np.full((1, 4, 5), 0.90, dtype=np.float32)
        fused_p = combine_fold_probs([p0, p1], weights=[3.0, 1.0])
        np.testing.assert_allclose(fused_p, 0.30, atol=1e-6)

    def test_false_positive_spike_cancellation_across_five_folds(self) -> None:
        # 1 noisy fold spikes to 0.95 while 4 clean folds sit at 0.05 -> mean = 0.23 < 0.25.
        clean = np.full((1, 8, 5), 0.05, dtype=np.float32)
        noisy = np.full((1, 8, 5), 0.05, dtype=np.float32)
        noisy[0, 3, 0] = 0.95
        folds_probs = [noisy, clean.copy(), clean.copy(), clean.copy(), clean.copy()]
        fused_probs = combine_fold_probs(folds_probs)
        self.assertLess(float(fused_probs[0, 3, 0]), 0.25)
        self.assertAlmostEqual(float(fused_probs[0, 3, 0]), 0.23, places=5)

        # Also verify variance reduction in logit space (both prob_avg and logit_avg).
        folds_logits = [stable_logit(p) for p in folds_probs]
        fused_prob_mode = stable_sigmoid(combine_fold_logits(folds_logits, mode="prob_avg"))
        fused_logit_mode = stable_sigmoid(combine_fold_logits(folds_logits, mode="logit_avg"))
        self.assertLess(float(fused_prob_mode[0, 3, 0]), 0.25)
        self.assertLess(float(fused_logit_mode[0, 3, 0]), 0.25)

    def test_nan_and_inf_sanitization(self) -> None:
        f0 = np.array([[np.nan, np.inf, -np.inf, 0.5, -0.5]], dtype=np.float32)
        f1 = np.array([[0.2, 0.4, 0.6, 0.5, -0.5]], dtype=np.float32)
        for mode in ("logit_avg", "prob_avg"):
            out_logits = combine_fold_logits([f0, f1], mode=mode)
            self.assertTrue(np.isfinite(out_logits).all(), f"Non-finite logits in mode={mode}")
        out_probs = combine_fold_probs([f0, f1])
        self.assertTrue(np.isfinite(out_probs).all())
        self.assertGreaterEqual(float(out_probs.min()), 0.0)
        self.assertLessEqual(float(out_probs.max()), 1.0)

    def test_single_frame_t1_edge_case(self) -> None:
        for shape in ((1, 5), (1, 1, 5), (1, 19), (1, 1, 19)):
            folds = [np.zeros(shape, dtype=np.float32), np.ones(shape, dtype=np.float32)]
            out_l = combine_fold_logits(folds, mode="logit_avg")
            out_p = combine_fold_probs([np.full(shape, 0.2, dtype=np.float32), np.full(shape, 0.8, dtype=np.float32)])
            self.assertEqual(out_l.shape, shape)
            self.assertEqual(out_p.shape, shape)
            np.testing.assert_allclose(out_l, 0.5, atol=1e-6)
            np.testing.assert_allclose(out_p, 0.5, atol=1e-6)

    def test_validation_rejects_invalid_inputs(self) -> None:
        a = np.zeros((4, 5), dtype=np.float32)
        b = np.zeros((4, 6), dtype=np.float32)
        # Too few / too many folds
        with self.assertRaises(ValueError):
            combine_fold_logits([a])
        with self.assertRaises(ValueError):
            combine_fold_logits([a] * 6)
        # Shape mismatch
        with self.assertRaises(ValueError):
            combine_fold_logits([a, b])
        # Invalid ndim (1D)
        with self.assertRaises(ValueError):
            combine_fold_probs([np.zeros((5,), dtype=np.float32), np.zeros((5,), dtype=np.float32)])
        # Empty tensor
        with self.assertRaises(ValueError):
            combine_fold_logits([np.zeros((0, 5), dtype=np.float32), np.zeros((0, 5), dtype=np.float32)])
        # Invalid weights
        with self.assertRaises(ValueError):
            normalize_ensemble_weights(2, [-0.5, 1.5])
        with self.assertRaises(ValueError):
            normalize_ensemble_weights(2, [0.0, 0.0])
        with self.assertRaises(ValueError):
            normalize_ensemble_weights(2, [1.0, float("nan")])
        with self.assertRaises(ValueError):
            normalize_ensemble_weights(2, [1.0, 1.0, 1.0])
        # Invalid mode
        with self.assertRaises(ValueError):
            combine_fold_logits([a, a], mode="geometric_mean")


class TestBudgetVerificationAndBenchmark(unittest.TestCase):
    """Tests for Helio G85 budget verification, OOF benchmark, and arch inference."""

    def test_verify_ensemble_budget_passes_valid_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_onnx = Path(tmp) / "valid_ensemble.onnx"
            fake_onnx.write_bytes(b"\x00" * (1024 * 512))  # 0.5 MB <= 2.5 MB

            def _runner(x: np.ndarray) -> np.ndarray:
                return np.zeros((x.shape[0], x.shape[1], 5), dtype=np.float32)

            def _ref(x: np.ndarray) -> np.ndarray:
                return np.full((x.shape[0], x.shape[1], 5), 1e-5, dtype=np.float32)

            report = verify_ensemble_budget(
                fake_onnx,
                reference_fn=_ref,
                session_runner=_runner,
                in_ch=DEFAULT_IN_CHANNELS,
                expected_out_ch=5,
                max_mb=DEFAULT_MAX_SIZE_MB,
                max_diff=DEFAULT_MAX_PARITY_DIFF,
                lengths=(1, 192, 900),
            )
            self.assertTrue(report["passed"], f"Expected pass, got errors: {report['errors']}")
            self.assertEqual(report["tested_lengths"], [1, 192, 900])
            self.assertEqual(report["output_shapes"][1], [1, 1, 5])
            self.assertEqual(report["output_shapes"][192], [1, 192, 5])
            self.assertEqual(report["output_shapes"][900], [1, 900, 5])
            self.assertLessEqual(report["max_abs_diff"], DEFAULT_MAX_PARITY_DIFF)

    def test_verify_ensemble_budget_rejects_oversized_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            big_onnx = Path(tmp) / "oversized.onnx"
            big_onnx.write_bytes(b"\x00" * (3 * 1024 * 1024))  # 3.0 MB > 2.5 MB

            report = verify_ensemble_budget(
                big_onnx,
                session_runner=lambda x: np.zeros((1, x.shape[1], 5), dtype=np.float32),
                max_mb=2.5,
                lengths=(1, 16),
            )
            self.assertFalse(report["passed"])
            self.assertTrue(any("exceeds Helio G85 budget" in e for e in report["errors"]))
            with self.assertRaises(ValueError):
                verify_ensemble_budget(
                    big_onnx,
                    session_runner=lambda x: np.zeros((1, x.shape[1], 5), dtype=np.float32),
                    max_mb=2.5,
                    lengths=(1,),
                    raise_on_failure=True,
                )

    def test_verify_ensemble_budget_rejects_nan_and_parity_drift(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            fake_onnx = Path(tmp) / "drift.onnx"
            fake_onnx.write_bytes(b"\x00" * 1024)

            # Reject NaN output
            def _nan_runner(x: np.ndarray) -> np.ndarray:
                out = np.zeros((1, x.shape[1], 5), dtype=np.float32)
                out[0, 0, 0] = np.nan
                return out

            nan_report = verify_ensemble_budget(
                fake_onnx,
                session_runner=_nan_runner,
                lengths=(1, 16),
            )
            self.assertFalse(nan_report["passed"])
            self.assertTrue(any("Non-finite output" in e for e in nan_report["errors"]))

            # Reject parity drift > 1e-4
            drift_report = verify_ensemble_budget(
                fake_onnx,
                session_runner=lambda x: np.zeros((1, x.shape[1], 5), dtype=np.float32),
                reference_fn=lambda x: np.full((1, x.shape[1], 5), 5e-4, dtype=np.float32),
                max_diff=1e-4,
                lengths=(1, 16),
            )
            self.assertFalse(drift_report["passed"])
            self.assertTrue(any("Parity drift" in e for e in drift_report["errors"]))

    def test_verify_ensemble_budget_rejects_missing_file(self) -> None:
        report = verify_ensemble_budget("/tmp/nonexistent_studio_ensemble_12345.onnx")
        self.assertFalse(report["passed"])
        self.assertTrue(any("not found" in e for e in report["errors"]))

    def test_verify_ensemble_budget_rejects_empty_file_empty_lengths_and_missing_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            empty_onnx = Path(tmp) / "empty.onnx"
            empty_onnx.write_bytes(b"")
            rep_empty = verify_ensemble_budget(
                empty_onnx,
                session_runner=lambda x: np.zeros((1, x.shape[1], 5), dtype=np.float32),
                lengths=(1,),
            )
            self.assertFalse(rep_empty["passed"])
            self.assertTrue(any("empty (0 bytes)" in e for e in rep_empty["errors"]))

            valid_onnx = Path(tmp) / "valid.onnx"
            valid_onnx.write_bytes(b"\x00" * 1024)
            rep_no_len = verify_ensemble_budget(
                valid_onnx,
                session_runner=lambda x: np.zeros((1, x.shape[1], 5), dtype=np.float32),
                lengths=(),
            )
            self.assertFalse(rep_no_len["passed"])
            self.assertTrue(any("No valid verification sequence lengths" in e for e in rep_no_len["errors"]))

            rep_missing_gate = verify_ensemble_budget(
                valid_onnx,
                session_runner=lambda x: np.zeros((1, x.shape[1], 5), dtype=np.float32),
                reference_gate_fn=lambda x: np.full((1, 1), 0.5, dtype=np.float32),
                lengths=(1,),
            )
            self.assertFalse(rep_missing_gate["passed"])
            self.assertTrue(any("clip_gate_prob output not found" in e for e in rep_missing_gate["errors"]))

    def test_benchmark_oof_ensembles_and_cli_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            clean_p = np.full((20, 5), 0.05, dtype=np.float32)
            noisy_p = clean_p.copy()
            noisy_p[10, 0] = 0.95
            paths = []
            for idx, arr in enumerate((noisy_p, clean_p, clean_p, clean_p, clean_p)):
                p = tmp_dir / f"oof_seed{idx}.npz"
                np.savez_compressed(p, vid_a=stable_logit(arr))
                paths.append(p)
            out_oof = tmp_dir / "fused_oof.npz"
            out_json = tmp_dir / "bench.json"

            rc = main([
                "--benchmark-oof",
                *[str(p) for p in paths],
                "--mode",
                "prob_avg",
                "--out-oof",
                str(out_oof),
                "--json-report",
                str(out_json),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_oof.is_file())
            self.assertTrue(out_json.is_file())

            payload = json.loads(out_json.read_text(encoding="utf-8"))
            bench = payload["oof_benchmark"]
            self.assertEqual(bench["num_models"], 5)
            self.assertEqual(bench["common_videos"], 1)
            self.assertEqual(bench["ensemble_frames_ge_80"], 0)
            self.assertEqual(bench["cancelled_single_model_spikes"], 1)

    def test_infer_studio_arch_from_state_dict(self) -> None:
        ch_mask = np.ones(24, dtype=np.float32)
        ch_mask[19] = 0.0
        fake_sd = {
            "norm_mean": np.zeros(24, dtype=np.float32),
            "channel_mask": ch_mask,
            "stem.weight": np.zeros((48, 54), dtype=np.float32),
            "convs.0.weight": np.zeros((96, 48, 3), dtype=np.float32),
            "convs.3.weight": np.zeros((96, 48, 3), dtype=np.float32),
            "head.weight": np.zeros((19, 48), dtype=np.float32),
            "clip_gate_attn.weight": np.zeros((1, 48), dtype=np.float32),
        }
        inferred = infer_studio_arch_from_state_dict(fake_sd)
        self.assertEqual(inferred["in_ch"], 24)
        self.assertEqual(inferred["hidden"], 48)
        self.assertEqual(inferred["out_ch"], 19)
        self.assertTrue(inferred["dilated_glu_tcn"])
        self.assertTrue(inferred["global_gatekeeper"])
        self.assertTrue(inferred["mask_ch19"])
        self.assertFalse(inferred["mask_wrist_y"])
        # Fallback without norm_mean must infer 24 from 54 - 30 derived channels
        no_norm = {k: v for k, v in fake_sd.items() if k != "norm_mean"}
        self.assertEqual(infer_studio_arch_from_state_dict(no_norm)["in_ch"], 24)


class TestCliArgumentParsing(unittest.TestCase):
    """Tests for CLI --help output and argument parsing."""

    def test_parser_arguments(self) -> None:
        parser = build_arg_parser()
        args = parser.parse_args([
            "--checkpoints",
            "f0.pt",
            "f1.pt",
            "f2.pt",
            "--out",
            "studio_ensemble.onnx",
            "--mode",
            "prob_avg",
            "--weights",
            "0.5",
            "0.3",
            "0.2",
            "--max-mb",
            "2.5",
        ])
        self.assertEqual([str(p) for p in args.checkpoints], ["f0.pt", "f1.pt", "f2.pt"])
        self.assertEqual(str(args.out), "studio_ensemble.onnx")
        self.assertEqual(args.mode, "prob_avg")
        self.assertEqual(args.weights, [0.5, 0.3, 0.2])
        self.assertAlmostEqual(args.max_mb, 2.5)

    def test_cli_help_exits_zero(self) -> None:
        script = PIPELINE_DIR / "export_studio_ensemble.py"
        proc = subprocess.run(
            [sys.executable, str(script), "--help"],
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("--checkpoints", proc.stdout)
        self.assertIn("--benchmark-oof", proc.stdout)
        self.assertIn("--max-mb", proc.stdout)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestTorchStudioEnsembleExport(unittest.TestCase):
    """PyTorch + ONNX opset-17 export tests (runs automatically on Kaggle GPU / torch VMs)."""

    def test_wrapper_forward_and_onnx_opset17_export(self) -> None:
        import torch
        from train_v20 import StudioMultiScaleGru

        torch.manual_seed(123)
        models = [
            StudioMultiScaleGru(in_ch=DEFAULT_IN_CHANNELS, out_ch=DEFAULT_OUT_CHANNELS, hidden=48).eval()
            for _ in range(3)
        ]
        weights = [0.5, 0.3, 0.2]

        for mode in ("logit_avg", "prob_avg"):
            wrapper = StudioEnsembleWrapper(models, weights=weights, mode=mode).eval()
            sample = torch.randn(1, 32, DEFAULT_IN_CHANNELS, dtype=torch.float32)
            with torch.no_grad():
                fused = wrapper(sample).numpy()
                indiv = [m(sample).numpy() for m in models]
            expected = combine_fold_logits(indiv, weights=weights, mode=mode)
            np.testing.assert_allclose(fused, expected, atol=1e-5, rtol=1e-5)

        with tempfile.TemporaryDirectory() as tmp:
            out_onnx = Path(tmp) / "studio_ensemble_3fold.onnx"
            result = export_fused_ensemble_onnx(
                models,
                out_onnx,
                weights=weights,
                mode="logit_avg",
                opset_version=17,
                verify=True,
                max_mb=DEFAULT_MAX_SIZE_MB,
                max_diff=DEFAULT_MAX_PARITY_DIFF,
                verify_lengths=(1, 192, 900),
            )
            self.assertTrue(out_onnx.is_file())
            self.assertEqual(result["opset_version"], 17)
            self.assertEqual(result["in_ch"], DEFAULT_IN_CHANNELS)
            self.assertEqual(result["out_ch"], DEFAULT_OUT_CHANNELS)
            self.assertTrue(result["verification"]["passed"])
            self.assertLessEqual(result["verification"]["file_size_mb"], DEFAULT_MAX_SIZE_MB)
            self.assertLessEqual(result["verification"]["max_abs_diff"], DEFAULT_MAX_PARITY_DIFF)

            # Checkpoint save/load round-trip
            ckpt_path = Path(tmp) / "fold0.pt"
            torch.save({"studio_state_dict": models[0].state_dict()}, str(ckpt_path))
            reloaded = load_studio_fold_model(ckpt_path, map_location="cpu")
            with torch.no_grad():
                ref = models[0](sample).numpy()
                got = reloaded(sample).numpy()
            np.testing.assert_allclose(got, ref, atol=1e-6)

    def test_wave18_gate_bias_scale_alignment_nested_config_and_five_fold_onnx(self) -> None:
        import torch
        from train_v20 import StudioMultiScaleGru

        torch.manual_seed(42)
        sample = torch.randn(1, 32, DEFAULT_IN_CHANNELS, dtype=torch.float32)

        # Build a Wave 18 global_gatekeeper=True, gate_bias_scale=0.0 model and force a strongly
        # negative clip_gate_head bias so any accidental gate_bias_scale=1.0 drift drops logits by ~3.5.
        folds = []
        for idx in range(5):
            torch.manual_seed(100 + idx)
            m = StudioMultiScaleGru(
                in_ch=DEFAULT_IN_CHANNELS,
                out_ch=DEFAULT_OUT_CHANNELS,
                hidden=48,
                shuffle_veto_scale=5.5,
                shuffle_veto_thresh=0.35,
                global_gatekeeper=True,
                gate_bias_scale=0.0,
            ).eval()
            with torch.no_grad():
                m.clip_gate_head[-1].weight.zero_()
                m.clip_gate_head[-1].bias.fill_(-8.0)
            folds.append(m)

        # 1. Plain state_dict without metadata must default gate_bias_scale to 0.0 (not 1.0).
        inferred_default = infer_studio_arch_from_state_dict(folds[0].state_dict())
        self.assertTrue(inferred_default["global_gatekeeper"])
        self.assertEqual(inferred_default["gate_bias_scale"], 0.0)
        # Explicit gate_bias_scale in model_config must still be honored.
        inferred_explicit = infer_studio_arch_from_state_dict(
            folds[0].state_dict(), {"gate_bias_scale": 0.25}
        )
        self.assertAlmostEqual(inferred_explicit["gate_bias_scale"], 0.25)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            active_cfg = {
                "model": {"studio_arch": "v20", "studio_hidden": 48},
                "training": {
                    "global_gatekeeper": True,
                    "gate_bias_scale": 0.0,
                    "shuffle_veto_scale": 5.5,
                    "shuffle_veto_thresh": 0.35,
                },
            }
            cfg_path = tmp_dir / "active_config.json"
            cfg_path.write_text(json.dumps(active_cfg), encoding="utf-8")

            ckpt_paths = []
            for idx, model in enumerate(folds):
                p = tmp_dir / f"studio_fold{idx}.pt"
                if idx == 0:
                    # Nested config format (training + model) matching train_v20.py
                    torch.save({"studio_state_dict": model.state_dict(), "config": active_cfg}, str(p))
                else:
                    # Plain state_dict checkpoint relying on --config / default alignment
                    torch.save(model.state_dict(), str(p))
                ckpt_paths.append(p)

            # Nested config reload preserves shuffle_veto_scale=5.5, thresh=0.35, gate_bias_scale=0.0
            reloaded0 = load_studio_fold_model(ckpt_paths[0], map_location="cpu")
            self.assertEqual(reloaded0.gate_bias_scale, 0.0)
            self.assertAlmostEqual(reloaded0.shuffle_veto_scale, 5.5)
            self.assertAlmostEqual(reloaded0.shuffle_veto_thresh, 0.35)
            with torch.no_grad():
                np.testing.assert_allclose(reloaded0(sample).numpy(), folds[0](sample).numpy(), atol=1e-6)

            # Explicit override (--gate-bias-scale 1.0) must re-enable the ~3.5 logit suppression
            reloaded_veto = load_studio_fold_model(
                ckpt_paths[0], map_location="cpu", gate_bias_scale_override=1.0
            )
            with torch.no_grad():
                diff_jump = folds[0](sample)[..., :3] - reloaded_veto(sample)[..., :3]
            self.assertTrue((diff_jump > 3.0).all())

            # Full CLI 5-fold fused ONNX opset-17 export with --config must pass Helio G85 budget & parity
            out_onnx = tmp_dir / "studio_ensemble_5fold_w18.onnx"
            out_json = tmp_dir / "export_w18.json"
            rc = main([
                "--checkpoints",
                *[str(p) for p in ckpt_paths],
                "--config",
                str(cfg_path),
                "--gate-bias-scale",
                "0.0",
                "--out",
                str(out_onnx),
                "--json-report",
                str(out_json),
            ])
            self.assertEqual(rc, 0)
            self.assertTrue(out_onnx.is_file())
            report = json.loads(out_json.read_text(encoding="utf-8"))
            ver = report["export"]["verification"]
            self.assertTrue(ver["passed"], msg=f"Verification failed: {ver}")
            self.assertEqual(report["export"]["num_models"], 5)
            self.assertLessEqual(ver["file_size_mb"], DEFAULT_MAX_SIZE_MB)
            self.assertLessEqual(ver["max_abs_diff"], DEFAULT_MAX_PARITY_DIFF)


    def test_dual_veto_clip_gate_prob_onnx_export_and_parity(self) -> None:
        import onnxruntime as ort
        import torch
        from train_v20 import StudioModernTcn

        torch.manual_seed(77)
        folds = []
        for idx, bias_val in enumerate((-4.0, 2.0)):
            torch.manual_seed(200 + idx)
            m = StudioModernTcn(
                in_ch=DEFAULT_IN_CHANNELS,
                out_ch=DEFAULT_OUT_CHANNELS,
                hidden=32,
                global_gatekeeper=True,
                gate_bias_scale=0.0,
            ).eval()
            with torch.no_grad():
                m.clip_gate_head[-1].weight.zero_()
                m.clip_gate_head[-1].bias.fill_(bias_val)
            folds.append(m)

        with tempfile.TemporaryDirectory() as tmp:
            out_onnx = Path(tmp) / "dual_veto_2fold.onnx"
            result = export_fused_ensemble_onnx(
                folds,
                out_onnx,
                mode="logit_avg",
                verify=True,
                max_mb=DEFAULT_MAX_SIZE_MB,
                max_diff=DEFAULT_MAX_PARITY_DIFF,
                verify_lengths=(1, 32, 192),
            )
            self.assertTrue(result["has_clip_gate"])
            self.assertEqual(result["output_names"], ["logits", "clip_gate_prob"])
            ver = result["verification"]
            self.assertTrue(ver["passed"], msg=f"Verification failed: {ver}")
            self.assertTrue(ver["has_clip_gate"])
            self.assertLessEqual(ver["max_abs_diff"], DEFAULT_MAX_PARITY_DIFF)
            self.assertLessEqual(ver["max_gate_abs_diff"], DEFAULT_MAX_PARITY_DIFF)

            # Verify exact fold-mean sigmoid probability: 0.5 * (sigmoid(-4) + sigmoid(2))
            expected_gate = 0.5 * (1.0 / (1.0 + np.exp(4.0)) + 1.0 / (1.0 + np.exp(-2.0)))
            sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
            sample_np = np.zeros((1, 48, DEFAULT_IN_CHANNELS), dtype=np.float32)
            logits_np, gate_np = sess.run(["logits", "clip_gate_prob"], {"features": sample_np})
            self.assertEqual(logits_np.shape, (1, 48, DEFAULT_OUT_CHANNELS))
            self.assertEqual(gate_np.shape, (1, 1))
            self.assertAlmostEqual(float(gate_np[0, 0]), float(expected_gate), places=5)

            # Explicit export_clip_gate=False must remain 1-output backward-compatible
            out_legacy = Path(tmp) / "legacy_1out.onnx"
            res_legacy = export_fused_ensemble_onnx(
                folds,
                out_legacy,
                mode="logit_avg",
                verify=True,
                verify_lengths=(1, 32),
                export_clip_gate=False,
            )
            self.assertFalse(res_legacy["has_clip_gate"])
            self.assertEqual(res_legacy["output_names"], ["logits"])

    def test_atomic_export_preserves_existing_file_and_cleans_temp_on_failure(self) -> None:
        import torch
        from train_v20 import StudioModernTcn

        folds = [
            StudioModernTcn(
                in_ch=DEFAULT_IN_CHANNELS,
                out_ch=DEFAULT_OUT_CHANNELS,
                hidden=16,
                global_gatekeeper=False,
            ).eval()
            for _ in range(2)
        ]
        sentinel = b"EXISTING_VALID_ONNX_SENTINEL"
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            out_onnx = tmp_dir / "studio_ensemble.onnx"
            out_onnx.write_bytes(sentinel)

            with self.assertRaises(ValueError):
                export_fused_ensemble_onnx(
                    folds,
                    out_onnx,
                    mode="logit_avg",
                    verify=True,
                    max_mb=0.0001,
                    verify_lengths=(1,),
                )

            # Existing artifact must remain untouched and zero temp files may linger.
            self.assertEqual(out_onnx.read_bytes(), sentinel)
            leftovers = [p.name for p in tmp_dir.iterdir() if ".tmp.onnx" in p.name]
            self.assertEqual(leftovers, [])

    def test_logit_temperature_scaling_baked_into_onnx_with_ort_parity(self) -> None:
        import onnxruntime as ort
        import torch
        from train_v20 import StudioModernTcn

        torch.manual_seed(123)
        folds = [
            StudioModernTcn(
                in_ch=DEFAULT_IN_CHANNELS,
                out_ch=DEFAULT_OUT_CHANNELS,
                hidden=16,
                global_gatekeeper=False,
            ).eval()
            for _ in range(2)
        ]
        temp = 0.40
        sample = np.random.default_rng(7).normal(0.0, 0.5, size=(1, 32, DEFAULT_IN_CHANNELS)).astype(np.float32)

        with tempfile.TemporaryDirectory() as tmp:
            p_raw = Path(tmp) / "raw.onnx"
            p_scaled = Path(tmp) / "scaled.onnx"
            res_raw = export_fused_ensemble_onnx(
                folds, p_raw, mode="logit_avg", verify=True, verify_lengths=(32,), logit_temperature=1.0
            )
            res_scaled = export_fused_ensemble_onnx(
                folds, p_scaled, mode="logit_avg", verify=True, verify_lengths=(32,), logit_temperature=temp
            )
            self.assertEqual(res_raw["logit_temperature"], 1.0)
            self.assertAlmostEqual(res_scaled["logit_temperature"], temp, places=6)

            out_raw = ort.InferenceSession(str(p_raw), providers=["CPUExecutionProvider"]).run(None, {"features": sample})[0]
            out_scaled = ort.InferenceSession(str(p_scaled), providers=["CPUExecutionProvider"]).run(None, {"features": sample})[0]
            expected = np.clip(out_raw / np.float32(temp), -16.0, 16.0)
            self.assertLessEqual(float(np.max(np.abs(out_scaled - expected))), 1e-4)

        with self.assertRaises(ValueError):
            StudioEnsembleWrapper(folds, logit_temperature=0.0)
        with self.assertRaises(ValueError):
            StudioEnsembleWrapper(folds, logit_temperature=-0.5)


@unittest.skipUnless(HAS_TORCH, "torch not installed")
class TestDensityHeadEnsembleExport(unittest.TestCase):
    """exp-089a: density_head checkpoints load/infer, stripped from ONNX."""

    def test_infer_density_head_from_state_dict_keys(self) -> None:
        base_sd = {
            "norm_mean": np.zeros(24, dtype=np.float32),
            "channel_mask": np.ones(24, dtype=np.float32),
            "stem.weight": np.zeros((48, 54), dtype=np.float32),
            "convs.0.weight": np.zeros((48, 48, 3), dtype=np.float32),
            "head.weight": np.zeros((19, 48), dtype=np.float32),
        }
        self.assertIs(infer_studio_arch_from_state_dict(base_sd)["use_density_head"], False)
        dens_sd = dict(base_sd)
        dens_sd["density_head.weight"] = np.zeros((1, 48), dtype=np.float32)
        dens_sd["density_head.bias"] = np.zeros((1,), dtype=np.float32)
        self.assertIs(infer_studio_arch_from_state_dict(dens_sd)["use_density_head"], True)
        # model_config declaring density for a legacy checkpoint (no keys)
        # still constructs the legacy model so strict load succeeds.
        self.assertIs(
            infer_studio_arch_from_state_dict(
                base_sd, {"use_density_head": True})["use_density_head"],
            False,
        )

    def test_density_checkpoint_export_opset17_parity_no_density_nodes(self) -> None:
        import torch
        from train_v20 import StudioMultiScaleGru

        try:
            import onnx
        except ImportError:
            self.skipTest("onnx not installed")

        torch.manual_seed(7)
        folds = [
            StudioMultiScaleGru(
                in_ch=DEFAULT_IN_CHANNELS, out_ch=DEFAULT_OUT_CHANNELS,
                hidden=48, use_density_head=True,
            ).eval()
            for _ in range(2)
        ]
        for m in folds:
            self.assertIn("density_head.weight", m.state_dict())
        sample = torch.randn(1, 32, DEFAULT_IN_CHANNELS, dtype=torch.float32)

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            ckpt_paths = []
            # Fold 0: train_v20 model_config metadata pattern.
            p0 = tmp_dir / "studio_fold0.pt"
            torch.save(
                {
                    "fold_index": 0,
                    "studio_state_dict": folds[0].state_dict(),
                    "model_config": {
                        "in_ch": DEFAULT_IN_CHANNELS,
                        "out_ch": DEFAULT_OUT_CHANNELS,
                        "hidden": 48,
                        "studio_arch": "v20",
                        "use_density_head": True,
                        "density_ot_weight": 0.1,
                        "density_count_weight": 0.5,
                    },
                },
                str(p0),
            )
            # Fold 1: jvx_train_runner hp metadata pattern.
            p1 = tmp_dir / "studio_fold1.pt"
            torch.save(
                {
                    "arm": "exp089a",
                    "fold_index": 1,
                    "studio_state_dict": folds[1].state_dict(),
                    "hp": {"use_density_head": True, "density_ot_weight": 0.1,
                           "density_count_weight": 0.5},
                },
                str(p1),
            )
            # Fold 1b: bare state_dict, density detected from keys alone.
            p1b = tmp_dir / "studio_fold1_bare.pt"
            torch.save(folds[1].state_dict(), str(p1b))
            ckpt_paths = [p0, p1]

            for path, ref_model in ((p0, folds[0]), (p1, folds[1]), (p1b, folds[1])):
                reloaded = load_studio_fold_model(path, map_location="cpu")
                self.assertTrue(reloaded.use_density_head)
                self.assertIsNotNone(reloaded.density_head)
                with torch.no_grad():
                    np.testing.assert_allclose(
                        reloaded(sample).numpy(), ref_model(sample).numpy(), atol=1e-6)
                    # Density path still available on the reloaded checkpoint.
                    _, density = reloaded(sample, return_density=True)
                self.assertEqual(tuple(density.shape), (1, 32, 1))
                self.assertTrue(bool((density >= 0).all()))

            models = [load_studio_fold_model(p, map_location="cpu") for p in ckpt_paths]
            out_onnx = tmp_dir / "studio_ensemble_density.onnx"
            result = export_fused_ensemble_onnx(
                models,
                out_onnx,
                mode="logit_avg",
                opset_version=17,
                verify=True,
                max_mb=3.0,
                max_diff=1e-4,
                verify_lengths=(1, 192, 900),
            )
            self.assertTrue(out_onnx.is_file())
            self.assertEqual(result["opset_version"], 17)
            ver = result["verification"]
            self.assertTrue(ver["passed"], msg=f"Verification failed: {ver}")
            self.assertLessEqual(ver["file_size_mb"], 3.0)
            self.assertLessEqual(ver["max_abs_diff"], 1e-4)

            onnx_model = onnx.load(str(out_onnx))
            opsets = {o.domain: o.version for o in onnx_model.opset_import}
            self.assertEqual(opsets.get("", opsets.get("ai.onnx")), 17)
            graph_names = []
            for node in onnx_model.graph.node:
                graph_names.append(node.name)
                graph_names.extend(node.input)
                graph_names.extend(node.output)
            graph_names.extend(init.name for init in onnx_model.graph.initializer)
            graph_names.extend(v.name for v in onnx_model.graph.value_info)
            density_names = [n for n in graph_names if "density_head" in n]
            self.assertEqual(density_names, [])


    def test_moderntcn_density_checkpoint_export_both_variants_stripped(self) -> None:
        import torch
        from train_v20 import StudioModernTcn

        try:
            import onnx
        except ImportError:
            self.skipTest("onnx not installed")

        sample = torch.randn(1, 32, DEFAULT_IN_CHANNELS, dtype=torch.float32)
        for studio_arch in ("v22_moderntcn", "v22_moderntcn_gru"):
            with self.subTest(studio_arch=studio_arch):
                use_top_gru = studio_arch == "v22_moderntcn_gru"
                folds = []
                for idx in range(2):
                    torch.manual_seed(100 + idx + (10 if use_top_gru else 0))
                    folds.append(StudioModernTcn(
                        in_ch=DEFAULT_IN_CHANNELS,
                        out_ch=DEFAULT_OUT_CHANNELS,
                        hidden=32,
                        use_top_gru=use_top_gru,
                        use_density_head=True,
                    ).eval())
                legacy = StudioModernTcn(
                    in_ch=DEFAULT_IN_CHANNELS,
                    out_ch=DEFAULT_OUT_CHANNELS,
                    hidden=32,
                    use_top_gru=use_top_gru,
                ).eval()
                self.assertEqual(
                    [k for k in legacy.state_dict() if "density_head" in k], [])
                self.assertIs(
                    infer_moderntcn_arch_from_state_dict(
                        legacy.state_dict(), {"studio_arch": studio_arch}
                    )["use_density_head"],
                    False,
                )
                self.assertIs(
                    infer_moderntcn_arch_from_state_dict(
                        folds[0].state_dict(), {"studio_arch": studio_arch}
                    )["use_density_head"],
                    True,
                )
                # A config declaring density for a legacy checkpoint without
                # density keys still constructs legacy for strict loading.
                self.assertIs(
                    infer_moderntcn_arch_from_state_dict(
                        legacy.state_dict(),
                        {"studio_arch": studio_arch, "use_density_head": True},
                    )["use_density_head"],
                    False,
                )

                with tempfile.TemporaryDirectory() as tmp:
                    tmp_dir = Path(tmp)
                    p0 = tmp_dir / "moderntcn_fold0.pt"
                    torch.save(
                        {
                            "fold_index": 0,
                            "studio_state_dict": folds[0].state_dict(),
                            "model_config": {
                                "in_ch": DEFAULT_IN_CHANNELS,
                                "out_ch": DEFAULT_OUT_CHANNELS,
                                "hidden": 32,
                                "studio_arch": studio_arch,
                                "use_top_gru": use_top_gru,
                                "use_density_head": True,
                                "density_ot_weight": 0.1,
                                "density_count_weight": 0.5,
                            },
                        },
                        str(p0),
                    )
                    p1 = tmp_dir / "moderntcn_fold1.pt"
                    torch.save(
                        {
                            "arm": "exp089a-moderntcn",
                            "fold_index": 1,
                            "studio_state_dict": folds[1].state_dict(),
                            "hp": {
                                "studio_arch": studio_arch,
                                "use_density_head": True,
                                "density_ot_weight": 0.1,
                                "density_count_weight": 0.5,
                            },
                        },
                        str(p1),
                    )
                    p_bare = tmp_dir / "moderntcn_fold1_bare.pt"
                    torch.save(folds[1].state_dict(), str(p_bare))

                    for path, ref_model in (
                        (p0, folds[0]), (p1, folds[1]), (p_bare, folds[1])
                    ):
                        reloaded = load_studio_fold_model(path, map_location="cpu")
                        self.assertIsInstance(reloaded, StudioModernTcn)
                        self.assertEqual(reloaded.use_top_gru, use_top_gru)
                        self.assertTrue(reloaded.use_density_head)
                        self.assertIsNotNone(reloaded.density_head)
                        with torch.no_grad():
                            np.testing.assert_allclose(
                                reloaded(sample).numpy(),
                                ref_model(sample).numpy(),
                                atol=1e-6,
                            )
                            _, density = reloaded(sample, return_density=True)
                        self.assertEqual(tuple(density.shape), (1, 32, 1))
                        self.assertTrue(bool((density >= 0).all()))

                    models = [
                        load_studio_fold_model(p, map_location="cpu")
                        for p in (p0, p1)
                    ]
                    out_onnx = tmp_dir / f"{studio_arch}_density.onnx"
                    result = export_fused_ensemble_onnx(
                        models,
                        out_onnx,
                        mode="logit_avg",
                        opset_version=17,
                        verify=True,
                        max_mb=3.0,
                        max_diff=1e-4,
                        verify_lengths=(1, 32, 192),
                    )
                    self.assertTrue(out_onnx.is_file())
                    self.assertEqual(result["opset_version"], 17)
                    ver = result["verification"]
                    self.assertTrue(
                        ver["passed"], msg=f"Verification failed: {ver}")
                    self.assertLessEqual(ver["file_size_mb"], 3.0)
                    self.assertLessEqual(ver["max_abs_diff"], 1e-4)

                    onnx_model = onnx.load(str(out_onnx))
                    opsets = {o.domain: o.version for o in onnx_model.opset_import}
                    self.assertEqual(opsets.get("", opsets.get("ai.onnx")), 17)
                    graph_names = []
                    for node in onnx_model.graph.node:
                        graph_names.append(node.name)
                        graph_names.extend(node.input)
                        graph_names.extend(node.output)
                    graph_names.extend(
                        init.name for init in onnx_model.graph.initializer)
                    graph_names.extend(
                        v.name for v in onnx_model.graph.value_info)
                    self.assertEqual(
                        [n for n in graph_names if "density_head" in n], [])


if __name__ == "__main__":
    unittest.main()
