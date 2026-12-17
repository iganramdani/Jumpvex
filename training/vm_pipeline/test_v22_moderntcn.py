"""Unit tests for Phase 1 StudioModernTcn (v22_moderntcn / v22_moderntcn_gru) and clean4 4-loss stack."""

from __future__ import annotations

import inspect
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnxruntime as ort
import torch

PIPE_DIR = Path(__file__).resolve().parent
if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))

import export_studio_ensemble as ese
import train_v20 as tv


def _export_single_onnx(model: torch.nn.Module, out_path: Path) -> None:
    model.eval()
    dummy = torch.randn(1, 16, tv.NUM_CHANNELS, dtype=torch.float32)
    kwargs = dict(
        input_names=["features"],
        output_names=["logits"],
        dynamic_axes={"features": {1: "seq_len"}, "logits": {1: "seq_len"}},
        opset_version=17,
        do_constant_folding=True,
    )
    if "dynamo" in inspect.signature(torch.onnx.export).parameters:
        kwargs["dynamo"] = False
    torch.onnx.export(model, dummy, str(out_path), **kwargs)


class TestStudioModernTcnAndClean4(unittest.TestCase):
    def test_shapes_nan_resilience_and_diagnostics_parity(self) -> None:
        for use_top_gru in (False, True):
            model = tv.StudioModernTcn(hidden=64, use_top_gru=use_top_gru).eval()
            n_params = sum(p.numel() for p in model.parameters())
            # Must stay well below 500 KB/fold FP32 (~125K params)
            self.assertLess(n_params, 125_000, f"Too many params ({n_params}) for use_top_gru={use_top_gru}")
            for seq_len in (1, 16, 192):
                x = torch.randn(1, seq_len, tv.NUM_CHANNELS)
                x[0, 0, 0] = float("nan")
                if seq_len > 1:
                    x[0, 1, 3] = float("inf")
                out = model(x)
                self.assertEqual(tuple(out.shape), (1, seq_len, tv.NUM_OUTPUTS))
                self.assertTrue(torch.isfinite(out).all().item())
                diag = model.forward_diagnostics(x)
                self.assertTrue(torch.allclose(out, diag["final_logits"], atol=1e-6))

    def test_clean4_losses_numerical_safety_and_ch3_gradient_isolation(self) -> None:
        torch.manual_seed(7)
        logits = torch.randn(4, 32, tv.NUM_OUTPUTS, requires_grad=True)
        targets = torch.zeros(4, 32, tv.NUM_OUTPUTS)
        targets[0, 5:10, 0] = 1.0
        targets[0, 5:10, 3] = 1.0
        targets[1, 12:18, 0] = 0.8
        targets[1, 12:18, 3] = 1.0
        mask = torch.ones(4, 32, 1)
        frame_hn = torch.zeros(4, 32, 1)
        frame_hn[2:, :, :] = 1.0
        sw = torch.tensor([1.0, 0.7, 1.0, 0.5])

        # Loss 1: Unified Asymmetric Focal + Tversky
        l1, l1_ps = tv.unified_asymmetric_focal_loss(logits, targets, mask=mask, sample_weights=sw, return_per_sample=True)
        self.assertTrue(torch.isfinite(l1).item())
        self.assertEqual(tuple(l1_ps.shape), (4,))

        # Loss 2: Truncated MSE Smoothing must NEVER backprop into ch3
        logits_s = logits.detach().clone().requires_grad_(True)
        l2 = tv.truncated_mse_smoothing_loss(logits_s, mask=mask, tau=4.0, channels=3, sample_weights=sw)
        l2.backward()
        self.assertTrue(torch.isfinite(l2).item())
        self.assertEqual(float(logits_s.grad[..., 3:].abs().max().item()), 0.0)

        # Loss 3: Clip Top-k Hard-Negative BCE must NEVER backprop into ch3
        logits_hn = logits.detach().clone().requires_grad_(True)
        l3 = tv.clip_topk_hard_negative_bce_loss(logits_hn, frame_hn, mask=mask, channels=3, topk_frac=0.10, sample_weights=sw)
        l3.backward()
        self.assertTrue(torch.isfinite(l3).item())
        self.assertEqual(float(logits_hn.grad[..., 3:].abs().max().item()), 0.0)
        self.assertGreater(float(logits_hn.grad[2:, :, :3].abs().max().item()), 0.0)

        # Loss 4: Soft-Count Huber
        logits_c = logits.detach().clone().requires_grad_(True)
        l4 = tv.soft_count_huber_loss(logits_c, targets, mask=mask, delta=1.5, sample_weights=sw)
        l4.backward()
        self.assertTrue(torch.isfinite(l4).item())
        self.assertEqual(float(logits_c.grad[..., 1:].abs().max().item()), 0.0)

        # Edge cases: empty, zero mask, zero sample weights, NaN logits
        z_mask = torch.zeros_like(mask)
        z_sw = torch.zeros_like(sw)
        nan_logits = logits.detach().clone()
        nan_logits[0, 0, 0] = float("nan")
        for fn_val in (
            tv.unified_asymmetric_focal_loss(nan_logits, targets, mask=z_mask),
            tv.truncated_mse_smoothing_loss(nan_logits, mask=z_mask),
            tv.truncated_mse_smoothing_loss(nan_logits[:, :1, :], mask=mask[:, :1, :]),
            tv.clip_topk_hard_negative_bce_loss(nan_logits, torch.zeros_like(frame_hn), mask=mask),
            tv.clip_topk_hard_negative_bce_loss(nan_logits, frame_hn, mask=mask, sample_weights=z_sw),
            tv.soft_count_huber_loss(nan_logits, targets, mask=z_mask),
            tv.soft_count_huber_loss(nan_logits, targets, mask=mask, sample_weights=z_sw),
        ):
            self.assertTrue(torch.isfinite(fn_val).item())

    def test_single_onnx_and_5fold_ensemble_export_parity_and_size_gate(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            for arch, use_top_gru in (("v22_moderntcn", False), ("v22_moderntcn_gru", True)):
                torch.manual_seed(123)
                m = tv.StudioModernTcn(hidden=64, use_top_gru=use_top_gru).eval()
                onnx_path = tmp_dir / f"{arch}.onnx"
                _export_single_onnx(m, onnx_path)
                self.assertLessEqual(onnx_path.stat().st_size, 500 * 1024)

                sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
                for seq_len in (1, 192, 900):
                    x_np = np.random.randn(1, seq_len, tv.NUM_CHANNELS).astype(np.float32)
                    with torch.no_grad():
                        pt_out = m(torch.from_numpy(x_np)).numpy()
                    ort_out = sess.run(None, {"features": x_np})[0]
                    max_diff = float(np.max(np.abs(pt_out - ort_out)))
                    self.assertLessEqual(
                        max_diff, 1e-4, f"{arch} T={seq_len} ONNX parity diff={max_diff:.2e}"
                    )

                # Save 5 fold checkpoints and export fused 5-fold ensemble via export_studio_ensemble.py
                ckpts = []
                for k in range(5):
                    mk = tv.StudioModernTcn(hidden=64, use_top_gru=use_top_gru).eval()
                    ckpt_p = tmp_dir / f"{arch}_fold{k}.pt"
                    torch.save(
                        {
                            "fold_index": k,
                            "studio_state_dict": mk.state_dict(),
                            "model_config": {
                                "studio_arch": arch,
                                "hidden": 64,
                                "use_top_gru": use_top_gru,
                                "shuffle_veto_scale": 0.0,
                                "global_gatekeeper": False,
                                "gate_bias_scale": 0.0,
                                "studio_tslib_enhance": False,
                            },
                        },
                        ckpt_p,
                    )
                    ckpts.append(ckpt_p)

                models = [ese.load_studio_fold_model(p) for p in ckpts]
                ens_path = tmp_dir / f"{arch}_ens5.onnx"
                ens_model = ese.StudioEnsembleWrapper(models, mode="logit_avg").eval()
                _export_single_onnx(ens_model, ens_path)
                ens_mb = ens_path.stat().st_size / (1024.0 * 1024.0)
                self.assertLessEqual(
                    ens_mb, 2.5, f"{arch} 5-fold fused ONNX exceeded 2.5 MB gate: {ens_mb:.2f} MB"
                )
                ens_sess = ort.InferenceSession(str(ens_path), providers=["CPUExecutionProvider"])
                x_test = np.random.randn(1, 192, tv.NUM_CHANNELS).astype(np.float32)
                with torch.no_grad():
                    pt_ens = ens_model(torch.from_numpy(x_test)).numpy()
                ort_ens = ens_sess.run(None, {"features": x_test})[0]
                self.assertLessEqual(float(np.max(np.abs(pt_ens - ort_ens))), 1e-4)

    def test_train_smoke_clean4_moderntcn_and_ssl_pretrain(self) -> None:
        rng = np.random.default_rng(99)
        recs = []
        for idx in range(4):
            n_frames = 220
            feats = rng.normal(0.0, 1.0, size=(n_frames, tv.NUM_CHANNELS)).astype(np.float32)
            gt = 12 if idx < 2 else 0
            peaks = np.linspace(20, 180, gt, dtype=np.float32) if gt > 0 else np.zeros((0,), dtype=np.float32)
            recs.append(
                {
                    "name": f"synthetic_{idx}.mp4",
                    "feats": feats,
                    "gt_jumps": gt,
                    "peak_frames": peaks,
                    "fps": 30.0,
                    "is_ijrc": 0,
                    "hard_neg": (gt == 0),
                    "trick_type": "basic",
                    "n_frames": n_frames,
                    "audio_energy": np.zeros((n_frames,), dtype=np.float32),
                }
            )
        for arch in ("v22_moderntcn", "v22_moderntcn_gru"):
            _, studio, _, _ = tv.train(
                recs,
                epochs=2,
                batch_size=4,
                seed=42,
                device="cpu",
                studio_only=True,
                studio_arch=arch,
                studio_hidden=64,
                shuffle_veto_scale=0.0,
                global_gatekeeper=False,
                ssl_pretrain_epochs=1,
                ssl_mask_ratio=0.30,
                loss_mode="clean4",
            )
            self.assertIsInstance(studio, tv.StudioModernTcn)
            out = studio.eval()(torch.from_numpy(recs[0]["feats"]).unsqueeze(0))
            self.assertTrue(torch.isfinite(out).all().item())


if __name__ == "__main__":
    unittest.main()
