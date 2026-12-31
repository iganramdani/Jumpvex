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

PIPE_DIR = Path(__file__).resolve().parents[1]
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



def _run_jvx10_binary_streaming_ref(blob: bytes, raw_seq: np.ndarray) -> np.ndarray:
    """Bit-exact Python mirror of Kotlin LiveCausalJvx10Core.kt streaming forward kernel."""
    import struct
    assert blob[:4] == b"JV10"
    ver, variant, in_ch, out_ch, n_layers, hid = struct.unpack_from("<HHHHHH", blob, 4)
    assert ver == 1
    assert blob[16:24] == tv.CHANNEL_SCHEMA_SHA256_PREFIX
    floats = np.frombuffer(blob[24:], dtype="<f4")
    idx = 0

    def take(n: int) -> np.ndarray:
        nonlocal idx
        arr = floats[idx : idx + n].copy()
        idx += n
        return arr

    norm_mean = take(in_ch)
    norm_std = np.maximum(take(in_ch), 1e-4)
    stem_w = take(hid * in_ch).reshape(hid, in_ch)
    stem_b = take(hid)
    layers = []
    for _ in range(n_layers):
        rms_g = take(hid)
        conv_w = take(hid * 4).reshape(hid, 4)
        conv_b = take(hid)
        wr_w = take(hid * hid).reshape(hid, hid)
        wr_b = take(hid)
        wi_w = take(hid * hid).reshape(hid, hid)
        wi_b = take(hid)
        a_param = take(hid)
        out_w = take(hid * hid).reshape(hid, hid)
        out_b = take(hid)
        layers.append((rms_g, conv_w, conv_b, wr_w, wr_b, wi_w, wi_b, a_param, out_w, out_b))
    final_rms_g = take(hid)
    head_w = take(out_ch * hid).reshape(out_ch, hid)
    head_b = take(out_ch)
    assert idx == len(floats)

    def sigmoid(x):
        xc = np.clip(x, -30.0, 30.0)
        return 1.0 / (1.0 + np.exp(-xc))

    def silu(x):
        return x * sigmoid(x)

    def rms_norm(v, g):
        return v / np.sqrt(np.mean(v * v) + 1e-5) * g

    rings = [np.zeros((4, hid), dtype=np.float32) for _ in range(n_layers)]
    states = [np.zeros((hid,), dtype=np.float32) for _ in range(n_layers)]
    outputs = []
    for t in range(raw_seq.shape[0]):
        x = np.nan_to_num(raw_seq[t], nan=0.0, posinf=8.0, neginf=-8.0)
        normed = np.clip((x - norm_mean) / norm_std, -8.0, 8.0)
        h = silu(stem_w @ normed + stem_b)
        p0, p1, p2, p3 = t & 3, (t - 1) & 3, (t - 2) & 3, (t - 3) & 3
        for l_idx, (rms_g, conv_w, conv_b, wr_w, wr_b, wi_w, wi_b, a_param, out_w, out_b) in enumerate(layers):
            u = rms_norm(h, rms_g)
            rings[l_idx][p0] = u
            c_t = silu(
                conv_b
                + conv_w[:, 0] * rings[l_idx][p3]
                + conv_w[:, 1] * rings[l_idx][p2]
                + conv_w[:, 2] * rings[l_idx][p1]
                + conv_w[:, 3] * rings[l_idx][p0]
            )
            r_pre = wr_w @ c_t + wr_b
            i_pre = wi_w @ c_t + wi_b
            if variant == 1:
                r_g = sigmoid(r_pre)
                i_g = sigmoid(i_pre)
                nla = np.log1p(np.exp(np.clip(-a_param, -30.0, 20.0)))
                a = np.exp(-8.0 * nla * r_g)
                b_sc = np.sqrt(np.maximum(1.0 - a * a, 1e-6))
                s = a * states[l_idx] + b_sc * (i_g * c_t)
            else:
                z_g = sigmoid(r_pre)
                s = (1.0 - z_g) * states[l_idx] + z_g * i_pre
            states[l_idx] = np.where(np.abs(s) < 1e-12, 0.0, s).astype(np.float32)
            h = h + (out_w @ states[l_idx] + out_b)
        out_t = head_w @ rms_norm(h, final_rms_g) + head_b
        outputs.append(out_t.astype(np.float32))
    return np.stack(outputs, axis=0)


class TestLiveCausalJvx10(unittest.TestCase):
    def test_jvx10_strict_causality_export_and_streaming_parity(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            for variant in ("rg_lru", "mingru"):
                torch.manual_seed(2026)
                m = tv.LiveCausalJvx10(hidden=48, num_layers=3, variant=variant).eval()
                n_params = sum(p.numel() for p in m.parameters())
                self.assertLess(n_params, 35_000)

                # Causality proof: perturbing t >= 20 must have ZERO effect on t < 20
                x1 = torch.randn(1, 40, tv.NUM_CHANNELS)
                x2 = x1.clone()
                x2[:, 20:, :] += 5.0
                with torch.no_grad():
                    y1 = m(x1)
                    y2 = m(x2)
                self.assertEqual(float((y1[:, :20, :] - y2[:, :20, :]).abs().max().item()), 0.0)

                # Export JV10 binary and verify size <= 120 KB + streaming parity <= 1e-5
                mean = np.random.randn(tv.NUM_CHANNELS).astype(np.float32) * 0.2
                std = (np.abs(np.random.randn(tv.NUM_CHANNELS)) + 0.5).astype(np.float32)
                out_p = td / f"live_{variant}.jvxmodel"
                tv.export_jvx10(m, mean, std, out_p)
                self.assertLessEqual(out_p.stat().st_size, 120 * 1024)

                raw_seq = np.random.randn(32, tv.NUM_CHANNELS).astype(np.float32)
                normed = np.clip((raw_seq - mean) / np.maximum(std, 1e-4), -8.0, 8.0)
                with torch.no_grad():
                    pt_out = m(torch.from_numpy(normed).unsqueeze(0)).squeeze(0).numpy()
                ref_out = _run_jvx10_binary_streaming_ref(out_p.read_bytes(), raw_seq)
                max_diff = float(np.max(np.abs(pt_out - ref_out)))
                self.assertLessEqual(max_diff, 1e-5, f"JVX10 {variant} streaming parity diff={max_diff:.2e}")

                # Non-finite stats must fail fast
                bad_std = std.copy()
                bad_std[0] = float("nan")
                with self.assertRaises(ValueError):
                    tv.export_jvx10(m, mean, bad_std, td / "bad.jvxmodel")

    def test_jvx10_live_only_clean4_train_smoke(self) -> None:
        rng = np.random.default_rng(77)
        recs = []
        for idx in range(4):
            n_frames = 220
            feats = rng.normal(0.0, 1.0, size=(n_frames, tv.NUM_CHANNELS)).astype(np.float32)
            gt = 10 if idx < 2 else 0
            peaks = np.linspace(25, 185, gt, dtype=np.float32) if gt > 0 else np.zeros((0,), dtype=np.float32)
            recs.append(
                {
                    "name": f"live_syn_{idx}.mp4",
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
        for live_arch in ("jvx10_rglru", "jvx10_mingru"):
            live, studio, _, _ = tv.train(
                recs,
                epochs=2,
                batch_size=4,
                seed=42,
                device="cpu",
                live_only=True,
                live_arch=live_arch,
                live_hidden=48,
                live_layers=3,
                loss_mode="clean4",
            )
            self.assertIsNone(studio)
            self.assertIsInstance(live, tv.LiveCausalJvx10)
            out = live.eval()(torch.from_numpy(recs[0]["feats"]).unsqueeze(0))
            self.assertTrue(torch.isfinite(out).all().item())


    def test_export_and_verify_v22_end_to_end_and_fail_fast(self) -> None:
        import export_and_verify as ev

        with tempfile.TemporaryDirectory() as tmp:
            td = Path(tmp)
            mean = np.zeros(tv.NUM_CHANNELS, dtype=np.float32)
            std = np.ones(tv.NUM_CHANNELS, dtype=np.float32)
            # Export fused 5-fold StudioModernTcn ONNX
            models = [tv.StudioModernTcn(hidden=64, use_top_gru=False).eval() for _ in range(5)]
            ens = ese.StudioEnsembleWrapper(models, mode="logit_avg").eval()
            _export_single_onnx(ens, td / "studio_ensemble_v20.onnx")

            for variant in ("rg_lru", "mingru"):
                live = tv.LiveCausalJvx10(hidden=48, num_layers=3, variant=variant).eval()
                tv.export_jvx10(live, mean, std, td / "live_causal_v22.jvxmodel")
                self.assertEqual(ev.verify_v22(td, golden_path=None), 0)

            # Corrupt magic must fail fast
            bad_bytes = bytearray((td / "live_causal_v22.jvxmodel").read_bytes())
            bad_bytes[:4] = b"BAD!"
            (td / "live_causal_v22.jvxmodel").write_bytes(bytes(bad_bytes))
            with self.assertRaises(AssertionError):
                ev.verify_v22(td, golden_path=None)




    def test_v22_moderntcn_normalization_and_extra_max_windows_cap(self):
        rng = np.random.default_rng(77)
        recs = []
        tids = []
        # 4 core clips (tier 0) + 12 extra hard-neg clips (tier 3) + 6 extra pos clips (tier 1)
        def _mk_rec(name, x, has_jumps, is_hn):
            t_arr = np.zeros((len(x), tv.NUM_OUTPUTS), dtype=np.float32)
            if has_jumps:
                for p in (40, 80, 120, 160):
                    t_arr[p, 0] = 1.0
                t_arr[30:175, 3] = 1.0
            return {"name": name, "feats": x, "targets": t_arr, "gt_jumps": 4 if has_jumps else 0, "fps": 30.0, "is_ijrc": 0, "hard_neg": is_hn, "trick_type": "basic", "n_frames": len(x), "ts": np.arange(len(x), dtype=np.int64) * 33, "audio_energy": np.zeros((len(x),), dtype=np.float32)}

        for i in range(4):
            x = (rng.standard_normal((220, tv.NUM_CHANNELS)).astype(np.float32) * 3.0) + 5.0
            r = _mk_rec(f"core_{i}.mp4", x, has_jumps=(i < 2), is_hn=(i >= 2))
            recs.append(r)
            nw = len(tv.make_windows([r], neg_intervals=None)[0])
            tids.extend([0] * nw)
        for i in range(12):
            x = (rng.standard_normal((220, tv.NUM_CHANNELS)).astype(np.float32) * 2.5) + 4.0
            r = _mk_rec(f"ex_neg_{i}.mp4", x, has_jumps=False, is_hn=True)
            recs.append(r)
            nw = len(tv.make_windows([r], neg_intervals=None)[0])
            tids.extend([3] * nw)
        for i in range(6):
            x = (rng.standard_normal((220, tv.NUM_CHANNELS)).astype(np.float32) * 2.5) + 4.5
            r = _mk_rec(f"ex_pos_{i}.mp4", x, has_jumps=True, is_hn=False)
            recs.append(r)
            nw = len(tv.make_windows([r], neg_intervals=None)[0])
            tids.extend([1] * nw)

        import json, pathlib, tempfile
        with tempfile.TemporaryDirectory() as td:
            _, studio, _, _ = tv.train(
                recs, epochs=1, seed=42, device="cpu", batch_size=8, val_records=recs[:2],
                studio_only=True, studio_arch="v22_moderntcn", studio_hidden=16,
                loss_mode="clean4", extra_max_windows=6, extra_neg_ratio=0.50,
                win_tier_ids=tids, win_tier_weights=[1.0] * len(tids),
                extra_loss_weighting=True, telemetry_dir=pathlib.Path(td), fold_index=0,
            )
            # 1) Normalization must be copied into StudioModernTcn (not left at 0/1)
            self.assertGreater(float(studio.norm_mean.abs().mean().item()), 1.0)
            self.assertGreater(float(studio.norm_std.mean().item()), 1.5)
            # 2) Telemetry tier_losses must prove extra windows were capped to <= 6
            telem = json.loads((pathlib.Path(td) / "fold_0_telemetry.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            tl = telem["tier_losses"]
            ex_n = sum(tl.get(k, {}).get("n_win", 0) for k in ("tier_3a_gold", "tier_3b_silver", "tier_3c_hard_neg"))
            self.assertLessEqual(ex_n, 6)
            self.assertGreater(telem["tier_losses"]["core_170"]["n_win"], 0)

    def test_extra_max_windows_auto_dynamic_scaling(self):
        rng = np.random.default_rng(123)
        recs = []
        tids = []
        def _mk_rec(name, x, has_jumps, is_hn):
            t_arr = np.zeros((len(x), tv.NUM_OUTPUTS), dtype=np.float32)
            if has_jumps:
                for p in (40, 80, 120, 160):
                    t_arr[p, 0] = 1.0
                t_arr[30:175, 3] = 1.0
            return {"name": name, "feats": x, "targets": t_arr, "gt_jumps": 4 if has_jumps else 0, "fps": 30.0, "is_ijrc": 0, "hard_neg": is_hn, "trick_type": "basic", "n_frames": len(x), "ts": np.arange(len(x), dtype=np.int64) * 33, "audio_energy": np.zeros((len(x),), dtype=np.float32)}

        for i in range(4):
            x = rng.standard_normal((220, tv.NUM_CHANNELS)).astype(np.float32)
            r = _mk_rec(f"core_{i}.mp4", x, has_jumps=(i < 2), is_hn=(i >= 2))
            recs.append(r)
            tids.extend([0] * len(tv.make_windows([r], neg_intervals=None)[0]))
        n_ex_neg = 0
        for i in range(4):
            x = rng.standard_normal((220, tv.NUM_CHANNELS)).astype(np.float32)
            r = _mk_rec(f"ex_neg_{i}.mp4", x, has_jumps=False, is_hn=True)
            recs.append(r)
            nw = len(tv.make_windows([r], neg_intervals=None)[0])
            n_ex_neg += nw
            tids.extend([3] * nw)
        n_ex_pos = 0
        for i in range(12):
            x = rng.standard_normal((220, tv.NUM_CHANNELS)).astype(np.float32)
            r = _mk_rec(f"ex_pos_{i}.mp4", x, has_jumps=True, is_hn=False)
            recs.append(r)
            nw = len(tv.make_windows([r], neg_intervals=None)[0])
            n_ex_pos += nw
            tids.extend([1] * nw)

        import json, pathlib, tempfile
        with tempfile.TemporaryDirectory() as td:
            tv.train(
                recs, epochs=1, seed=42, device="cpu", batch_size=8, val_records=recs[:2],
                studio_only=True, studio_arch="v22_moderntcn", studio_hidden=16,
                loss_mode="clean4", extra_max_windows=-1, extra_neg_ratio=0.50,
                win_tier_ids=tids, win_tier_weights=[1.0] * len(tids),
                extra_loss_weighting=True, telemetry_dir=pathlib.Path(td), fold_index=0,
            )
            telem = json.loads((pathlib.Path(td) / "fold_0_telemetry.jsonl").read_text(encoding="utf-8").splitlines()[-1])
            tl = telem["tier_losses"]
            got_neg = tl.get("tier_3c_hard_neg", {}).get("n_win", 0)
            got_pos = tl.get("tier_3a_gold", {}).get("n_win", 0)
            # With extra_max_windows=-1 and extra_neg_ratio=0.50, 100% of scarce negs are used
            # and pos windows dynamically scale to match (instead of hardcoding or taking all 12 pos clips).
            self.assertEqual(got_neg, n_ex_neg)
            self.assertEqual(got_pos, n_ex_neg)
            self.assertLess(got_pos, n_ex_pos)


    def test_clip_topk_hn_margin_floor_and_ch3_isolation(self):
        # All hard-negative logits <= -3.2 must yield exact zero loss and zero gradient
        z_clean = torch.full((2, 64, tv.NUM_OUTPUTS), -3.5, requires_grad=True)
        hn = torch.ones((2, 64, 1))
        mask = torch.ones((2, 64, 1))
        loss_clean = tv.clip_topk_hard_negative_bce_loss(
            z_clean, hn, mask=mask, channels=3, topk_frac=0.10, margin=-3.2,
        )
        self.assertEqual(float(loss_clean.item()), 0.0)
        loss_clean.backward()
        self.assertEqual(float(z_clean.grad.abs().max().item()), 0.0)

        # Spikes above -3.2 must emit positive loss and ch0..2 gradients with exact zero dL/dz3
        z_spike = torch.full((2, 64, tv.NUM_OUTPUTS), -4.0)
        z_spike[0, 10:14, 0] = 0.5
        z_spike[1, 20:24, 3] = 2.0
        z_spike.requires_grad_(True)
        loss_spike = tv.clip_topk_hard_negative_bce_loss(
            z_spike, hn, mask=mask, channels=3, topk_frac=0.10, margin=-3.2,
        )
        self.assertGreater(float(loss_spike.item()), 0.0)
        loss_spike.backward()
        self.assertGreater(float(z_spike.grad[0, 10:14, 0].abs().sum().item()), 0.0)
        self.assertEqual(float(z_spike.grad[..., 3].abs().max().item()), 0.0)

    def test_clean4_wires_shuffle_veto_and_pause_boundary_guardrails(self):
        rng = np.random.default_rng(123)
        recs = []
        for i in range(4):
            x = rng.standard_normal((220, tv.NUM_CHANNELS)).astype(np.float32)
            has_jumps = (i % 2 == 0)
            y = np.zeros((220, tv.NUM_OUTPUTS), dtype=np.float32)
            if has_jumps:
                for pk in (40, 80, 120, 160):
                    y[pk, 0] = 1.0
                y[30:175, 3] = 1.0
            recs.append({
                "name": f"c4_guard_{i}.mp4",
                "feats": x,
                "targets": y,
                "gt_jumps": 4 if has_jumps else 0,
                "fps": 30.0,
                "is_ijrc": 0,
                "hard_neg": not has_jumps,
                "trick_type": "basic",
                "n_frames": 220,
                "ts": np.arange(220, dtype=np.int64) * 33,
                "audio_energy": np.zeros((220,), dtype=np.float32),
            })
        _, studio, _, _ = tv.train(
            recs, epochs=1, seed=42, device="cpu", batch_size=4, val_records=recs[:2],
            studio_only=True, studio_arch="v22_moderntcn_gru", studio_hidden=16,
            loss_mode="clean4", clean4_smooth_weight=0.0, clean4_hn_weight=0.12,
            clean4_hn_margin=-3.2, shuffle_loss_weight=0.35, shuffle_veto_scale=5.5,
            shuffle_veto_thresh=0.35, pause_boundary_weight=0.25, pause_suppress_ch3=False,
        )
        self.assertIsNotNone(studio)
        out = studio(torch.zeros((1, 128, tv.NUM_CHANNELS)))
        self.assertTrue(torch.isfinite(out).all())

if __name__ == "__main__":
    unittest.main()
