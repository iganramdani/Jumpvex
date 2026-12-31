"""Unit tests for JGT-v13 Referee 2 Wrist-Handle MIL model, timm: adapter, and ONNX parity."""

from __future__ import annotations

import pathlib
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np
import torch
import torch.nn as nn

VM_PIPELINE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(VM_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(VM_PIPELINE_DIR))

import jgt_referee2_wrist_handle as ref2  # noqa: E402


class _FakeTimmConvNet(nn.Module):
    """Minimal 4D feature-map CNN mimicking timm.create_model(..., num_classes=0, global_pool='')."""

    def __init__(self, out_channels: int = 96) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.SiLU(),
            nn.Conv2d(32, out_channels, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.stem(x)


class _FakeTimmFeaturesOnlyNet(nn.Module):
    """Mimics timm.create_model(..., features_only=True) returning a list of feature maps."""

    def __init__(self, out_channels: int = 64) -> None:
        super().__init__()
        self.stage1 = nn.Conv2d(3, 16, kernel_size=3, stride=2, padding=1)
        self.stage2 = nn.Conv2d(16, out_channels, kernel_size=3, stride=2, padding=1)

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        f1 = torch.relu(self.stage1(x))
        f2 = torch.relu(self.stage2(f1))
        return [f1, f2]


class TestReferee2TimmAndOnnx(unittest.TestCase):
    def test_resolve_min_ckpt_epoch_defaults_and_override(self) -> None:
        self.assertEqual(ref2.resolve_min_ckpt_epoch("timm:emo2_5m.dist_in1k"), 4)
        self.assertEqual(ref2.resolve_min_ckpt_epoch("timm:mobilenetv3_small_100"), 4)
        self.assertEqual(ref2.resolve_min_ckpt_epoch("mobilenet_v3_small"), 10)
        self.assertEqual(ref2.resolve_min_ckpt_epoch("mobilenet_v2"), 10)
        self.assertEqual(ref2.resolve_min_ckpt_epoch("tiny_dw"), 10)
        self.assertEqual(ref2.resolve_min_ckpt_epoch("timm:emo2_5m.dist_in1k", 7), 7)
        self.assertEqual(ref2.resolve_min_ckpt_epoch("mobilenet_v3_small", 5), 5)

    def test_empty_timm_backbone_raises_value_error(self) -> None:
        with self.assertRaises(ValueError):
            ref2.WristHandleMILNet(backbone="timm:", pretrained=False)

    def _assert_onnx_dynamic_batch_parity(self, model: ref2.WristHandleMILNet) -> None:
        import onnxruntime as ort

        model.eval()
        wrapper = ref2.SingleCropHandleONNXWrapper(model).eval()
        with tempfile.TemporaryDirectory() as tmp_dir:
            onnx_path = pathlib.Path(tmp_dir) / "ref2_test.onnx"
            meta = ref2.export_single_crop_onnx(model, onnx_path, opset_version=17, verify_atol=1e-4)
            self.assertTrue(meta["parity_pass"])
            self.assertLess(meta["max_abs_diff"], 1e-4)

            sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
            self.assertEqual([i.name for i in sess.get_inputs()], ["wrist_crop_rgb01"])
            self.assertEqual([o.name for o in sess.get_outputs()], ["handle_prob"])

            rng = np.random.default_rng(123)
            for batch_size in (1, 20):
                inp_np = rng.uniform(0.0, 1.0, size=(batch_size, 3, ref2.CROP_SIZE, ref2.CROP_SIZE)).astype(
                    np.float32
                )
                with torch.no_grad():
                    pt_out = wrapper(torch.from_numpy(inp_np)).numpy()
                ort_out = sess.run(["handle_prob"], {"wrist_crop_rgb01": inp_np})[0]
                self.assertEqual(ort_out.shape, (batch_size, 1))
                max_diff = float(np.max(np.abs(pt_out - ort_out)))
                self.assertLess(max_diff, 1e-4, f"B={batch_size} max_abs_diff={max_diff}")

    def test_tiny_dw_onnx_export_parity_dynamic_batches(self) -> None:
        torch.manual_seed(7)
        model = ref2.WristHandleMILNet(backbone="tiny_dw", pretrained=False)
        self.assertEqual(model.feat_dim, 256)
        self._assert_onnx_dynamic_batch_parity(model)

    def test_timm_adapter_dynamic_channel_probe_and_onnx_parity(self) -> None:
        torch.manual_seed(11)
        calls: list[dict[str, object]] = []

        def fake_create_model(model_name: str, **kwargs: object) -> nn.Module:
            calls.append({"model_name": model_name, **kwargs})
            return _FakeTimmConvNet(out_channels=112)

        fake_timm = types.ModuleType("timm")
        fake_timm.create_model = fake_create_model  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"timm": fake_timm}):
            model = ref2.WristHandleMILNet(backbone="timm:emo2_5m.dist_in1k", pretrained=False)

        self.assertEqual(model.feat_dim, 112)
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["model_name"], "emo2_5m.dist_in1k")
        self.assertEqual(calls[0]["num_classes"], 0)
        self.assertEqual(calls[0]["global_pool"], "")

        # Verify MIL bag forward pass works end-to-end.
        bag = torch.rand(2, 4, 3, ref2.CROP_SIZE, ref2.CROP_SIZE)
        mask = torch.tensor([[True, True, True, False], [True, True, False, False]])
        out = model(bag, mask)
        self.assertEqual(tuple(out["video_logit"].shape), (2,))
        self.assertEqual(tuple(out["crop_logits"].shape), (2, 4))

        self._assert_onnx_dynamic_batch_parity(model)

    def test_timm_adapter_features_only_fallback(self) -> None:
        torch.manual_seed(13)

        def fake_create_model(model_name: str, **kwargs: object) -> nn.Module:
            if kwargs.get("features_only"):
                return _FakeTimmFeaturesOnlyNet(out_channels=80)
            raise ValueError("global_pool='' unsupported for this model")

        fake_timm = types.ModuleType("timm")
        fake_timm.create_model = fake_create_model  # type: ignore[attr-defined]

        with mock.patch.dict(sys.modules, {"timm": fake_timm}):
            model = ref2.WristHandleMILNet(backbone="timm:custom_features_only", pretrained=False)

        self.assertEqual(model.feat_dim, 80)
        self._assert_onnx_dynamic_batch_parity(model)

    def test_adaptive_bucket_count_clamping(self) -> None:
        self.assertEqual(ref2.compute_adaptive_bucket_count(0.0), 32)
        self.assertEqual(ref2.compute_adaptive_bucket_count(5.0), 32)
        self.assertEqual(ref2.compute_adaptive_bucket_count(30.0), 60)
        self.assertEqual(ref2.compute_adaptive_bucket_count(60.0), 120)
        self.assertEqual(ref2.compute_adaptive_bucket_count(180.0), 120)

    def test_single_pass_collector_selects_sharper_frame_and_preserves_geometry(self) -> None:
        h, w = 1080, 1080
        lms = {
            "LEFT_SHOULDER": (440.0, 300.0, 0.95),
            "RIGHT_SHOULDER": (640.0, 300.0, 0.95),
            "LEFT_HIP": (440.0, 600.0, 0.95),
            "RIGHT_HIP": (640.0, 600.0, 0.95),
            "LEFT_ELBOW": (380.0, 440.0, 0.95),
            "RIGHT_ELBOW": (700.0, 440.0, 0.95),
            "LEFT_WRIST": (300.0, 500.0, 0.95),
            "RIGHT_WRIST": (780.0, 500.0, 0.95),
        }
        # Torso height = 300 px -> raw_handle_px = 0.55 * 300 = 165.0 px
        # Shifted left wrist center = (300 + 0.15*(300-380), 500 + 0.15*(500-440)) = (288, 509)
        blurry = np.full((h, w, 3), 120, dtype=np.uint8)
        sharp = np.full((h, w, 3), 40, dtype=np.uint8)
        # Draw high-contrast checkerboard around the shifted left and right wrist handle centers
        yy, xx = np.mgrid[0:h, 0:w]
        checker = (((xx // 4) + (yy // 4)) % 2 == 0).astype(np.uint8) * 220
        sharp[420:600, 200:380, 0] = checker[420:600, 200:380]
        sharp[420:600, 700:880, 1] = checker[420:600, 700:880]
        # Place bright marker at exact +15% shifted left wrist center (288, 509)
        sharp[504:514, 283:293, 2] = 250

        collector = ref2.SinglePassWristCropCollector("clip1", "clip1.mp4", est_dur_s=20.0)
        self.assertEqual(collector.num_buckets, 40)
        # Feed blurry frame first, then sharp frame into bucket 0
        collector.update(blurry, lms, ts_s=0.05, is_bgr=False)
        collector.update(sharp, lms, ts_s=0.10, is_bgr=False)
        res = collector.finalize()
        self.assertEqual(res.source_mode, "single_pass")
        self.assertEqual(res.valid_count, 2)
        self.assertEqual(res.crops_rgb.shape, (2, ref2.CROP_SIZE, ref2.CROP_SIZE, 3))
        self.assertAlmostEqual(res.wrist_crop_px_median, 165.0, places=3)
        # Verify sharp frame won over blurry frame (high variance in selected crops)
        self.assertGreater(float(np.std(res.crops_rgb[0])), 20.0)
        self.assertGreater(float(np.std(res.crops_rgb[1])), 20.0)
        # Verify +15% shift centered the marker at (48, 48) in crop 0
        self.assertGreater(float(np.mean(res.crops_rgb[0, 46:50, 46:50, 2])), 200.0)

    def test_ref2_chunked_hflip_tta_averages_logits_cleanly(self) -> None:
        import math
        import jgt_var_runner as runner

        seen_batches: list[int] = []
        seen_inputs: list[np.ndarray] = []

        class _FakeInp:
            name = "wrist_crop_rgb01"

        class _FakeSess:
            def get_inputs(self) -> list[_FakeInp]:
                return [_FakeInp()]

            def run(self, _out: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
                x = feed["wrist_crop_rgb01"]
                seen_batches.append(int(x.shape[0]))
                seen_inputs.append(x.copy())
                # Return higher prob when left half is brighter than right half (asymmetric across hflip)
                left_mean = x[:, 0, :, : ref2.CROP_SIZE // 2].mean(axis=(1, 2))
                right_mean = x[:, 0, :, ref2.CROP_SIZE // 2 :].mean(axis=(1, 2))
                probs = np.where(left_mean > right_mean, 0.9, 0.1).astype(np.float32)
                return [probs[:, None]]

        # 50 crops with bright left half -> orig gets 0.9 (logit +2.197), hflip gets 0.1 (logit -2.197) -> avg logit = 0.0 -> prob = 0.5
        crops = np.zeros((50, ref2.CROP_SIZE, ref2.CROP_SIZE, 3), dtype=np.uint8)
        crops[:, :, : ref2.CROP_SIZE // 2, 0] = 240
        crops[:, :, ref2.CROP_SIZE // 2 :, 0] = 20

        vid_p, topk_p = runner.infer_ref2_crops_tta(_FakeSess(), crops, batch_size=32)
        self.assertEqual(seen_batches, [32, 32, 18, 18])
        # Verify second call of each pair is exact horizontal flip along width axis (-1)
        np.testing.assert_array_equal(seen_inputs[1], seen_inputs[0][:, :, :, ::-1])
        np.testing.assert_array_equal(seen_inputs[3], seen_inputs[2][:, :, :, ::-1])
        self.assertIsNotNone(vid_p)
        self.assertIsNotNone(topk_p)
        self.assertAlmostEqual(float(vid_p), 0.5, places=5)
        self.assertAlmostEqual(float(topk_p), 0.5, places=5)


if __name__ == "__main__":
    unittest.main()
