"""Unit tests for JGT-v13 Referee 2 Wrist-Handle MIL model, timm: adapter, and ONNX parity."""

from __future__ import annotations

import ast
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
import kaggle_ref2_muse_extract as muse_ext  # noqa: E402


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


class TestReferee2MuseCpuExtractor(unittest.TestCase):
    def test_infer_label_and_kernel_code_ast(self) -> None:
        self.assertEqual(muse_ext.infer_label_from_path(("pos",)), (1, "muse_ig_pos"))
        self.assertEqual(muse_ext.infer_label_from_path(("ig_batch6", "neg")), (0, "muse_ig_neg"))
        self.assertIsNone(muse_ext.infer_label_from_path(("misc", "unlabeled")))
        ast.parse(muse_ext.build_kaggle_kernel_code())

    def test_extract_muse_leak_filter_npz_parity_and_faithful_failure(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = pathlib.Path(td)
            (root / "pos").mkdir()
            (root / "neg").mkdir()
            (root / "ig_batch2" / "pos").mkdir(parents=True)
            (root / "pos" / "clip_pos1.mp4").write_bytes(b"x")
            (root / "pos" / "core_leak.mp4").write_bytes(b"x")
            (root / "neg" / "clip_neg1.mp4").write_bytes(b"x")
            (root / "ig_batch2" / "pos" / "clip_pos2.mp4").write_bytes(b"x")

            core_npz = root / "wrist_crops_cache_v1.npz"
            np.savez(core_npz, stems=np.asarray(["core_leak.mp4"], dtype=np.str_))
            holdout_tsv = root / "manifest_holdout20.tsv"
            holdout_tsv.write_text("filename\tlabel\n", encoding="utf-8")
            out_npz = root / "wrist_crops_cache_v4_muse.npz"

            class _DummyLM:
                def close(self) -> None:
                    pass

            def _fake_extract(mp4_path: pathlib.Path, **_kw: object) -> ref2.VideoCropResult:
                return ref2.VideoCropResult(
                    stem=mp4_path.stem,
                    filename=mp4_path.name,
                    crops_rgb=np.full((6, ref2.CROP_SIZE, ref2.CROP_SIZE, 3), 88, dtype=np.uint8),
                    valid_count=6,
                    wrist_crop_px_median=46.0,
                    source_mode="mediapipe",
                )

            with mock.patch.object(ref2, "_create_pose_landmarker", return_value=_DummyLM()), mock.patch.object(
                muse_ext, "extract_wrist_crops_fast", side_effect=_fake_extract
            ):
                summary = muse_ext.extract_muse_wrist_crops(
                    local_dir=root,
                    out_npz=out_npz,
                    pose_model_path=root / "dummy.task",
                    holdout_manifest_path=holdout_tsv,
                    core_cache_npz=core_npz,
                    workers=1,
                )
                self.assertEqual(summary["total_clips"], 3)
                self.assertEqual(summary["n_pos"], 2)
                self.assertEqual(summary["n_neg"], 1)
                self.assertEqual(summary["skipped_leak"], 1)

                stems, bags, vcnts, labels, tags, wpx = ref2._load_extra_npz(out_npz)
                self.assertEqual(len(stems), 3)
                self.assertEqual(bags[0].shape, (ref2.MAX_CROPS_PER_VIDEO, ref2.CROP_SIZE, ref2.CROP_SIZE, 3))
                self.assertEqual(bags[0].dtype, np.uint8)
                self.assertEqual(vcnts, [6, 6, 6])
                self.assertEqual(set(tags), {"muse_ig_pos", "muse_ig_neg"})
                self.assertTrue(all(abs(x - 46.0) < 1e-4 for x in wpx))

                empty_dir = root / "empty"
                empty_dir.mkdir()
                with self.assertRaises(RuntimeError):
                    muse_ext.extract_muse_wrist_crops(
                        local_dir=empty_dir,
                        out_npz=root / "empty.npz",
                        pose_model_path=root / "dummy.task",
                        holdout_manifest_path=holdout_tsv,
                        workers=1,
                    )


    def test_fast_sequential_grab_downscaled_detect_hd_crop_and_thread_pinning(self) -> None:
        import os
        import types

        # Build a 720x1280 portrait BGR frame with a bright red/orange RGB marker at HD wrist (360, 640).
        hd_bgr = np.full((1280, 720, 3), 20, dtype=np.uint8)
        hd_bgr[590:690, 310:410] = (10, 40, 230)  # BGR -> RGB (230, 40, 10)

        class _SpyCap:
            def __init__(self) -> None:
                self.pos = -1
                self.set_calls = 0
                self.grab_calls = 0
                self.retrieve_calls = 0

            def isOpened(self) -> bool:
                return True

            def get(self, prop: int) -> float:
                if prop == ref2.cv2.CAP_PROP_FRAME_WIDTH:
                    return 720.0
                if prop == ref2.cv2.CAP_PROP_FRAME_HEIGHT:
                    return 1280.0
                if prop == ref2.cv2.CAP_PROP_FPS:
                    return 30.0
                if prop == ref2.cv2.CAP_PROP_FRAME_COUNT:
                    return 40.0
                return 0.0

            def set(self, _prop: int, _val: float) -> bool:
                self.set_calls += 1
                return True

            def grab(self) -> bool:
                self.grab_calls += 1
                self.pos += 1
                return self.pos < 40

            def retrieve(self) -> tuple[bool, np.ndarray]:
                self.retrieve_calls += 1
                return True, hd_bgr.copy()

            def release(self) -> None:
                pass

        seen_det_shapes: list[tuple[int, int, int]] = []

        class _FakeMPImage:
            def __init__(self, image_format: object, data: np.ndarray) -> None:
                self.image_format = image_format
                self.data = data

        class _FakeMP:
            ImageFormat = types.SimpleNamespace(SRGB=1)
            Image = _FakeMPImage

        class _Pt:
            def __init__(self, x: float, y: float, visibility: float = 0.99) -> None:
                self.x = x
                self.y = y
                self.visibility = visibility

        class _SpyLandmarker:
            def detect(self, mp_img: _FakeMPImage) -> object:
                seen_det_shapes.append(tuple(mp_img.data.shape))
                pts = [_Pt(0.5, 0.5, 0.99) for _ in range(33)]
                pts[ref2.MP_LEFT_SHOULDER] = _Pt(0.42, 0.30)
                pts[ref2.MP_RIGHT_SHOULDER] = _Pt(0.58, 0.30)
                pts[ref2.MP_LEFT_ELBOW] = _Pt(0.45, 0.42)
                pts[ref2.MP_RIGHT_ELBOW] = _Pt(0.55, 0.42)
                pts[ref2.MP_LEFT_WRIST] = _Pt(0.50, 0.50)   # HD (360, 640)
                pts[ref2.MP_RIGHT_WRIST] = _Pt(0.50, 0.50)  # HD (360, 640)
                pts[ref2.MP_LEFT_HIP] = _Pt(0.44, 0.55)
                pts[ref2.MP_RIGHT_HIP] = _Pt(0.56, 0.55)
                return types.SimpleNamespace(pose_landmarks=[pts])

        spy_cap = _SpyCap()
        with mock.patch.object(ref2.cv2, "VideoCapture", return_value=spy_cap), mock.patch.dict(
            sys.modules, {"mediapipe": _FakeMP}
        ):
            res = muse_ext.extract_wrist_crops_fast(
                pathlib.Path("fake_hd.mp4"),
                mp_landmarker=_SpyLandmarker(),
                max_frames=4,
                mp_det_max_side=480,
            )

        self.assertEqual(spy_cap.set_calls, 0, "Expected 0 random-seek cap.set() calls")
        self.assertEqual(spy_cap.retrieve_calls, 4)
        self.assertGreater(spy_cap.grab_calls, 4)
        self.assertEqual(res.source_mode, "mediapipe")
        self.assertEqual(res.valid_count, 8)
        self.assertTrue(all(max(s[0], s[1]) == 480 for s in seen_det_shapes), f"Got {seen_det_shapes}")
        center_rgb = res.crops_rgb[0, ref2.CROP_SIZE // 2, ref2.CROP_SIZE // 2]
        self.assertGreater(int(center_rgb[0]), 200)
        self.assertLess(int(center_rgb[2]), 30)

        muse_ext._pin_worker_threads()
        self.assertEqual(os.environ.get("OMP_NUM_THREADS"), "1")
        self.assertEqual(os.environ.get("OPENBLAS_NUM_THREADS"), "1")

if __name__ == "__main__":
    unittest.main()
