import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import jgt_referee5_vjepa as ref5
import jgt_referee6_qwen_vl as ref6
import jgt_var_runner as runner


def _make_synthetic_mp4(
    path: Path,
    n_frames: int = 40,
    w: int = 360,
    h: int = 640,
    fps: int = 30,
    color_offset: int = 0,
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(fps), (w, h))
    assert writer.isOpened()
    for i in range(n_frames):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        cx = int((w * 0.2) + (w * 0.6) * (i / max(1, n_frames - 1)))
        color = ((color_offset * 40) % 255, 255, max(50, 180 - color_offset * 20))
        cv2.circle(frame, (cx, h // 2), 30, color, -1)
        writer.write(frame)
    writer.release()


class TestRef5Vjepa(unittest.TestCase):
    def test_resolve_model_source_local_and_fallback(self):
        with tempfile.TemporaryDirectory() as td:
            local_dir = Path(td) / "vjepa_local"
            local_dir.mkdir()
            chosen, is_local = ref5.resolve_model_source(None, local_default=str(local_dir))
            self.assertEqual(chosen, str(local_dir))
            self.assertTrue(is_local)

            chosen_hf, is_local_hf = ref5.resolve_model_source(None, local_default=str(Path(td) / "missing"))
            self.assertEqual(chosen_hf, ref5.DEFAULT_HF_MODEL)
            self.assertFalse(is_local_hf)

    def test_letterbox_preserves_portrait_aspect_ratio(self):
        portrait = np.full((640, 360, 3), 200, dtype=np.uint8)
        lb = ref5.letterbox_resize(portrait, size=384)
        self.assertEqual(lb.shape, (384, 384, 3))
        # Left/right padding must be black (0), center must be bright (200)
        self.assertEqual(int(lb[192, 0, 0]), 0)
        self.assertEqual(int(lb[192, 383, 0]), 0)
        self.assertEqual(int(lb[192, 192, 0]), 200)

    def test_ref5_end_to_end_dry_run_batch2_cache_and_sharding(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vdir = root / "videos"
            vdir.mkdir()
            for i in range(4):
                _make_synthetic_mp4(vdir / f"clip_{i}.mp4", n_frames=28, color_offset=i + 1)

            out_dir = root / "out_ref5"
            rc = ref5.main([
                "--video-dir", str(vdir),
                "--out-dir", str(out_dir),
                "--cache-dir", str(root / "cache"),
                "--hf-cache-dir", str(root / "hf"),
                "--batch-size", "2",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            rep = json.loads((out_dir / "ref5_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["referee"], "ref5_vjepa21")
            self.assertEqual(rep["n_videos_decoded"], 4)
            self.assertEqual(rep["ref5"]["batch_size"], 2)
            self.assertEqual(len(rep["ref5"]["items"]), 4)
            self.assertTrue(all(not it["cached"] for it in rep["ref5"]["items"]))

            # Second run must skip video decode and hit SHA-256 cache
            rc2 = ref5.main([
                "--video-dir", str(vdir),
                "--out-dir", str(out_dir),
                "--cache-dir", str(root / "cache"),
                "--hf-cache-dir", str(root / "hf"),
                "--dry-run",
            ])
            self.assertEqual(rc2, 0)
            rep2 = json.loads((out_dir / "ref5_report.json").read_text(encoding="utf-8"))
            self.assertTrue(all(c["decode_skipped_cached"] for c in rep2["clips"]))
            self.assertTrue(all(it["cached"] for it in rep2["ref5"]["items"]))

            # Sharding splits 4 clips into 2 + 2
            s0 = ref5.discover_videos(vdir, None, limit=0, shard_idx=0, num_shards=2)
            s1 = ref5.discover_videos(vdir, None, limit=0, shard_idx=1, num_shards=2)
            self.assertEqual(len(s0), 2)
            self.assertEqual(len(s1), 2)
            self.assertEqual(set(s0) & set(s1), set())

    def test_ref5_centered_4_2s_window_clamping(self):
        # Short 2s clip @ 30 FPS (60 frames) -> clamps cleanly to [0, 59] with 64 frames
        s_short, e_short, idx_short = ref5.compute_ref5_window_indices(total_frames=60, fps=30.0, num_frames=64)
        self.assertEqual(s_short, 0)
        self.assertEqual(e_short, 59)
        self.assertEqual(len(idx_short), 64)
        self.assertEqual(min(idx_short), 0)
        self.assertEqual(max(idx_short), 59)

        # Normal 10s clip @ 30 FPS (300 frames) -> centered 4.2s window (126 frames: [87..212])
        s_norm, e_norm, idx_norm = ref5.compute_ref5_window_indices(total_frames=300, fps=30.0, num_frames=64)
        self.assertEqual(len(idx_norm), 64)
        self.assertEqual(e_norm - s_norm + 1, 126)
        self.assertAlmostEqual(0.5 * (s_norm + e_norm), 149.5, delta=1.0)
        self.assertEqual(idx_norm[0], s_norm)
        self.assertEqual(idx_norm[-1], e_norm)

        # Long 60s clip @ 30 FPS (1800 frames) -> centered 4.2s window around frame 900
        s_long, e_long, idx_long = ref5.compute_ref5_window_indices(total_frames=1800, fps=30.0, num_frames=64)
        self.assertEqual(len(idx_long), 64)
        self.assertEqual(e_long - s_long + 1, 126)
        self.assertAlmostEqual(0.5 * (s_long + e_long), 899.5, delta=1.0)
        self.assertGreater(s_long, 800)
        self.assertLess(e_long, 1000)

        # Verify decode_ref5_clip on a synthetic 6s MP4 produces exact centered 4.2s window
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            mp4 = root / "six_sec.mp4"
            _make_synthetic_mp4(mp4, n_frames=180, fps=30)
            res = ref5.decode_ref5_clip(mp4, cache_dir=root / "cache", num_frames=64, size=384)
            self.assertEqual(res["ref5_shape"], [64, 384, 384, 3])
            self.assertGreater(res["window_start_frame"], 0)
            self.assertLess(res["window_end_frame"], 179)
            self.assertEqual(res["window_end_frame"] - res["window_start_frame"] + 1, 126)


class TestRef6QwenVL(unittest.TestCase):
    def test_defaults_and_fla_check(self):
        args = ref6.parse_args(["--out-dir", "/tmp/out"])
        self.assertEqual(args.keyframes, 10)
        self.assertEqual(args.max_edge, 448)
        self.assertEqual(args.micro_burst, 4)
        self.assertEqual(args.max_memory, "0:13GiB,1:14.2GiB")
        self.assertEqual(args.cascade_skip_neg_thresh, 0.0)
        fla_info = ref6.check_fla_available()
        self.assertIn("fla", fla_info)
        self.assertIn("causal_conv1d", fla_info)
        self.assertIsInstance(fla_info["fla"], bool)

    def test_is_prequantized_4bit_config_detection(self):
        with tempfile.TemporaryDirectory() as td:
            mdir = Path(td) / "custom_model"
            mdir.mkdir()
            (mdir / "config.json").write_text(
                json.dumps({"quantization_config": {"load_in_4bit": True}}),
                encoding="utf-8",
            )
            self.assertTrue(ref6.is_prequantized_4bit(str(mdir)))

    def test_select_peak_motion_indices_stratified_and_sorted(self):
        scores = [0.1] * 100
        scores[12] = 9.0
        scores[87] = 8.5
        picks = ref6.select_peak_motion_indices(scores, n_keyframes=10, micro_burst=4)
        self.assertEqual(len(picks), 10)
        self.assertEqual(picks, sorted(set(picks)))
        self.assertIn(12, picks)
        self.assertIn(87, picks)

    def test_parse_strict_verdict_json_cases(self):
        fenced = (
            "```json\n"
            '{"is_jump_rope": true, "rope_visible": true, "primary_trick": "CRISS_CROSS", '
            '"tricks_seen": ["REGULAR", "CRISS_CROSS"], "confidence": 0.94, "reason": "clear cross"}\n'
            "```"
        )
        verdict, err = ref6.parse_strict_verdict_json(fenced)
        self.assertIsNone(err)
        self.assertIsNotNone(verdict)
        self.assertEqual(verdict["primary_trick"], "CRISS_CROSS")

        multi = 'Note {foo: bar} -> {"is_jump_rope": true, "rope_visible": true, "primary_trick": "DOUBLE_UNDER", "confidence": 0.94} trailing {x}'
        v_multi, err_multi = ref6.parse_strict_verdict_json(multi)
        self.assertIsNone(err_multi)
        self.assertEqual(v_multi["primary_trick"], "DOUBLE_UNDER")

        bad_trick = '{"is_jump_rope": true, "rope_visible": true, "primary_trick": "BACKFLIP", "confidence": 0.5}'
        v_bad, err_bad = ref6.parse_strict_verdict_json(bad_trick)
        self.assertIsNone(v_bad)
        self.assertIn("invalid_trick", err_bad)

        nan_conf = '{"is_jump_rope": true, "rope_visible": true, "primary_trick": "REGULAR", "confidence": NaN}'
        v_nan, err_nan = ref6.parse_strict_verdict_json(nan_conf)
        self.assertIsNone(v_nan)
        self.assertEqual(err_nan, "non_finite_confidence")

    def test_parse_max_memory_clamps_to_gpu_count(self):
        self.assertEqual(ref6.parse_max_memory("0:13GiB,1:14.2GiB", n_gpus=1), {0: "13GiB"})
        self.assertEqual(
            ref6.parse_max_memory("0:13GiB,1:14.2GiB", n_gpus=2),
            {0: "13GiB", 1: "14.2GiB"},
        )

    def test_ref6_dry_run_cascade_skip_cache_and_faithful_failure(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vdir = root / "videos"
            vdir.mkdir()
            _make_synthetic_mp4(vdir / "neg_box.mp4", n_frames=24, color_offset=1)
            _make_synthetic_mp4(vdir / "pos_jump.mp4", n_frames=24, color_offset=2)

            hints_path = root / "hints.json"
            hints_path.write_text(
                json.dumps({
                    "neg_box.mp4": {"is_jump_rope": False, "confidence": 0.96},
                    "pos_jump.mp4": {"is_jump_rope": True, "confidence": 0.85},
                }),
                encoding="utf-8",
            )

            out_dir = root / "out_ref6"
            rc = ref6.main([
                "--video-dir", str(vdir),
                "--out-dir", str(out_dir),
                "--cache-dir", str(root / "cache"),
                "--hf-cache-dir", str(root / "hf"),
                "--stage1-hints", str(hints_path),
                "--cascade-skip-neg-thresh", "0.90",
                "--dry-run",
            ])
            self.assertEqual(rc, 0)
            rep = json.loads((out_dir / "ref6_report.json").read_text(encoding="utf-8"))
            self.assertEqual(rep["ref6"]["json_valid"], "2/2")
            self.assertEqual(rep["ref6"]["cascade_skipped"], 1)

            # Second run must skip decode and hit SHA-256 cache
            rc2 = ref6.main([
                "--video-dir", str(vdir),
                "--out-dir", str(out_dir),
                "--cache-dir", str(root / "cache"),
                "--hf-cache-dir", str(root / "hf"),
                "--dry-run",
            ])
            self.assertEqual(rc2, 0)
            rep2 = json.loads((out_dir / "ref6_report.json").read_text(encoding="utf-8"))
            self.assertTrue(all(c["decode_skipped_cached"] for c in rep2["clips"]))
            self.assertTrue(all(it["cached"] for it in rep2["ref6"]["items"]))

            # Faithful failure: 0/N valid JSON must return exit code 1
            out_fail = root / "out_fail"
            with mock.patch.object(ref6, "parse_strict_verdict_json", return_value=(None, "forced_fail")):
                rc_fail = ref6.main([
                    "--video-dir", str(vdir),
                    "--out-dir", str(out_fail),
                    "--cache-dir", str(root / "cache_fail"),
                    "--hf-cache-dir", str(root / "hf"),
                    "--dry-run",
                ])
            self.assertEqual(rc_fail, 1)


class TestVarRunnerRef5Ref6Wiring(unittest.TestCase):
    def test_runner_cli_and_kaggle_wrappers_for_ref5_and_ref6(self):
        args_r5 = runner.parse_args([
            "--stage", "dispatch-kaggle",
            "--kaggle-action", "push-ref5",
            "--kaggle-target", "ref5",
            "--num-shards", "2",
        ])
        self.assertEqual(runner.DEFAULT_MP4_DATASET, "iganramdani/jumpvex-muse-ig-reels")
        self.assertEqual(args_r5.mp4_dataset, "iganramdani/jumpvex-muse-ig-reels")
        self.assertEqual(args_r5.ref5_dataset, "iganramdani/jumpvex-ref5-vjepa21-v1")
        self.assertEqual(args_r5.ref5_batch_size, 1)
        w5 = runner._build_kaggle_wrapper_script("ref5", args_r5, 0, 2)
        self.assertIn("'--stage', 'ref5'", w5)
        self.assertIn("/kaggle/input/jumpvex-ref5-vjepa21-v1", w5)
        self.assertNotIn("bitsandbytes", w5)
        self.assertNotIn("mediapipe", w5)
        jobs5 = runner._kernel_titles_and_slugs("Jumpvex VAR", "ref5", 2)
        self.assertEqual(jobs5[0][2], "Jumpvex VAR REF5 S0")

        args_r6 = runner.parse_args([
            "--stage", "dispatch-kaggle",
            "--kaggle-action", "push-ref6",
            "--kaggle-target", "ref6",
            "--num-shards", "2",
        ])
        self.assertEqual(args_r6.ref6_dataset, "iganramdani/jumpvex-ref6-qwen38-27b-4bit-v1")
        self.assertEqual(args_r6.ref6_max_memory, "0:13GiB,1:14.2GiB")
        self.assertEqual(args_r6.ref6_keyframes, 10)
        self.assertEqual(args_r6.ref6_max_edge, 448)
        w6 = runner._build_kaggle_wrapper_script("ref6", args_r6, 1, 2)
        self.assertIn("'--stage', 'ref6'", w6)
        self.assertIn("/kaggle/input/jumpvex-ref6-qwen38-27b-4bit-v1", w6)
        self.assertIn("0:13GiB,1:14.2GiB", w6)
        self.assertIn("bitsandbytes", w6)
        jobs6 = runner._kernel_titles_and_slugs("Jumpvex VAR", "ref6", 2)
        self.assertEqual(jobs6[1][2], "Jumpvex VAR REF6 S1")

    def test_runner_stage_ref5_and_ref6_dry_run_dispatch(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vdir = root / "mp4"
            vdir.mkdir()
            _make_synthetic_mp4(vdir / "sample.mp4", n_frames=20)

            out5 = root / "out5"
            rc5 = runner.main([
                "--stage", "ref5",
                "--mp4-root", str(vdir),
                "--out-dir", str(out5),
                "--dry-run",
            ])
            self.assertEqual(rc5, 0)
            self.assertTrue((out5 / "ref5_report.json").exists())

            out6 = root / "out6"
            rc6 = runner.main([
                "--stage", "ref6",
                "--mp4-root", str(vdir),
                "--out-dir", str(out6),
                "--dry-run",
            ])
            self.assertEqual(rc6, 0)
            self.assertTrue((out6 / "ref6_report.json").exists())


if __name__ == "__main__":
    unittest.main()
