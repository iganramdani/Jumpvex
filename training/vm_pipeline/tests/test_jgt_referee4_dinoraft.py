#!/usr/bin/env python3
"""Unit and chaos tests for JGT-v13 Stage 5 Referee 4 (DINOv2-Small + RAFT-Small)."""

from __future__ import annotations

import pathlib
import sys
import unittest

import numpy as np
import torch

PIPE_DIR = pathlib.Path(__file__).resolve().parents[1]
if str(PIPE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPE_DIR))

import jgt_referee4_dinoraft as ref4


class TestJgtReferee4DinoRaft(unittest.TestCase):
    def test_raft_physics_stats_shape_and_finiteness(self) -> None:
        rng = np.random.default_rng(42)
        raft = np.abs(rng.normal(0.5, 0.2, size=(120, 4))).astype(np.float32)
        stats = ref4.extract_raft_physics_stats(raft)
        self.assertEqual(stats.shape, (ref4.RAFT_STATS_DIM,))
        self.assertTrue(np.all(np.isfinite(stats)))

    def test_chaos_nan_inf_and_empty_inputs(self) -> None:
        bad_raft = np.array([[np.nan, np.inf, -np.inf, 0.0]], dtype=np.float32)
        stats_bad = ref4.extract_raft_physics_stats(bad_raft)
        self.assertEqual(stats_bad.shape, (ref4.RAFT_STATS_DIM,))
        self.assertTrue(np.all(np.isfinite(stats_bad)))

        empty_stats = ref4.extract_raft_physics_stats(np.zeros((0, 4), dtype=np.float32))
        self.assertEqual(empty_stats.shape, (ref4.RAFT_STATS_DIM,))
        self.assertTrue(np.all(empty_stats == 0.0))

        seq, length = ref4.sanitize_sequence(
            np.full((500, ref4.DINO_DIM), np.nan, dtype=np.float32),
            ref4.DINO_DIM,
            max_len=64,
        )
        self.assertEqual(seq.shape, (64, ref4.DINO_DIM))
        self.assertEqual(length, 64)
        self.assertTrue(np.all(np.isfinite(seq)))

    def test_fusion_net_forward_and_backward(self) -> None:
        torch.manual_seed(7)
        rng = np.random.default_rng(7)
        dino_seqs = [rng.normal(size=(15, ref4.DINO_DIM)).astype(np.float32), rng.normal(size=(40, ref4.DINO_DIM)).astype(np.float32)]
        raft_seqs = [rng.normal(size=(30, ref4.RAFT_CHANNELS)).astype(np.float32), rng.normal(size=(90, ref4.RAFT_CHANNELS)).astype(np.float32)]
        stats = np.stack([ref4.extract_raft_physics_stats(r) for r in raft_seqs], axis=0)

        d_t, d_m = ref4.pad_batch_sequences(dino_seqs, ref4.DINO_DIM, max_len=64)
        r_t, r_m = ref4.pad_batch_sequences(raft_seqs, ref4.RAFT_CHANNELS, max_len=128)
        s_t = torch.from_numpy(stats)

        model = ref4.DinoRaftFusionNet()
        out = model(d_t, d_m, r_t, r_m, s_t)
        self.assertEqual(out["fused_logit"].shape, (2,))
        self.assertEqual(out["dino_logit"].shape, (2,))
        self.assertEqual(out["raft_logit"].shape, (2,))
        loss = out["fused_logit"].sum() + out["dino_logit"].sum() + out["raft_logit"].sum()
        loss.backward()
        for p in model.parameters():
            if p.grad is not None:
                self.assertTrue(torch.all(torch.isfinite(p.grad)))

    def test_roc_auc_and_temperature_calibration(self) -> None:
        y = np.array([0, 0, 0, 1, 1, 1], dtype=np.int64)
        z = np.array([-3.0, -2.0, -1.0, 1.0, 2.0, 3.0], dtype=np.float32)
        self.assertAlmostEqual(ref4.compute_roc_auc(y, z), 1.0, places=6)
        t = ref4.calibrate_temperature(z, y)
        self.assertGreaterEqual(t, 0.5)
        self.assertLessEqual(t, 3.0)

    def test_decode_sampled_frames_timestamp_accumulator_fps_rates(self) -> None:
        from unittest import mock
        import cv2
        import extract_jgt_sym108_raft_dino as sym_ex

        class _FakeCap:
            def __init__(self, fps: float, dur_s: float = 10.0) -> None:
                self.fps = fps
                self.total = int(round(fps * dur_s))
                self.idx = -1
                self.grab_calls = 0
                self.retrieve_calls = 0
                self._frame = np.zeros((64, 64, 3), dtype=np.uint8)
                self._frame[:, :, 0] = 10   # B
                self._frame[:, :, 1] = 20   # G
                self._frame[:, :, 2] = 200  # R

            def isOpened(self) -> bool:
                return True

            def get(self, prop: int) -> float:
                if prop == cv2.CAP_PROP_FPS:
                    return self.fps
                return 0.0

            def grab(self) -> bool:
                self.idx += 1
                self.grab_calls += 1
                return self.idx < self.total

            def retrieve(self) -> tuple[bool, np.ndarray]:
                self.retrieve_calls += 1
                return True, self._frame

            def release(self) -> None:
                pass

        for src_fps in (24.0, 25.0, 30.0, 50.0, 60.0):
            fake = _FakeCap(fps=src_fps, dur_s=10.0)
            with mock.patch.object(cv2, "VideoCapture", return_value=fake):
                r_frames, r_times, d_frames = sym_ex.decode_sampled_frames(
                    pathlib.Path("dummy.mp4"),
                    raft_fps=15.0,
                    raft_size=256,
                    dino_fps=5.0,
                    dino_size=224,
                )
            # 10s @ 15 FPS -> ~150 RAFT frames, 5 FPS -> ~50 DINO frames (exact 150/50 on 30/50/60/25/24)
            self.assertAlmostEqual(len(r_frames) / 10.0, 15.0, delta=0.5, msg=f"src_fps={src_fps}")
            self.assertAlmostEqual(len(d_frames) / 10.0, 5.0, delta=0.3, msg=f"src_fps={src_fps}")
            self.assertEqual(len(r_frames), len(r_times))
            self.assertEqual(r_frames[0].shape, (256, 256, 3))
            self.assertEqual(d_frames[0].shape, (224, 224, 3))
            # Verify BGR->RGB conversion preserved R=200 at channel 0
            self.assertEqual(int(r_frames[0][0, 0, 0]), 200)
            self.assertEqual(int(r_frames[0][0, 0, 2]), 10)
            # Verify grab/retrieve skipped unneeded frames (retrieve_calls < total)
            self.assertLess(fake.retrieve_calls, fake.total)

    def test_long_clip_sliding_window_preserves_15fps_and_combines_logits(self) -> None:
        import math
        import types
        import jgt_var_runner as runner

        # 76.8s clip -> 1152 RAFT frames (15 FPS) & 384 DINO frames (5 FPS) -> 2 overlapping 51.2s windows
        n_raft = 1152
        n_dino = 384
        raft_arr = np.zeros((n_raft, ref4.RAFT_CHANNELS), dtype=np.float32)
        raft_arr[:768, 0] = 1.0
        raft_arr[768:, 0] = 5.0
        dino_arr = np.zeros((n_dino, ref4.DINO_DIM), dtype=np.float32)
        dino_arr[256:, 0] = 3.0

        fake_sym = types.SimpleNamespace(
            extract_raft_4ch=lambda *a, **kw: raft_arr,
            extract_dinov2_fp16=lambda *a, **kw: dino_arr.astype(np.float16),
        )

        seen_window_lens: list[tuple[int, int]] = []

        class _FakeModel:
            def __call__(self, dino_t, dino_m, raft_t, raft_m, stat_t):
                seen_window_lens.append((int(dino_t.shape[1]), int(raft_t.shape[1])))
                # First window has mean dino[:,0]==0 -> logit 0.0; second window has higher dino -> logit 2.0
                z = 2.0 if float(dino_t.mean().item()) > 0.001 else 0.0
                return {"fused_logit": torch.tensor([z], dtype=torch.float32)}

        ckpts = [
            {
                "model": _FakeModel(),
                "temperature": 1.0,
                "raft_mu": np.zeros(ref4.RAFT_CHANNELS, dtype=np.float32),
                "raft_sd": np.ones(ref4.RAFT_CHANNELS, dtype=np.float32),
                "stat_mu": np.zeros(ref4.RAFT_STATS_DIM, dtype=np.float32),
                "stat_sd": np.ones(ref4.RAFT_STATS_DIM, dtype=np.float32),
            }
        ]
        prefetched = {
            "raft_frames": [np.zeros((4, 4, 3), dtype=np.uint8)],
            "raft_times": np.zeros((1,), dtype=np.float32),
            "dino_frames": [np.zeros((4, 4, 3), dtype=np.uint8)],
            "pose_ts": None,
            "pose_boxes": None,
        }
        prob, _ = runner.score_ref4_from_prefetched(
            prefetched,
            raft_model=None,
            dino_model=None,
            ref4_ckpts=ckpts,
            device=torch.device("cpu"),
            sym_ex=fake_sym,
            r4_mod=ref4,
        )
        # Exactly 2 overlapping 51.2s windows at native 768 RAFT / 256 DINO frames (no subsampling!)
        self.assertEqual(seen_window_lens, [(256, 768), (256, 768)])
        expected_logit = 0.7 * 2.0 + 0.3 * 1.0
        expected_prob = 1.0 / (1.0 + math.exp(-expected_logit))
        self.assertIsNotNone(prob)
        self.assertAlmostEqual(float(prob), expected_prob, places=6)

    def test_bounded_prefetch_limits_in_flight_futures_to_at_most_3(self) -> None:
        import concurrent.futures
        import threading
        import time
        import jgt_var_runner as runner

        lock = threading.Lock()
        active_submitted = 0
        max_in_flight = 0

        class _TrackingPool(concurrent.futures.ThreadPoolExecutor):
            def submit(self, fn, *args, **kwargs):
                nonlocal active_submitted, max_in_flight
                with lock:
                    active_submitted += 1
                    max_in_flight = max(max_in_flight, active_submitted)
                return super().submit(fn, *args, **kwargs)

        def _work(x: int) -> int:
            time.sleep(0.005)
            return x * 10

        items = list(range(12))
        seen: list[tuple[int, int]] = []
        with _TrackingPool(max_workers=2) as pool:
            for item, res, _ in runner._iter_bounded_prefetch(pool, _work, items, max_in_flight=3):
                with lock:
                    active_submitted -= 1
                seen.append((item, res))

        self.assertEqual(seen, [(i, i * 10) for i in items])
        self.assertLessEqual(max_in_flight, 3)

    def test_runner_defaults_and_stage2_gpu_wrapper_cleanup(self) -> None:
        import jgt_var_runner as runner

        args_cpu = runner.parse_args(["--stage", "cpu"])
        self.assertEqual(args_cpu.max_dur_s, 0.0)
        self.assertEqual(args_cpu.mp_max_side, 1280)

        w_cpu = runner._build_kaggle_wrapper_script("cpu", args_cpu, shard_idx=0, num_shards=1)
        w_gpu = runner._build_kaggle_wrapper_script("gpu", args_cpu, shard_idx=0, num_shards=1)
        self.assertIn("onnxruntime", w_cpu)
        self.assertIn("mediapipe", w_cpu)
        self.assertNotIn("onnxruntime", w_gpu)
        self.assertNotIn("mediapipe", w_gpu)

    def test_stage1_worker_fault_isolation_and_streaming_zip_cleanup(self) -> None:
        import json
        import tempfile
        import zipfile
        from unittest import mock
        import onnxruntime as ort
        import jgt_referee1_pose as r1_mod
        import jgt_var_runner as runner

        # 1. Verify _stage1_cpu_worker catches exceptions and returns status=error
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            bad_job = {
                "idx": 2,
                "clip": {"bucket": "pos", "batch": "b1", "stem": "corrupt_clip", "rel_path": "pos/corrupt_clip.mp4", "path": str(tmp / "missing.mp4")},
                "clip_tmp": str(tmp / "clip_0002"),
                "mp_model": str(tmp / "pose.task"),
                "max_dur_s": 0.0,
                "mp_max_side": 1280,
                "s1_workers": 1,
                "vm_dir": str(PIPE_DIR),
            }
            with mock.patch.object(runner, "extract_pose_tsv_fast", side_effect=RuntimeError("corrupt_mp4_header")):
                err_rec = runner._stage1_cpu_worker(bad_job)
            self.assertEqual(err_rec["status"], "error")
            self.assertEqual(err_rec["idx"], 2)
            self.assertIn("corrupt_mp4_header", err_rec["error"])

        # 2. Verify _execute_stage1 isolates failing clip, streams poses+wavs+sorted manifest, and cleans temp
        with tempfile.TemporaryDirectory() as td:
            tmp = pathlib.Path(td)
            pose_model = tmp / "pose.task"
            pose_model.write_bytes(b"fake")
            out_dir = tmp / "out"
            zip_path = out_dir / "stage1_shard0.zip"
            mf_path = out_dir / "stage1_manifest_shard0.jsonl"
            work_tmp = tmp / "work"
            work_tmp.mkdir()

            clips = [
                {"bucket": "pos", "batch": "b1", "stem": "clip_a", "rel_path": "pos/clip_a.mp4", "path": str(tmp / "clip_a.mp4")},
                {"bucket": "neg", "batch": "b1", "stem": "clip_bad", "rel_path": "neg/clip_bad.mp4", "path": str(tmp / "clip_bad.mp4")},
                {"bucket": "neg", "batch": "b1", "stem": "clip_c", "rel_path": "neg/clip_c.mp4", "path": str(tmp / "clip_c.mp4")},
            ]

            def _fake_worker(job: dict) -> dict:
                stem = job["clip"]["stem"]
                cdir = pathlib.Path(job["clip_tmp"])
                cdir.mkdir(parents=True, exist_ok=True)
                if stem == "clip_bad":
                    return {
                        "status": "error",
                        "idx": job["idx"],
                        "clip": job["clip"],
                        "clip_tmp": str(cdir),
                        "error": "RuntimeError('corrupt')",
                    }
                tsv_p = cdir / f"{stem}.tsv"
                wav_p = cdir / f"{stem}.wav"
                f37_p = cdir / f"{stem}_37ch.npy"
                crops_p = cdir / f"{stem}_r2_crops.npy"
                specs_p = cdir / f"{stem}_r3_specs.npy"
                tsv_p.write_text("# tsv\n0\tNOSE:10,20,0.9,0\n", encoding="utf-8")
                wav_p.write_bytes(b"RIFF" + b"\x00" * 120)
                np.save(f37_p, np.zeros((30, 37), dtype=np.float32))
                np.save(crops_p, np.zeros((4, 96, 96, 3), dtype=np.uint8))
                np.save(specs_p, np.zeros((4, 2, 64, 64), dtype=np.float32))
                return {
                    "status": "ok",
                    "idx": job["idx"],
                    "clip": job["clip"],
                    "clip_tmp": str(cdir),
                    "tsv_path": str(tsv_p),
                    "wav_path": str(wav_p),
                    "feats_37_path": str(f37_p),
                    "crops_path": str(crops_p),
                    "specs_path": str(specs_p),
                    "eff_w": 720,
                    "eff_h": 1280,
                    "valid_frames": 30,
                    "valid_ratio": 1.0,
                    "dur_s": 5.0,
                    "scale_conf": 0.9,
                    "audio_conf": 0.8,
                    "t_pose_s": 0.1,
                    "t_wav_s": 0.05,
                    "t_r1_feat_s": 0.01,
                    "t_r2_crop_s": 0.01,
                    "t_r3_feat_s": 0.01,
                }

            captured_threads: list[int] = []

            class _FakeInp:
                name = "input"

            class _FakeOrtSess:
                def __init__(self, path: str, opts: object, providers: object = None) -> None:
                    captured_threads.append(int(getattr(opts, "intra_op_num_threads", -1)))

                def get_inputs(self) -> list[_FakeInp]:
                    return [_FakeInp()]

                def run(self, _out: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
                    x = next(iter(feed.values()))
                    return [np.full((x.shape[0], 1), 0.75, dtype=np.float32)]

            args = runner.parse_args(["--stage", "cpu", "--s1-workers", "1", "--pose-model", str(pose_model)])
            weights = {
                "jgt_v13_full1656_checkpoints.pt": tmp / "r1.pt",
                "jgt_referee2_wrist_handle_v3_fp32.onnx": tmp / "r2.onnx",
                "jgt_referee3_audio_whip_fp32.onnx": tmp / "r3.onnx",
            }
            failed_out: list[dict] = []
            with (
                mock.patch.object(r1_mod, "load_ref1_ensemble", return_value=["fake_ens"]),
                mock.patch.object(r1_mod, "predict_ref1_ensemble", return_value={"pose_prob": 0.91, "pred_count": 12.0}),
                mock.patch.object(ort, "InferenceSession", side_effect=_FakeOrtSess),
                mock.patch.object(runner, "_stage1_cpu_worker", side_effect=_fake_worker),
            ):
                recs, _, _ = runner._execute_stage1(
                    clips,
                    weights,
                    work_tmp,
                    PIPE_DIR,
                    torch.device("cpu"),
                    args,
                    stream_zip_path=zip_path,
                    manifest_jsonl_path=mf_path,
                    cleanup_clip_tmp=True,
                    failed_out=failed_out,
                )

            self.assertEqual([r["clip"]["stem"] for r in recs], ["clip_a", "clip_c"])
            self.assertEqual(len(failed_out), 1)
            self.assertEqual(failed_out[0]["stem"], "clip_bad")
            # ORT intra_op_num_threads clamped to <= 2
            self.assertTrue(captured_threads and all(1 <= t <= 2 for t in captured_threads))
            # Streaming zip contains poses/*.tsv, wavs/*.wav, and sorted stage1_manifest.jsonl
            with zipfile.ZipFile(zip_path, "r") as zf:
                names = set(zf.namelist())
                self.assertIn("poses/clip_a.tsv", names)
                self.assertIn("wavs/clip_a.wav", names)
                self.assertIn("poses/clip_c.tsv", names)
                self.assertIn("wavs/clip_c.wav", names)
                self.assertNotIn("poses/clip_bad.tsv", names)
                self.assertIn("stage1_manifest.jsonl", names)
                mf_rows = [json.loads(line) for line in zf.read("stage1_manifest.jsonl").decode("utf-8").splitlines() if line.strip()]
                self.assertEqual([row["stem"] for row in mf_rows], ["clip_a", "clip_c"])
                self.assertTrue(all(row["has_wav"] for row in mf_rows))
            # Incremental manifest jsonl on disk matches
            disk_rows = [json.loads(line) for line in mf_path.read_text(encoding="utf-8").splitlines() if line.strip()]
            self.assertEqual(len(disk_rows), 2)
            # Temporary clip_tmp dirs and .npy files cleaned up in --stage cpu mode
            self.assertFalse((work_tmp / "clip_0001").exists())
            self.assertFalse((work_tmp / "clip_0002").exists())
            self.assertFalse((work_tmp / "clip_0003").exists())

    def test_suppress_native_stderr_restores_fd2_on_normal_and_exception_exit(self) -> None:
        import os
        import jgt_var_runner as runner

        r_fd, w_fd = os.pipe()
        orig_fd2 = os.dup(2)
        try:
            os.dup2(w_fd, 2)
            os.write(2, b"BEFORE|")
            with runner._suppress_native_stderr():
                os.write(2, b"SUPPRESSED_NORMAL|")
            os.write(2, b"AFTER_NORMAL|")

            with self.assertRaises(RuntimeError):
                with runner._suppress_native_stderr():
                    os.write(2, b"SUPPRESSED_ERR|")
                    raise RuntimeError("boom")
            os.write(2, b"AFTER_ERR|")
        finally:
            os.dup2(orig_fd2, 2)
            os.close(orig_fd2)
            os.close(w_fd)
            captured = os.read(r_fd, 4096)
            os.close(r_fd)

        self.assertEqual(captured, b"BEFORE|AFTER_NORMAL|AFTER_ERR|")


if __name__ == "__main__":
    unittest.main()
