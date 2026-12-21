#!/usr/bin/env python3
"""Unit tests for colab_harvest_extra_v2_hn.py and Ref2 truncated-stem matching."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

VM_DIR = Path(__file__).resolve().parent
if str(VM_DIR) not in sys.path:
    sys.path.insert(0, str(VM_DIR))

import colab_harvest_extra_v2_hn as hv2  # noqa: E402
import eval_dual_veto_parity as dv  # noqa: E402
import extract_poses as ep  # noqa: E402
import train_v20 as tv  # noqa: E402


class TestHarvestExtraV2HN(unittest.TestCase):
    def test_drive_path_guard_enforces_inside_jumpvex(self) -> None:
        root = Path("/content/drive/MyDrive/Jumpvex")
        ok = hv2.assert_inside_jumpvex_drive(root / "datasets" / "extra_train_v2_hn", allowed_root=root)
        self.assertTrue(str(ok).endswith("Jumpvex/datasets/extra_train_v2_hn"))

        for bad in (
            Path("/content/drive/MyDrive/Jumpvex_Extra_Out"),
            Path("/content/drive/MyDrive/Outside"),
            Path("/content/drive/MyDrive/Jumpvex/../Outside"),
            root,
        ):
            with self.assertRaises(ValueError):
                hv2.assert_inside_jumpvex_drive(bad, allowed_root=root)

    def test_excluded_jump_rope_path_filter(self) -> None:
        self.assertTrue(hv2.is_excluded_jump_rope_path(Path("workout/jump_rope/clip1.mp4")))
        self.assertTrue(hv2.is_excluded_jump_rope_path(Path("cardio/Skipping-Fast/a.mp4")))
        self.assertFalse(hv2.is_excluded_jump_rope_path(Path("workout/jumping_jacks/a.mp4")))
        self.assertFalse(hv2.is_excluded_jump_rope_path(Path("boxing/jab_cross_footwork.mp4")))
        self.assertFalse(hv2.is_excluded_jump_rope_path(Path("dance/shuffle_clip_01.mp4")))

    def test_pack_harvest_artifacts_jvf8_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "Jumpvex" / "datasets" / "extra_train_v2_hn"
            hv2.assert_inside_jumpvex_drive(out_dir, allowed_root=Path(td) / "Jumpvex")
            ts = np.arange(0, 60 * 33, 33, dtype=np.int64)
            feats = np.zeros((len(ts), ep.NUM_CHANNELS), dtype=np.float32)
            records = [
                {"name": "hn2_boxing_clip_1234567890", "ts": ts, "feats": feats, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 0}
            ]
            clips = [
                {
                    "stem": "hn2_boxing_clip_1234567890",
                    "tier": "tier_3c_pure_hard_neg",
                    "sample_weight": 0.85,
                    "source_dataset": "olympic_boxing_hn",
                    "yt_id": "",
                    "gt_jumps": 0,
                    "gt_count": 0.0,
                    "ss_known": True,
                    "n_frames": len(ts),
                    "dur_s": 1.95,
                }
            ]
            summary = hv2.pack_harvest_artifacts(out_dir, records, clips, {"olympic_boxing_hn": {"extracted": 1}})
            self.assertEqual(summary["total_clips"], 1)
            loaded = tv.load_features_v18(out_dir / "extra_train_v2_hn_jvf8_24ch.jvxbin")
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded[0]["name"], "hn2_boxing_clip_1234567890")
            self.assertEqual(loaded[0]["feats"].shape, (len(ts), ep.NUM_CHANNELS))
            with np.load(out_dir / "extra_train_v2_hn_targets.npz", allow_pickle=False) as z:
                self.assertIn("hn2_boxing_clip_1234567890__rate", z)
                self.assertEqual(z["hn2_boxing_clip_1234567890__rate"].shape, (len(ts),))

    def test_ref2_truncated_snapvideo_stem_matching(self) -> None:
        full_stem = "SnapVideo.app_AQMqPW4-gOXOSeO00b9LWCHzLJ04ESEcYDtxf9dxTeYtLjjB5d0VuwWd5eoA2IxPjCKYzWvsm0LatW_nKH5NYvNPHSs64WAEU76Gu7o"
        trunc_stem = "SnapVideo.app_AQMqPW4-gOXOSeO00b9LWCHzLJ04ESEcYD_64WAEU76Gu7o"
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "ref2.json"
            p.write_text(
                json.dumps(
                    {
                        "predictions": [
                            {
                                "stem": full_stem,
                                "filename": full_stem + ".mp4",
                                "handle_prob": 0.82665,
                                "scale_confidence": 1.0,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            rmap = dv._load_ref_predictions(p, "handle_prob", "scale_confidence")
            self.assertIn(trunc_stem, rmap)
            self.assertAlmostEqual(rmap[trunc_stem][0], 0.82665, places=5)



class TestKaggle5JobParallelHarvestV2(unittest.TestCase):
    def test_mece_5_shard_partitioning(self) -> None:
        import kaggle_harvest_extra_v2_hn_shard as sh
        items = list(range(37))
        seen = []
        for s in range(5):
            part = sh.select_shard_items(items, s, 5)
            seen.extend(part)
        self.assertEqual(sorted(seen), items)

    def test_kaggle_payload_slug_kebab_and_cpu_only(self) -> None:
        import re
        import termux_kaggle_harvest_v2_hn as tk
        for s in range(5):
            pl = tk.build_shard_payload("alice", s)
            self.assertFalse(pl["enableGpu"])
            self.assertFalse(pl["enableTpu"])
            self.assertEqual(len(pl["datasetDataSources"]), 3)
            self.assertEqual(pl["kernelDataSources"], ["alice/jumpvex-ref4-dinoraft-train"])
            self.assertIn("scipy", pl["text"])
            kebab = re.sub(r"[^a-z0-9]+", "-", pl["newTitle"].lower()).strip("-")
            self.assertEqual(pl["slug"], f"alice/{kebab}")
        mp = tk.build_merge_payload("alice")
        self.assertFalse(mp["enableGpu"])
        self.assertEqual(len(mp["kernelDataSources"]), 5)
        mkebab = re.sub(r"[^a-z0-9]+", "-", mp["newTitle"].lower()).strip("-")
        self.assertEqual(mp["slug"], f"alice/{mkebab}")

    def test_merge_5_shards_roundtrip_and_dedup(self) -> None:
        import kaggle_harvest_extra_v2_hn_merge as mg
        with tempfile.TemporaryDirectory() as td:
            in_root = Path(td) / "in"
            out_dir = Path(td) / "out"
            ts = np.arange(0, 60 * 33, 33, dtype=np.int64)
            feats = np.zeros((len(ts), ep.NUM_CHANNELS), dtype=np.float32)
            for s in range(5):
                sdir = in_root / f"jumpvex-hn2-cpu-s{s}"
                sdir.mkdir(parents=True, exist_ok=True)
                stem = f"hn2_boxing_clip_{s}"
                ep.write_features_v18_jvxbin(
                    sdir / f"shard_{s}_jvf8_24ch.jvxbin",
                    [{"name": stem, "ts": ts, "feats": feats, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 0}],
                )
                (sdir / f"shard_{s}_manifest.json").write_text(
                    json.dumps({"clips": [{
                        "stem": stem,
                        "source_dataset": "olympic_boxing_hn",
                        "dur_s": 2.0,
                        "ref1_pose_prob": 0.12,
                        "ref2_handle_prob": 0.06,
                        "ref4_dinoraft_prob": 0.04,
                        "var_verdict": "GOLD_HARD_NEGATIVE",
                    }]}),
                    encoding="utf-8",
                )
            # Add 1 shard with missing Ref2 to verify fail-closed blocking
            bad_dir = in_root / "jumpvex-hn2-cpu-s5"
            bad_dir.mkdir(parents=True, exist_ok=True)
            ep.write_features_v18_jvxbin(
                bad_dir / "shard_5_jvf8_24ch.jvxbin",
                [{"name": "hn2_missing_ref2", "ts": ts, "feats": feats, "gt_jumps": 0, "is_ijrc": 0, "has_3d": 0}],
            )
            (bad_dir / "shard_5_manifest.json").write_text(
                json.dumps({"clips": [{"stem": "hn2_missing_ref2", "ref1_pose_prob": 0.1, "ref2_handle_prob": None, "ref4_dinoraft_prob": 0.05}]}),
                encoding="utf-8",
            )
            summary = mg.merge_shard_directories(in_root, out_dir)
            self.assertEqual(summary["total_clips"], 5)
            self.assertEqual(summary["skipped_missing_referee"], 1)
            loaded = tv.load_features_v18(out_dir / "extra_train_v2_hn_jvf8_24ch.jvxbin")
            self.assertEqual(len(loaded), 5)

    def test_ai_global_var_quarantine_gate_and_onnx_sessions(self) -> None:
        import kaggle_harvest_extra_v2_hn_shard as sh
        # Strong Eyes suspect -> quarantined
        q, reason = sh.should_quarantine_hard_neg(0.62, 0.85, 0.10, 0.50)
        self.assertTrue(q)
        self.assertIn("REF2_EYES", reason)
        # Joint Eyes+Ears suspect -> quarantined
        q, reason = sh.should_quarantine_hard_neg(0.45, 0.80, 0.55, 0.40)
        self.assertTrue(q)
        self.assertIn("REF2_REF3_JOINT", reason)
        # Clean boxing/dance clip -> passes VAR
        q, _ = sh.should_quarantine_hard_neg(0.12, 0.90, 0.08, 0.70)
        self.assertFalse(q)
        # Verify real repo ONNX Ref2 & Ref3 models load and run cleanly
        s2, s3 = sh._get_worker_onnx_sessions(sh.DEFAULT_REF2_ONNX, sh.DEFAULT_REF3_ONNX)
        self.assertIsNotNone(s2)
        self.assertIsNotNone(s3)
        out2 = s2.run(None, {s2.get_inputs()[0].name: np.zeros((2, 3, 96, 96), dtype=np.float32)})[0]
        out3 = s3.run(None, {s3.get_inputs()[0].name: np.zeros((2, 2, 64, 64), dtype=np.float32)})[0]
        self.assertEqual(out2.shape, (2, 1))
        self.assertEqual(out3.shape, (2, 1))

    def test_discover_mounted_tasks_nested_kaggle_datasets_path(self) -> None:
        import kaggle_harvest_extra_v2_hn_shard as sh
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            for rel in (
                "datasets/hasyimabdillah/workoutfitness-video/jumping_jacks/a.mp4",
                "datasets/hasyimabdillah/workoutfitness-video/jump_rope/skip.mp4",
                "datasets/ziya07/multimodal-dance-motion-analysis-dataset/d1.mp4",
                "datasets/piotrstefaskiue/olympic-boxing-punch-classification-video-dataset/b1.mp4",
            ):
                fp = root / rel
                fp.parent.mkdir(parents=True, exist_ok=True)
                fp.write_bytes(b"fake")
            tasks = sh.discover_mounted_tasks(root, max_per_dataset=300)
            tags = [t[0] for t in tasks]
            self.assertEqual(sorted(tags), ["dance_footwork_hn", "olympic_boxing_hn", "workoutfitness_hn"])

    def test_run_ai_global_var_on_mp4_end_to_end(self) -> None:
        import cv2
        import wave
        import kaggle_harvest_extra_v2_hn_shard as sh
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            mp4_p = td_p / "synth_box.mp4"
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            vw = cv2.VideoWriter(str(mp4_p), fourcc, 30.0, (160, 160))
            for i in range(60):
                frame = np.full((160, 160, 3), (i * 3) % 255, dtype=np.uint8)
                vw.write(frame)
            vw.release()

            # Write matching 17-landmark TSV and 16 kHz WAV
            tsv_lines = ["# synth tsv\n"]
            for i in range(60):
                ts_ms = int(round(i * 1000.0 / 30.0))
                toks = [str(ts_ms)]
                coords = {
                    "LEFT_SHOULDER": (0.42, 0.30), "RIGHT_SHOULDER": (0.58, 0.30),
                    "LEFT_ELBOW": (0.36, 0.45), "RIGHT_ELBOW": (0.64, 0.45),
                    "LEFT_WRIST": (0.32, 0.56), "RIGHT_WRIST": (0.68, 0.56),
                    "LEFT_HIP": (0.44, 0.62), "RIGHT_HIP": (0.56, 0.62),
                }
                for name, _ in hv2.LM_SPEC:
                    lx, ly = coords.get(name, (0.50, 0.50))
                    toks.append(f"{name}:{lx * 320.0:.2f},{ly * 240.0:.2f},0.950,0.00")
                tsv_lines.append("\t".join(toks) + "\n")
            (td_p / "synth_box.tsv").write_text("".join(tsv_lines), encoding="utf-8")

            sr = 16000
            t_arr = np.arange(sr * 2, dtype=np.float32) / sr
            sig = (np.sin(2.0 * np.pi * 440.0 * t_arr) * 8000.0).astype(np.int16)
            with wave.open(str(td_p / "synth_box.wav"), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(sr)
                wf.writeframes(sig.tobytes())

            res = sh.run_ai_global_var_on_mp4(mp4_p, td_p, sh.DEFAULT_REF2_ONNX, sh.DEFAULT_REF3_ONNX)
            self.assertGreater(res["ref2_valid_crops"], 0)
            self.assertIsNotNone(res["ref2_handle_prob"])
            self.assertTrue(0.0 <= res["ref2_handle_prob"] <= 1.0)
            self.assertIsNotNone(res["ref3_whip_prob"])
            self.assertTrue(0.0 <= res["ref3_whip_prob"] <= 1.0)


    def test_hard_negative_full_4ref_binary_gate(self) -> None:
        import jgt_v13_var_4referee_panel as var4
        import kaggle_harvest_extra_v2_hn_shard as sh

        clean_v23 = {
            "ref2_handle_prob": 0.08,
            "ref2_scale_conf": 0.90,
            "ref3_whip_prob": 0.05,
            "ref3_audio_conf": 0.70,
        }
        # 1. Clean 4-Referee consensus -> GOLD_HARD_NEGATIVE passes
        dec_ok = var4.evaluate_clip_4ref(
            pose_prob=0.10, handle_prob=0.08, scale_confidence=0.90,
            whip_prob=0.05, audio_confidence=0.70, dinoraft_prob=0.04,
        )
        ok, reason = sh.evaluate_hard_negative_binary_gate(dec_ok, clean_v23, dinoraft_prob=0.04)
        self.assertTrue(ok, reason)
        self.assertIn("GOLD_HARD_NEGATIVE_4REF_VERIFIED", reason)

        # 2. Missing Ref4 -> rejected (indivisible 4-Referee package)
        ok_miss, reason_miss = sh.evaluate_hard_negative_binary_gate(dec_ok, clean_v23, dinoraft_prob=None)
        self.assertFalse(ok_miss)
        self.assertEqual(reason_miss, "REF4_DINORAFT_MISSING")

        # 3. Ref4 suspects real rope -> quarantined even if Ref2/Ref3 look quiet
        ok_r4, reason_r4 = sh.evaluate_hard_negative_binary_gate(dec_ok, clean_v23, dinoraft_prob=0.72)
        self.assertFalse(ok_r4)
        self.assertIn("REF4_DINORAFT_ROPE_SUSPECT", reason_r4)

        # 4. Ambiguous 4-Referee QUARANTINE verdict -> rejected (0% Silver)
        dec_amb = var4.evaluate_clip_4ref(
            pose_prob=0.60, handle_prob=0.35, scale_confidence=0.80,
            whip_prob=0.40, audio_confidence=0.60, dinoraft_prob=0.45,
        )
        ok_amb, reason_amb = sh.evaluate_hard_negative_binary_gate(
            dec_amb,
            {"ref2_handle_prob": 0.35, "ref2_scale_conf": 0.80, "ref3_whip_prob": 0.40, "ref3_audio_conf": 0.60},
            dinoraft_prob=0.45,
        )
        self.assertFalse(ok_amb)
        self.assertIn("VAR_", reason_amb)

    def test_shard_scripts_helper_contract_ast(self) -> None:
        import ast
        for fname, alias in (
            ("kaggle_harvest_gold_pos_var_shard.py", "base_h"),
            ("kaggle_harvest_extra_v2_hn_shard.py", "hv2"),
            ("kaggle_merge_extra_train_master.py", "base_h"),
            ("gha_harvest_jumpscore_4ref_shard.py", "base_h"),
        ):
            src = (VM_DIR / fname).read_text(encoding="utf-8")
            tree = ast.parse(src)
            for node in ast.walk(tree):
                if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == alias:
                    self.assertTrue(
                        hasattr(hv2, node.attr),
                        f"{fname} references missing attribute {alias}.{node.attr} on colab_harvest_extra_v2_hn",
                    )

if __name__ == "__main__":
    unittest.main()
