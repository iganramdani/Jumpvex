#!/usr/bin/env python3
"""Unit tests and cross-module AST contract checks for GHA Multi-Source Positive 4-Referee VAR v2 Harvester."""

from __future__ import annotations

import ast
import importlib
import io
import tarfile
import tempfile
import types
import unittest
from pathlib import Path

import gha_harvest_multipos_4ref_shard as mp_mod


class TestGhaHarvestMultiPos4Ref(unittest.TestCase):
    def test_is_repcount_jumprope_action_strict_filtering(self) -> None:
        for ok in ("jump_rope", "JumpRope", "skipping", "skipping_rope", "rope_skipping", "skip rope"):
            self.assertTrue(mp_mod.is_repcount_jumprope_action(ok), f"Expected True for {ok}")
        for bad in ("jump_jacks", "jumping_jacks", "jumping jacks", "squat", "pullups", "pushups", "situp", ""):
            self.assertFalse(mp_mod.is_repcount_jumprope_action(bad), f"Expected False for {bad}")

    def test_parse_repcount_csv_row_frames_midpoints(self) -> None:
        row = {
            "type": "jump_rope",
            "name": "stu1_10.mp4",
            "L1": "10",
            "L2": "24",
            "L3": "30",
            "L4": "46",
            "L5": "52",
            "L6": "68",
            "L7": "",
        }
        mids = mp_mod.parse_repcount_csv_row_frames(row)
        self.assertEqual(mids, [17.0, 38.0, 60.0])

    def test_extract_youtube_id_and_stem_deterministic(self) -> None:
        self.assertEqual(
            mp_mod.extract_youtube_id_from_kinetics_name("abc12345678_000010_000020.mp4"),
            "abc12345678",
        )
        self.assertIsNone(mp_mod.extract_youtube_id_from_kinetics_name("stu1_10.mp4"))
        s1 = mp_mod.make_multipos_clip_stem("k600_skipping_pos", "abc12345678_000010_000020.mp4")
        s2 = mp_mod.make_multipos_clip_stem("k600_skipping_pos", "abc12345678_000010_000020.mp4")
        self.assertEqual(s1, s2)
        self.assertIn("abc12345678", s1)

    def test_extract_shard_videos_from_tar_gz_mece_partition(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            tar_p = root / "skipping_rope.tar.gz"
            with tarfile.open(tar_p, "w:gz") as tf:
                for i in range(10):
                    data = f"fake-mp4-{i}".encode("utf-8")
                    info = tarfile.TarInfo(name=f"skipping rope/vid_{i:02d}.mp4")
                    info.size = len(data)
                    tf.addfile(info, io.BytesIO(data))
                # Hidden macOS metadata file must be ignored
                mac = tarfile.TarInfo(name="skipping rope/._vid_00.mp4")
                mac.size = 4
                tf.addfile(mac, io.BytesIO(b"junk"))

            seen: set[str] = set()
            for s in range(5):
                got = mp_mod.extract_shard_videos_from_tar_gz(tar_p, "k600_train", s, 5, root / f"s{s}")
                self.assertEqual(len(got), 2)
                for item in got:
                    self.assertTrue(Path(item["video_path"]).is_file())
                    seen.add(item["orig_name"])
            self.assertEqual(len(seen), 10)

    def test_evaluate_multipos_binary_gate(self) -> None:
        import numpy as np
        import kaggle_harvest_gold_pos_var_shard as pos_shard

        gold = types.SimpleNamespace(verdict="GOLD_POSITIVE", reason="ok", var_prob=0.92)
        quar = types.SimpleNamespace(verdict="QUARANTINE", reason="ambiguous", var_prob=0.55)

        # Build a real 30Hz synthetic jump wave through estimate_physics_jumps_and_targets
        # to enforce the exact dict-key contract (count_consistent, est_jumps, cadence_cv)
        t_len = 180
        ts_ms = (np.arange(t_len, dtype=np.int64) * 33)
        feats = np.zeros((t_len, 24), dtype=np.float32)
        wave = np.maximum(0.0, np.sin(2.0 * np.pi * (ts_ms / 1000.0) * 2.0)) * 0.25
        feats[:, 0] = wave
        feats[:, 2] = wave
        feats[:, 3] = wave
        feats[:, 15] = 0.95
        real_phys = pos_shard.estimate_physics_jumps_and_targets(ts_ms, feats)
        self.assertTrue(real_phys["count_consistent"])
        self.assertGreaterEqual(real_phys["est_jumps"], 3)

        bad_phys = {"est_jumps": 1, "hip_jumps": 1, "cadence_cv": 1.0, "count_consistent": False}

        ok_rc, r_rc = mp_mod.evaluate_multipos_binary_gate(gold, 0.90, bad_phys, gt_jump_count=5)
        self.assertTrue(ok_rc)
        self.assertEqual(r_rc, "GOLD_POSITIVE_4REF_REPCOUNT_GT_VERIFIED")

        ok_k600, r_k600 = mp_mod.evaluate_multipos_binary_gate(gold, 0.90, real_phys, gt_jump_count=0)
        self.assertTrue(ok_k600)
        self.assertEqual(r_k600, "GOLD_POSITIVE_4REF_K600_VERIFIED")

        bad_k600, r_bad = mp_mod.evaluate_multipos_binary_gate(gold, 0.90, bad_phys, gt_jump_count=0)
        self.assertFalse(bad_k600)
        self.assertTrue(r_bad.startswith("PHYSICS_UNVERIFIED"))

        bad_dr, _ = mp_mod.evaluate_multipos_binary_gate(gold, None, real_phys, gt_jump_count=5)
        self.assertFalse(bad_dr)

        bad_q, _ = mp_mod.evaluate_multipos_binary_gate(quar, 0.90, real_phys, gt_jump_count=5)
        self.assertFalse(bad_q)

    def test_cross_module_ast_symbols_all_exist(self) -> None:
        src_path = Path(__file__).resolve().parent / "gha_harvest_multipos_4ref_shard.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    aliases[a.asname or a.name] = a.name
        checked_mods = {
            "base_h": "colab_harvest_extra_v2_hn",
            "ep": "extract_poses",
            "js_mod": "gha_harvest_jumpscore_4ref_shard",
            "var4_mod": "jgt_v13_var_4referee_panel",
            "hn_shard": "kaggle_harvest_extra_v2_hn_shard",
            "pos_shard": "kaggle_harvest_gold_pos_var_shard",
        }
        loaded = {alias: importlib.import_module(mod_name) for alias, mod_name in checked_mods.items()}
        missing: list[str] = []
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in loaded and not hasattr(loaded[node.value.id], node.attr):
                    missing.append(f"{node.value.id}.{node.attr}")
        self.assertEqual(missing, [], f"Missing cross-module attributes: {missing}")

    def test_workflow_yaml_contains_parallel_sources_and_guardrails(self) -> None:
        wf_path = Path(__file__).resolve().parents[2] / ".github/workflows/harvest-4ref-multi-pos-swarm.yml"
        self.assertTrue(wf_path.is_file())
        txt = wf_path.read_text(encoding="utf-8")
        for token in (
            "fetch-ref4:",
            "stage-repcount:",
            "harvest:",
            "merge:",
            "max-parallel: 20",
            "libegl1",
            "GITHUB_TOKEN",
            "jumpvex-multipos-4ref-master",
            "gha_harvest_multipos_4ref_shard.py",
        ):
            self.assertIn(token, txt, f"Missing expected workflow token: {token}")


    def test_stage_repcount_jumprope_only_filters_zip_and_avoids_fuzzy_kwarg(self) -> None:
        import json
        import sys
        import zipfile

        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            out_dir = root / "staged"
            seen_kwargs: dict[str, object] = {}

            def fake_download(url: str, output: str, quiet: bool = False, **kwargs: object) -> str:
                seen_kwargs.update(kwargs)
                self.assertIn("drive.google.com/uc?id=TEST_ID", url)
                zip_out = Path(output)
                with zipfile.ZipFile(zip_out, "w") as zf:
                    zf.writestr(
                        "RepCount_pose/annotation/video_train.csv",
                        "type,name,L1,L2,L3,L4\njump_rope,jr_01.mp4,10,20,30,40\njump_jacks,jj_01.mp4,5,15,25,35\n",
                    )
                    zf.writestr("RepCount_pose/video/train/jr_01.mp4", b"fake-jr-mp4")
                    zf.writestr("RepCount_pose/video/train/jj_01.mp4", b"fake-jj-mp4")
                return str(zip_out)

            fake_gdown = types.SimpleNamespace(download=fake_download)
            prev = sys.modules.get("gdown")
            sys.modules["gdown"] = fake_gdown  # type: ignore[assignment]
            try:
                idx_p = mp_mod.stage_repcount_jumprope_only(out_dir, gdrive_file_id="TEST_ID")
            finally:
                if prev is None:
                    sys.modules.pop("gdown", None)
                else:
                    sys.modules["gdown"] = prev

            self.assertEqual(seen_kwargs, {})
            meta = json.loads(idx_p.read_text(encoding="utf-8"))
            self.assertEqual(meta["total_jumprope_videos"], 1)
            self.assertEqual(meta["clips"][0]["orig_name"], "jr_01.mp4")
            self.assertEqual(meta["clips"][0]["rep_mid_frames"], [15.0, 35.0])
            self.assertTrue((out_dir / "videos" / "jr_01.mp4").is_file())
            self.assertFalse((out_dir / "videos" / "jj_01.mp4").exists())


if __name__ == "__main__":
    unittest.main()
