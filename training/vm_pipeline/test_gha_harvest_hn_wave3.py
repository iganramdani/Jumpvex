#!/usr/bin/env python3
"""Unit, AST symbol-integrity, streaming tar slice, and profile tests for gha_harvest_hn_wave3_4ref_shard.py."""

from __future__ import annotations

import ast
import io
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gha_harvest_hn_wave3_4ref_shard as hn3


def _build_synthetic_targz(filenames: list[str]) -> io.BytesIO:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for fn in filenames:
            data = f"fake-video-{fn}".encode("utf-8")
            ti = tarfile.TarInfo(name=fn)
            ti.size = len(data)
            tf.addfile(ti, io.BytesIO(data))
    buf.seek(0)
    return buf


class TestGhaHarvestHnWave3(unittest.TestCase):
    def test_clip_stem_and_youtube_id_and_url(self) -> None:
        self.assertEqual(
            hn3.build_k600_tar_url("val", "jumping jacks"),
            "https://s3.amazonaws.com/kinetics/600/val/jumping%20jacks.tar.gz",
        )
        self.assertEqual(hn3.extract_youtube_id_from_kinetics_name("abcDEF_0123_000010_000020.mp4"), "abcDEF_0123")
        self.assertIsNone(hn3.extract_youtube_id_from_kinetics_name("short.mp4"))
        s1 = hn3.make_hn3_clip_stem("k600_hn3_jumpstyle", "abcDEF_0123_000010_000020.mp4")
        self.assertTrue(s1.startswith("hn3_k600_hn3_jumpstyle_"))

    def test_stream_tar_slice_for_shard_and_early_stop(self) -> None:
        names = [f"v_{i:02d}.mp4" for i in range(10)] + ["readme.txt"]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tasks_s0, next_idx = hn3.stream_tar_slice_for_shard(
                _build_synthetic_targz(names),
                source_tag="k600_hn3_jumping_jacks",
                shard_id=0,
                num_shards=3,
                out_dir=d / "s0",
                max_clips_to_scan=6,
                start_global_idx=0,
            )
            self.assertEqual(next_idx, 6)
            self.assertEqual([t["orig_name"] for t in tasks_s0], ["v_00.mp4", "v_03.mp4"])
            for t in tasks_s0:
                self.assertTrue(Path(t["video_path"]).is_file())

    def test_stream_tar_slice_skip_first_clips_non_overlapping(self) -> None:
        names = [f"v_{i:02d}.mp4" for i in range(10)]
        with tempfile.TemporaryDirectory() as td:
            d = Path(td)
            tasks_s0, next_idx = hn3.stream_tar_slice_for_shard(
                _build_synthetic_targz(names),
                source_tag="k600_hn4_jumpstyle",
                shard_id=0,
                num_shards=2,
                out_dir=d / "s0",
                max_clips_to_scan=4,
                start_global_idx=0,
                skip_first_clips=4,
            )
            self.assertEqual(next_idx, 4)
            self.assertEqual([t["orig_name"] for t in tasks_s0], ["v_04.mp4", "v_06.mp4"])

    def test_profiles_integrity_and_zero_overlap_with_wave3(self) -> None:
        self.assertIn("hn3_wave3", hn3.K600_HN_PROFILES)
        self.assertIn("hn4_cardio_dance", hn3.K600_HN_PROFILES)
        w3_train_caps = {
            cls_name: max_scan
            for _tag, split, cls_name, _skip, max_scan in hn3.K600_HN_PROFILES["hn3_wave3"]
            if split == "train"
        }
        w3_val_classes = {
            cls_name
            for _tag, split, cls_name, _skip, _max in hn3.K600_HN_PROFILES["hn3_wave3"]
            if split == "val"
        }
        for tag, split, cls_name, skip_first, max_scan in hn3.K600_HN_PROFILES["hn4_cardio_dance"]:
            self.assertTrue(tag.startswith("k600_hn4_"))
            self.assertIn(split, {"val", "train"})
            self.assertGreaterEqual(skip_first, 0)
            self.assertGreaterEqual(max_scan, 0)
            if split == "val":
                self.assertNotIn(cls_name, w3_val_classes, f"Duplicate val class already in Wave 3: {cls_name}")
            if split == "train" and cls_name in w3_train_caps:
                self.assertGreaterEqual(
                    skip_first,
                    w3_train_caps[cls_name],
                    f"HN4 train slice overlaps Wave 3 for {cls_name}",
                )

    def test_hn5_boxing_footwork_profile_non_overlapping(self) -> None:
        self.assertIn("hn5_boxing_footwork", hn3.K600_HN_PROFILES)
        hn5_sources = hn3.K600_HN_PROFILES["hn5_boxing_footwork"]
        self.assertGreaterEqual(len(hn5_sources), 15)
        prior_train_caps: dict[str, int] = {}
        for src in list(hn3.K600_HN_SOURCES) + list(hn3.K600_HN4_CARDIO_DANCE_SOURCES):
            _, split, cls_name, skip_first, max_clips = src
            if split == "train" and max_clips > 0:
                prior_train_caps[cls_name] = max(prior_train_caps.get(cls_name, 0), skip_first + max_clips)
        for tag, split, cls_name, skip_first, _ in hn5_sources:
            self.assertTrue(tag.startswith("k600_hn5_"), tag)
            if split == "train" and cls_name in prior_train_caps:
                self.assertGreaterEqual(
                    skip_first,
                    prior_train_caps[cls_name],
                    f"HN5 train slice overlaps prior waves for {cls_name}",
                )

    def test_ast_cross_module_symbol_integrity(self) -> None:
        src_path = SCRIPT_DIR / "gha_harvest_hn_wave3_4ref_shard.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        local_modules = {
            "colab_harvest_extra_v2_hn",
            "extract_poses",
            "jgt_v13_var_4referee_panel",
            "kaggle_harvest_extra_v2_hn_shard",
            "kaggle_harvest_gold_pos_var_shard",
        }
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in local_modules:
                        aliases[a.asname or a.name] = a.name
        self.assertEqual(len(aliases), len(local_modules))
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in aliases:
                    mod_name = aliases[node.value.id]
                    target_tree = ast.parse((SCRIPT_DIR / f"{mod_name}.py").read_text(encoding="utf-8"))
                    defined = set()
                    for tn in target_tree.body:
                        if isinstance(tn, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                            defined.add(tn.name)
                        elif isinstance(tn, ast.Assign):
                            for tgt in tn.targets:
                                if isinstance(tgt, ast.Name):
                                    defined.add(tgt.id)
                        elif isinstance(tn, ast.AnnAssign) and isinstance(tn.target, ast.Name):
                            defined.add(tn.target.id)
                        elif isinstance(tn, (ast.Import, ast.ImportFrom)):
                            for a in tn.names:
                                defined.add(a.asname or a.name)
                    self.assertIn(node.attr, defined, f"Missing {mod_name}.{node.attr}")


if __name__ == "__main__":
    unittest.main()
