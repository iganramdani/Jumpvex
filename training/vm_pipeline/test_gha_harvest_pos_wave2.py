#!/usr/bin/env python3
"""Unit and pre-flight verification tests for gha_harvest_pos_wave2_4ref_shard.py."""

from __future__ import annotations

import ast
import importlib
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

import gha_harvest_pos_wave2_4ref_shard as w2


class TestGhaHarvestPosWave2(unittest.TestCase):
    def test_extract_canonical_yt_id_all_sources(self) -> None:
        self.assertEqual(w2.extract_canonical_yt_id("cocomaro_pos", "xAkz6vNcEyc.mp4"), "xAkz6vNcEyc")
        self.assertEqual(w2.extract_canonical_yt_id("anet_pos", "v_FeKEqUxiReA.mp4"), "FeKEqUxiReA")
        self.assertEqual(w2.extract_canonical_yt_id("anet_pos", "v__EZnGbfMqsc.mkv"), "_EZnGbfMqsc")
        self.assertEqual(w2.extract_canonical_yt_id("countix_qa_pos", "PaQMCSuKoPY_cut1.mp4"), "PaQMCSuKoPY")
        self.assertIsNone(w2.extract_canonical_yt_id("wikimedia_pos", "Juego_BRINCA_SOGA.webm"))

    def test_make_wave2_clip_stem_deterministic(self) -> None:
        s1 = w2.make_wave2_clip_stem("cocomaro_pos", "train_xAkz6vNcEyc.mp4")
        s2 = w2.make_wave2_clip_stem("cocomaro_pos", "train_xAkz6vNcEyc.mp4")
        self.assertEqual(s1, s2)
        self.assertTrue(s1.startswith("pos_cocomaro_pos_"))
        self.assertTrue(s1.isascii())

    def test_select_best_anet_segment_picks_longest_rope_skipping(self) -> None:
        anns = [
            {"label": "Doing karate", "segment": [0.0, 99.0]},
            {"label": "Rope skipping", "segment": [5.0, 12.0]},
            {"label": "Rope skipping", "segment": [20.0, 55.0]},
        ]
        self.assertEqual(w2.select_best_anet_segment(anns), (20.0, 55.0))
        self.assertIsNone(w2.select_best_anet_segment([{"label": "Jumping jacks", "segment": [0.0, 10.0]}]))

    def test_zip_central_directory_and_range_extract_deflate_and_store(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            zp = Path(td) / "sample.zip"
            payload_a = b"FAKE_MP4_DEFLATE_DATA_" * 200
            payload_b = b"FAKE_MP4_STORE_DATA_1234567890"
            with zipfile.ZipFile(zp, "w") as zf:
                zf.writestr("clip_a.mp4", payload_a, compress_type=zipfile.ZIP_DEFLATED)
                zf.writestr("sub/clip_b.mp4", payload_b, compress_type=zipfile.ZIP_STORED)

            raw_zip = zp.read_bytes()
            cd_offset, cd_size = w2.locate_zip_central_directory(raw_zip, len(raw_zip))
            entries = w2.parse_zip_central_directory_entries(raw_zip[cd_offset : cd_offset + cd_size])
            self.assertIn("clip_a.mp4", entries)
            self.assertIn("sub/clip_b.mp4", entries)

            # Monkeypatch http_get_bytes to serve exact byte ranges from raw_zip
            orig_get = w2.http_get_bytes
            try:
                w2.http_get_bytes = lambda url, byte_range=None, **kw: (
                    raw_zip[byte_range[0] : byte_range[1] + 1] if byte_range else raw_zip
                )
                out_a = Path(td) / "out_a.mp4"
                out_b = Path(td) / "out_b.mp4"
                w2.extract_remote_zip_member("https://fake/sample.zip", entries["clip_a.mp4"], out_a)
                w2.extract_remote_zip_member("https://fake/sample.zip", entries["sub/clip_b.mp4"], out_b)
                self.assertEqual(out_a.read_bytes(), payload_a)
                self.assertEqual(out_b.read_bytes(), payload_b)
            finally:
                w2.http_get_bytes = orig_get

    def test_ast_cross_module_symbol_integrity(self) -> None:
        """Pre-Flight Caution Gate: verify every local module.ATTR call exists on target module."""
        src_path = SCRIPT_DIR / "gha_harvest_pos_wave2_4ref_shard.py"
        tree = ast.parse(src_path.read_text(encoding="utf-8"))
        local_aliases: dict[str, str] = {}
        local_modules = {
            "colab_harvest_extra_v2_hn",
            "extract_poses",
            "gha_harvest_multipos_4ref_shard",
            "jgt_v13_var_4referee_panel",
            "kaggle_harvest_extra_v2_hn_shard",
            "kaggle_harvest_gold_pos_var_shard",
        }
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name in local_modules:
                        local_aliases[alias.asname or alias.name] = alias.name

        self.assertGreaterEqual(len(local_aliases), 5)
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
                if node.value.id in local_aliases:
                    mod_name = local_aliases[node.value.id]
                    mod = importlib.import_module(mod_name)
                    self.assertTrue(
                        hasattr(mod, node.attr),
                        f"Missing symbol {mod_name}.{node.attr} referenced in {src_path.name}",
                    )


if __name__ == "__main__":
    unittest.main()
