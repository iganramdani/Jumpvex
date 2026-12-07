import io
import unittest
import tempfile
from pathlib import Path

import validate_annotations as annotations


class TestAnnotations(unittest.TestCase):
    def test_validator_checks_manifest_and_rejects_holdout(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "manifest_holdout20.tsv").write_text("held\treserved.mp4\n")
            (root / "manifest_all.tsv").write_text("train\ttrain.mp4\t720\t1280\tp\tw\t10\n")
            groups = root / "groups.csv"
            groups.write_text("filename,athlete_group\ntrain.mp4,athlete-a\n")
            intervals = root / "intervals.csv"
            intervals.write_text("filename,start_ms,end_ms,label,reviewer\ntrain.mp4,0,1000,negative,r\n")
            summary = annotations.validate(root, groups, intervals)
            self.assertEqual(summary["negative_intervals"], 1)
            self.assertEqual(summary["grouped_videos"], 1)
            groups.write_text("filename,athlete_group\nreserved.mp4,athlete-a\n")
            with self.assertRaises(ValueError):
                annotations.validate(root, groups, intervals)

    def test_intervals_reject_invalid_times_overlap_and_holdout(self):
        header = "filename,start_ms,end_ms,label,reviewer\n"
        durations = {"train.mp4": 10000}
        groups = {"train.mp4": "athlete-a"}
        for rows in (
            "train.mp4,nan,1000,negative,reviewer\n",
            "train.mp4,0,10001,negative,reviewer\n",
            "train.mp4,500,500,negative,reviewer\n",
            "train.mp4,0,1000,negative,\n",
            "reserved.mp4,0,1000,negative,reviewer\n",
            "train.mp4,0,1000,negative,reviewer\ntrain.mp4,500,2000,active,reviewer\n",
        ):
            with self.subTest(rows=rows), self.assertRaises(ValueError):
                annotations.read_intervals(io.StringIO(header + rows), durations, groups)

    def test_adjacent_intervals_and_zero_jump_segments_are_preserved(self):
        rows = annotations.read_intervals(io.StringIO(
            "filename,start_ms,end_ms,label,reviewer\n"
            "train.mp4,0,1000,negative,reviewer\n"
            "train.mp4,1000,2000,active,reviewer\n"
        ), {"train.mp4": 2000}, {"train.mp4": "athlete-a"})
        self.assertEqual([(r["start_ms"], r["end_ms"], r["label"]) for r in rows],
                         [(0, 1000, "negative"), (1000, 2000, "active")])

    def test_missing_groups_and_empty_templates_fail(self):
        header = "filename,start_ms,end_ms,label,reviewer\n"
        with self.assertRaises(ValueError):
            annotations.read_intervals(io.StringIO(header), {}, {})
        with self.assertRaises(ValueError):
            annotations.read_intervals(io.StringIO(header + "train.mp4,0,100,negative,r\n"),
                                       {"train.mp4": 1000}, {})
