#!/usr/bin/env python3
"""Unit tests for Jumpvex Global Teacher (JGT) Flight Recorder."""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flight_recorder_jgt as fr

SAMPLE_V6_LOG = """
Caches built in 42.8s | Positives=61 | Negatives=20
  [GPU-0 B_BRUTAL YOLO11x+BP-RAFT] Fold 0 | ZeroLeak=91.20% | v3-Parity=92.40%
  [GPU-1 B_BRUTAL MP+BP-RAFT] Fold 0 | ZeroLeak=90.10% | v3-Parity=91.50%
==============================================================================
JGT-v6 [B_BRUTAL] (EXACT v3 ENGINE + YOLO11x + BP-RAFT) SCOREBOARD
==============================================================================
Baseline JGT-v3 (StageA+B 50/50)           : StrictAcc = 89.99% | MAE = 5.10 jumps
--- Zero-Leakage Final-Epoch OOF (Strictest) ---
  YOLO11x + BP-RAFT                        : StrictAcc = 90.45% | MAE = 4.88 jumps
  MediaPipe + BP-RAFT                      : StrictAcc = 89.80% | MAE = 5.20 jumps
  Cross-Backbone 50/50                     : StrictAcc = 91.12% | MAE = 4.52 jumps
--- v3-Parity Best-Epoch OOF (Apples-to-Apples vs JGT-v3 89.99%) ---
  YOLO11x + BP-RAFT                        : StrictAcc = 91.25% | MAE = 4.45 jumps
  MediaPipe + BP-RAFT                      : StrictAcc = 90.60% | MAE = 4.80 jumps
  Cross-Backbone 60% YL / 40% MP           : StrictAcc = 91.80% | MAE = 4.18 jumps
  Cross-Backbone 50% YL / 50% MP           : StrictAcc = 91.95% | MAE = 4.10 jumps
  Cross-Backbone 40% YL / 60% MP           : StrictAcc = 91.70% | MAE = 4.22 jumps
TIER-1 Auto-Accept (42/61 videos)         : StrictAcc = 94.15% | MAE = 2.95 jumps
==============================================================================

=== TOP 12 HARDEST VIDEOS (JGT-v6 Cross-Backbone 50/50) ===
  VID_20261122_052613_168      | GT= 30 | v6= 48.5 | YL= 46.0 | MP= 51.0 | err= 18.5
  VID_20261123_040449_013      | GT= 85 | v6= 71.0 | YL= 73.0 | MP= 69.0 | err= 14.0

Total runtime: 742.5s
"""


class TestJgtFlightRecorder(unittest.TestCase):
    def test_parse_v6_dual_scoreboard_and_hardest(self) -> None:
        parsed = fr.parse_jgt_raw_log(SAMPLE_V6_LOG)
        self.assertEqual(parsed["detected_version"], "v6")
        self.assertEqual(parsed["mode"], "B_BRUTAL")
        self.assertEqual(parsed["positives_count"], 61)
        self.assertEqual(parsed["negatives_count"], 20)
        self.assertAlmostEqual(parsed["runtime_sec"], 742.5)
        self.assertEqual(len(parsed["hardest_videos"]), 2)
        self.assertEqual(parsed["hardest_videos"][0]["video_id"], "VID_20261122_052613_168")
        self.assertAlmostEqual(parsed["hardest_videos"][0]["abs_err"], 18.5)

        m = fr.extract_headline_metrics(parsed)
        self.assertAlmostEqual(m["zero_leak_strict_acc"], 91.12)
        self.assertAlmostEqual(m["v3_parity_strict_acc"], 91.95)
        self.assertAlmostEqual(m["strict_acc"], 91.95)
        self.assertAlmostEqual(m["mae"], 4.10)
        self.assertAlmostEqual(m["yolo_strict_acc"], 91.25)
        self.assertAlmostEqual(m["mp_strict_acc"], 90.60)
        self.assertAlmostEqual(m["cross50_strict_acc"], 91.95)
        self.assertEqual(m["tier1_videos"], 42)
        self.assertAlmostEqual(m["tier1_strict_acc"], 94.15)

    def test_end_to_end_cli_diff_digest_and_markdown(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            # Seed previous champion
            (runs_dir / "jgt-v3-colab-t4.json").write_text(
                json.dumps({
                    "run_id": "jgt-v3-colab-t4",
                    "timestamp_utc": "2026-12-13T21:15:00+00:00",
                    "status": "COMPLETED",
                    "slot": "COLAB",
                    "mode": "V3",
                    "git_commit": "colab",
                    "experiment_id": "jgt-v3",
                    "hypothesis": "Baseline JGT-v3 champion on Colab T4.",
                    "metrics": {"strict_acc": 89.99, "mae": 5.10, "tier1_strict_acc": 91.79},
                    "hardest_videos": [
                        {"video_id": "VID_20261122_052613_168", "gt": 30, "pred": 95.6, "abs_err": 65.6}
                    ],
                }),
                encoding="utf-8",
            )
            raw_log = root / "v6b.log"
            raw_log.write_text(SAMPLE_V6_LOG, encoding="utf-8")
            cfg_path = root / "v6b_cfg.json"
            cfg_path.write_text(
                json.dumps({
                    "experiment_id": "jgt-v6b-test",
                    "parent_run_id": "jgt-v3-colab-t4",
                    "hypothesis": "Testing exact v3 physics core + ConvNeXt-1D + 20 hard negatives beats 89.99%.",
                }),
                encoding="utf-8",
            )
            md_out = root / "JGT_TRAINING_LOG.md"
            digest_out = root / "digest.json"

            cmd = [
                sys.executable,
                str(Path(__file__).resolve().parent / "flight_recorder_jgt.py"),
                "--run-id", "jgt-v6b-test-run",
                "--slot", "B",
                "--config", str(cfg_path),
                "--raw-log", str(raw_log),
                "--runs-dir", str(runs_dir),
                "--md-out", str(md_out),
                "--digest-out", str(digest_out),
                "--git-commit", "abc1234",
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, check=True)
            self.assertIn("Saved", res.stdout)

            rec = json.loads((runs_dir / "jgt-v6b-test-run.json").read_text(encoding="utf-8"))
            self.assertAlmostEqual(rec["champion_diff"]["strict_acc_delta"], 1.96)
            self.assertEqual(len(rec["champion_diff"]["improved_videos"]), 1)
            self.assertEqual(rec["champion_diff"]["improved_videos"][0]["video_id"], "VID_20261122_052613_168")
            self.assertTrue(any("NEW_CHAMPION" in f for f in rec["sanity_flags"]))

            digest = json.loads(digest_out.read_text(encoding="utf-8"))
            self.assertEqual(digest["run_id"], "jgt-v6b-test-run")
            self.assertAlmostEqual(digest["metrics"]["zero_leak_strict_acc"], 91.12)

            md_text = md_out.read_text(encoding="utf-8")
            self.assertIn("All-Time Global Teacher Champion", md_text)
            self.assertIn("jgt-v6b-test-run", md_text)
            self.assertIn("Cross-Backbone Matrix", md_text)
            self.assertIn("Recurring Hardest-Video Watchlist", md_text)



    def test_parse_v12_neg_fp(self) -> None:
        v12_log = """
==============================================================================
JGT-v12.1 [B_BRUTAL] (SYM108 DECOUPLED STAGE-0) SCOREBOARD
==============================================================================
--- Zero-Leakage Final-Epoch OOF (Strictest Multi-Seed SWA) ---
  Cross-Backbone Vis-Weighted              : StrictAcc = 93.80% | MAE = 3.15 jumps
--- v3-Parity Best-Epoch OOF (Apples-to-Apples vs JGT-v11A 93.01%) ---
  Cross-Backbone Vis-Weighted              : StrictAcc = 94.10% | MAE = 3.00 jumps
TIER-1 Auto-Accept (34/61 videos)         : StrictAcc = 96.20% | MAE = 1.85 jumps
OOF Hard Negatives (47 zero-jump videos) : Total NegFP = 158.4 (50/50=158.9) | Mean = 3.37 jumps/video
Total runtime: 712.4s
"""
        parsed = fr.parse_jgt_raw_log(v12_log)
        self.assertEqual(parsed["detected_version"], "v12.1")
        self.assertAlmostEqual(parsed["neg_fp"], 158.4)
        m = fr.extract_headline_metrics(parsed)
        self.assertAlmostEqual(m["neg_fp"], 158.4)
        self.assertAlmostEqual(m["zero_leak_strict_acc"], 93.80)


if __name__ == "__main__":
    unittest.main()
