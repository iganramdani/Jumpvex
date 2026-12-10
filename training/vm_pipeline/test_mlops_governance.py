import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import flight_recorder as fr
import verify_governance_lock as gov


class MLOpsGovernanceTests(unittest.TestCase):
    def test_verify_active_config_blocks_duplicate_completed_experiment(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            cfg_path = root / "active_config.json"
            runs_dir = root / "runs"
            runs_dir.mkdir()
            cfg = {
                "experiment_id": "exp-099-test",
                "hypothesis": "Testing duplicate experiment detection in governance lock.",
                "model": {"studio_arch": "v20"},
                "training": {"epochs": 10},
            }
            cfg_path.write_text(json.dumps(cfg), encoding="utf-8")

            ok, _ = gov.verify_active_config(cfg_path, runs_dir, "workflow_dispatch")
            self.assertTrue(ok)

            (runs_dir / "12345.json").write_text(
                json.dumps({"run_id": "12345", "status": "COMPLETED", "experiment_id": "exp-099-test"}),
                encoding="utf-8",
            )
            ok2, msg2 = gov.verify_active_config(cfg_path, runs_dir, "workflow_dispatch")
            self.assertFalse(ok2)
            self.assertIn("Duplicate experiment_id", msg2)

    def test_flight_recorder_rebuilds_training_log_deterministically(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            md_out = root / "TRAINING_LOG.md"
            (runs_dir / "100.json").write_text(
                json.dumps({
                    "run_id": "100",
                    "timestamp_utc": "2026-12-09T10:00:00+00:00",
                    "status": "FAILED",
                    "git_commit": "abc1234",
                    "experiment_id": "exp-001",
                    "hypothesis": "Initial failed run must be recorded.",
                    "metrics": {},
                    "top_offenders": [],
                }),
                encoding="utf-8",
            )
            count = fr.rebuild_training_log(runs_dir, md_out)
            self.assertEqual(count, 1)
            text = md_out.read_text(encoding="utf-8")
            self.assertIn("`100`", text)
            self.assertIn("`FAILED`", text)
            self.assertIn("`exp-001`", text)


if __name__ == "__main__":
    unittest.main()
