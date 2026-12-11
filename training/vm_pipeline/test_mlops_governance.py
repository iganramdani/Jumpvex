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

    def test_flight_recorder_parses_holdout_log_metrics(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            ho_log = root / "holdout.log"
            ho_log.write_text(
                "21-Video Release Gate PASS\nStrict Accuracy: 95.40% | Vol Accuracy: 98.10% | Neg FP: 0\n",
                encoding="utf-8",
            )
            parsed = fr.parse_holdout_log(ho_log)
            self.assertAlmostEqual(parsed["strict_acc"], 95.40)
            self.assertAlmostEqual(parsed["vol_acc"], 98.10)
            self.assertEqual(parsed["negative_fp"], 0)
            self.assertTrue(parsed.get("gate_passed"))

    def test_verify_locked_files_detects_multi_commit_bypass(self):
        from unittest.mock import patch

        def fake_git(cmd):
            if cmd[:2] == ["git", "rev-list"]:
                return "rev_head\nrev_prev"
            if cmd[:4] == ["git", "log", "-1", "--pretty=%B"]:
                return "docs: clean head" if cmd[-1] == "rev_head" else "chore: sneaky eval edit"
            if cmd[:2] == ["git", "diff-tree"]:
                return "README.md" if cmd[-1] == "rev_head" else "training/vm_pipeline/calibrate_ai08.py"
            return ""

        with patch.object(gov, "_git_output", side_effect=fake_git):
            violations = gov.verify_locked_files(base_ref="origin/main")
            self.assertEqual(violations, ["training/vm_pipeline/calibrate_ai08.py"])

    def test_duplicate_hyperparameters_blocked_even_with_new_hypothesis(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            base_cfg = {
                "experiment_id": "exp-101-test",
                "hypothesis": "First hypothesis text with more than twenty five chars.",
                "model": {"studio_arch": "v20", "margin_weight": 0.4},
                "training": {"epochs": 120, "lr": 0.0008},
            }
            hp_sha = fr.compute_config_sha256(base_cfg)
            (runs_dir / "run_101.json").write_text(
                json.dumps({"run_id": "101", "status": "COMPLETED", "experiment_id": "exp-100-old", "config_sha256": hp_sha}),
                encoding="utf-8",
            )
            base_cfg["hypothesis"] = "Reworded hypothesis text with identical hyperparameters."
            cfg_path = root / "active_config.json"
            cfg_path.write_text(json.dumps(base_cfg), encoding="utf-8")
            ok, msg = gov.verify_active_config(cfg_path, runs_dir, "workflow_dispatch")
            self.assertFalse(ok)
            self.assertIn("Duplicate config_sha256", msg)

    def test_verify_zero_leakage_catches_manifest_all_and_verified_groups(self):
        import eval_holdout
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            (d / "manifest_holdout20.tsv").write_text("stem1\thold1.mp4\t720\t1280\tp.tsv\tw.wav\t10.0\n", encoding="utf-8")
            (d / "manifest_all.tsv").write_text("stem1\thold1.mp4\t720\t1280\tp.tsv\tw.wav\t10.0\n", encoding="utf-8")
            (d / "verified_groups.csv").write_text("filename,group_id\nhold1.mp4,g1\n", encoding="utf-8")
            leaks = eval_holdout.verify_zero_leakage(d)
            self.assertIn("manifest_all.tsv:hold1.mp4", leaks)
            self.assertIn("verified_groups.csv:hold1.mp4", leaks)


    def test_flight_recorder_honors_explicit_git_commit_override(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg_path = root / "active_config.json"
            cfg_path.write_text(
                json.dumps({
                    "experiment_id": "exp-test-commit",
                    "hypothesis": "Verify explicit --git-commit overrides HEAD after rebase.",
                    "model": {"studio_arch": "v20"},
                    "training": {"epochs": 1},
                }),
                encoding="utf-8",
            )
            runs_dir = root / "runs"
            md_out = root / "TRAINING_LOG.md"
            subprocess.check_call([
                sys.executable,
                str(Path(__file__).resolve().parent / "flight_recorder.py"),
                "--run-id", "999001",
                "--status", "COMPLETED",
                "--git-commit", "422f437bc0d96e34285d10285a2dde91fd9b16e6",
                "--config", str(cfg_path),
                "--runs-dir", str(runs_dir),
                "--md-out", str(md_out),
            ])
            rec = json.loads((runs_dir / "999001.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["git_commit"], "422f437")


if __name__ == "__main__":
    unittest.main()
