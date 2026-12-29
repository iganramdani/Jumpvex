import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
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
                str(Path(__file__).resolve().parents[1] / "flight_recorder.py"),
                "--run-id", "999001",
                "--status", "COMPLETED",
                "--git-commit", "422f437bc0d96e34285d10285a2dde91fd9b16e6",
                "--config", str(cfg_path),
                "--runs-dir", str(runs_dir),
                "--md-out", str(md_out),
            ])
            rec = json.loads((runs_dir / "999001.json").read_text(encoding="utf-8"))
            self.assertEqual(rec["git_commit"], "422f437")


    def test_flight_recorder_writes_run_digest_and_metric_diff(self):
        import subprocess
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            runs_dir = root / "runs"
            runs_dir.mkdir()
            (runs_dir / "parent-run.json").write_text(json.dumps({
                "run_id": "parent-run",
                "timestamp_utc": "2026-12-10T00:00:00+00:00",
                "status": "COMPLETED",
                "experiment_id": "exp-parent",
                "metrics": {"strict_acc": 60.0, "vol_acc": 80.0, "negative_fp": 100},
                "top_offenders": ["a.mp4:80FP", "b.mp4:20FP"],
            }), encoding="utf-8")
            cfg_path = root / "cfg.json"
            cfg_path.write_text(json.dumps({
                "experiment_id": "exp-child",
                "parent_run_id": "parent-run",
                "hypothesis": "Structured digest and metric diff regression test.",
                "model": {"margin_weight": 2.5},
                "training": {"lr": 0.0008},
            }), encoding="utf-8")
            sum_path = root / "summary.json"
            sum_path.write_text(json.dumps({
                "promotion_status": "no_eligible_candidate",
                "best": {"aggregate": {"strict_acc": 10.0, "negative_fp": 0}, "parameters": {"threshold": 0.9}},
                "unconstrained_best": {
                    "aggregate": {"strict_acc": 75.5, "vol_acc": 92.0, "negative_fp": 15, "total_pred": 5400, "total_gt": 5924},
                    "parameters": {"threshold": 0.5},
                    "top_offending_intervals": [{"filename": "a.mp4", "false_peaks": 10, "start_ms": 0, "end_ms": 5000}],
                    "top_error_videos": [{"filename": "pos.mp4", "gt": 100, "pred": 90, "abs_err": 10}],
                },
                "best_strict_by_fp_budget": {"0": {"aggregate": {"strict_acc": 10.0, "negative_fp": 0}}},
            }), encoding="utf-8")
            digest_path = root / "run_digest.json"
            md_path = root / "TRAINING_LOG.md"
            proc = subprocess.run([
                sys.executable, "training/vm_pipeline/flight_recorder.py",
                "--run-id", "child-run",
                "--config", str(cfg_path),
                "--summary-json", str(sum_path),
                "--runs-dir", str(runs_dir),
                "--md-out", str(md_path),
                "--digest-out", str(digest_path),
            ], capture_output=True, text=True, check=True)
            self.assertIn("Metric Diff vs parent-run", proc.stdout)
            digest = json.loads(digest_path.read_text(encoding="utf-8"))
            self.assertEqual(digest["metric_diff"]["strict_acc_delta"], 15.5)
            self.assertEqual(digest["metric_diff"]["negative_fp_delta"], -85)
            self.assertEqual(digest["metric_diff"]["improved_offenders"][0]["filename"], "a.mp4")


    def test_xray_oof_diagnoses_p3_suppression_and_p12_starvation(self):
        import numpy as np
        import xray_oof

        # Case 1: high p0 (+3.0 -> ~0.95) crushed by low p3 (-5.0 -> ~0.007) => p3_suppressed
        logits_p3 = np.full((60, 19), -5.0, dtype=np.float32)
        logits_p3[:, 0] = 3.0
        res1 = xray_oof.summarize_video_logits(logits_p3, is_ijrc=False, threshold=0.45)
        self.assertEqual(res1["diagnosis"], "p3_suppressed")
        self.assertGreater(res1["p0_p95"], 0.90)
        self.assertLess(res1["agg_p95"], 0.45)

        # Case 2: IJRC video with high p0 & p3 but starved p1/p2 => p12_starved_p0_ok
        logits_ijrc = np.full((60, 19), -4.0, dtype=np.float32)
        logits_ijrc[:, 0] = 3.0
        logits_ijrc[:, 3] = 3.0
        res2 = xray_oof.summarize_video_logits(logits_ijrc, is_ijrc=True, threshold=0.45)
        self.assertEqual(res2["diagnosis"], "p12_starved_p0_ok")

        # Case 3: End-to-end build_xray_report + format_xray_table
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            oof_p = td_p / "oof.npz"
            np.savez_compressed(oof_p, **{"vid_a.mp4": logits_p3, "vid_neg.mp4": logits_ijrc})
            sum_p = td_p / "summary.json"
            sum_p.write_text(json.dumps({
                "unconstrained_best": {
                    "parameters": {"threshold": 0.45},
                    "top_error_videos": [{"filename": "vid_a.mp4", "gt": 80, "pred": 0, "abs_err": 80, "is_ijrc": False}],
                    "top_offending_intervals": [{"filename": "vid_neg.mp4", "false_peaks": 12}],
                }
            }), encoding="utf-8")
            rep = xray_oof.build_xray_report(oof_p, sum_p, manifest_path=None)
            self.assertEqual(len(rep["top_error_xray"]), 1)
            self.assertEqual(rep["top_error_xray"][0]["diagnosis"], "p3_suppressed")
            self.assertEqual(rep["top_negative_xray"][0]["fp"], 12)
            table = xray_oof.format_xray_table(rep)
            self.assertIn("vid_a.mp4", table)
            self.assertIn("p3_suppressed", table)


    def test_termux_kaggle_watch_auto_zip_bundles_logs(self):
        import zipfile
        import termux_kaggle_watch

        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            f1 = td_p / "exp024a_kaggle_full_logs.txt"
            f2 = td_p / "exp024b_kaggle_full_logs.txt"
            f1.write_text("log A " * 200, encoding="utf-8")
            f2.write_text("log B " * 200, encoding="utf-8")
            zp = termux_kaggle_watch._bundle_logs_zip([f1, f2], td_p / "exp024_kaggle_logs.zip")
            self.assertTrue(zp.is_file())
            with zipfile.ZipFile(zp, "r") as zf:
                self.assertEqual(sorted(zf.namelist()), [f1.name, f2.name])
            # Separate-tab run (only slot B passed) must still preserve sibling slot A in the zip
            zp2 = termux_kaggle_watch._bundle_logs_zip([f2], td_p / "exp024_kaggle_logs.zip", prefix="exp024")
            with zipfile.ZipFile(zp2, "r") as zf2:
                self.assertEqual(sorted(zf2.namelist()), [f1.name, f2.name])

    def test_termux_exp_go_bundle_lookup_and_payload(self):
        import time
        import termux_exp_go as go

        with tempfile.TemporaryDirectory() as tmp:
            dl = Path(tmp)
            old_b = dl / "jumpvex_exp026_old.bundle.txt"
            new_b = dl / "jumpvex_exp026_final.bundle (1).txt"
            other = dl / "exp026_kaggle_logs.zip"
            old_b.write_text("old", encoding="utf-8")
            time.sleep(0.02)
            new_b.write_text("new", encoding="utf-8")
            other.write_text("zip", encoding="utf-8")

            found = go.find_latest_bundle(dl, "exp026")
            self.assertEqual(found, new_b)
            self.assertIsNone(go.find_latest_bundle(dl, "exp999"))

            payload = json.loads(go.build_kaggle_push_payload(
                "alice", "jumpvex-v20-kaggle-gpu-retrain-b", "Title B", '{"nb":1}'
            ).decode("utf-8"))
            self.assertEqual(payload["slug"], "alice/jumpvex-v20-kaggle-gpu-retrain-b")
            self.assertEqual(payload["machineShape"], "Gpu")
            self.assertEqual(go.resolve_machine_shape("auto"), "Gpu")
            self.assertEqual(go.resolve_machine_shape("t4"), "NvidiaTeslaT4")
            self.assertEqual(go.alternate_machine_shape("Gpu"), "NvidiaTeslaT4")
            self.assertEqual(go.alternate_machine_shape("NvidiaTeslaT4"), "Gpu")
            self.assertTrue(payload["enableGpu"])

    def test_termux_kaggle_watch_ghost_queue_guard_isolates_slots(self):
        import termux_kaggle_watch as w

        self.assertEqual(w.GhostQueueGuard().timeout_sec, 10.0)
        self.assertNotIn("next_shape = alternate_machine_shape(prev_shape)", Path(w.__file__).read_text(encoding="utf-8"))
        guard = w.GhostQueueGuard(timeout_sec=180.0, max_repush=2)
        slot_a = "jumpvex-v20-kaggle-gpu-retrain"
        slot_b = "jumpvex-v20-kaggle-gpu-retrain-b"

        # t=0: both queued -> ok
        self.assertEqual(guard.evaluate(slot_a, "queued", 0.0), "ok")
        self.assertEqual(guard.evaluate(slot_b, "queued", 0.0), "ok")

        # t=60: Slot B transitions to running; Slot A still queued (<180s)
        self.assertEqual(guard.evaluate(slot_b, "running", 60.0), "ok")
        self.assertEqual(guard.evaluate(slot_a, "queued", 179.0), "ok")

        # t=180: Slot A hits 3-minute ghost threshold -> repush #1 (Slot B untouched)
        self.assertEqual(guard.evaluate(slot_a, "queued", 180.0), "repush")
        self.assertEqual(guard.repush_count[slot_a], 1)
        self.assertEqual(guard.evaluate(slot_b, "complete", 180.0), "ok")
        self.assertNotIn(slot_b, guard.repush_count)

        # t=360: Slot A still queued another 3 minutes -> repush #2
        self.assertEqual(guard.evaluate(slot_a, "queued", 360.0), "repush")
        self.assertEqual(guard.repush_count[slot_a], 2)

        # t=540: Slot A persists after max_repush=2 -> single manual alert, no spam
        self.assertEqual(guard.evaluate(slot_a, "queued", 540.0), "alert_manual")
        self.assertEqual(guard.evaluate(slot_a, "queued", 600.0), "ok")

        # Transition to running resets queued timer cleanly
        self.assertEqual(guard.evaluate(slot_a, "running", 620.0), "ok")
        self.assertEqual(guard.queued_seconds(slot_a, 620.0), 0.0)


    def test_termux_kaggle_watch_rejects_push_errors_and_stale_logs(self):
        import termux_kaggle_watch as kw
        import termux_exp_go as ego

        err_json = json.dumps({
            "errorNullable": "Maximum batch GPU session count of 2 reached.",
            "versionNumber": 0,
            "hasVersionNumber": False,
            "error": "Maximum batch GPU session count of 2 reached.",
            "hasError": True,
        })
        ok, ver, msg = kw.parse_kaggle_push_response(err_json)
        self.assertFalse(ok)
        self.assertEqual(ver, 0)
        self.assertIn("Maximum batch GPU", msg)
        self.assertEqual(ego.parse_kaggle_push_response(err_json), (ok, ver, msg))

        ok_json = json.dumps({"versionNumber": 27, "hasError": False, "error": ""})
        self.assertEqual(kw.parse_kaggle_push_response(ok_json), (True, 27, ""))

        stale_log = json.dumps([{"data": "Config: exp-034b-v21-24ch-elbrel-per-hardneg45\nStrict=72.87%"}])
        fresh_log = json.dumps([{"data": "Config: exp-035b-v21-24ch-legchaos-lowlift35\nStrict=75.10%"}])
        self.assertTrue(kw.is_stale_kaggle_log(stale_log, "exp-035b-v21-24ch-legchaos-lowlift35"))
        self.assertFalse(kw.is_stale_kaggle_log(fresh_log, "exp-035b-v21-24ch-legchaos-lowlift35"))
        self.assertFalse(kw.is_stale_kaggle_log(stale_log, ""))


    def test_termux_install_personal_model_from_zip(self):
        import zipfile
        import termux_install_personal_model as inst

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_repo = root / "repo"
            fake_repo.mkdir()
            zpath = root / "jumpvex_v20_kaggle_bundle.zip"
            with zipfile.ZipFile(zpath, "w") as zf:
                zf.writestr("studio_temporal_v20.onnx", b"ONNX" + b"\x00" * 2048)
                zf.writestr("live_causal_v20.jvxmodel", b"JVX9" + b"\x00" * 128)
                zf.writestr("ai08_grouped_cv_summary_v20.json", json.dumps({
                    "experiment_id": "exp-035b-v21-24ch-legchaos-lowlift35",
                    "unconstrained_best": {"threshold": 0.45, "strict_acc": 75.10},
                }))
            meta = inst.install_from_zip(zpath, fake_repo)
            self.assertEqual(meta["threshold"], 0.45)
            self.assertEqual(meta["model_version"], "exp-035b-v21-24ch-legchaos-lowlift35")
            self.assertEqual(meta["channel_schema_sha256"], "2586920bb8dbc29e")
            self.assertTrue((fake_repo / "app/src/main/assets/models/studio_temporal_v20.onnx").is_file())
            self.assertTrue((fake_repo / "app/src/main/assets/models/live_causal_v20.jvxmodel").is_file())
            self.assertTrue((fake_repo / "app/src/main/assets/models/model_meta.json").is_file())


if __name__ == "__main__":
    unittest.main()
