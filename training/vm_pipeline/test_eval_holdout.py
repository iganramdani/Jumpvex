import sys
import unittest
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent
if str(PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(PIPELINE_DIR))


class TestAi04StrictHoldoutGate(unittest.TestCase):
    def test_holdout_zero_data_leakage(self) -> None:
        import eval_holdout

        dataset_dir = PIPELINE_DIR.parent / "dataset"
        leaks = eval_holdout.verify_zero_leakage(dataset_dir)
        self.assertEqual(leaks, [], f"Hold-out videos leaked into training manifests: {leaks}")

    def test_holdout_manifest_and_gt_parity(self) -> None:
        import eval_holdout

        dataset_dir = PIPELINE_DIR.parent / "dataset"
        entries = eval_holdout.load_holdout_entries(dataset_dir)
        self.assertGreaterEqual(len(entries), 15, "Hold-out set must contain at least 15 videos")
        negatives = [e for e in entries if e["gt_jumps"] == 0]
        self.assertGreaterEqual(len(negatives), 1, "Hold-out set must include >= 1 negative (0-jump) clip")

    def test_holdout_release_gate_rejects_low_strict_or_ghost_jumps(self) -> None:
        import eval_holdout

        passing = [
            {"filename": "pos1.mp4", "gt_jumps": 50, "pred_jumps": 50},
            {"filename": "pos2.mp4", "gt_jumps": 40, "pred_jumps": 39},
            {"filename": "neg1.mp4", "gt_jumps": 0, "pred_jumps": 0},
        ]
        ok_res = eval_holdout.evaluate_release_gate(passing)
        self.assertTrue(ok_res["passed"], f"Expected gate pass, got: {ok_res}")
        self.assertGreaterEqual(ok_res["strict_acc"], 94.0)
        self.assertEqual(ok_res["max_negative_fp"], 0)

        low_strict = [
            {"filename": "pos1.mp4", "gt_jumps": 50, "pred_jumps": 40},
            {"filename": "neg1.mp4", "gt_jumps": 0, "pred_jumps": 0},
        ]
        low_res = eval_holdout.evaluate_release_gate(low_strict)
        self.assertFalse(low_res["passed"], "Gate must fail when strict_acc < 94.0%")

        ghost_jump = [
            {"filename": "pos1.mp4", "gt_jumps": 100, "pred_jumps": 100},
            {"filename": "neg1.mp4", "gt_jumps": 0, "pred_jumps": 1},
        ]
        ghost_res = eval_holdout.evaluate_release_gate(ghost_jump)
        self.assertFalse(ghost_res["passed"], "Gate must fail when a 0-jump negative clip triggers false jumps")


if __name__ == "__main__":
    unittest.main()
