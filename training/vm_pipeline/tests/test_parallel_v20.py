import tempfile
import unittest
from pathlib import Path

import sys
_VM_PIPELINE_DIR = Path(__file__).resolve().parents[1]
if str(_VM_PIPELINE_DIR) not in sys.path:
    sys.path.insert(0, str(_VM_PIPELINE_DIR))

import numpy as np

from merge_oof import merge
from extract_poses import NUM_CHANNELS
from train_v18 import build_count_calibrated_targets


class ParallelTrainingTests(unittest.TestCase):
    def test_forbidden_peak_cannot_suppress_neighbor(self):
        feats = np.zeros((24, NUM_CHANNELS), np.float32)
        feats[[6, 9], 0] = [1, 2]
        forbidden = np.arange(24) == 9
        targets = build_count_calibrated_targets(dict(feats=feats, gt_jumps=1, is_ijrc=0,
                                                      forbidden_centers=forbidden))
        self.assertEqual(targets[6, 0], 1)
        self.assertEqual(targets[9, 0], 0)

    def test_shard_must_match_fold_and_be_finite(self):
        records = [dict(name=str(i), ts=[0]) for i in range(5)]
        folds = [([], [i]) for i in range(5)]
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for i in range(5):
                np.savez(directory / f'oof_fold_{i}.npz', **{str(i): np.zeros((1, 19), np.float32)})
            self.assertEqual(len(merge(records, folds, directory)), 5)
            for name, value in [('0', np.nan), ('1', 0)]:
                np.savez(directory / 'oof_fold_0.npz', **{name: np.full((1, 19), value, np.float32)})
                with self.assertRaises(ValueError):
                    merge(records, folds, directory)
