"""Merge validated Studio logits from the five training workers."""
import argparse
from pathlib import Path

import numpy as np

from train_v20 import load_features_v18, load_verified_groups_map, validate_training_sources


def merge(records, folds, directory):
    scores = {}
    for fold, (_, validation) in enumerate(folds):
        expected = {records[i]['name']: len(records[i]['ts']) for i in validation
                    if not records[i]['name'].endswith('#mlkit')}
        with np.load(directory / f'oof_fold_{fold}.npz', allow_pickle=False) as shard:
            if sorted(shard.files) != sorted(expected) or scores.keys() & expected.keys():
                raise ValueError(f'Unexpected or duplicate validation records in fold {fold}')
            for name, length in expected.items():
                logits = shard[name]
                if logits.dtype != np.float32 or logits.shape != (length, 19) or not np.isfinite(logits).all():
                    raise ValueError(f'Invalid logits for {name}')
                scores[name] = logits
    if set(scores) != {r['name'] for r in records if not r['name'].endswith('#mlkit')}:
        raise ValueError('Incomplete OOF coverage')
    return scores


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    dataset = Path('training/dataset')
    records = load_features_v18(args.features)
    folds = validate_training_sources(records, load_verified_groups_map(dataset / 'verified_groups.csv'), dataset)
    np.savez_compressed(args.output, **merge(records, folds, args.directory))
