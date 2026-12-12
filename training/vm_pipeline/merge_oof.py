"""Merge validated Studio logits from the five training workers."""
import argparse
import json
from pathlib import Path

import numpy as np

from train_v20 import filter_ijrc_records, load_features_v18, load_verified_groups_map, validate_training_sources


def resolve_exclude_ijrc(cli_flag: bool | None, config_path: Path | None) -> bool:
    if cli_flag is not None:
        return bool(cli_flag)
    if config_path is not None:
        raw_cfg = json.loads(config_path.read_text(encoding='utf-8'))
        return bool((raw_cfg.get('training') or {}).get('exclude_ijrc', False))
    return False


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


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('features', type=Path)
    parser.add_argument('directory', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--config', type=Path, default=None,
                        help='Optional experiment config JSON (reads training.exclude_ijrc if present)')
    parser.add_argument('--exclude-ijrc', action=argparse.BooleanOptionalAction, default=None,
                        help='Exclude IJRC sprint videos (is_ijrc==1) to match Pure Freestyle folds')
    parser.add_argument('--dataset-dir', type=Path, default=Path('training/dataset'))
    args = parser.parse_args(argv)
    dataset = args.dataset_dir
    records = load_features_v18(args.features)
    exclude_ijrc = resolve_exclude_ijrc(args.exclude_ijrc, args.config)
    if exclude_ijrc:
        records, n_excluded = filter_ijrc_records(records, exclude_ijrc=True)
        print(f'[merge_oof] Excluded {n_excluded} IJRC records (is_ijrc==1); {len(records)} records remaining', flush=True)
    folds = validate_training_sources(records, load_verified_groups_map(dataset / 'verified_groups.csv'), dataset)
    np.savez_compressed(args.output, **merge(records, folds, args.directory))


if __name__ == '__main__':
    main()
