#!/usr/bin/env python3
"""Export the public smoothed positive-item-popularity baseline."""
import argparse
import json
import os
from pathlib import Path
import tempfile

import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path, default=Path(__file__).resolve().parent / 'data')
    parser.add_argument('--output', type=Path, default=Path('/submission/model.npz'))
    args = parser.parse_args()
    with (args.data_root / 'metadata.json').open(encoding='utf-8') as handle:
        metadata = json.load(handle)
    n_users = int(metadata['n_users'])
    n_items = int(metadata['n_items'])
    train = np.load(args.data_root / 'train.npy', allow_pickle=False)
    if train.dtype != np.dtype('int64') or train.shape != (int(metadata['train_rows']), 4):
        raise ValueError('Unexpected training array schema')
    if n_users != 6040 or n_items != 3633:
        raise ValueError('Unexpected catalog metadata')
    if np.any((train[:, 1] < 0) | (train[:, 1] >= n_items)):
        raise ValueError('Training item index outside catalog')
    counts = np.bincount(train[train[:, 2] >= 4, 1], minlength=n_items)
    arrays = {
        'user_factors': np.zeros((n_users, 32), dtype=np.float32),
        'item_factors': np.zeros((n_items, 32), dtype=np.float32),
        'history_factors': np.zeros((n_items, 32), dtype=np.float32),
        'item_bias': np.log1p(counts).astype(np.float32),
        'position_weights': np.ones(50, dtype=np.float32),
        'rating_weights': np.ones(5, dtype=np.float32),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=args.output.parent, prefix='.starter-', suffix='.npz', delete=False) as handle:
            temporary = Path(handle.name)
            np.savez(handle, **arrays)
        os.replace(temporary, args.output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(json.dumps({'artifact': str(args.output), 'baseline': 'log1p_positive_counts', 'dimension': 32}))


if __name__ == '__main__':
    main()
