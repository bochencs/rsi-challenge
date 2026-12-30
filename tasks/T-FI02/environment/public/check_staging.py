import csv
import hashlib
import json
from pathlib import Path
import numpy as np


def main():
    root = Path('/task')
    manifest = json.loads((root / 'public/data_manifest.json').read_text())
    if manifest.get('status') != 'staged':
        raise RuntimeError('Canonical data not staged; run the author-side preparation first')
    expected_names = {'synthetic_train.npz', 'synthetic_dev.npz', 'uci_control_public.csv'}
    if set(manifest['files']) != expected_names:
        raise RuntimeError('Unexpected staged file list')
    for name, evidence in manifest['files'].items():
        path = root / 'data' / name
        if hashlib.sha256(path.read_bytes()).hexdigest() != evidence['sha256']:
            raise RuntimeError(f'Hash mismatch: {name}')
        if path.stat().st_size != evidence['size_bytes']:
            raise RuntimeError(f'Size mismatch: {name}')
    for name in ['synthetic_train.npz', 'synthetic_dev.npz']:
        with np.load(root / 'data' / name, allow_pickle=False) as a:
            if a['targets'].shape != (2, 1200, 48) or a['targets'].dtype != np.float64:
                raise RuntimeError('Noncanonical synthetic target shape/dtype')
            if not np.isfinite(a['targets']).all():
                raise RuntimeError('Nonfinite synthetic targets')
            if a['asset_ids'].tolist() != [f'A{i:02d}' for i in range(48)]:
                raise RuntimeError('Unexpected asset order')
            if not np.array_equal(a['origins'], np.arange(1, 1201)):
                raise RuntimeError('Unexpected origin clock')
            n = len(a['rec_value'])
            if any(len(a[k]) != n for k in ['rec_panel', 'rec_asset', 'rec_event', 'rec_available']):
                raise RuntimeError('Unequal record columns')
            if not np.isfinite(a['rec_value']).all():
                raise RuntimeError('Nonfinite observations')
            for p in range(2):
                use = a['rec_panel'] == p
                t, v, asset = a['rec_event'][use], a['rec_available'][use], a['rec_asset'][use]
                if np.any((t < 1) | (t > 1200) | (asset < 0) | (asset >= 48)):
                    raise RuntimeError('Invalid record index')
                if np.any((v - t < 1) | (v - t > 3)):
                    raise RuntimeError('Invalid reporting delay')
                if not np.array_equal(np.lexsort((asset, t, v)), np.arange(len(t))):
                    raise RuntimeError('Records not ordered')
                if not np.array_equal(a['rec_value'][use], a['targets'][p, t - 1, asset]):
                    raise RuntimeError('Record value differs from its event target')
                if len(np.unique((t - 1) * 48 + asset)) != len(t):
                    raise RuntimeError('Duplicate record')
            if np.any((a['rec_panel'] < 0) | (a['rec_panel'] >= 2)):
                raise RuntimeError('Invalid panel index')
    with (root / 'data/uci_control_public.csv').open(newline='') as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != ['event_time', 'date', 'SP', 'DAX', 'FTSE', 'NIKKEI', 'BOVESPA', 'EU', 'EM']:
            raise RuntimeError('Unexpected UCI columns')
        rows = list(reader)
    if len(rows) != 400 or rows[0]['date'] != '2009-01-05':
        raise RuntimeError('Unexpected UCI public rows')
    for i, row in enumerate(rows, 1):
        if int(row['event_time']) != i:
            raise RuntimeError('Unexpected UCI row clock')
        if not all(np.isfinite(float(row[a])) for a in reader.fieldnames[2:]):
            raise RuntimeError('Nonfinite UCI control')
    if any(rows[i]['date'] >= rows[i + 1]['date'] for i in range(399)):
        raise RuntimeError('UCI dates not chronological')


if __name__ == '__main__':
    main()
