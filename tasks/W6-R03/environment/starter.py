#!/usr/bin/env python3
"""Full-data naive click-rate baseline; exports only the required JSON model."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[_name] = '8'

import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingRegressor
from threadpoolctl import threadpool_limits


N_DOCUMENTS = 723412
N_QUERIES = 6000
MAX_BYTES = 16 * 1024 * 1024


def load_training(path):
    specs = {
        'features': (np.dtype('float32'), (N_DOCUMENTS, 136)),
        'offsets': (np.dtype('int64'), (N_QUERIES + 1,)),
        'query_ids': (np.dtype('int64'), (N_QUERIES,)),
        'position': (np.dtype('int32'), (N_DOCUMENTS,)),
        'propensity': (np.dtype('float64'), (N_DOCUMENTS,)),
        'clicks': (np.dtype('int16'), (N_DOCUMENTS,)),
        'impressions': (np.dtype('int16'), (N_DOCUMENTS,)),
    }
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != set(specs):
            raise ValueError('Training archive does not have exactly the public training fields')
        data = {key: archive[key] for key in specs}
    for key, (dtype, shape) in specs.items():
        if data[key].dtype != dtype or data[key].shape != shape:
            raise ValueError(f'Unexpected dtype/shape for {key}: {data[key].dtype}, {data[key].shape}')
    x = data['features']
    if not np.isfinite(x).all() or np.min(x) < 0 or np.max(x) > 1:
        raise ValueError('Features must be finite and within [0,1]')
    offsets = data['offsets']
    if offsets[0] != 0 or offsets[-1] != N_DOCUMENTS or not np.all(np.diff(offsets) > 0):
        raise ValueError('Invalid query offsets')
    if np.unique(data['query_ids']).size != N_QUERIES:
        raise ValueError('Query identifiers must be distinct')
    positions = data['position']
    for start, stop in zip(offsets[:-1], offsets[1:]):
        if not np.array_equal(np.sort(positions[start:stop]), np.arange(1, stop - start + 1)):
            raise ValueError('Logged positions must be a per-query permutation')
    p = data['propensity']
    if not np.isfinite(p).all() or not np.allclose(
        p, np.maximum(0.03, positions.astype(np.float64) ** -0.8), rtol=1e-12, atol=1e-14
    ):
        raise ValueError('Propensities disagree with the documented examination mechanism')
    if not np.all(data['impressions'] == 8):
        raise ValueError('Expected eight impressions for every document')
    if np.any(data['clicks'] < 0) or np.any(data['clicks'] > 8):
        raise ValueError('Invalid click counts')
    return x, data['clicks'].astype(np.float64) / data['impressions'], p


def export_model(estimator):
    baseline = np.asarray(estimator._baseline_prediction)
    if baseline.size != 1:
        raise ValueError('Expected scalar regressor baseline')
    model = {
        'schema_version': 1,
        'base_score': float(baseline.reshape(-1)[0]),
        'linear': [0.0] * 136,
        'trees': [],
    }
    for iteration in estimator._predictors:
        if len(iteration) != 1:
            raise ValueError('Expected one tree per regression iteration')
        nodes = iteration[0].nodes
        if not 1 <= len(nodes) <= 511:
            raise ValueError('Tree exceeds the node budget')
        tree = {key: [] for key in ('left', 'right', 'feature', 'threshold', 'value')}
        for node in nodes:
            leaf = bool(node['is_leaf'])
            if not leaf and bool(node['is_categorical']):
                raise ValueError('Categorical splits cannot be exported')
            tree['left'].append(-1 if leaf else int(node['left']))
            tree['right'].append(-1 if leaf else int(node['right']))
            tree['feature'].append(-1 if leaf else int(node['feature_idx']))
            tree['threshold'].append(0.0 if leaf else float(node['num_threshold']))
            # sklearn 1.7.2 stores learning-rate-scaled predictor leaf values.
            tree['value'].append(float(node['value']) if leaf else 0.0)
        stack = [(0, 0)]
        seen = set()
        while stack:
            index, depth = stack.pop()
            if index in seen or not 0 <= index < len(nodes) or depth > 8:
                raise ValueError('Invalid exported tree topology or depth')
            seen.add(index)
            if tree['left'][index] != -1:
                if not 0 <= tree['feature'][index] < 136:
                    raise ValueError('Invalid split feature')
                stack.extend(((tree['left'][index], depth + 1), (tree['right'][index], depth + 1)))
        if len(seen) != len(nodes):
            raise ValueError('Export contains unreachable nodes')
        model['trees'].append(tree)
    if len(model['trees']) > 512:
        raise ValueError('Too many trees')
    return model


def predict_export(model, x):
    x = np.asarray(x, dtype=np.float64)
    scores = np.full(len(x), model['base_score'], dtype=np.float64)
    scores += x @ np.asarray(model['linear'], dtype=np.float64)
    for tree in model['trees']:
        for row in range(len(x)):
            node = 0
            while tree['left'][node] != -1:
                node = (tree['left'][node] if x[row, tree['feature'][node]] <= tree['threshold'][node]
                        else tree['right'][node])
            scores[row] += tree['value'][node]
    return scores


def write_model(model, output):
    payload = json.dumps(model, allow_nan=False, separators=(',', ':')).encode('utf-8')
    if len(payload) > MAX_BYTES:
        raise ValueError('Export exceeds 16 MiB')
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='wb', dir=output.parent, prefix='.starter-model-', delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, output)
        temporary = None
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    print(json.dumps({'model_path': str(output), 'bytes': len(payload),
                      'sha256': hashlib.sha256(payload).hexdigest(), 'trees': len(model['trees'])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, default=Path(__file__).resolve().parent / 'data' / 'train.npz')
    parser.add_argument('--output', type=Path, default=Path('/submission/model.json'))
    args = parser.parse_args()
    if sklearn.__version__ != '1.7.2':
        raise RuntimeError('This exporter requires scikit-learn 1.7.2')
    x, click_rate, _ = load_training(args.train)
    estimator = HistGradientBoostingRegressor(
        max_iter=32, max_leaf_nodes=15, learning_rate=0.1, max_depth=6,
        random_state=1729, early_stopping=False, categorical_features=None,
    )
    with threadpool_limits(limits=8):
        estimator.fit(x, click_rate)
        model = export_model(estimator)
        probe = x[np.linspace(0, len(x) - 1, 1024, dtype=np.int64)]
        actual = predict_export(model, probe)
        expected = estimator.predict(probe)
        if not np.isfinite(actual).all():
            raise ValueError('Nonfinite exported probe scores')
        np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
    write_model(model, args.output)


if __name__ == '__main__':
    main()
