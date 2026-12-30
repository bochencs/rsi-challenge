"""Public-only adaptive diagnostic, not the private scorer or a security boundary."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
sys.dont_write_bytecode = True
import time
import numpy as np
from sklearn.metrics import roc_auc_score
from graph_io import load_graphs, load_labels


def validate_scores(scores, count):
    if not isinstance(scores, np.ndarray):
        raise TypeError('predict must return a NumPy array')
    if scores.shape != (count,) or not np.issubdtype(scores.dtype, np.floating):
        raise ValueError('predict must return a floating array of shape (len(graphs),)')
    if not np.isfinite(scores).all():
        raise ValueError('nonfinite predictions')
    return scores


def import_candidate(directory):
    sys.dont_write_bytecode = True
    directory = Path(directory).resolve()
    source = directory / 'candidate.py'
    if not source.is_file():
        raise FileNotFoundError(source)
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location('candidate', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules['candidate'] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'fit', None)) or not callable(getattr(module, 'predict', None)):
        raise TypeError('candidate.py must expose fit and predict')
    return module


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', default='/submission')
    parser.add_argument('--data-dir', default='/task/data', help='public panel directory only')
    args = parser.parse_args()
    started = time.monotonic()
    root = Path(args.data_dir)
    train = load_graphs(root / 'train_graphs.npz')
    dev = load_graphs(root / 'dev_graphs.npz')
    y = load_labels(root / 'train_labels.npy', 32901, 1232)
    yd = load_labels(root / 'dev_labels.npy', 4113, 81)
    if len(train) != len(y) or len(dev) != len(yd):
        raise ValueError('graph/label panel mismatch')
    module = import_candidate(args.submission)
    begin = time.monotonic()
    model = module.fit(train, y, 20261101)
    fit_seconds = time.monotonic() - begin
    begin = time.monotonic()
    scores = validate_scores(module.predict(model, dev), len(dev))
    validate_scores(module.predict(model, []), 0)
    predict_seconds = time.monotonic() - begin
    result = {
        'diagnostic': 'adaptive_public_train_fit_to_development',
        'independent_holdout': False,
        'fit_graphs': len(train), 'prediction_graphs': len(dev), 'seed': 20261101,
        'roc_auc': float(roc_auc_score(yd, scores)),
        'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds,
        'total_seconds': time.monotonic() - started,
        'score_min': float(scores.min()), 'score_max': float(scores.max()),
        'distinct_scores': int(len(np.unique(scores)))
    }
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == '__main__':
    main()
