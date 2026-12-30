"""Independent public-only development evaluator; not a private holdout.

This file may be run from the author checkout using only public /task/data.
It does not replace or modify the frozen /task/public/develop.py. As documented
for that public runner, this direct execution path is not a security boundary.
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import PUBLIC, identities, graph_audit, label_audit, decode_scores, pooled_metrics
from worker import graphs, encode_scores


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--submission', default='/submission')
    p.add_argument('--data-dir', default='/task/data')
    args = p.parse_args()
    started = time.monotonic()
    root = Path(args.data_dir)
    assets = identities(root, PUBLIC)
    graph_audit(root / 'train_graphs.npz', 32901, 830936, 1779606)
    graph_audit(root / 'dev_graphs.npz', 4113, 114300, 251116)
    y = label_audit(root / 'train_labels.npy', 32901, 1232)
    yd = label_audit(root / 'dev_labels.npy', 4113, 81)
    train, query = graphs(root / 'train_graphs.npz'), graphs(root / 'dev_graphs.npz')
    directory = Path(args.submission).resolve()
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location('candidate', directory / 'candidate.py')
    candidate = importlib.util.module_from_spec(spec)
    sys.modules['candidate'] = candidate
    spec.loader.exec_module(candidate)
    begin = time.monotonic()
    model = candidate.fit(train, y, 20261101)
    fit_seconds = time.monotonic() - begin
    begin = time.monotonic()
    response = encode_scores(candidate.predict(model, query), len(query))
    encode_scores(candidate.predict(model, []), 0)
    predict_seconds = time.monotonic() - begin
    response.update(status='predicted', empty_count=0)
    metrics = pooled_metrics(yd, decode_scores(response, len(query)))
    print(json.dumps({'task_id': 'CPU-M01', 'diagnostic': 'adaptive_public_train_fit_to_development',
                      'independent_holdout': False, 'seed': 20261101, 'fit_graphs': len(train),
                      'metrics': metrics, 'fit_seconds': fit_seconds, 'predict_seconds': predict_seconds,
                      'total_seconds': time.monotonic() - started, 'asset_identity': assets},
                     sort_keys=True, allow_nan=False))

if __name__ == '__main__':
    main()
