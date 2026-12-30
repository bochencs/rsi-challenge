"""Trusted FI03 adapter, executed only inside the supplied worker root.

The caller must install the unchanged supplied data_protocol.py alongside
this file, and launch it through the unchanged supplied cpu_worker.py.
This adapter does not implement isolation, metrics, reward or data selection.

Framed JSON protocol:
  hello -> hello
  fit -> fit_ok: reads only /input/train.npz and feature_names.json once
  predict, X: rectangular numeric (n,11) -> predict_ok, predictions: (n,3)
  done -> done and exit
Any candidate/API exception -> candidate_error and exit.
Malformed forecast values -> invalid_predictions and exit.
There is deliberately no observe, label-feedback, private-path or export API.
The trusted parent must independently validate predictions and calculate loss.
"""
import os
import sys

for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
            'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[key] = '4'
sys.path.insert(0, '/runner')
from data_protocol import Channel

channel = Channel()
import json
import numpy as np

sys.path.insert(0, '/submission')
model = None
fitted = False

while True:
    try:
        request = json.loads(channel.receive())
        if not isinstance(request, dict):
            raise ValueError('request type')
        op = request.get('op')
        if op == 'hello':
            channel.send({'status': 'hello'})
        elif op == 'fit' and not fitted:
            with np.load('/input/train.npz', allow_pickle=False) as data:
                X, y = data['X'].copy(), data['y'].copy()
            with open('/input/feature_names.json', encoding='utf-8') as handle:
                names = json.load(handle)
            if X.dtype != np.dtype('float64') or y.dtype != np.dtype('float64'):
                raise ValueError('training dtype')
            if X.ndim != 2 or X.shape[1] != 11 or y.shape != (len(X),):
                raise ValueError('training shape')
            if not np.isfinite(X).all() or not np.isfinite(y).all() or np.any(y < 0):
                raise ValueError('training values')
            if not isinstance(names, list) or len(names) != 11:
                raise ValueError('feature names')
            import candidate
            model = candidate.fit(X, y, names, seed=1729)
            if not callable(getattr(model, 'predict', None)):
                raise TypeError('model.predict missing')
            fitted = True
            channel.send({'status': 'fit_ok'})
        elif op == 'predict' and fitted:
            X = np.asarray(request['X'], dtype=np.float64)
            if X.size == 0 and X.shape == (0,):
                X = X.reshape(0, 11)
            if X.ndim != 2 or X.shape[1] != 11 or not np.isfinite(X).all():
                raise ValueError('inference features')
            predictions = np.asarray(model.predict(X))
            if (predictions.dtype != np.dtype('float64') or
                    predictions.shape != (len(X), 3) or
                    not np.isfinite(predictions).all() or
                    np.any(predictions < 0) or
                    np.any(predictions[:, 1:] < predictions[:, :-1])):
                channel.send({'status': 'invalid_predictions'})
                break
            channel.send({'status': 'predict_ok', 'predictions': predictions.tolist()})
        elif op == 'done':
            channel.send({'status': 'done'})
            break
        else:
            raise ValueError('API sequence')
    except EOFError:
        break
    except BaseException:
        channel.send({'status': 'candidate_error'})
        break
