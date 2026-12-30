"""ST04 API adapter, executed only inside the supplied CPU worker boundary.

The caller must install the supplied, UNCHANGED data_protocol.py beside this
file in /runner, and use the supplied UNCHANGED cpu_worker.py in the trusted
parent. This adapter is not itself a sandbox or a trusted metric engine.

Parent staging contract: /input/train.npz contains exactly X,T,Y,p, with
float64 X of shape (18000,23) for dev or (24000,23) for final; the other
arrays have shape (n,), binary T/Y, and p=.5. No IDs or oracle arrays may be
staged. /input/feature_names.json contains the ordered 23 feature names.
The parent sends only held-out X for inference. It retains held-out factual
labels, IDs, potential means, ranking, treatment budget, and all metrics.

JSON requests over the supplied framed channel:
  {op: hello} -> {status: hello}
  {op: fit} -> {status: fit_ok}
  {op: score, X: numeric n-by-23 matrix} -> {status: score_ok, scores: [...]}
  {op: done} -> {status: done}
No outcome-observation or oracle operation exists. The parent owns the
single cumulative 1050-second deadline, four-CPU affinity, and cleanup.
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
FEATURES = ['LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
            'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
            'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5',
            'BILL_AMT6', 'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4',
            'PAY_AMT5', 'PAY_AMT6']


def reject_constant(value):
    raise ValueError('nonfinite JSON')


model = None
fitted = False
while True:
    try:
        request = json.loads(channel.receive(), parse_constant=reject_constant)
        op = request['op']
        if op == 'hello':
            channel.send({'status': 'hello'})
        elif op == 'fit' and not fitted:
            with np.load('/input/train.npz', allow_pickle=False) as data:
                if set(data.files) != {'X', 'T', 'Y', 'p'}:
                    raise ValueError('fit asset keys')
                X, T, Y, p = (data[k].copy() for k in ('X', 'T', 'Y', 'p'))
            with open('/input/feature_names.json', encoding='utf-8') as handle:
                names = json.load(handle)
            if names != FEATURES or X.shape not in ((18000, 23), (24000, 23)):
                raise ValueError('fit asset shape')
            if X.dtype != np.dtype('float64') or not np.isfinite(X).all():
                raise ValueError('fit asset features')
            if any(a.shape != (len(X),) for a in (T, Y, p)):
                raise ValueError('fit asset vector shapes')
            if not np.isin(T, [0, 1]).all() or not np.isin(Y, [0, 1]).all():
                raise ValueError('fit asset binary values')
            if not np.all(p == 0.5):
                raise ValueError('fit asset propensity')
            import candidate
            model = candidate.fit(X, T, Y, p, names, seed=1729)
            if not callable(getattr(model, 'score', None)):
                raise TypeError('model.score missing')
            fitted = True
            channel.send({'status': 'fit_ok'})
        elif op == 'score' and fitted:
            X = np.asarray(request['X'], dtype=np.float64)
            if X.size == 0 and X.shape == (0,):
                X = X.reshape(0, 23)
            if X.ndim != 2 or X.shape[1] != 23 or not np.isfinite(X).all():
                raise ValueError('inference feature schema')
            scores = np.asarray(model.score(X))
            if (scores.shape != (len(X),) or scores.dtype != np.dtype('float64')
                    or not np.isfinite(scores).all()):
                channel.send({'status': 'invalid_scores'})
                break
            channel.send({'status': 'score_ok', 'scores': scores.tolist()})
        elif op == 'done':
            channel.send({'status': 'done'})
            break
        else:
            raise ValueError('API sequence')
    except EOFError:
        break
    except BaseException:
        # No candidate-controlled exception text is promoted to feedback.
        channel.send({'status': 'candidate_error'})
        break
