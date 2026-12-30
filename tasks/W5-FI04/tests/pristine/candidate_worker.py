"""Trusted W5-FI04 API adapter, executed only inside the supplied CPU worker root.

The caller must install the unchanged supplied data_protocol.py beside this
file, and launch it using the unchanged supplied cpu_worker.py primitive.
Do not import this adapter in the scoring parent.

Protocol (framed JSON through Channel):
  hello -> hello
  fit -> fit_ok, once; reads only /input/train.npz['days'] and
         /input/feature_names.json; calls candidate.fit(days, names, seed=1729)
  reset -> reset_ok, before each date's two-asset batch; optional model.reset()
  action, state: numeric (n,10) -> action_ok, actions: numeric (n,)
  done -> done
Failures return candidate_error or invalid_actions and terminate the adapter.
All responses are untrusted; the parent must independently validate them.

Training days: float64 (N,24,6), ordered columns
open, high, low, close, volume, asset_is_eth.
State: float64 (n,10), ordered columns
hour_div23, remaining_divQ, currentopen_divarrival,
previousclose_divarrival, previoushourvolume_divQ, previousdayvolume_divQ,
previousdayRV, asset_is_eth, previousfilled_divQ,
cumulativepaid_divQarrival.
Actions are finite fractions of remaining quantity in [0,1]. The parent alone
owns current-hour realized volume, fills, payments, terminal completion and
metrics. No evaluation bars, dates, targets, paths or rewards are accepted here.
Dependencies: Python 3.12.3 and numpy 2.2.6. No training runs at import of candidate.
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
started_day = False
FEATURES = ['open', 'high', 'low', 'close', 'volume', 'asset_is_eth']

while True:
    try:
        request = json.loads(channel.receive())
        if not isinstance(request, dict):
            raise ValueError('request')
        op = request['op']
        if op == 'hello':
            channel.send({'status': 'hello'})
        elif op == 'fit' and not fitted:
            with np.load('/input/train.npz', allow_pickle=False) as data:
                days = data['days'].copy()
            with open('/input/feature_names.json', encoding='utf-8') as handle:
                names = json.load(handle)
            if names != FEATURES:
                raise ValueError('feature order')
            if days.dtype != np.dtype('float64') or days.ndim != 3 or days.shape[1:] != (24, 6):
                raise ValueError('training shape')
            if not len(days) or not np.isfinite(days).all():
                raise ValueError('training values')
            import candidate
            model = candidate.fit(days, names, seed=1729)
            if not callable(getattr(model, 'action', None)):
                raise TypeError('model.action missing')
            fitted = True
            channel.send({'status': 'fit_ok'})
        elif op == 'reset' and fitted:
            resetter = getattr(model, 'reset', None)
            if resetter is not None:
                if not callable(resetter):
                    raise TypeError('reset is not callable')
                resetter()
            started_day = True
            channel.send({'status': 'reset_ok'})
        elif op == 'action' and fitted and started_day:
            raw = np.asarray(request['state'])
            if raw.dtype.kind not in 'fiu' or raw.ndim != 2 or raw.shape[1] != 10 or len(raw) == 0:
                raise ValueError('state schema')
            state = raw.astype(np.float64, copy=False)
            if not np.isfinite(state).all():
                raise ValueError('state values')
            actions = np.asarray(model.action(state))
            if actions.shape != (len(state),) or actions.dtype.kind not in 'fiu':
                channel.send({'status': 'invalid_actions'})
                break
            with np.errstate(over='ignore', invalid='ignore'):
                actions = actions.astype(np.float64, copy=False)
            if not np.isfinite(actions).all() or np.any(actions < 0.0) or np.any(actions > 1.0):
                channel.send({'status': 'invalid_actions'})
                break
            channel.send({'status': 'action_ok', 'actions': actions.tolist()})
        elif op == 'done':
            channel.send({'status': 'done'})
            break
        else:
            raise ValueError('API sequence')
    except EOFError:
        break
    except BaseException:
        # Never promote candidate exception strings or tracebacks to the parent.
        channel.send({'status': 'candidate_error'})
        break
