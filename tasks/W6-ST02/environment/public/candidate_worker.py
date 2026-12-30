"""W6-ST02 adapter, executed only inside the supplied CPU worker boundary.

Assembly must install the EXACT supplied data_protocol.py in /runner and use
unchanged cpu_worker.py in the trusted parent. RootFactory itself installs only
worker.py. No replacement isolation or transport implementation is supplied here.

Wire protocol: hello -> hello; fit -> fit_ok; update with numeric lists named
values, stream_ids, elapsed_seconds -> update_ok with boolean list alarms;
done -> done. fit occurs once. /input/train.npz contains ONLY the four legal
fit arrays, never groups, evaluation arrays, filenames, or evaluation windows.
Parent independently validates every response and the full causal schedule.
The parent must enforce the single cumulative deadline and cleanup, not this
adapter. Its library snapshot must be pristine and contain no private assets.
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


def numeric_vector(request, key, dtype):
    raw = request[key]
    if not isinstance(raw, list):
        raise ValueError('vector required')
    if dtype == np.int64:
        if any(type(v) is not int for v in raw):
            raise ValueError('integer vector required')
    else:
        if any(type(v) not in (float, int) for v in raw):
            raise ValueError('numeric vector required')
    result = np.asarray(raw, dtype=dtype)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError('invalid vector')
    return result


model = None
fitted = False
while True:
    try:
        request = json.loads(channel.receive(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError()))
        op = request['op']
        if op == 'hello' and not fitted:
            channel.send({'status': 'hello'})
        elif op == 'fit' and not fitted:
            keys = ('values', 'timestamps', 'offsets', 'windows')
            with np.load('/input/train.npz', allow_pickle=False) as data:
                if set(data.files) != set(keys):
                    raise ValueError('illegal staged keys')
                training = {key: data[key].copy() for key in keys}
            import candidate
            model = candidate.fit(training, seed=1729)
            if not callable(getattr(model, 'update', None)):
                raise TypeError('update missing')
            fitted = True
            channel.send({'status': 'fit_ok'})
        elif op == 'update' and fitted:
            values = numeric_vector(request, 'values', np.float64)
            ids = numeric_vector(request, 'stream_ids', np.int64)
            elapsed = numeric_vector(request, 'elapsed_seconds', np.int64)
            if ids.shape != values.shape or elapsed.shape != values.shape:
                raise ValueError('shape mismatch')
            if len(np.unique(ids)) != len(ids) or np.any(elapsed < 0):
                raise ValueError('invalid current round')
            alarms = model.update(values, ids, elapsed)
            if not isinstance(alarms, np.ndarray) or alarms.dtype != np.dtype('bool') or alarms.shape != values.shape:
                channel.send({'status': 'invalid_alarms'})
                break
            channel.send({'status': 'update_ok', 'alarms': alarms.tolist()})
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
