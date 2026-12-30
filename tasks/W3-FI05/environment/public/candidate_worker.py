"""Data-only W3-FI05 worker; not an evaluator or a sandbox implementation.

Pinned host runtime: Python==3.12.3, numpy==2.2.6,
scikit-learn==1.7.2. No pandas pickle decoding occurs here.

The trusted parent must launch this inside the supplied dropped-UID/chroot
isolation, stage immutable train.npz and feature_names.json, and expose ONLY
candidate sources plus permitted runtime files. For final, staged train.npz
contains the parent-created concatenation of public train and public dev.
Never mount final.npz, parent targets, credentials, or grader files here.
The parent owns the single 1050-second lifecycle deadline, transport limits,
diagnostic bounds, process-tree cleanup, target rows, review budget, tie
breaking, metric calculation, and infrastructure/error classification.
This worker does not enforce those security or evaluation responsibilities.

CLI:
  python candidate_worker.py --submission /submission \
      --train /task/data/train.npz \
      --feature-names /task/public/feature_names.json

Channel is the supplied 4-byte network-order length + UTF-8 JSON framing,
maximum 16 MiB per message. Commands, in order:
  {"op":"fit"}                         -> {"ok":true}
  {"op":"score","X":[[six numbers],...]} -> {"ok":true,"scores":[...]}
  {"op":"observe","X":[...],"y":[0,1,...]} -> {"ok":true}
  {"op":"close"}                       -> {"ok":true}, then exit
Fit occurs exactly once. Zero or more score/observe commands follow.
Feature names are a JSON array of the six names, in contract order. Empty
X lists mean shape (0,6). observe is optional on the returned model.
Errors return {"ok":false,"error":...} and exit nonzero. No labels, row IDs,
review selections, metrics, serialized models, or executable payloads cross
this protocol. Only this worker imports the submission.
"""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import struct
import sys

# Bound native pools before importing numpy or any submitted code. Estimators
# can still explicitly use up to four Python/joblib worker threads.
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
              'BLIS_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
              'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '1'
os.environ['OMP_DYNAMIC'] = 'FALSE'

MAX_MESSAGE = 16 * 1024 * 1024
HEADER = struct.Struct('!I')


class Channel:
    def __init__(self):
        self.input = sys.stdin.buffer
        self.output = os.fdopen(os.dup(1), 'wb', buffering=0)
        os.dup2(2, 1)

    def _read(self, count):
        result = bytearray()
        while len(result) < count:
            data = self.input.read(count - len(result))
            if not data:
                raise EOFError()
            result.extend(data)
        return bytes(result)

    def receive(self):
        size = HEADER.unpack(self._read(HEADER.size))[0]
        if size > MAX_MESSAGE:
            raise ValueError('message size')
        return self._read(size)

    def send(self, payload):
        raw = json.dumps(payload, allow_nan=False, separators=(',', ':')).encode()
        if len(raw) > MAX_MESSAGE:
            raise ValueError('message size')
        packet = memoryview(HEADER.pack(len(raw)) + raw)
        offset = 0
        while offset < len(packet):
            sent = self.output.write(packet[offset:])
            if not sent:
                raise BrokenPipeError('protocol stream closed')
            offset += sent


FEATURE_NAMES = [
    'TX_AMOUNT', 'TX_TIME_SECONDS', 'TX_TIME_DAYS',
    'CUSTOMER_ID', 'TERMINAL_ID', 'TRANSACTION_ID',
]


def reject_constant(value):
    raise ValueError('nonfinite JSON constant: ' + value)


def matrix(value, np):
    if not isinstance(value, list):
        raise ValueError('X must be an array of rows')
    if not value:
        return np.empty((0, 6), dtype=np.float64)
    for row in value:
        if not isinstance(row, list) or len(row) != 6:
            raise ValueError('X must have six columns')
        if any(type(v) not in (int, float) for v in row):
            raise ValueError('X must be numeric')
    result = np.asarray(value, dtype=np.float64)
    if not np.isfinite(result).all():
        raise ValueError('nonfinite X')
    return result


def labels(value, count, np):
    if not isinstance(value, list) or len(value) != count:
        raise ValueError('y length')
    if any(type(v) is not int or v not in (0, 1) for v in value):
        raise ValueError('y must contain binary integers')
    return np.asarray(value, dtype=np.int64)


def load_training(train_path, names_path, np):
    names = json.loads(Path(names_path).read_text(encoding='utf-8'))
    if names != FEATURE_NAMES:
        raise ValueError('staged feature names do not match contract')
    with np.load(train_path, allow_pickle=False) as data:
        if set(data.files) != {'X', 'y', 'ids', 'days'}:
            raise ValueError('staged training schema')
        X = data['X']
        y = data['y']
        if X.dtype != np.dtype('float64') or X.ndim != 2 or X.shape[1] != 6:
            raise ValueError('staged training X schema')
        if y.dtype != np.dtype('int64') or y.shape != (len(X),):
            raise ValueError('staged training y schema')
        if not len(X) or not np.isfinite(X).all() or not np.isin(y, [0, 1]).all():
            raise ValueError('staged training values')
    return X, y, names


def import_candidate(directory):
    directory = Path(directory).resolve(strict=True)
    path = directory / 'candidate.py'
    if not path.is_file():
        raise ValueError('candidate.py is missing')
    sys.path.insert(0, str(directory))
    spec = importlib.util.spec_from_file_location('candidate', path)
    if spec is None or spec.loader is None:
        raise ValueError('cannot load candidate.py')
    module = importlib.util.module_from_spec(spec)
    sys.modules['candidate'] = module
    spec.loader.exec_module(module)
    if not callable(getattr(module, 'fit', None)):
        raise ValueError('candidate.fit is not callable')
    return module


def run(channel, args):
    import numpy as np
    model = None
    fitted = False
    while True:
        try:
            raw = channel.receive()
        except EOFError:
            return
        command = json.loads(raw.decode('utf-8'), parse_constant=reject_constant)
        if not isinstance(command, dict):
            raise ValueError('command must be an object')
        op = command.get('op')
        if op == 'close':
            if set(command) != {'op'}:
                raise ValueError('close schema')
            channel.send({'ok': True})
            return
        if op == 'fit':
            if fitted or set(command) != {'op'}:
                raise ValueError('fit must occur exactly once, without payload')
            X, y, names = load_training(args.train, args.feature_names, np)
            module = import_candidate(args.submission)
            model = module.fit(X, y, names, seed=1729)
            if not callable(getattr(model, 'score', None)):
                raise ValueError('fit result must have callable score')
            observer = getattr(model, 'observe', None)
            if observer is not None and not callable(observer):
                raise ValueError('observe must be callable when present')
            fitted = True
            del X, y
            channel.send({'ok': True})
        elif op == 'score':
            if not fitted or set(command) != {'op', 'X'}:
                raise ValueError('score schema or order')
            X = matrix(command['X'], np)
            result = np.asarray(model.score(X))
            if result.shape != (len(X),) or result.dtype.kind not in 'iuf':
                raise ValueError('scores must be a real numeric vector of length n')
            result = result.astype(np.float64, copy=False)
            if not np.isfinite(result).all():
                raise ValueError('scores must be finite')
            channel.send({'ok': True, 'scores': result.tolist()})
        elif op == 'observe':
            if not fitted or set(command) != {'op', 'X', 'y'}:
                raise ValueError('observe schema or order')
            X = matrix(command['X'], np)
            y = labels(command['y'], len(X), np)
            observer = getattr(model, 'observe', None)
            if observer is not None:
                observer(X, y)
            channel.send({'ok': True})
        else:
            raise ValueError('unknown operation')


def main():
    channel = Channel()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', default='/submission')
    parser.add_argument('--train', default='/task/data/train.npz')
    parser.add_argument('--feature-names', default='/task/public/feature_names.json')
    args = parser.parse_args()
    try:
        run(channel, args)
    except Exception as error:
        # Diagnostics contain no success claim. The trusted parent classifies
        # candidate failures versus staging/transport/infrastructure failures.
        message = type(error).__name__ + ': ' + str(error)
        try:
            channel.send({'ok': False, 'error': message[:2000]})
        except Exception:
            pass
        raise SystemExit(1)


if __name__ == '__main__':
    main()
