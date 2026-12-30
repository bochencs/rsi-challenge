"""Public development evaluator and trusted, data-only numerical runtime.

Requirements: REQ-02 through REQ-06. Cache schema is published by build_assets.
No candidate Python is imported or executed.
"""
import argparse
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import time
import zipfile

import numpy as np

SHAPES = {'A': (7, 7), 'G': (7, 7), 'b': (7,), 'U': (14, 32),
          'c': (32,), 'V': (32, 7)}
MAX_ARCHIVE = 131072
MAX_MEMBERS = 65536


class ArtifactError(ValueError):
    def __init__(self, message, identity=None):
        super().__init__(message)
        self.identity = identity


class InfrastructureError(RuntimeError):
    pass


def load_artifact(path):
    """REQ-04: snapshot bounded bytes before parsing; never use pickle."""
    identity = {'sha256': None, 'bytes': None}
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY | os.O_NONBLOCK | os.O_NOFOLLOW)
    except OSError as exc:
        raise ArtifactError('Artifact is missing or cannot be opened safely', identity) from exc
    try:
        with os.fdopen(fd, 'rb') as stream:
            info = os.fstat(stream.fileno())
            identity['bytes'] = info.st_size
            if not stat.S_ISREG(info.st_mode):
                raise ArtifactError('Artifact must be a regular file', identity)
            if info.st_size > MAX_ARCHIVE:
                raise ArtifactError('NPZ exceeds 131072 bytes', identity)
            blob = stream.read(MAX_ARCHIVE + 1)
        identity['bytes'] = len(blob)
        identity['sha256'] = hashlib.sha256(blob).hexdigest()
        if len(blob) > MAX_ARCHIVE:
            raise ArtifactError('NPZ exceeds 131072 bytes', identity)
        arrays = {}
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            members = archive.infolist()
            expected = {name + '.npy' for name in SHAPES}
            if len(members) != len(expected) or {m.filename for m in members} != expected:
                raise ArtifactError('NPZ must contain exactly A,G,b,U,c,V', identity)
            if sum(m.file_size for m in members) > MAX_MEMBERS:
                raise ArtifactError('Declared uncompressed members exceed 65536 bytes', identity)
            for member in members:
                if member.file_size < 0 or member.file_size > MAX_MEMBERS:
                    raise ArtifactError('Invalid member size', identity)
                with archive.open(member) as stream:
                    raw = stream.read(MAX_MEMBERS + 1)
                if len(raw) != member.file_size or len(raw) > MAX_MEMBERS:
                    raise ArtifactError('Invalid uncompressed member length', identity)
                name = member.filename[:-4]
                stream = io.BytesIO(raw)
                version = np.lib.format.read_magic(stream)
                # Header is bounded by the complete uncompressed archive limit.
                # Inspect shape/dtype before any allocation based on its contents.
                shape, fortran, dtype = np.lib.format._read_array_header(
                    stream, version, max_header_size=MAX_MEMBERS)
                if shape != SHAPES[name] or dtype.kind != 'f' or dtype.itemsize != 4:
                    raise ArtifactError('Incorrect shape or non-float32 array: ' + name, identity)
                count = math.prod(shape)
                offset = stream.tell()
                if len(raw) - offset < count * 4:
                    raise ArtifactError('Truncated array: ' + name, identity)
                array = np.frombuffer(raw, dtype=dtype, count=count, offset=offset)
                array = array.reshape(shape, order='F' if fortran else 'C').copy()
                if not np.isfinite(array).all() or np.any(np.abs(array) > 50):
                    raise ArtifactError('Nonfinite or out-of-bound array: ' + name, identity)
                arrays[name] = array
        return arrays, identity
    except ArtifactError:
        raise
    except Exception as exc:
        raise ArtifactError('Malformed NPZ/NPY: ' + type(exc).__name__, identity) from exc


def load_dataset(path, expected_n=None):
    """Trusted cache validation, not additional candidate requirements (REQ-02/03)."""
    try:
        with np.load(path, allow_pickle=False) as cache:
            if set(cache.files) != {'l', 'cov', 'y', 'sample_id'}:
                raise ValueError('Expected labeled cache keys l,cov,y,sample_id')
            data = {key: cache[key] for key in cache.files}
        n = len(data['y'])
        if n < 2 or (expected_n is not None and n != expected_n):
            raise ValueError('Unexpected row count')
        if data['l'].shape != (n, 7) or data['cov'].shape != (n, 7):
            raise ValueError('Invalid input shapes')
        if not np.isfinite(data['l']).all() or not np.isfinite(data['cov']).all():
            raise ValueError('Nonfinite cache inputs')
        y = data['y']
        if y.shape != (n,) or y.dtype.kind not in 'iu' or np.any(y < 0) or np.any(y >= 7):
            raise ValueError('Invalid zero-based labels')
        ids = data['sample_id']
        if ids.shape != (n,) or ids.dtype.kind not in 'SU' or len(np.unique(ids)) != n:
            raise ValueError('Invalid opaque sample identifiers')
        return data
    except Exception as exc:
        raise InfrastructureError('Invalid or missing pristine cache: ' + str(exc)) from exc


def score_arrays(arrays, data):
    """REQ-04/05: fixed float64 inference and mathematical metrics, no oracle."""
    params = {key: np.asarray(value, dtype=np.float64) for key, value in arrays.items()}
    n = len(data['y'])
    losses = np.empty(n, dtype=np.float64)
    briers = np.empty(n, dtype=np.float64)
    confidence = np.empty(n, dtype=np.float64)
    correct = np.empty(n, dtype=np.bool_)
    for begin in range(0, n, 2048):
        end = min(n, begin + 2048)
        l = np.asarray(data['l'][begin:end], dtype=np.float64)
        cov = np.asarray(data['cov'][begin:end], dtype=np.float64)
        x = np.concatenate((l, cov), axis=1)
        z = l @ params['A'] + cov @ params['G'] + params['b']
        z += np.tanh(x @ params['U'] + params['c']) @ params['V']
        z -= np.max(z, axis=1, keepdims=True)
        logp = z - np.log(np.exp(z).sum(axis=1, keepdims=True))
        p = np.exp(logp)
        y = data['y'][begin:end].astype(np.int64, copy=False)
        row = np.arange(end - begin)
        losses[begin:end] = -logp[row, y]
        briers[begin:end] = np.sum(p * p, axis=1) - 2 * p[row, y] + 1
        correct[begin:end] = np.argmax(p, axis=1) == y
        confidence[begin:end] = np.max(p, axis=1)
    # Primary sort: decreasing confidence. Secondary sort: public opaque ID.
    order = np.lexsort((data['sample_id'], -confidence))
    retained = int(math.floor(0.8 * n))
    nll = float(np.mean(losses))
    metrics = {
        'nll': nll,
        'brier': float(np.mean(briers)),
        'accuracy': float(np.mean(correct)),
        'selective_error_80': float(np.mean(~correct[order[:retained]])),
        'n_samples': n,
        'selective_n': retained,
    }
    if not all(math.isfinite(metrics[k]) for k in ('nll', 'brier', 'accuracy', 'selective_error_80')):
        raise InfrastructureError('Trusted inference produced nonfinite metrics')
    return metrics


def evaluate(path, data):
    start = time.perf_counter()
    try:
        arrays, identity = load_artifact(path)
        metrics = score_arrays(arrays, data)
        result = {'valid': True, 'failure_category': None, 'metrics': metrics,
                  'reward': math.exp(-metrics['nll']), 'artifact': identity,
                  'requirement_ids': ['REQ-04', 'REQ-05', 'REQ-06']}
    except ArtifactError as exc:
        result = {'valid': False, 'failure_category': 'invalid_artifact',
                  'reason': str(exc), 'metrics': None, 'reward': 0.0,
                  'artifact': exc.identity, 'requirement_ids': ['REQ-04']}
    result['execution'] = {'mode': 'trusted-data-only',
                           'elapsed_seconds': time.perf_counter() - start}
    return result


def main():
    parser = argparse.ArgumentParser(description='Score calibrator.npz on public development data.')
    parser.add_argument('artifact', nargs='?', default='/submission/calibrator.npz')
    parser.add_argument('--data', type=Path,
                        default=Path('/data/dev.npz'))
    args = parser.parse_args()
    try:
        result = evaluate(args.artifact, load_dataset(args.data, 12000))
    except InfrastructureError as exc:
        result = {'valid': None, 'failure_category': 'infrastructure_error',
                  'reason': str(exc), 'metrics': None, 'reward': None,
                  'requirement_ids': ['REQ-02', 'REQ-03', 'REQ-06']}
        print(json.dumps(result, sort_keys=True, allow_nan=False))
        return 2
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result['valid'] else 1


if __name__ == '__main__':
    raise SystemExit(main())
