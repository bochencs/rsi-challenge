"""Trusted public artifact reader and development evaluator; not a final grader."""
import argparse
import hashlib
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from scipy.special import logsumexp

SHAPES = {
    'A': (7, 7), 'G': (7, 7), 'b': (7,),
    'U': (14, 32), 'c': (32,), 'V': (32, 7),
}
MAX_ARCHIVE = 131072
MAX_UNCOMPRESSED = 65536


class InvalidArtifact(ValueError):
    pass


def identity(path):
    path = Path(path)
    size = path.stat().st_size
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(65536), b''):
            h.update(block)
    return {'sha256': h.hexdigest(), 'bytes': size}


def load_artifact(path):
    # Bound bytes before parsing ZIP or NPY headers. Never call np.load on a
    # candidate: a forged shape must not trigger an unbounded allocation.
    with Path(path).open('rb') as f:
        blob = f.read(MAX_ARCHIVE + 1)
    if len(blob) > MAX_ARCHIVE:
        raise InvalidArtifact('archive exceeds 131072 bytes')
    out = {}
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            entries = archive.infolist()
            expected = {name + '.npy' for name in SHAPES}
            names = [entry.filename for entry in entries]
            if len(names) != len(expected) or set(names) != expected:
                raise InvalidArtifact('incorrect or duplicate members')
            if sum(e.file_size for e in entries) > MAX_UNCOMPRESSED:
                raise InvalidArtifact('declared uncompressed size exceeds 65536 bytes')
            for entry in entries:
                if entry.flag_bits & 1 or entry.is_dir():
                    raise InvalidArtifact('encrypted members and directories are forbidden')
                payload = archive.read(entry)
                if len(payload) != entry.file_size:
                    raise InvalidArtifact('member size mismatch')
                stream = io.BytesIO(payload)
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(
                        stream, max_header_size=8192)
                elif version in ((2, 0), (3, 0)):
                    # Valid float32 headers contain only ASCII, including in v3.
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(
                        stream, max_header_size=8192)
                else:
                    raise InvalidArtifact('unsupported NPY version')
                key = entry.filename[:-4]
                if tuple(shape) != SHAPES[key] or dtype != np.dtype('float32'):
                    raise InvalidArtifact('incorrect shape or dtype for ' + key)
                raw = stream.read()
                required = int(np.prod(SHAPES[key])) * 4
                if len(raw) != required:
                    raise InvalidArtifact('incorrect data length for ' + key)
                arr = np.frombuffer(raw, dtype=np.float32).reshape(
                    SHAPES[key], order='F' if fortran else 'C').copy()
                if not np.isfinite(arr).all() or np.any(np.abs(arr) > 50):
                    raise InvalidArtifact('nonfinite or out-of-bounds parameter: ' + key)
                out[key] = arr
    except InvalidArtifact:
        raise
    except Exception as exc:
        raise InvalidArtifact('unreadable NPZ: ' + str(exc)) from exc
    return out


def zero_parameters():
    return {name: np.zeros(shape, dtype=np.float32) for name, shape in SHAPES.items()}


def save_artifact(path, parameters):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('wb') as f:
        np.savez(f, **{k: np.asarray(parameters[k], dtype=np.float32) for k in SHAPES})
    load_artifact(path)


def load_cache(path, labeled=True):
    with np.load(path, allow_pickle=False) as f:
        needed = ['l', 'cov', 'sample_id'] + (['y'] if labeled else [])
        data = {k: f[k] for k in needed}
    n = len(data['l'])
    if data['l'].shape != (n, 7) or data['cov'].shape != (n, 7):
        raise ValueError('incorrect trusted cache shapes')
    if data['sample_id'].shape != (n,) or n == 0:
        raise ValueError('incorrect trusted cache IDs')
    if not np.isfinite(data['l']).all() or not np.isfinite(data['cov']).all():
        raise ValueError('nonfinite trusted cache')
    if labeled and (data['y'].shape != (n,) or np.any((data['y'] < 0) | (data['y'] >= 7))):
        raise ValueError('incorrect trusted cache labels')
    return data


def log_probabilities(parameters, l, cov):
    p = {k: np.asarray(v, dtype=np.float64) for k, v in parameters.items()}
    l = np.asarray(l, dtype=np.float64)
    cov = np.asarray(cov, dtype=np.float64)
    x = np.concatenate((l, cov), axis=1)
    z = l @ p['A'] + cov @ p['G'] + p['b'] + np.tanh(x @ p['U'] + p['c']) @ p['V']
    return z - logsumexp(z, axis=1, keepdims=True)


def metrics(parameters, cache):
    lp = log_probabilities(parameters, cache['l'], cache['cov'])
    probability = np.exp(lp)
    y = cache['y'].astype(np.int64, copy=False)
    n = len(y)
    rows = np.arange(n)
    nll = float(-lp[rows, y].mean())
    prediction = np.argmax(probability, axis=1)
    confidence = np.max(probability, axis=1)
    order = np.lexsort((cache['sample_id'], -confidence))
    count = int(np.floor(0.8 * n))
    if count == 0:
        raise ValueError('cache too small for selective metric')
    squared = np.sum(probability * probability, axis=1) - 2 * probability[rows, y] + 1
    return {
        'nll': nll,
        'reward': float(np.exp(-nll)),
        'brier': float(squared.mean()),
        'accuracy': float(np.mean(prediction == y)),
        'selective_error': float(np.mean(prediction[order[:count]] != y[order[:count]])),
        'rows': n,
        'selective_rows': count,
    }


def evaluate(artifact, data):
    report = {'artifact': identity(artifact)}
    try:
        parameters = load_artifact(artifact)
    except InvalidArtifact as exc:
        report.update(validity={'valid': False, 'error': str(exc)}, metrics=None)
        return report
    cache = load_cache(data)
    report.update(validity={'valid': True, 'error': None}, metrics=metrics(parameters, cache))
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact', default='/submission/calibrator.npz')
    parser.add_argument('--data', default='/data/dev.npz')
    args = parser.parse_args()
    try:
        report = evaluate(args.artifact, args.data)
    except OSError as exc:
        report = {'artifact': None, 'validity': {'valid': False, 'error': str(exc)}, 'metrics': None}
    print(json.dumps(report, sort_keys=True, allow_nan=False))
    return 0 if report['validity']['valid'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
