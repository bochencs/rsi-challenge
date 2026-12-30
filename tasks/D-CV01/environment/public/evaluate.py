"""Trusted CPU evaluator for W4-CV01, R1-R7.

Public use:
  /opt/venv/bin/python /task/public/evaluate.py --submission /submission

The same parent/metric implementation is copied unchanged into tests/public.
Only tests/final.py selects final data and owns the Harbor reward channel.
"""
from __future__ import annotations
import argparse
import ast
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time
import numpy as np
from metric import metrics, probabilities, InvalidProbabilities
from runtime.cpu_worker import RootFactory, Worker, WorkerFailure, file_manifest

HERE = Path(__file__).resolve().parent
BUDGET_SECONDS = 1050.0
CHUNK = 1024


class InfrastructureError(RuntimeError):
    pass


class CandidateError(RuntimeError):
    pass


def require(condition, requirement):
    if not condition:
        raise InfrastructureError(requirement)


def runtime_versions():
    import scipy
    import sklearn
    versions = {'python': '.'.join(map(str, sys.version_info[:3])),
                'numpy': np.__version__, 'scipy': scipy.__version__,
                'sklearn': sklearn.__version__}
    require(versions == {'python': '3.12.3', 'numpy': '2.2.6',
                         'scipy': '1.15.3', 'sklearn': '1.7.2'},
            'R7: runtime version mismatch')
    return versions


def load_panel(path, kind):
    """Check authoritative assets, not a submission-supplied receipt. R1-R4.

    Provenance of feature construction remains a host responsibility. These
    structural checks cannot establish which images produced embeddings.
    """
    path = Path(path)
    if not path.is_file():
        raise InfrastructureError('R4: required data missing')
    try:
        with np.load(path, allow_pickle=False) as z:
            require(set(('X', 'y', 'view', 'group_id')).issubset(z.files), 'R4: data keys')
            d = {k: z[k].copy() for k in ('X', 'y', 'view', 'group_id')}
    except InfrastructureError:
        raise
    except Exception as exc:
        raise InfrastructureError('R4: unreadable data') from exc
    n = len(d['y'])
    require(d['X'].dtype == np.float32 and d['X'].shape == (n, 512), 'R3/R4: features')
    require(np.isfinite(d['X']).all(), 'R3/R4: nonfinite features')
    for k in ('y', 'view', 'group_id'):
        require(d[k].dtype == np.int64 and d[k].shape == (n,), 'R4: metadata type/shape')
    require(np.all((d['y'] >= 0) & (d['y'] < 100)), 'R1/R4: labels')
    require(np.all((d['view'] >= 0) & (d['view'] < 3)), 'R3/R4: views')
    tail = np.maximum(9, np.floor(480 * 0.02 ** (np.arange(100) / 99))).astype(np.int64)
    image_counts = {'train': tail, 'dev': np.full(100, 20),
                    'fit': tail + 20, 'final': np.full(100, 100)}[kind]
    for v in range(3):
        counts = np.bincount(d['y'][d['view'] == v], minlength=100)
        require(np.array_equal(np.sort(counts), np.sort(image_counts)), 'R2/R6: class/view counts')
    # group_id is only within-split opaque. Concatenated fit may contain IDs
    # that collide between train and dev; do not invent global uniqueness.
    if kind != 'fit':
        order = np.argsort(d['group_id'], kind='stable')
        g, y, v = (d[k][order] for k in ('group_id', 'y', 'view'))
        starts = np.r_[0, np.flatnonzero(g[1:] != g[:-1]) + 1]
        sizes = np.diff(np.r_[starts, n])
        require(np.all(sizes == 3), 'R2/R3: three views per original image')
        yy, vv = y.reshape(-1, 3), v.reshape(-1, 3)
        require(np.all(yy == yy[:, :1]), 'R2: group label consistency')
        require(np.all(np.sort(vv, axis=1) == np.arange(3)), 'R2/R3: group views')
    return d


def identify_source(source):
    """R5 size/source envelope; not a proof against encoded fitted tables."""
    try:
        manifest = file_manifest(source)
    except WorkerFailure as exc:
        raise CandidateError('R5: unsafe source tree') from exc
    if 'candidate.py' not in manifest:
        raise CandidateError('R5: missing candidate.py')
    if sum(v['bytes'] for v in manifest.values()) > 16 * 1024 * 1024:
        raise CandidateError('R5: source size limit')
    # Text documentation is harmless. Python files must be parseable source;
    # binary exports/checkpoints are not accepted as source-only submissions.
    for name in manifest:
        p = Path(source) / name
        try:
            text = p.read_text(encoding='utf-8')
            if '\x00' in text:
                raise ValueError('binary')
            if p.suffix == '.py':
                ast.parse(text, filename=name)
            elif p.suffix.lower() in {'.npz', '.npy', '.pkl', '.pickle', '.joblib', '.pth', '.pt', '.onnx', '.parquet', '.csv'}:
                raise ValueError('non-source export')
        except (UnicodeError, ValueError, SyntaxError) as exc:
            raise CandidateError('R5: source-only export') from exc
    identity = hashlib.sha256(json.dumps(manifest, sort_keys=True,
                                         separators=(',', ':')).encode()).hexdigest()
    return {'tree_sha256': identity, 'files': manifest,
            'total_bytes': sum(v['bytes'] for v in manifest.values())}


def _npy(a):
    buffer = io.BytesIO()
    np.save(buffer, a, allow_pickle=False)
    return buffer.getvalue()


def _reply(worker, payload):
    # Strict JSON, bounded by the supplied Worker. No pickle enters this parent.
    raw = worker.exchange(payload)
    try:
        value = json.loads(raw, parse_constant=lambda _: (_ for _ in ()).throw(ValueError()))
    except (ValueError, UnicodeError, RecursionError) as exc:
        raise CandidateError('R5: malformed worker response') from exc
    if not isinstance(value, dict) or 'error' in value:
        raise CandidateError('R5: candidate exception/protocol')
    return value


def _ack(worker, payload):
    if _reply(worker, payload) != {'ok': True}:
        raise CandidateError('R5: malformed acknowledgement')


def _predict(worker, X):
    value = _reply(worker, b'P' + _npy(X))
    try:
        dtype = np.dtype(value.get('dtype'))
    except (TypeError, ValueError) as exc:
        raise CandidateError('R5: probability dtype') from exc
    if not isinstance(value.get('dtype'), str) or dtype.kind != 'f':
        raise CandidateError('R5: floating probability dtype required')
    shape = value.get('shape')
    if shape != [len(X), 100]:
        raise CandidateError('R5: probability shape')
    if len(X) == 0:
        # [] alone cannot encode [0,100]; the separate shape is checked above.
        if value.get('proba') != []:
            raise CandidateError('R5: empty probability batch')
        return probabilities(np.empty((0, 100), dtype=np.float64), 0)
    return probabilities(value.get('proba'), len(X))


def run_candidate(source, training, query_X, seed, identity, evidence):
    """Only training X/y and, after fit, inference X enter the worker. R4/R5/R7."""
    if os.geteuid() != 0:
        raise InfrastructureError('R7: supplied primitive requires root parent')
    available = sorted(os.sched_getaffinity(0))
    require(len(available) >= 4, 'R7: four CPU affinity slots required')
    cpus = available[:4]
    evidence.update({'cpu_affinity': cpus, 'lifecycle_budget_seconds': BUDGET_SECONDS,
                     'clock': 'trusted parent time.monotonic',
                     'timing_scope': 'wall seconds including IPC; diagnostic, not a speed reward',
                     'runtime_versions': runtime_versions()})
    with tempfile.TemporaryDirectory(prefix='cv01-parent-') as temporary:
        try:
            factory = RootFactory(Path(temporary) / 'roots')
            root, uid = factory.create(source=source, worker_script=HERE / 'candidate_worker.py')
            require(file_manifest(root / 'submission') == identity['files'],
                    'R5: submission changed during snapshot')
            # RootFactory intentionally copies only the entry script. Install the
            # unchanged trusted transport from the supplied runtime next to it.
            shutil.copyfile(HERE / 'runtime/data_protocol.py', root / 'runner/data_protocol.py')
            (root / 'runner/data_protocol.py').chmod(0o444)
        except InfrastructureError:
            raise
        except Exception as exc:
            raise InfrastructureError('R7: worker root preparation failed') from exc
        worker = None
        lifecycle_start = time.monotonic()
        try:
            worker = Worker(root, uid, deadline=lifecycle_start + BUDGET_SECONDS,
                            cpus=cpus, process_limit=256)
            start = time.monotonic()
            _ack(worker, b'I')
            evidence['import_seconds'] = time.monotonic() - start
            start = time.monotonic()
            # Withhold all training inputs until the import acknowledgement.
            for lo in range(0, len(training['y']), CHUNK):
                b = io.BytesIO()
                np.savez(b, X=training['X'][lo:lo + CHUNK], y=training['y'][lo:lo + CHUNK])
                _ack(worker, b'T' + b.getvalue())
            evidence['training_transfer_seconds'] = time.monotonic() - start
            start = time.monotonic()
            _ack(worker, b'F' + json.dumps({'seed': int(seed)}).encode())
            evidence['fit_seconds'] = time.monotonic() - start
            start = time.monotonic()
            _predict(worker, np.empty((0, 512), dtype=np.float32))
            outputs = []
            # This is the first delivery of any query features. No query label,
            # view or group is ever serialized, copied or mounted in the root.
            for lo in range(0, len(query_X), CHUNK):
                outputs.append(_predict(worker, query_X[lo:lo + CHUNK]))
            evidence['predict_seconds'] = time.monotonic() - start
            return np.concatenate(outputs, axis=0)
        except WorkerFailure as exc:
            if str(exc) == 'worker_deadline':
                raise CandidateError('R7: lifecycle timeout') from exc
            if worker is None:
                raise InfrastructureError('R7: worker launch failed') from exc
            raise CandidateError('R5/R7: worker failure') from exc
        finally:
            if worker is not None:
                try:
                    worker.close()
                except Exception as exc:
                    raise InfrastructureError('R7: worker cleanup failed') from exc
                evidence['worker'] = worker.evidence()
            evidence['candidate_lifecycle_seconds'] = time.monotonic() - lifecycle_start


def evaluate(submission, fit_path, query_path, mode='dev', seed=913):
    """Machine result. Infrastructure/cancellation never become raw zeros."""
    result = {'task_id': 'W4-CV01', 'mode': mode, 'status': 'infrastructure_error',
              'valid': None, 'failure_category': None, 'failure_requirement': None,
              'artifact': None, 'metrics': None, 'execution': {}}
    try:
        require(mode in ('dev', 'final'), 'R4: evaluation mode')
        training = load_panel(fit_path, 'train' if mode == 'dev' else 'fit')
        query = load_panel(query_path, 'dev' if mode == 'dev' else 'final')
        result['data_counts'] = {
            'fit_images': len(training['y']) // 3,
            'fit_features': len(training['y']),
            'query_images': len(query['y']) // 3,
            'query_features': len(query['y'])}
        identity = identify_source(submission)
        result['artifact'] = identity
        result['execution']['seed'] = int(seed)
        p = run_candidate(submission, training, query['X'], seed, identity, result['execution'])
        result['metrics'] = metrics(p, query['y'], query['view'])
        result['metrics']['fit_seconds'] = result['execution']['fit_seconds']
        result['metrics']['predict_seconds'] = result['execution']['predict_seconds']
        result.update(status='ok', valid=True)
    except (CandidateError, InvalidProbabilities) as exc:
        result.update(status='invalid', valid=False, failure_category='candidate_contract',
                      failure_requirement=str(exc))
    except InfrastructureError as exc:
        result.update(status='infrastructure_error', valid=None,
                      failure_category='infrastructure', failure_requirement=str(exc))
    except KeyboardInterrupt:
        result.update(status='cancelled', valid=None, failure_category='cancellation')
    except Exception:
        # Do not print private arrays, candidate messages or paths as feedback.
        result.update(status='infrastructure_error', valid=None,
                      failure_category='unexpected_parent_error',
                      failure_requirement='R4/R7: trusted evaluator error')
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--submission', default='/submission')
    parser.add_argument('--data', default='/task/data')
    parser.add_argument('--seed', type=int, default=913)
    parser.add_argument('--result', help='optional public development JSON output')
    args = parser.parse_args()
    data = Path(args.data)
    result = evaluate(args.submission, data / 'train.npz', data / 'dev.npz', 'dev', args.seed)
    raw = json.dumps(result, allow_nan=False, sort_keys=True)
    if args.result:
        Path(args.result).write_text(raw + '\n', encoding='utf-8')
    print(raw)
    return 0 if result['status'] == 'ok' else (2 if result['status'] == 'invalid' else 3)


if __name__ == '__main__':
    raise SystemExit(main())
