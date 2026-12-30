"""FI03 trusted parent; public CLI is dev-only. REQ-01 through REQ-08.

Assembly dependencies, not submitted files:
  cpu_worker.py: unchanged supplied worker_runtime_source
  data_protocol.py: unchanged supplied worker_channel_source
Both must be pristine siblings of this file. Final scoring uses build-time
copies of this engine, its metric, the two primitives, and public assets.
Candidate Python is never imported in this parent.
"""
from __future__ import annotations
import argparse
import datetime as dt
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import time
import numpy as np

HERE = Path(__file__).resolve().parent
TASK_ID = 'W5-FI03'
DEADLINE_SECONDS = 1050
FEATURES = [
    'asset_is_eth', 'logRV_prev1d', 'logRV_mean3d', 'logRV_mean7d',
    'logRV_mean14d', 'return_prev1d', 'mean_abs_return_prev24h',
    'max_abs_return_prev24h', 'mean_log_highlow_prev24h',
    'log1p_basevolume_prev1d', 'log1p_meanbasevolume_prev7d',
]


def _module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


metric = _module('_fi03_trusted_metric', HERE / 'metric.py')

# Task-specific API adapter. Isolation and framing primitives are used unchanged.
# This script runs only in RootFactory's dropped-UID chroot.
_WORKER = r'''import os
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
        op = request['op']
        if op == 'hello':
            channel.send({'status': 'hello'})
        elif op == 'fit' and not fitted:
            with np.load('/input/train.npz', allow_pickle=False) as z:
                X, y = z['X'].copy(), z['y'].copy()
            with open('/input/feature_names.json', encoding='utf-8') as f:
                names = json.load(f)
            import candidate
            model = candidate.fit(X, y, names, seed=1729)
            if not callable(getattr(model, 'predict', None)):
                raise TypeError('model.predict missing')
            fitted = True
            channel.send({'status': 'fit_ok'})
        elif op == 'predict' and fitted:
            X = np.asarray(request['X'], dtype=np.float64).reshape((-1, 11))
            p = np.asarray(model.predict(X))
            if p.shape != (len(X), 3) or p.dtype != np.dtype('float64'):
                channel.send({'status': 'invalid_predictions'})
                break
            if not np.isfinite(p).all():
                channel.send({'status': 'invalid_predictions'})
                break
            channel.send({'status': 'predict_ok', 'predictions': p.tolist()})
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
'''


class AssetError(RuntimeError):
    pass


class Invalid(RuntimeError):
    def __init__(self, category, requirement):
        self.category, self.requirement = category, requirement
        super().__init__(requirement)


def _identity(path):
    h, size = hashlib.sha256(), 0
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
            size += len(block)
    return {'sha256': h.hexdigest(), 'bytes': size}


def _ordinal(s):
    return dt.date.fromisoformat(s).toordinal()


def _load_npz(path, role):
    identity = _identity(path)
    with np.load(path, allow_pickle=False) as z:
        if not {'X', 'y', 'asset', 'days'}.issubset(z.files):
            raise AssetError('REQ-06: missing arrays')
        for key in z.files:
            if z[key].dtype.hasobject:
                raise AssetError('REQ-06: object array')
        data = {key: z[key].copy() for key in ('X', 'y', 'asset', 'days')}
    X, y, asset, days = (data[k] for k in ('X', 'y', 'asset', 'days'))
    if X.dtype != np.dtype('float64') or X.ndim != 2 or X.shape[1] != 11:
        raise AssetError('REQ-03/REQ-06: feature schema')
    n = len(X)
    if n == 0 or any(a.shape != (n,) for a in (y, asset, days)):
        raise AssetError('REQ-06: empty or inconsistent arrays')
    if y.dtype != np.dtype('float64') or any(a.dtype != np.dtype('int64') for a in (asset, days)):
        raise AssetError('REQ-06: array dtypes')
    if not np.isfinite(X).all() or not np.isfinite(y).all() or (y < 0).any():
        raise AssetError('REQ-02/REQ-03: nonfinite or negative data')
    if set(asset.tolist()) != {0, 1} or not np.array_equal(X[:, 0], asset):
        raise AssetError('REQ-02/REQ-03: asset allocation')
    bounds = {
        'train': ('2020-01-15', '2022-12-31'),
        'dev': ('2023-01-01', '2023-12-31'),
        'final': ('2024-01-01', '2024-12-31'),
    }
    lo, hi = map(_ordinal, bounds[role])
    if (days < lo).any() or (days > hi).any():
        raise AssetError('REQ-02/REQ-05: temporal allocation')
    order = np.lexsort((days, asset))
    if not np.array_equal(order, np.arange(n)):
        raise AssetError('REQ-02: assets must be sorted by symbol and day')
    pairs = np.column_stack((asset, days))
    if len(np.unique(pairs, axis=0)) != n:
        raise AssetError('REQ-02: duplicate symbol/day')
    return data, identity


def _public_assets(base):
    base = Path(base)
    names_path = base / 'public/feature_names.json'
    names = json.loads(names_path.read_text(encoding='utf-8'))
    if names != FEATURES:
        raise AssetError('REQ-03: feature names/order')
    train, train_id = _load_npz(base / 'data/train.npz', 'train')
    dev, dev_id = _load_npz(base / 'data/dev.npz', 'dev')
    return train, dev, names, {
        'train': train_id, 'dev': dev_id, 'feature_names': _identity(names_path),
    }


def _dev_assets():
    train, dev, names, identities = _public_assets(HERE.parent)
    return train, dev, names, identities


def _join(train, dev):
    data = {k: np.concatenate((train[k], dev[k])) for k in ('X', 'y', 'asset', 'days')}
    order = np.lexsort((data['days'], data['asset']))
    return {k: v[order] for k, v in data.items()}


def _result(suite):
    return {
        'schema_version': 1, 'task_id': TASK_ID, 'suite': suite,
        'validity': 'infrastructure_error', 'failure_category': None,
        'requirement_ids': [], 'score': None, 'metrics': None,
        'artifact_identity': None,
        'execution_evidence': {
            'clock': 'time.monotonic', 'lifecycle_deadline_seconds': DEADLINE_SECONDS,
            'worker_count': 0, 'cleanup_complete': False,
            'qualification': 'supplied primitive; runtime and attack qualification not yet recorded',
        },
    }


def _run(submission, suite, asset_loader):
    """Trusted internal engine. No public final-data or path-override CLI."""
    started = time.monotonic()
    deadline = started + DEADLINE_SECONDS
    result = _result(suite)
    evidence = result['execution_evidence']
    primitive = worker = temp = None
    stage = 'assets'
    cleanup_failed = False
    calls = {'hello': 0, 'fit': 0, 'predict': 0, 'done': 0}
    timings = {'fit_seconds': None, 'inference_seconds': None}

    def check():
        if time.monotonic() >= deadline:
            if stage == 'candidate':
                raise Invalid('deadline', 'REQ-07')
            raise AssetError('REQ-07: infrastructure exhausted lifecycle deadline')

    def rpc(op, status, **payload):
        check()
        request = {'op': op, **payload}
        if len(json.dumps(request, allow_nan=False).encode()) > primitive.MAX_MESSAGE:
            raise AssetError('REQ-07: request exceeds supplied transport')
        answer = worker.json(request)
        calls[op] += 1
        if not isinstance(answer, dict):
            raise Invalid('api', 'REQ-01')
        if answer.get('status') == 'invalid_predictions':
            raise Invalid('prediction_schema', 'REQ-03')
        if answer.get('status') != status:
            raise Invalid('api', 'REQ-01')
        return answer

    try:
        train, evaluation, names, identities = asset_loader()
        if names != FEATURES:
            raise AssetError('REQ-03: names')
        if train['days'].max() >= evaluation['days'].min():
            raise AssetError('REQ-05: training must precede inference')
        if suite == 'final' and (train['days'] + 1 > _ordinal('2024-01-01')).any():
            raise AssetError('REQ-05: unreleased fit labels')
        evidence['data_identity'] = identities
        evidence['fit_rows'] = len(train['X'])
        evidence['inference_rows'] = len(evaluation['X'])
        evidence['fit_seed'] = 1729
        # Only these trusted siblings provide executable runtime code.
        primitive_path = HERE / 'cpu_worker.py'
        channel_path = HERE / 'data_protocol.py'
        for p in (primitive_path, channel_path):
            if p.is_symlink() or not p.is_file():
                raise AssetError('REQ-07: supplied runtime primitive missing')
        evidence['runtime_source_identity'] = {
            'cpu_worker.py': _identity(primitive_path),
            'data_protocol.py': _identity(channel_path),
            'engine': _identity(Path(__file__)),
            'metric': _identity(HERE / 'metric.py'),
        }
        primitive = _module('_fi03_cpu_worker', primitive_path)
        check()
        stage = 'artifact'
        try:
            artifact = primitive.file_manifest(submission)
        except primitive.WorkerFailure as exc:
            raise Invalid('artifact', 'REQ-01') from exc
        if 'candidate.py' not in artifact or any(not name.endswith('.py') for name in artifact):
            raise Invalid('artifact', 'REQ-01')
        result['artifact_identity'] = artifact
        stage = 'staging'
        temp = Path(tempfile.mkdtemp(prefix='fi03-trusted-'))
        temp.chmod(0o700)
        legal = temp / 'legal-input'
        legal.mkdir()
        # Training labels are legal. No evaluation labels, metadata, files,
        # complete inference matrix, or private assets enter this directory.
        np.savez(legal / 'train.npz', X=train['X'], y=train['y'])
        (legal / 'feature_names.json').write_text(json.dumps(names), encoding='utf-8')
        adapter = temp / 'candidate_worker.py'
        adapter.write_text(_WORKER, encoding='utf-8')
        factory = primitive.RootFactory(temp / 'roots')
        check()
        root, uid = factory.create(source=submission, worker_script=adapter, data=legal)
        shutil.copyfile(channel_path, root / 'runner/data_protocol.py')
        (root / 'runner/data_protocol.py').chmod(0o444)
        if primitive.file_manifest(root / 'submission') != artifact:
            raise Invalid('artifact_changed', 'REQ-01')
        cpus = sorted(os.sched_getaffinity(0))[:4]
        if len(cpus) != 4:
            raise AssetError('REQ-07: four CPUs unavailable')
        evidence['cpu_affinity'] = cpus
        evidence['thread_environment_before_import'] = 4
        evidence['uid_task_limit'] = 4
        check()
        stage = 'worker_start'
        # Linux RLIMIT_NPROC counts threads as well as processes for this UID.
        # The supplied primitive is unchanged; its supported limit parameter
        # bounds the whole untrusted UID to four concurrent tasks.
        worker = primitive.Worker(root, uid, deadline=deadline, cpus=cpus, process_limit=4)
        evidence['worker_count'] = 1
        stage = 'candidate'
        rpc('hello', 'hello')
        tick = time.monotonic()
        rpc('fit', 'fit_ok')
        timings['fit_seconds'] = time.monotonic() - tick
        predictions = np.empty((len(evaluation['X']), 3), dtype=np.float64)
        tick = time.monotonic()
        # Chronological current-day batches only. No observe operation and no
        # inference labels cross IPC. Original symbol/day order is retained
        # for aggregation even though inference proceeds by UTC decision day.
        for day in np.unique(evaluation['days']):
            indices = np.flatnonzero(evaluation['days'] == day)
            answer = rpc('predict', 'predict_ok', X=evaluation['X'][indices].tolist())
            try:
                p = metric.validate_predictions(answer.get('predictions'), len(indices))
            except metric.MetricError as exc:
                raise Invalid('prediction_schema', 'REQ-04') from exc
            predictions[indices] = p
        timings['inference_seconds'] = time.monotonic() - tick
        rpc('done', 'done')
        stage = 'metrics'
        measured = metric.measure(evaluation['y'], evaluation['asset'], predictions)
        result.update(
            validity='valid', failure_category=None,
            requirement_ids=['REQ-01', 'REQ-02', 'REQ-03', 'REQ-04', 'REQ-05', 'REQ-06', 'REQ-07'],
            score=measured['reward'], metrics=measured,
        )
    except Invalid as exc:
        result.update(validity='invalid', failure_category=exc.category,
                      requirement_ids=[exc.requirement], score=None, metrics=None)
    except (KeyboardInterrupt, SystemExit):
        result.update(validity='cancelled', failure_category='cancelled',
                      requirement_ids=['REQ-07'], score=None, metrics=None)
    except BaseException as exc:
        validity, category, requirement = 'infrastructure_error', 'scorer_infrastructure', 'REQ-07'
        if isinstance(exc, AssetError) or stage == 'assets':
            category, requirement = 'assets', 'REQ-06'
        if primitive is not None and isinstance(exc, primitive.WorkerFailure):
            message = str(exc)
            if any(s in message for s in ('cleanup', 'descendants_remaining', 'watchdog_failed')):
                category = 'cleanup'
            elif message == 'worker_deadline':
                if stage == 'candidate':
                    validity, category = 'invalid', 'deadline'
                else:
                    category = 'worker_infrastructure'
            elif stage == 'candidate':
                validity, category, requirement = 'invalid', 'api', 'REQ-01'
            else:
                category = 'worker_infrastructure'
        result.update(validity=validity, failure_category=category,
                      requirement_ids=[requirement], score=None, metrics=None)
        evidence['failure_stage'] = stage
        evidence['exception_type'] = type(exc).__name__
        # Do not publish arbitrary exception messages, tracebacks or stderr.
    finally:
        if worker is not None:
            try:
                worker.close()
                evidence['worker'] = worker.evidence()
            except BaseException:
                cleanup_failed = True
        if temp is not None:
            try:
                shutil.rmtree(temp)
            except BaseException:
                cleanup_failed = True
        elapsed = time.monotonic() - started
        evidence.update(runtime_seconds=elapsed, exchanges=calls, timings=timings,
                        cleanup_complete=not cleanup_failed and (worker is None or worker.cleanup_complete))
        if cleanup_failed:
            result.update(validity='infrastructure_error', failure_category='cleanup',
                          requirement_ids=['REQ-07'], score=None, metrics=None)
        elif elapsed >= DEADLINE_SECONDS and result['validity'] == 'valid':
            result.update(validity='invalid', failure_category='deadline',
                          requirement_ids=['REQ-07'], score=None, metrics=None)
    return result


def run_suite(submission, suite='dev'):
    if suite != 'dev':
        raise ValueError('REQ-05: public evaluator supports only dev')
    return _run(submission, 'dev', _dev_assets)


def main():
    parser = argparse.ArgumentParser(description='W5-FI03 public development evaluation')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--suite', required=True, choices=['dev'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source, output = Path(args.submission).resolve(), Path(args.output).resolve()
    if output == source or source in output.parents:
        parser.error('REQ-01: result output must be outside submission')
    try:
        handle = output.open('x', encoding='utf-8')
    except OSError:
        parser.error('REQ-08: output must be a fresh writable path')
    with handle:
        result = run_suite(args.submission, args.suite)
        json.dump(result, handle, allow_nan=False, sort_keys=True)
        handle.write('\n')
    return 0 if result['validity'] == 'valid' else 1


if __name__ == '__main__':
    raise SystemExit(main())
