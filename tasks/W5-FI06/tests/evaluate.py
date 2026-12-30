"""W5-FI06 public dev evaluator and trusted scoring engine.

REQ-01..REQ-08. Candidate modules are never imported by this parent.
Scaffold dependencies: unchanged supplied cpu_worker.py and data_protocol.py
must be pristine siblings of this file. Final uses pristine copies of this
engine and metric.py in the tests context, not candidate-visible copies.
There is deliberately no public final-data/path override.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import numpy as np
from metric import MetricError, measure, validate_probabilities

TASK_ID = 'W5-FI06'
DEADLINE_SECONDS = 1050
HERE = Path(__file__).resolve().parent

# UCI XLS feature headers in original X1..X23 order; ID and target excluded.
FEATURES = [
    'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
    'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
    'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
    'PAY_AMT1', 'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6',
]

# This is an API adapter, not an isolation replacement. cpu_worker.py and
# data_protocol.py are used unchanged. Only legal training arrays are staged.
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
                X = z['X'].copy()
                y = z['y'].copy()
                observed = z['observed'].copy()
                propensity = z['propensity'].copy()
            with open('/input/feature_names.json', encoding='utf-8') as f:
                names = json.load(f)
            import candidate
            model = candidate.fit(X, y, observed, propensity, names, seed=1729)
            if not callable(getattr(model, 'predict', None)):
                raise TypeError('predict missing')
            fitted = True
            channel.send({'status': 'fit_ok'})
        elif op == 'predict' and fitted:
            X = np.asarray(request['X'], dtype=np.float64)
            if X.ndim != 2 or X.shape[1] != 23:
                raise ValueError('trusted request shape')
            p = np.asarray(model.predict(X))
            if (p.shape != (len(X),) or p.dtype != np.dtype('float64') or
                    not np.isfinite(p).all() or np.any(p < 0) or np.any(p > 1)):
                channel.send({'status': 'invalid_probabilities'})
                break
            channel.send({'status': 'predict_ok', 'probabilities': p.tolist()})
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
        self.category = category
        self.requirement = requirement
        super().__init__(requirement)


def file_identity(path):
    h = hashlib.sha256()
    size = 0
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            size += len(chunk)
            h.update(chunk)
    return {'sha256': h.hexdigest(), 'bytes': size}


def load_npz(path, role, expected_rows):
    """Load only trusted, prebuilt assets. No filtering, sorting or imputation.

The source builder, not this runtime loader, must establish source lock,
original values, split membership, and the retained private MAR seed.
"""
    identity = file_identity(path)
    keys = ('X', 'y', 'observed', 'propensity') if role == 'train' else ('X', 'y')
    with np.load(path, allow_pickle=False) as z:
        if not set(keys).issubset(z.files):
            raise AssetError('REQ-06: missing arrays')
        for key in z.files:
            if z[key].dtype.hasobject:
                raise AssetError('REQ-06: object arrays forbidden')
        data = {key: z[key].copy() for key in keys}
    X, y = data['X'], data['y']
    if X.shape != (expected_rows, 23) or X.dtype != np.dtype('float64'):
        raise AssetError('REQ-06: X shape/dtype')
    if y.shape != (expected_rows,) or y.dtype != np.dtype('int64'):
        raise AssetError('REQ-06: y shape/dtype')
    if not np.isfinite(X).all():
        raise AssetError('REQ-02: nonfinite source features')
    if role == 'train':
        mask, p = data['observed'], data['propensity']
        if mask.shape != (expected_rows,) or mask.dtype != np.dtype('bool'):
            raise AssetError('REQ-06: mask shape/dtype')
        if p.shape != (expected_rows,) or p.dtype != np.dtype('float64'):
            raise AssetError('REQ-06: propensity shape/dtype')
        if not np.isfinite(p).all() or np.any(p <= .1) or np.any(p >= .9):
            raise AssetError('REQ-03: propensity positivity')
        if np.any(y[~mask] != -1) or not np.isin(y[mask], [0, 1]).all():
            raise AssetError('REQ-03: legal training target exposure')
        if np.any(X[:, 0] <= -1):
            raise AssetError('REQ-03: limit outside formula domain')
        z = (np.log1p(X[:, 0]) - 11) / 1.2
        a = .6 * z - .8 * X[:, 5] - .02 * (X[:, 4] - 35)
        # Numerically stable sigmoid, independently evaluating the public formula.
        s = np.empty_like(a)
        pos = a >= 0
        s[pos] = 1 / (1 + np.exp(-a[pos]))
        e = np.exp(a[~pos])
        s[~pos] = e / (1 + e)
        if not np.allclose(p, .1 + .8 * s, rtol=1e-13, atol=1e-15):
            raise AssetError('REQ-03: known propensity formula')
    elif not np.isin(y, [0, 1]).all():
        raise AssetError('REQ-02: factual heldout targets')
    return data, identity


def load_names(path):
    names = json.loads(Path(path).read_text(encoding='utf-8'))
    if names != FEATURES:
        raise AssetError('REQ-02/REQ-06: original feature names/order')
    return names


def _dev_assets():
    train, train_id = load_npz('/task/data/train.npz', 'train', 18000)
    dev, dev_id = load_npz('/task/data/dev.npz', 'dev', 6000)
    names_path = Path('/task/public/feature_names.json')
    names = load_names(names_path)
    return train, dev, names, {
        'train': train_id, 'dev': dev_id,
        'feature_names': file_identity(names_path),
    }


def _new_result(suite):
    return {
        'schema_version': 1, 'task_id': TASK_ID, 'suite': suite,
        'validity': 'infrastructure_error', 'failure_category': None,
        'requirement_ids': [], 'score': None, 'metrics': None,
        'artifact_identity': None,
        'execution_evidence': {
            'clock': 'time.monotonic',
            'lifecycle_deadline_seconds': DEADLINE_SECONDS,
            'worker_count': 0, 'cleanup_complete': False,
            'qualification': 'supplied primitive reused; runtime isolation and resource qualification not yet measured',
        },
    }


def _load_primitive():
    path = HERE / 'cpu_worker.py'
    spec = importlib.util.spec_from_file_location('_fi06_trusted_cpu_worker', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _run(submission, suite, asset_loader):
    """Trusted-only engine. asset_loader is never provided by a candidate.

Each invocation starts from scratch and has one cumulative deadline, including
staging, fit, inference, transport and cleanup. No gold is sent over IPC.
"""
    started = time.monotonic()
    deadline = started + DEADLINE_SECONDS
    result = _new_result(suite)
    evidence = result['execution_evidence']
    temp = None
    worker = None
    primitive = None
    stage = 'assets'
    exchanges = {'hello': 0, 'fit': 0, 'predict': 0, 'done': 0}
    cleanup_failed = False

    def check_deadline():
        if time.monotonic() >= deadline:
            raise Invalid('deadline', 'REQ-07')

    def rpc(op, expected, **payload):
        check_deadline()
        request = {'op': op, **payload}
        raw = json.dumps(request, allow_nan=False).encode('utf-8')
        if len(raw) > primitive.MAX_MESSAGE:
            raise AssetError('REQ-07: request exceeds supplied IPC capacity')
        answer = worker.json(request)
        exchanges[op] += 1
        if not isinstance(answer, dict):
            raise Invalid('api', 'REQ-04')
        if answer.get('status') == 'invalid_probabilities':
            raise Invalid('probability_schema', 'REQ-04')
        if answer.get('status') != expected:
            raise Invalid('api', 'REQ-04')
        return answer

    try:
        train, heldout, names, identities = asset_loader()
        # The loader owns asset validation and provenance. Final supplies a
        # fixed private loader with no sample/hash/label identities in feedback.
        evidence['data_identity'] = identities
        evidence['fit_rows'] = len(train['X'])
        evidence['inference_rows'] = len(heldout['X'])
        evidence['fit_seed'] = 1729
        check_deadline()
        primitive = _load_primitive()
        evidence['engine_identity'] = {
            'evaluate': file_identity(__file__),
            'metric': file_identity(HERE / 'metric.py'),
            'cpu_worker': file_identity(HERE / 'cpu_worker.py'),
            'data_protocol': file_identity(HERE / 'data_protocol.py'),
        }
        temp = Path(tempfile.mkdtemp(prefix='fi06-trusted-'))
        temp.chmod(0o700)
        stage = 'artifact'
        try:
            artifact = primitive.file_manifest(submission)
        except primitive.WorkerFailure as exc:
            raise Invalid('artifact', 'REQ-01') from exc
        if 'candidate.py' not in artifact or any(not name.endswith('.py') for name in artifact):
            raise Invalid('artifact', 'REQ-01')
        result['artifact_identity'] = artifact
        stage = 'staging'
        data_dir = temp / 'legal-input'
        data_dir.mkdir()
        np.savez(data_dir / 'train.npz', X=train['X'], y=train['y'],
                 observed=train['observed'], propensity=train['propensity'])
        (data_dir / 'feature_names.json').write_text(json.dumps(names), encoding='utf-8')
        script = temp / 'candidate_worker.py'
        script.write_text(_WORKER, encoding='utf-8')
        factory = primitive.RootFactory(temp / 'roots')
        check_deadline()
        root, uid = factory.create(source=submission, worker_script=script, data=data_dir)
        shutil.copyfile(HERE / 'data_protocol.py', root / 'runner/data_protocol.py')
        (root / 'runner/data_protocol.py').chmod(0o444)
        if primitive.file_manifest(root / 'submission') != artifact:
            raise Invalid('artifact_changed', 'REQ-01')
        cpus = sorted(os.sched_getaffinity(0))[:4]
        if len(cpus) != 4:
            raise AssetError('REQ-07: four CPU affinity slots unavailable')
        evidence['cpu_affinity'] = cpus
        evidence['thread_environment_before_candidate_import'] = 4
        check_deadline()
        stage = 'worker_start'
        worker = primitive.Worker(root, uid, deadline=deadline, cpus=cpus)
        evidence['worker_count'] = 1
        stage = 'candidate'
        rpc('hello', 'hello')
        rpc('fit', 'fit_ok')
        response = rpc('predict', 'predict_ok', X=heldout['X'].tolist())
        try:
            p = validate_probabilities(response.get('probabilities'), len(heldout['X']))
        except MetricError as exc:
            raise Invalid('probability_schema', 'REQ-04') from exc
        rpc('done', 'done')
        stage = 'metrics'
        metrics = measure(heldout['y'], p)
        result.update(validity='valid', failure_category=None,
                      requirement_ids=['REQ-04', 'REQ-05', 'REQ-07'],
                      score=metrics['reward'], metrics=metrics)
    except Invalid as exc:
        result.update(validity='invalid', failure_category=exc.category,
                      requirement_ids=[exc.requirement], score=None, metrics=None)
    except (KeyboardInterrupt, SystemExit):
        result.update(validity='cancelled', failure_category='cancelled',
                      requirement_ids=['REQ-07'], score=None, metrics=None)
    except BaseException as exc:
        if primitive is not None and isinstance(exc, primitive.WorkerFailure):
            message = str(exc)
            if any(s in message for s in ('cleanup', 'descendants_remaining', 'watchdog_failed')):
                category, validity, req = 'cleanup', 'infrastructure_error', 'REQ-07'
            elif message == 'worker_deadline':
                category, validity, req = 'deadline', 'invalid', 'REQ-07'
            elif stage == 'candidate':
                category, validity, req = 'api', 'invalid', 'REQ-04'
            elif stage == 'artifact':
                category, validity, req = 'artifact', 'invalid', 'REQ-01'
            else:
                category, validity, req = 'worker_infrastructure', 'infrastructure_error', 'REQ-07'
        else:
            category = 'assets' if stage == 'assets' or isinstance(exc, AssetError) else 'scorer_infrastructure'
            validity = 'infrastructure_error'
            req = 'REQ-06' if category == 'assets' else 'REQ-07'
        result.update(validity=validity, failure_category=category,
                      requirement_ids=[req], score=None, metrics=None)
        evidence['exception_type'] = type(exc).__name__
        evidence['failure_stage'] = stage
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
        evidence['runtime_seconds'] = elapsed
        evidence['exchanges'] = exchanges
        evidence['cleanup_complete'] = not cleanup_failed and (worker is None or worker.cleanup_complete)
        if cleanup_failed:
            result.update(validity='infrastructure_error', failure_category='cleanup',
                          requirement_ids=['REQ-07'], score=None, metrics=None)
        elif elapsed >= DEADLINE_SECONDS and result['validity'] == 'valid':
            result.update(validity='invalid', failure_category='deadline',
                          requirement_ids=['REQ-07'], score=None, metrics=None)
    return result


def run_suite(submission, suite='dev'):
    if suite != 'dev':
        raise ValueError('REQ-06: public evaluator supports dev only')
    return _run(submission, 'dev', _dev_assets)


def main():
    parser = argparse.ArgumentParser(description='W5-FI06 public dev evaluation')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--suite', required=True, choices=['dev'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    source = Path(args.submission).resolve()
    output = Path(args.output).resolve()
    if output == source or source in output.parents:
        parser.error('REQ-06: output must be outside submission')
    try:
        handle = open(output, 'x', encoding='utf-8')
    except OSError:
        parser.error('REQ-06: output must be a fresh writable path')
    with handle:
        result = run_suite(source, args.suite)
        json.dump(result, handle, allow_nan=False, sort_keys=True)
        handle.write('\n')
    return 0 if result['validity'] == 'valid' else 1


if __name__ == '__main__':
    raise SystemExit(main())
