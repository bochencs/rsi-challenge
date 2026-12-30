"""Trusted W6-ST02 development evaluator, REQ-01 through REQ-08.

Assembly dependencies: install the EXACT supplied worker_runtime_source as
/task/public/cpu_worker.py and worker_channel_source as data_protocol.py.
Neither dependency nor candidate code is imported from the submission path.
The private entrypoint supplies a fixed private asset loader, not a public CLI.
"""
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import shutil
import stat
import tempfile
import time
import numpy as np
from metric import AssetError, MetricError, validate_data, validate_alarms, score_dataset

TASK_ID = 'W6-ST02'
DEADLINE_SECONDS = 1050
PUBLIC = Path('/task/public')

WORKER_ADAPTER = r'''# Trusted adapter executed only inside the supplied worker boundary.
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
        op = request['op']
        if op == 'hello':
            channel.send({'status': 'hello'})
        elif op == 'fit' and not fitted:
            with np.load('/input/train.npz', allow_pickle=False) as z:
                training = {k: z[k].copy() for k in ('values', 'timestamps', 'offsets', 'windows')}
            import candidate
            model = candidate.fit(training, seed=1729)
            if not callable(getattr(model, 'update', None)):
                raise TypeError('REQ-04: detector.update')
            fitted = True
            channel.send({'status': 'fit_ok'})
        elif op == 'update' and fitted:
            values = np.asarray(request['values'], dtype=np.float64)
            ids = np.asarray(request['stream_ids'], dtype=np.int64)
            times = np.asarray(request['elapsed_seconds'], dtype=np.int64)
            alarms = np.asarray(model.update(values, ids, times))
            if alarms.shape != values.shape or alarms.dtype != np.dtype('bool'):
                channel.send({'status': 'invalid_alarms'})
                break
            channel.send({'status': 'update_ok', 'alarms': alarms.tolist()})
        elif op == 'done':
            channel.send({'status': 'done'})
            break
        else:
            raise ValueError('REQ-04: operation sequence')
    except EOFError:
        break
    except BaseException:
        channel.send({'status': 'candidate_error'})
        break
'''


class Invalid(RuntimeError):
    def __init__(self, category, requirement):
        self.category = category
        self.requirement = requirement
        super().__init__(requirement)


def identity(path):
    h = hashlib.sha256()
    size = 0
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
            size += len(block)
    return {'bytes': size, 'sha256': h.hexdigest()}


def load_asset(path, manifest_path, role):
    """Author-built, pristine manifests are trusted inputs, not candidate receipts."""
    path = Path(path)
    manifest = json.loads(Path(manifest_path).read_text(encoding='utf-8'))
    if manifest.get('task_id') != TASK_ID or manifest.get('schema_version') != 1:
        raise AssetError('REQ-08: asset manifest schema')
    record = manifest['files'][path.name]
    actual = identity(path)
    if record['identity'] != actual or record['role'] != role:
        raise AssetError('REQ-08: asset identity/role mismatch')
    with np.load(path, allow_pickle=False) as z:
        d = {k: z[k].copy() for k in z.files}
    validate_data(d, role)
    return d, actual


def dev_assets():
    manifest = PUBLIC / 'data_manifest.json'
    train, train_id = load_asset('/task/data/train.npz', manifest, 'train')
    dev, dev_id = load_asset('/task/data/dev.npz', manifest, 'dev')
    return train, dev, {'train': train_id, 'dev': dev_id}


def causal_rounds(d):
    """REQ-03/REQ-04: exactly the next local point of every active stream.

    Indices stay parent-only. IDs are stable opaque integers, not filenames.
    Windows and groups never enter a request. No whole-stream data are staged.
    """
    offsets = d['offsets']
    lengths = np.diff(offsets)
    ids = np.arange(len(lengths), dtype=np.int64)
    for r in range(int(lengths.max())):
        active = ids[lengths > r]
        indices = offsets[active] + r
        yield indices, {
            'values': d['values'][indices].tolist(),
            'stream_ids': active.tolist(),
            'elapsed_seconds': d['timestamps'][indices].tolist(),
        }


def protected_dependency(path):
    p = Path(path)
    s = p.lstat()
    if not stat.S_ISREG(s.st_mode) or s.st_uid != 0 or s.st_mode & 0o022:
        raise AssetError('REQ-01/REQ-07: unprotected trusted runtime dependency')
    return p


def new_result(suite):
    return {
        'schema_version': 1, 'task_id': TASK_ID, 'suite': suite,
        'validity': 'infrastructure_error', 'failure_category': None,
        'requirement_ids': [], 'score': None, 'metrics': None,
        'artifact_identity': None,
        'execution_evidence': {
            'clock': 'time.monotonic', 'lifecycle_deadline_seconds': 1050,
            'worker_count': 0, 'cleanup_complete': False,
            'qualification': 'No runtime qualification, solver trial, or difficulty measurement is implied by this generated evaluator.',
        },
    }


def run_engine(submission, suite, asset_loader):
    started = time.monotonic()
    deadline = started + DEADLINE_SECONDS
    result = new_result(suite)
    evidence = result['execution_evidence']
    temp = None
    worker = None
    primitive = None
    stage = 'assets'
    exchanges = {'hello': 0, 'fit': 0, 'update': 0, 'done': 0}
    cleanup_failed = False

    def invalid(category, req):
        raise Invalid(category, req)

    def check_deadline():
        if time.monotonic() >= deadline:
            invalid('deadline', 'REQ-07')

    def rpc(op, expected, **payload):
        check_deadline()
        request = {'op': op, **payload}
        if len(json.dumps(request, allow_nan=False).encode()) > primitive.MAX_MESSAGE:
            raise AssetError('REQ-04/REQ-07: causal round exceeds supplied transport')
        response = worker.json(request)
        exchanges[op] += 1
        if not isinstance(response, dict):
            invalid('api', 'REQ-04')
        if response.get('status') == 'invalid_alarms':
            invalid('alarm_schema', 'REQ-04')
        if response.get('status') != expected:
            invalid('api', 'REQ-04')
        return response

    try:
        train, evaluation, asset_ids = asset_loader()
        validate_data(train, 'train')
        validate_data(evaluation, suite)
        evidence['data_identity'] = asset_ids if suite == 'dev' else {'verified_against_pristine_private_manifest': True}
        evidence['fit_seed'] = 1729
        evidence['fit_streams'] = len(train['groups'])
        evidence['fit_points'] = len(train['values'])
        stage = 'runtime'
        primitive_path = protected_dependency(PUBLIC / 'cpu_worker.py')
        channel_path = protected_dependency(PUBLIC / 'data_protocol.py')
        evidence['runtime_identity'] = {'cpu_worker.py': identity(primitive_path), 'data_protocol.py': identity(channel_path)}
        spec = importlib.util.spec_from_file_location('_st02_trusted_cpu_worker', primitive_path)
        primitive = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(primitive)
        check_deadline()
        stage = 'artifact'
        try:
            artifact = primitive.file_manifest(submission)
        except primitive.WorkerFailure as exc:
            raise Invalid('artifact', 'REQ-01') from exc
        if 'candidate.py' not in artifact or any(not name.endswith('.py') for name in artifact):
            invalid('artifact', 'REQ-01')
        result['artifact_identity'] = artifact
        stage = 'staging'
        temp = Path(tempfile.mkdtemp(prefix='st02-trusted-'))
        temp.chmod(0o700)
        legal = temp / 'legal-training'
        legal.mkdir()
        np.savez(legal / 'train.npz', **{k: train[k] for k in ('values', 'timestamps', 'offsets', 'windows')})
        script = temp / 'worker.py'
        script.write_text(WORKER_ADAPTER, encoding='utf-8')
        factory = primitive.RootFactory(temp / 'roots')
        check_deadline()
        root, uid = factory.create(source=submission, worker_script=script, data=legal)
        shutil.copyfile(channel_path, root / 'runner/data_protocol.py')
        (root / 'runner/data_protocol.py').chmod(0o444)
        if primitive.file_manifest(root / 'submission') != artifact:
            invalid('artifact_changed', 'REQ-01')
        cpus = sorted(os.sched_getaffinity(0))[:4]
        if len(cpus) != 4:
            raise AssetError('REQ-07: four CPU affinity slots unavailable')
        evidence['cpu_affinity'] = cpus
        evidence['thread_environment_before_numpy_and_candidate_import'] = 4
        check_deadline()
        stage = 'worker_start'
        worker = primitive.Worker(root, uid, deadline=deadline, cpus=cpus)
        evidence['worker_count'] = 1
        stage = 'candidate'
        rpc('hello', 'hello')
        rpc('fit', 'fit_ok')
        alarms = np.empty(len(evaluation['values']), dtype=bool)
        received = 0
        for indices, payload in causal_rounds(evaluation):
            response = rpc('update', 'update_ok', **payload)
            try:
                batch = validate_alarms(response.get('alarms'), len(indices))
            except MetricError as exc:
                raise Invalid('alarm_schema', 'REQ-04') from exc
            alarms[indices] = batch
            received += len(indices)
        if received != len(alarms):
            raise AssetError('REQ-03: scheduler observation coverage')
        rpc('done', 'done')
        evidence['observations_validated'] = received
        evidence['causal_rounds'] = exchanges['update']
        stage = 'metrics'
        metrics = score_dataset(evaluation, alarms)
        result.update(validity='valid', failure_category=None,
                      requirement_ids=['REQ-01', 'REQ-02', 'REQ-03', 'REQ-04', 'REQ-05', 'REQ-06', 'REQ-07', 'REQ-08'],
                      score=metrics['native_score'], metrics=metrics)
    except Invalid as exc:
        result.update(validity='invalid', failure_category=exc.category,
                      requirement_ids=[exc.requirement], score=None, metrics=None)
    except (KeyboardInterrupt, SystemExit):
        result.update(validity='cancelled', failure_category='cancelled',
                      requirement_ids=['REQ-07'], score=None, metrics=None)
    except BaseException as exc:
        category, validity, req = 'scorer_infrastructure', 'infrastructure_error', 'REQ-07'
        if isinstance(exc, AssetError) or stage == 'assets':
            category, req = 'assets', 'REQ-08'
        elif primitive is not None and isinstance(exc, primitive.WorkerFailure):
            message = str(exc)
            if any(s in message for s in ('cleanup', 'descendants_remaining', 'watchdog_failed')):
                category = 'cleanup'
            elif message == 'worker_deadline':
                category, validity = 'deadline', 'invalid'
            elif stage == 'candidate':
                category, validity, req = 'api', 'invalid', 'REQ-04'
            else:
                category = 'worker_infrastructure'
        result.update(validity=validity, failure_category=category,
                      requirement_ids=[req], score=None, metrics=None)
        evidence['failure_stage'] = stage
        evidence['exception_type'] = type(exc).__name__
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
    return run_engine(submission, 'dev', dev_assets)


def main():
    p = argparse.ArgumentParser(description='W6-ST02 public development evaluator')
    p.add_argument('--submission', required=True)
    p.add_argument('--suite', choices=['dev'], required=True)
    p.add_argument('--output', required=True)
    args = p.parse_args()
    source = Path(args.submission).resolve()
    output = Path(args.output).resolve()
    reward_dir = Path('/logs/verifier')
    if output == source or source in output.parents or output == reward_dir or reward_dir in output.parents:
        p.error('REQ-01/REQ-06: dev output must be outside submission and verifier reward channel')
    try:
        handle = output.open('x', encoding='utf-8')
    except OSError:
        p.error('REQ-06: output must be a fresh writable path')
    with handle:
        result = run_suite(args.submission, args.suite)
        json.dump(result, handle, allow_nan=False, sort_keys=True)
        handle.write('\n')
    return 0 if result['validity'] == 'valid' else 1


if __name__ == '__main__':
    raise SystemExit(main())
