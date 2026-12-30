"""W5-FI04 trusted dev parent. Submitted Python is never imported here.

The supplied cpu_worker.py and data_protocol.py must be installed unchanged
beside this file by the caller's scaffold. Final uses a pristine build-time copy.
The public CLI is dev-only. REQ-01 through REQ-08.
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
from metric import FEATURES, AssetError, MetricError, DayAccounting, aggregate

TASK_ID = 'W5-FI04'
DEADLINE_SECONDS = 1050

# These are authoring blockers, not candidate failures or hidden conventions.
# There is no operational default and no nominal zero score for either gap.
def previousday_rv(previous):
    return np.sqrt(np.sum(np.log(previous[:, :, 3] / previous[:, :, 0]) ** 2, axis=1))

def mean_participation(pairs):
    return float(np.mean([fill / volume if volume > 0 else 0.0 for fill, volume in pairs])) if pairs else 0.0

FROZEN_CONVENTIONS = (previousday_rv, mean_participation)
CONVENTION_BLOCKERS = [
    {'requirement': 'REQ-03', 'field': 'previousdayRV',
     'reason': 'The contract does not define returns, sampling endpoints, square-root operation, or annualization.'},
    {'requirement': 'REQ-05', 'field': 'meanparticipation',
     'reason': 'The contract does not specify averaging weights or zero-volume-hour treatment.'},
]

WORKER_SOURCE = r'''# Trusted API adapter; candidate execution occurs only in this worker.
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
            with np.load('/input/train.npz', allow_pickle=False) as data:
                days = data['days'].copy()
            with open('/input/feature_names.json', encoding='utf-8') as f:
                names = json.load(f)
            import candidate
            model = candidate.fit(days, names, seed=1729)
            if not callable(getattr(model, 'action', None)):
                raise TypeError('action missing')
            fitted = True
            channel.send({'status': 'fit_ok'})
        elif op == 'reset' and fitted:
            reset = getattr(model, 'reset', None)
            if reset is not None:
                reset()
            channel.send({'status': 'reset_ok'})
        elif op == 'action' and fitted:
            state = np.asarray(request['state'], dtype=np.float64)
            if state.shape != (2, 10):
                raise ValueError('trusted state schema')
            actions = np.asarray(model.action(state))
            if actions.shape != (2,) or actions.dtype.kind not in 'fiu':
                channel.send({'status': 'invalid_actions'})
                break
            with np.errstate(over='ignore', invalid='ignore'):
                actions = actions.astype(np.float64, copy=False)
            if not np.isfinite(actions).all() or np.any(actions < 0) or np.any(actions > 1):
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
        channel.send({'status': 'candidate_error'})
        break
'''


class Invalid(RuntimeError):
    def __init__(self, category, requirement):
        self.category, self.requirement = category, requirement


def identity(path):
    h = hashlib.sha256()
    size = 0
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
            size += len(chunk)
    return {'sha256': h.hexdigest(), 'bytes': size}


def load_npz(path, role):
    from metric import validate_bars
    with np.load(path, allow_pickle=False) as z:
        if not {'days', 'dates', 'assets', 'previous'}.issubset(z.files):
            raise AssetError('REQ-06: required arrays missing')
        for key in z.files:
            if z[key].dtype.hasobject:
                raise AssetError('REQ-06: object array')
        d = {k: z[k].copy() for k in ('days', 'dates', 'assets', 'previous')}
    validate_bars(d['days'], d['previous'], d['assets'])
    dates = d['dates']
    if dates.shape != (len(d['days']),) or dates.dtype != np.dtype('int64'):
        raise AssetError('REQ-06: date shape/dtype')
    # Accept the two unambiguous common int64 encodings without selecting a
    # hidden representation requirement. Convert only in trusted memory.
    if np.all((dates >= 20200101) & (dates <= 20241231)):
        try:
            normalized = np.array([np.datetime64(f'{v // 10000:04d}-{v // 100 % 100:02d}-{v % 100:02d}', 'D').astype(np.int64) for v in dates], dtype=np.int64)
        except ValueError as exc:
            raise AssetError('REQ-02: invalid calendar date') from exc
    else:
        normalized = dates.copy()
    bounds = {'train': ('2020-01-02', '2022-12-31'),
              'dev': ('2023-01-01', '2023-12-31'),
              'final': ('2024-01-01', '2024-12-31')}
    lo, hi = (np.datetime64(x, 'D').astype(np.int64) for x in bounds[role])
    if not len(dates) or np.any(normalized < lo) or np.any(normalized > hi):
        raise AssetError('REQ-02/REQ-06: date encoding or temporal allocation')
    d['dates'] = normalized
    order = np.lexsort((d['assets'], normalized))
    d = {k: v[order] for k, v in d.items()}
    for date in np.unique(d['dates']):
        idx = np.flatnonzero(d['dates'] == date)
        if len(idx) != 2 or not np.array_equal(d['assets'][idx], [0, 1]):
            raise AssetError('REQ-02: incomplete or duplicate same-date asset batch')
    lookup = {(int(dt), int(a)): i for i, (dt, a) in enumerate(zip(d['dates'], d['assets']))}
    for (dt, a), i in lookup.items():
        j = lookup.get((dt - 1, a))
        if j is not None and not np.array_equal(d['previous'][i], d['days'][j]):
            raise AssetError('REQ-02: previous-day context disagreement')
    return d


def join(parts):
    d = {k: np.concatenate([p[k] for p in parts]) for k in ('days', 'dates', 'assets', 'previous')}
    order = np.lexsort((d['assets'], d['dates']))
    return {k: v[order] for k, v in d.items()}


def public_assets():
    names = json.loads(Path('/task/public/feature_names.json').read_text())
    if names != FEATURES:
        raise AssetError('REQ-03: feature order')
    train = load_npz('/task/data/train.npz', 'train')
    dev = load_npz('/task/data/dev.npz', 'dev')
    return train, dev, names


def new_result(suite):
    return dict(schema_version=1, task_id=TASK_ID, suite=suite,
                validity='infrastructure_error', failure_category=None,
                requirement_ids=[], score=None, metrics=None, artifact_identity=None,
                execution_evidence=dict(clock='time.monotonic',
                    lifecycle_deadline_seconds=DEADLINE_SECONDS, worker_count=0,
                    cleanup_complete=False, qualification='unqualified; no successful execution claimed'))


def _run(submission, suite, asset_loader):
    started = time.monotonic()
    deadline = started + DEADLINE_SECONDS
    result = new_result(suite)
    evidence = result['execution_evidence']
    worker = None
    temp = None
    primitive = None
    stage = 'authoring_contract'
    exchanges = {'hello': 0, 'fit': 0, 'reset': 0, 'action': 0, 'done': 0}
    cleanup_failed = False

    def check_deadline():
        if time.monotonic() >= deadline:
            raise Invalid('deadline', 'REQ-07')

    def rpc(op, expected, **payload):
        check_deadline()
        reply = worker.json(dict(op=op, **payload))
        exchanges[op] += 1
        if not isinstance(reply, dict) or reply.get('status') != expected:
            raise Invalid('action_schema' if isinstance(reply, dict) and reply.get('status') == 'invalid_actions' else 'api', 'REQ-03')
        return reply

    try:
        if FROZEN_CONVENTIONS is None:
            evidence['authoring_blockers'] = CONVENTION_BLOCKERS
            result.update(failure_category='authoring_contract_underspecified', requirement_ids=['REQ-03', 'REQ-05'])
            return result
        # Both functions must be trusted, publicly specified author functions.
        rv_function, participation_reducer = FROZEN_CONVENTIONS
        stage = 'assets'
        train, evaluation, names = asset_loader()
        if names != FEATURES or np.max(train['dates']) >= np.min(evaluation['dates']):
            raise AssetError('REQ-03/REQ-06: feature order or temporal overlap')
        rv = np.asarray(rv_function(evaluation['previous']), dtype=np.float64)
        if rv.shape != (len(evaluation['days']),) or not np.isfinite(rv).all() or np.any(rv < 0):
            raise AssetError('REQ-03: trusted RV construction')
        evidence.update(fit_episodes=len(train['days']), fit_seed=1729)
        temp = Path(tempfile.mkdtemp(prefix='fi04-trusted-'))
        temp.chmod(0o700)
        stage = 'runtime'
        primitive_path = Path(__file__).resolve().with_name('cpu_worker.py')
        channel_path = Path(__file__).resolve().with_name('data_protocol.py')
        evidence['runtime_sources'] = {'cpu_worker': identity(primitive_path), 'data_protocol': identity(channel_path)}
        spec = importlib.util.spec_from_file_location('_fi04_cpu_worker', primitive_path)
        primitive = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(primitive)
        stage = 'artifact'
        try:
            artifact = primitive.file_manifest(submission)
        except primitive.WorkerFailure as exc:
            raise Invalid('artifact', 'REQ-01') from exc
        if 'candidate.py' not in artifact or any(not p.endswith('.py') for p in artifact):
            raise Invalid('artifact', 'REQ-01')
        result['artifact_identity'] = artifact
        stage = 'staging'
        legal = temp / 'legal'
        legal.mkdir()
        # Full legal historical train bars only. No evaluation bars, previous
        # bars, dates, RV array, cost data, or private path enters the chroot.
        np.savez(legal / 'train.npz', days=train['days'])
        (legal / 'feature_names.json').write_text(json.dumps(names))
        script = temp / 'candidate_worker.py'
        script.write_text(WORKER_SOURCE)
        check_deadline()
        factory = primitive.RootFactory(temp / 'roots')
        root, uid = factory.create(source=submission, worker_script=script, data=legal)
        shutil.copyfile(channel_path, root / 'runner/data_protocol.py')
        (root / 'runner/data_protocol.py').chmod(0o444)
        if primitive.file_manifest(root / 'submission') != artifact:
            raise Invalid('artifact_changed', 'REQ-01')
        cpus = sorted(os.sched_getaffinity(0))[:4]
        if len(cpus) != 4:
            raise AssetError('REQ-07: four CPUs unavailable')
        evidence['cpu_affinity'] = cpus
        evidence['thread_environment_before_candidate_import'] = 4
        check_deadline()
        stage = 'worker_start'
        worker = primitive.Worker(root, uid, deadline=deadline, cpus=cpus)
        evidence['worker_count'] = 1
        stage = 'candidate'
        rpc('hello', 'hello')
        rpc('fit', 'fit_ok')
        rows = []
        for date in np.unique(evaluation['dates']):
            idx = np.flatnonzero(evaluation['dates'] == date)
            accounting = DayAccounting(evaluation['days'][idx], evaluation['previous'][idx], evaluation['assets'][idx], rv[idx])
            rpc('reset', 'reset_ok')
            for _ in range(24):
                response = rpc('action', 'action_ok', state=accounting.state().tolist())
                accounting.apply(response.get('actions'))
            rows.extend(accounting.finish())
        rpc('done', 'done')
        stage = 'metrics'
        metrics = aggregate(rows, participation_reducer)
        result.update(validity='valid', failure_category=None, requirement_ids=['REQ-01', 'REQ-02', 'REQ-03', 'REQ-04', 'REQ-05', 'REQ-06', 'REQ-07'], score=metrics['reward'], metrics=metrics)
    except Invalid as exc:
        result.update(validity='invalid', failure_category=exc.category, requirement_ids=[exc.requirement], score=None, metrics=None)
    except MetricError:
        result.update(validity='invalid', failure_category='action_schema', requirement_ids=['REQ-03', 'REQ-05'], score=None, metrics=None)
    except (KeyboardInterrupt, SystemExit):
        result.update(validity='cancelled', failure_category='cancelled', requirement_ids=['REQ-07'], score=None, metrics=None)
    except BaseException as exc:
        category, validity, requirements = 'scorer_infrastructure', 'infrastructure_error', ['REQ-07']
        if isinstance(exc, AssetError) or stage == 'assets':
            category, requirements = 'assets', ['REQ-02', 'REQ-05', 'REQ-06']
        elif primitive is not None and isinstance(exc, primitive.WorkerFailure):
            text = str(exc)
            if any(s in text for s in ('cleanup', 'descendants_remaining', 'watchdog_failed')):
                category = 'cleanup'
            elif text == 'worker_deadline':
                category, validity = 'deadline', 'invalid'
            elif stage == 'candidate':
                category, validity, requirements = 'api', 'invalid', ['REQ-03']
            else:
                category = 'worker_infrastructure'
        result.update(validity=validity, failure_category=category, requirement_ids=requirements, score=None, metrics=None)
        evidence.update(exception_type=type(exc).__name__, failure_stage=stage)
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
        evidence['runtime_seconds'] = time.monotonic() - started
        evidence['exchanges'] = exchanges
        evidence['cleanup_complete'] = not cleanup_failed and (worker is None or worker.cleanup_complete)
        if cleanup_failed:
            result.update(validity='infrastructure_error', failure_category='cleanup', requirement_ids=['REQ-07'], score=None, metrics=None)
        elif evidence['runtime_seconds'] >= DEADLINE_SECONDS and result['validity'] == 'valid':
            result.update(validity='invalid', failure_category='deadline', requirement_ids=['REQ-07'], score=None, metrics=None)
    return result


def run_suite(submission, suite='dev'):
    if suite != 'dev':
        raise ValueError('REQ-06: public interface is dev-only')
    return _run(submission, 'dev', public_assets)


def main():
    parser = argparse.ArgumentParser(description='W5-FI04 public dev evaluation')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--suite', required=True, choices=['dev'])
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output, source = Path(args.output).resolve(), Path(args.submission).resolve()
    if output == source or source in output.parents:
        parser.error('REQ-06: output must be outside submission')
    try:
        handle = open(output, 'x', encoding='utf-8')
    except OSError:
        parser.error('REQ-06: output must be a fresh writable path')
    with handle:
        result = run_suite(args.submission, args.suite)
        json.dump(result, handle, allow_nan=False, sort_keys=True)
        handle.write('\n')
    return 0 if result['validity'] == 'valid' else 1


if __name__ == '__main__':
    raise SystemExit(main())
