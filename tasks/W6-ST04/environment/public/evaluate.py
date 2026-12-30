"""W6-ST04 trusted public dev evaluator. Public CLI has no final-data override.

Assembly interface (not additional candidate requirements): install the supplied
EXACT cpu_worker.py and data_protocol.py beside this file. Install pristine
/task/data/{train,dev}.npz, feature_names.json and data_manifest.json. The latter
has files mapping basenames to {sha256, bytes}. Dev contains factual outcomes
only; public feedback uses IPW. Private final alone has oracle means. If ids are absent from a public NPZ, put its row-aligned
IDs in manifest-pinned split_ids.npz under the corresponding train/dev key.
No private generator, final labels, or candidate code is loaded in this module.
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
from metric import MetricError, policy_metrics, ipw_policy_metrics, validate_scores, validate_ids

TASK_ID = 'W6-ST04'
DEADLINE_SECONDS = 1050
PUBLIC = Path('/task/public')
DATA = Path('/task/data')

# Task-specific adapter, not a modification to the supplied CPU isolation
# primitive or data_protocol.py. Candidate code runs only in this process.
ADAPTER = r'''import os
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
fitted = False
model = None
while True:
    try:
        request = json.loads(channel.receive())
        op = request['op']
        if op == 'hello':
            channel.send({'status': 'hello'})
        elif op == 'fit' and not fitted:
            with np.load('/input/train.npz', allow_pickle=False) as data:
                X, T, Y, p = [data[k].copy() for k in ('X', 'T', 'Y', 'p')]
            with open('/input/feature_names.json', encoding='utf-8') as f:
                names = json.load(f)
            import candidate
            model = candidate.fit(X, T, Y, p, names, seed=1729)
            if not callable(getattr(model, 'score', None)):
                raise TypeError('REQ-04')
            fitted = True
            channel.send({'status': 'fit_ok'})
        elif op == 'score' and fitted:
            X = np.asarray(request['X'], dtype=np.float64)
            if X.ndim != 2 or X.shape[1] != 23:
                raise ValueError('REQ-04')
            scores = np.asarray(model.score(X))
            if (scores.shape != (len(X),) or scores.dtype != np.dtype('float64')
                    or not np.isfinite(scores).all()):
                channel.send({'status': 'invalid_scores'})
                break
            channel.send({'status': 'score_ok', 'scores': scores.tolist()})
        elif op == 'done':
            channel.send({'status': 'done'})
            break
        else:
            raise ValueError('REQ-04')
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


def identity(path):
    digest = hashlib.sha256()
    size = 0
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            digest.update(block)
            size += len(block)
    return {'bytes': size, 'sha256': digest.hexdigest()}


def trusted_path(path):
    """Fail closed on agent-writable verifier code/assets, including ancestors."""
    path = Path(path)
    for item in (path, *path.parents):
        st = item.lstat()
        if item.is_symlink() or st.st_uid != 0 or st.st_mode & 0o022:
            raise AssetError('REQ-01/REQ-07: pristine controller-owned path required')
    return path


def read_manifest(path):
    path = trusted_path(path)
    manifest = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(manifest, dict) or not isinstance(manifest.get('files'), dict):
        raise AssetError('REQ-08: manifest schema')
    return manifest


def checked_file(path, manifest, key):
    path = trusted_path(path)
    observed = identity(path)
    if manifest['files'].get(key) != observed:
        raise AssetError('REQ-08: authoritative bytes mismatch')
    return observed


def load_npz(path, role, manifest, ids_fallback=None):
    file_id = checked_file(path, manifest, role + '.npz')
    with np.load(path, allow_pickle=False) as z:
        # Load every member, rejecting pickled/object arrays even if unused.
        raw = {name: z[name].copy() for name in z.files}
    if any(a.dtype.hasobject for a in raw.values()):
        raise AssetError('REQ-06: object data')
    required = {'X'} if role == 'final' else {'X', 'T', 'Y', 'p'}
    if role == 'final':
        required |= {'mu0', 'mu1'}
    if not required.issubset(raw):
        raise AssetError('REQ-06: missing arrays')
    if 'ids' not in raw and ids_fallback is not None:
        raw['ids'] = ids_fallback.copy()
    n = {'train': 18000, 'dev': 6000, 'final': 6000}[role]
    X = raw['X']
    if X.shape != (n, 23) or X.dtype != np.dtype('float64') or not np.isfinite(X).all():
        raise AssetError('REQ-02/REQ-06: feature schema')
    for name in (() if role == 'final' else ('T', 'Y')):
        a = raw[name]
        if a.shape != (n,) or a.dtype != np.dtype('int64') or not np.isin(a, [0, 1]).all():
            raise AssetError('REQ-03/REQ-06: factual schema')
    if role == 'final' and 'p' not in raw:
        raw['p'] = np.full(n, 0.5, dtype=np.float64)
    p = raw['p']
    if p.shape != (n,) or p.dtype != np.dtype('float64') or not np.equal(p, 0.5).all():
        raise AssetError('REQ-03/REQ-06: propensity schema')
    if 'ids' not in raw:
        raise AssetError('REQ-02/REQ-05: authoritative row-aligned original IDs missing')
    try:
        validate_ids(raw['ids'], n)
    except MetricError as exc:
        raise AssetError('REQ-02: ID schema') from exc
    if role == 'final':
        for name in ('mu0', 'mu1'):
            a = raw[name]
            if a.shape != (n,) or a.dtype != np.dtype('float64') or not np.isfinite(a).all():
                raise AssetError('REQ-03/REQ-06: oracle schema')
            if np.any(a < 0) or np.any(a > 1):
                raise AssetError('REQ-03: oracle range')
        if np.any(raw['mu1'] < 0.02) or np.any(raw['mu1'] > 0.98):
            raise AssetError('REQ-03: clipped treated mean range')
    # Discard all extra columns, including evaluation labels from fit data.
    keys = ('X', 'p', 'ids', 'mu0', 'mu1') if role == 'final' else ('X', 'T', 'Y', 'p', 'ids')
    return {key: raw[key] for key in keys}, file_id


def load_assets(manifest_path, final_path=None):
    """Trusted assembly function; the public CLI never supplies final_path."""
    manifest = read_manifest(manifest_path)
    names_path = PUBLIC / 'feature_names.json'
    names_id = checked_file(names_path, manifest, 'feature_names.json')
    names = json.loads(names_path.read_text(encoding='utf-8'))
    if (not isinstance(names, list) or len(names) != 23
            or any(not isinstance(x, str) or not x for x in names)
            or len(set(names)) != 23):
        raise AssetError('REQ-02/REQ-04: feature names')
    fallback = {}
    if 'split_ids.npz' in manifest['files']:
        path = PUBLIC / 'split_ids.npz'
        checked_file(path, manifest, 'split_ids.npz')
        with np.load(path, allow_pickle=False) as z:
            fallback = {k: z[k].copy() for k in z.files}
    train, train_id = load_npz(DATA / 'train.npz', 'train', manifest, fallback.get('train'))
    dev, dev_id = load_npz(DATA / 'dev.npz', 'dev', manifest, fallback.get('dev'))
    if final_path is None:
        parts = [train, dev]
        evaluation = dev
        fit = {k: train[k] for k in ('X', 'T', 'Y', 'p')}
        evidence = {'train': train_id, 'dev': dev_id, 'feature_names': names_id,
                    'manifest': identity(manifest_path)}
    else:
        final, _ = load_npz(final_path, 'final', manifest)
        parts = [train, dev, final]
        evaluation = final
        fit = {k: np.concatenate([train[k], dev[k]], axis=0) for k in ('X', 'T', 'Y', 'p')}
        # No private file hashes, IDs, labels, or generator material in feedback.
        evidence = {'authoritative_manifest_verified': True, 'private_identities_redacted': True}
    all_ids = np.concatenate([part['ids'] for part in parts])
    if len(np.unique(all_ids)) != len(all_ids):
        raise AssetError('REQ-02: overlapping splits')
    if final_path is not None:
        # Independently verify the frozen SHA ordering, not a public RNG seed.
        order = sorted((int(x) for x in all_ids), key=lambda x: hashlib.sha256(
            ('W6-ST04/split/v1:' + str(x)).encode('ascii')).digest())
        for part, expected in zip(parts, (order[:18000], order[18000:24000], order[24000:])):
            if set(map(int, part['ids'])) != set(expected):
                raise AssetError('REQ-02: split allocation')
    return fit, evaluation, names, evidence


def dev_assets():
    return load_assets(PUBLIC / 'data_manifest.json')


def new_result(suite):
    return {
        'schema_version': 1, 'task_id': TASK_ID, 'suite': suite,
        'validity': 'infrastructure_error', 'failure_category': None,
        'requirement_ids': [], 'score': None, 'metrics': None,
        'artifact_identity': None,
        'execution_evidence': {
            'clock': 'time.monotonic', 'lifecycle_deadline_seconds': DEADLINE_SECONDS,
            'worker_count': 0, 'cleanup_complete': False,
            'qualification': 'runtime isolation qualification and difficulty unmeasured',
        },
    }


def run_engine(submission, suite, asset_loader):
    """Parent-only lifecycle. No source import, pickle, or callable IPC."""
    started = time.monotonic()
    deadline = started + DEADLINE_SECONDS
    result = new_result(suite)
    evidence = result['execution_evidence']
    temp = None
    worker = None
    primitive = None
    stage = 'assets'
    cleanup_failed = False
    exchanges = {'hello': 0, 'fit': 0, 'score': 0, 'done': 0}

    def fail(validity, category, requirement):
        result.update(validity=validity, failure_category=category,
                      requirement_ids=[requirement], score=None, metrics=None)

    def check_deadline():
        if time.monotonic() >= deadline:
            if stage == 'candidate':
                raise Invalid('deadline', 'REQ-07')
            raise AssetError('REQ-07: preparation deadline')

    def rpc(op, expected, **payload):
        check_deadline()
        request = {'op': op, **payload}
        if len(json.dumps(request, allow_nan=False).encode()) > primitive.MAX_MESSAGE:
            raise AssetError('REQ-07: numeric transport feasibility')
        answer = worker.json(request)
        exchanges[op] += 1
        if not isinstance(answer, dict):
            raise Invalid('api', 'REQ-04')
        if answer.get('status') == 'invalid_scores':
            raise Invalid('score_schema', 'REQ-05')
        if answer.get('status') != expected:
            raise Invalid('api', 'REQ-04')
        return answer

    try:
        fit, evaluation, names, data_identity = asset_loader()
        evidence['data_identity'] = data_identity
        evidence['fit_rows'] = len(fit['X'])
        evidence['evaluation_rows'] = len(evaluation['X'])
        evidence['fit_seed'] = 1729
        evidence['simulation'] = 'controlled potential outcomes on real credit covariates; not a real randomized trial'
        check_deadline()
        # These two files must be supplied byte-for-byte by assembly, not by the
        # candidate and not synthesized from the unrelated FI05 API adapter.
        runtime_path = trusted_path(PUBLIC / 'cpu_worker.py')
        channel_path = trusted_path(PUBLIC / 'data_protocol.py')
        evidence['runtime_source_identity'] = identity(runtime_path)
        evidence['channel_source_identity'] = identity(channel_path)
        spec = importlib.util.spec_from_file_location('_st04_cpu_worker', runtime_path)
        primitive = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(primitive)
        stage = 'artifact'
        try:
            artifact = primitive.file_manifest(submission)
        except primitive.WorkerFailure as exc:
            raise Invalid('artifact', 'REQ-01') from exc
        if 'candidate.py' not in artifact or any(not name.endswith('.py') for name in artifact):
            raise Invalid('artifact', 'REQ-01')
        result['artifact_identity'] = artifact
        stage = 'staging'
        temp = Path(tempfile.mkdtemp(prefix='st04-trusted-'))
        temp.chmod(0o700)
        legal = temp / 'legal-input'
        legal.mkdir()
        # Explicit whitelist: neither IDs nor any mu column enters the worker.
        np.savez(legal / 'train.npz', **{k: fit[k] for k in ('X', 'T', 'Y', 'p')})
        (legal / 'feature_names.json').write_text(json.dumps(names), encoding='utf-8')
        adapter_path = temp / 'adapter.py'
        adapter_path.write_text(ADAPTER, encoding='utf-8')
        factory = primitive.RootFactory(temp / 'roots')
        check_deadline()
        root, uid = factory.create(source=submission, worker_script=adapter_path, data=legal)
        shutil.copyfile(channel_path, root / 'runner/data_protocol.py')
        (root / 'runner/data_protocol.py').chmod(0o444)
        if identity(root / 'runner/data_protocol.py') != identity(channel_path):
            raise AssetError('REQ-07: channel copy')
        if primitive.file_manifest(root / 'submission') != artifact:
            raise Invalid('artifact_changed', 'REQ-01')
        cpus = sorted(os.sched_getaffinity(0))[:4]
        if len(cpus) != 4:
            raise AssetError('REQ-07: four CPUs unavailable')
        evidence['cpu_affinity'] = cpus
        evidence['threads_before_candidate_import'] = 4
        check_deadline()
        stage = 'worker_start'
        worker = primitive.Worker(root, uid, deadline=deadline, cpus=cpus)
        evidence['worker_count'] = 1
        stage = 'candidate'
        rpc('hello', 'hello')
        rpc('fit', 'fit_ok')
        # One complete heldout batch: no uncontracted batching assumption and no
        # factual outcomes, oracle means, original IDs, or reward in the request.
        response = rpc('score', 'score_ok', X=evaluation['X'].tolist())
        try:
            scores = validate_scores(response.get('scores'), len(evaluation['X']))
        except (MetricError, ValueError, TypeError, OverflowError) as exc:
            raise Invalid('score_schema', 'REQ-05') from exc
        rpc('done', 'done')
        stage = 'metrics'
        if suite == 'dev':
            metrics = ipw_policy_metrics(scores, evaluation['ids'], evaluation['T'], evaluation['Y'], evaluation['p'])
            native = metrics['estimated_incremental_outcome_probability_per_population_member']
        else:
            metrics = policy_metrics(scores, evaluation['ids'], evaluation['mu0'], evaluation['mu1'], evaluation['p'])
            native = metrics['expected_incremental_outcome_probability_per_population_member']
        result.update(validity='valid', failure_category=None,
                      requirement_ids=['REQ-01', 'REQ-02', 'REQ-03', 'REQ-04', 'REQ-05', 'REQ-06', 'REQ-07', 'REQ-08'],
                      score=native,
                      metrics=metrics)
    except Invalid as exc:
        fail('invalid', exc.category, exc.requirement)
    except (KeyboardInterrupt, SystemExit):
        fail('cancelled', 'cancelled', 'REQ-07')
    except BaseException as exc:
        if primitive is not None and isinstance(exc, primitive.WorkerFailure):
            message = str(exc)
            if any(s in message for s in ('cleanup', 'descendants_remaining', 'watchdog_failed')):
                fail('infrastructure_error', 'cleanup', 'REQ-07')
            elif stage == 'candidate' and message == 'worker_deadline':
                fail('invalid', 'deadline', 'REQ-07')
            elif stage == 'candidate':
                fail('invalid', 'api', 'REQ-04')
            else:
                fail('infrastructure_error', 'worker_infrastructure', 'REQ-07')
        elif isinstance(exc, AssetError) or stage == 'assets':
            fail('infrastructure_error', 'assets', 'REQ-08')
        else:
            fail('infrastructure_error', 'scorer_infrastructure', 'REQ-07')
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
            fail('infrastructure_error', 'cleanup', 'REQ-07')
        elif result['validity'] == 'valid' and elapsed >= DEADLINE_SECONDS:
            fail('invalid', 'deadline', 'REQ-07')
    return result


def run_suite(submission, suite='dev'):
    if suite != 'dev':
        raise ValueError('REQ-06: public evaluator is dev-only')
    return run_engine(submission, suite, dev_assets)


def main():
    parser = argparse.ArgumentParser(description='W6-ST04 public development evaluation')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--suite', choices=['dev'], required=True)
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    output = Path(args.output).resolve()
    submission = Path(args.submission).resolve()
    if output == submission or submission in output.parents:
        parser.error('REQ-01: output must be outside submission')
    try:
        handle = output.open('x', encoding='utf-8')
    except OSError:
        parser.error('REQ-07: output must be a fresh writable path')
    with handle:
        result = run_suite(args.submission, args.suite)
        json.dump(result, handle, allow_nan=False, sort_keys=True)
        handle.write('\n')
    return 0 if result['validity'] == 'valid' else 1


if __name__ == '__main__':
    raise SystemExit(main())
