"""R4-R6 trusted evaluator; never imports candidate code.

Dev: python /task/public/evaluate.py --source /submission
Final uses the same evaluator with separate fit/query paths and a fresh process.
The inference timer is deliberately conservative: contiguous trusted-parent wall
elapsed time from first query exchange through validation of the empty query.
It includes JSON serialization, IPC, parsing and parent validation, excludes fit
and numerical scoring. It is not candidate-reported computation time.
"""
from __future__ import annotations
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import time
import numpy as np
from metric import compute
from runtime.cpu_worker import RootFactory, Worker, WorkerFailure, copy_regular_tree

TASK = 'W6-SC03'
SOURCE_LIMIT = 16 * 1024 * 1024


class Reject(Exception):
    def __init__(self, category, code):
        self.category, self.code = category, code
        super().__init__(code)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def source_preflight(path):
    # R4: only text source crosses the boundary, never cached model/data binaries.
    root = Path(path)
    if root.is_symlink() or not root.is_dir():
        raise Reject('artifact_invalid', 'R4_source_directory')
    total = 0
    for current, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            p = Path(current) / name
            if p.is_symlink() or not (p.is_file() or p.is_dir()):
                raise Reject('artifact_invalid', 'R4_source_special_entry')
        for name in files:
            p = Path(current) / name
            total += p.stat().st_size
            if total > SOURCE_LIMIT:
                raise Reject('artifact_invalid', 'R4_source_size')
            try:
                text = p.read_text(encoding='utf-8')
            except UnicodeError:
                raise Reject('artifact_invalid', 'R4_source_not_text') from None
            if '\x00' in text:
                raise Reject('artifact_invalid', 'R4_source_not_text')
    if not (root / 'candidate.py').is_file():
        raise Reject('artifact_invalid', 'R4_candidate_missing')


def load_data(path, count):
    with np.load(path, allow_pickle=False) as data:
        if set(data.files) != {'states', 'params'}:
            raise ValueError('R3: dataset keys')
        states, params = data['states'], data['params']
    if states.dtype != np.float32 or states.shape != (count, 36, 2, 32, 32):
        raise ValueError('R3: states schema')
    if params.dtype != np.float32 or params.shape != (count, 2):
        raise ValueError('R3: params schema')
    if not np.isfinite(states).all() or not np.isfinite(params).all():
        raise ValueError('R1/R3: nonfinite authoritative data')
    if states.min() < -.020001 or states.max() > 1.020001:
        raise ValueError('R1: authoritative data range')
    if (params < np.array([.025, .045]) - 1e-8).any() or (params > np.array([.055, .07]) + 1e-8).any():
        raise ValueError('R2: parameter range')
    return states, params


def runtime_evidence():
    import scipy
    import sklearn
    actual = {'python': platform.python_version(), 'numpy': np.__version__,
              'scipy': scipy.__version__, 'sklearn': sklearn.__version__}
    expected = {'python': '3.12.3', 'numpy': '2.2.6', 'scipy': '1.15.3', 'sklearn': '1.7.2'}
    if actual != expected:
        raise RuntimeError('R6: canonical runtime version mismatch')
    affinity = sorted(os.sched_getaffinity(0))
    if len(affinity) < 4:
        raise RuntimeError('R6: fewer than four available CPU cores')
    return {'versions': actual, 'platform': platform.platform(), 'worker_cpus': affinity[:4],
            'clock': 'time.monotonic',
            'inference_timer_scope': 'contiguous parent wall time including JSON, IPC and validation; excluding fit and scoring',
            'runtime_qualification': 'execution evidence only; not a standalone sandbox certification'}


def validate_answer(answer, n):
    if not isinstance(answer, dict):
        raise Reject('output_invalid', 'R4_response_object')
    if answer.get('ok') is not True:
        code = answer.get('error')
        if code in {'R4_output_shape', 'R4_output_dtype', 'R4_output_nonfinite'}:
            raise Reject('output_invalid', code)
        raise Reject('candidate_error', 'R4_candidate_call_failed')
    if answer.get('shape') != [n, 32, 2, 32, 32]:
        raise Reject('output_invalid', 'R4_output_shape')
    try:
        dtype_name = answer['dtype']
        if not isinstance(dtype_name, str) or len(dtype_name) > 32:
            raise ValueError()
        dtype = np.dtype(dtype_name)
        if dtype.kind != 'f':
            raise ValueError()
    except (KeyError, TypeError, ValueError):
        raise Reject('output_invalid', 'R4_output_dtype') from None
    values = answer.get('values')
    if not isinstance(values, list) or len(values) != n * 32 * 2 * 32 * 32:
        raise Reject('output_invalid', 'R4_output_size')
    if any(type(x) not in (int, float) for x in values):
        raise Reject('output_invalid', 'R4_output_not_numeric')
    try:
        array = np.asarray(values, dtype=np.float64).reshape(n, 32, 2, 32, 32)
    except (ValueError, OverflowError):
        raise Reject('output_invalid', 'R4_output_not_numeric') from None
    if not np.isfinite(array).all():
        raise Reject('output_invalid', 'R4_output_nonfinite')
    return array


def evaluate(source, fit_path, query_path, mode='dev'):
    started = time.monotonic()
    lifecycle_deadline = started + 1050
    result = {'task_id': TASK, 'mode': mode, 'validity': None,
              'failure_category': None, 'failure_code': None,
              'metrics': None, 'reward': None, 'artifact_identity': None,
              'execution_evidence': {'requirements': ['R3', 'R4', 'R5', 'R6']}}
    worker = None
    stage = 'infrastructure'
    try:
        if mode not in ('dev', 'final'):
            raise ValueError('R2: unknown evaluation split')
        count, fit_count = (12, 80) if mode == 'dev' else (24, 92)
        allowance = count * 1.25
        evidence = runtime_evidence()
        result['execution_evidence'].update(evidence)
        source_preflight(source)
        fit_states, fit_params = load_data(fit_path, fit_count)
        query_states, query_params = load_data(query_path, count)
        result['execution_evidence']['authoritative_data_sha256'] = {
            'fit': digest(fit_path), 'query': digest(query_path)}
        # Only the first four states ever enter requests. Future fields stay here.
        requests = []
        for start in range(0, count, 2):
            requests.append({'op': 'predict', 'n': 2,
                             'history': query_states[start:start + 2, :4].reshape(-1).tolist(),
                             'params': query_params[start:start + 2].reshape(-1).tolist()})
        requests.append({'op': 'predict', 'n': 0, 'history': [], 'params': []})
        with tempfile.TemporaryDirectory(prefix='w6-sc03-') as temp:
            temp = Path(temp)
            snapshot = temp / 'source'
            stage = 'artifact'
            manifest = copy_regular_tree(source, snapshot)
            source_preflight(snapshot)
            result['artifact_identity'] = {
                'files': manifest,
                'manifest_sha256': hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}
            stage = 'infrastructure'
            data_root = temp / 'fit-input'
            data_root.mkdir()
            # Re-serialize validated public arrays; no query asset is mounted.
            np.savez(data_root / 'fit.npz', states=fit_states, params=fit_params)
            del fit_states, fit_params
            factory = RootFactory(temp / 'roots')
            root, uid = factory.create(source=snapshot,
                                       worker_script=Path(__file__).with_name('candidate_worker.py'),
                                       data=data_root)
            shutil.copyfile(Path(__file__).parent / 'runtime/data_protocol.py', root / 'runner/data_protocol.py')
            (root / 'runner/data_protocol.py').chmod(0o444)
            if time.monotonic() >= lifecycle_deadline:
                raise RuntimeError('R6: trusted setup exceeded lifecycle')
            fit_started = time.monotonic()
            stage = 'infrastructure'
            # Watchdog owns the immutable lifecycle cap and parent-death cleanup;
            # parent exchanges enforce the shorter fit and prediction phases.
            worker = Worker(root, uid, deadline=lifecycle_deadline,
                            cpus=evidence['worker_cpus'], process_limit=256)
            stage = 'fit'
            worker.deadline = min(lifecycle_deadline, fit_started + 900)
            reply = worker.json({'op': 'fit', 'seed': 913})
            fit_seconds = time.monotonic() - fit_started
            if fit_seconds > 900:
                raise Reject('budget_exceeded', 'R5_fit_budget')
            if not isinstance(reply, dict) or reply.get('ok') is not True or reply.get('phase') != 'fit':
                raise Reject('candidate_error', 'R4_fit_failed')
            stage = 'predict'
            prediction_started = time.monotonic()
            worker.deadline = min(lifecycle_deadline, prediction_started + allowance)
            pieces = []
            for request in requests:
                answer = worker.json(request)
                array = validate_answer(answer, request['n'])
                if request['n']:
                    pieces.append(array)
            prediction_seconds = time.monotonic() - prediction_started
            if prediction_seconds > allowance:
                raise Reject('budget_exceeded', 'R5_predict_budget')
            worker.close()
            result['execution_evidence']['worker'] = worker.evidence()
            result['execution_evidence']['fit_wall_seconds'] = fit_seconds
            result['execution_evidence']['predict_wall_seconds'] = prediction_seconds
            result['execution_evidence']['predict_allowance_seconds'] = allowance
            result['execution_evidence']['query_chunks'] = [2] * (count // 2) + [0]
            stage = 'infrastructure'
            metrics, reward = compute(np.concatenate(pieces), query_states[:, 4:])
            metrics['predict_wall_seconds'] = prediction_seconds
            result.update(validity=True, failure_category=None, metrics=metrics, reward=reward)
    except Reject as exc:
        result.update(validity=False, failure_category=exc.category, failure_code=exc.code, reward=0.0)
    except WorkerFailure as exc:
        text = str(exc)
        if stage in ('fit', 'predict'):
            if 'deadline' in text:
                code = 'R5_fit_budget' if stage == 'fit' else 'R5_predict_budget'
                result.update(validity=False, failure_category='budget_exceeded', failure_code=code, reward=0.0)
            else:
                result.update(validity=False, failure_category='candidate_error', failure_code='R4_worker_failure', reward=0.0)
        elif stage == 'artifact':
            result.update(validity=False, failure_category='artifact_invalid', failure_code='R4_snapshot_failed', reward=0.0)
        else:
            result.update(validity=None, failure_category='infrastructure_error', failure_code='R6_worker_setup', reward=None)
    except Exception:
        result.update(validity=None, failure_category='infrastructure_error', failure_code='R3_R5_R6_trusted_evaluator_error', reward=None)
    finally:
        if worker is not None:
            try:
                worker.close()
                result['execution_evidence']['worker'] = worker.evidence()
            except Exception:
                result.update(validity=None, failure_category='infrastructure_error', failure_code='R6_cleanup_failed', reward=None)
        elapsed = time.monotonic() - started
        result['execution_evidence']['lifecycle_wall_seconds'] = elapsed
        if elapsed > 1050 and result['validity'] is True:
            result.update(validity=False, failure_category='budget_exceeded', failure_code='R5_lifecycle_budget', reward=0.0)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', '--submission', dest='source', required=True)
    parser.add_argument('--output')
    parser.add_argument('--fit', default='/task/data/train.npz')
    parser.add_argument('--query', default='/task/data/dev.npz')
    parser.add_argument('--mode', choices=['dev', 'final'], default='dev')
    args = parser.parse_args()
    result = evaluate(args.source, args.fit, args.query, args.mode)
    text = json.dumps(result, allow_nan=False, sort_keys=True)
    if args.output:
        Path(args.output).write_text(text + '\n')
    print(text)
    return 2 if result['validity'] is None else 0


if __name__ == '__main__':
    raise SystemExit(main())
