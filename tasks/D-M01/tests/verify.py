"""Trusted parent, REQ-01 through REQ-10. Never imports submitted Python.

Final mode uses only pristine private arrays; dev mode uses only public arrays.
The worker's model remains live across fit and predict. Query staging occurs only
after fit_complete. Artifact and asset identities belong to the parent.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from core import PRIVATE, PUBLIC, AssetError, OutputError, digest, identities, graph_audit, label_audit, decode_scores, pooled_metrics
from runtime.cpu_worker import RootFactory, Worker, WorkerFailure, file_manifest, copy_regular_tree

WORKER_SHA = '4f12fdeb57e4bdea0e08892fff0435b969cd87ee6cd835fd83b2073acee608ed'
CONTRACT_SHA = '31dfe5f7ea2404054ebf45ef7e5bef98c894b319a0465dadcf33f901a6f68e94'

class CandidateError(RuntimeError):
    def __init__(self, category, requirements):
        self.category, self.requirements = category, requirements

class Cancelled(RuntimeError):
    pass


def cancel(signum, frame):
    raise Cancelled()


def copy_input(src, dst):
    with Path(src).open('rb') as r, Path(dst).open('xb') as w:
        shutil.copyfileobj(r, w, 1048576)
    Path(dst).chmod(0o444)
    if digest(src) != digest(dst):
        raise AssetError('REQ-09:staged_asset_mismatch')


def snapshot(source, destination):
    try:
        original = file_manifest(source)
        # Ignore only interpreter-created cache files; never copy or execute them.
        # This keeps the documented development workflow source-only without
        # treating Python's incidental bytecode as a fitted model artifact.
        manifest = {name: meta for name, meta in original.items()
                    if not ('__pycache__' in Path(name).parts[:-1]
                            and Path(name).suffix == '.pyc')}
        if 'candidate.py' not in manifest or any(Path(n).suffix != '.py' for n in manifest):
            raise CandidateError('source_only_artifact', ['REQ-03', 'REQ-09'])
        destination.mkdir(parents=True, exist_ok=False)
        for name in manifest:
            target = destination / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with (source / name).open('rb') as reader, target.open('xb') as writer:
                shutil.copyfileobj(reader, writer, 1048576)
            target.chmod(0o444)
        if file_manifest(source) != original or file_manifest(destination) != manifest:
            raise CandidateError('artifact_changed_during_snapshot', ['REQ-09'])
        for name in manifest:
            try:
                compile((destination / name).read_bytes(), name, 'exec', dont_inherit=True)
            except (SyntaxError, UnicodeError, ValueError):
                raise CandidateError('invalid_python_source', ['REQ-03'])
        return manifest
    except WorkerFailure:
        raise CandidateError('artifact_directory_invalid', ['REQ-03', 'REQ-09'])


def evaluate(submission, data_dir, mode):
    started = time.monotonic()
    deadline = started + 1800.0
    result = {
        'task_id': 'CPU-M01', 'mode': mode, 'validity': None, 'native_score': None,
        'metric': {'name': 'ROC-AUC', 'direction': 'higher', 'unit': 'dimensionless', 'aggregation': 'pooled'},
        'failure_category': None, 'requirement_ids': [],
        'artifact_identity': None, 'asset_identity': None,
        'frozen_contract_sha256': CONTRACT_SHA,
        'execution': {'seed': 20261101, 'deadline_seconds': 1800, 'fit_calls_requested': 0,
                      'query_staged_after_fit_response': False, 'task_integration_qualification': 'unqualified_until_trusted_run'}
    }
    worker = None
    temporary = None
    phase = 'infrastructure'
    candidate_started = False
    def check_deadline():
        if time.monotonic() >= deadline:
            if candidate_started:
                raise CandidateError('verifier_timeout', ['REQ-07'])
            raise AssetError('REQ-07:pre_execution_deadline')
    try:
        if digest(HERE / 'runtime/cpu_worker.py') != WORKER_SHA:
            raise AssetError('REQ-09:worker_primitive_identity')
        result['execution']['worker_primitive_sha256'] = WORKER_SHA
        root = Path(data_dir)
        expected = PRIVATE if mode == 'final' else PUBLIC
        result['asset_identity'] = identities(root, expected)
        if mode == 'final':
            fit_file, y_file, query_file, target_file = 'fit_graphs.npz', 'fit_labels.npy', 'test_graphs.npz', 'test_labels.npy'
            fit_count, fit_pos, query_count, query_pos = 37014, 1313, 4113, 130
            graph_audit(root / fit_file, 37014, 945236, 2030722)
            graph_audit(root / query_file, 4113, 103927, 228654)
        else:
            fit_file, y_file, query_file, target_file = 'train_graphs.npz', 'train_labels.npy', 'dev_graphs.npz', 'dev_labels.npy'
            fit_count, fit_pos, query_count, query_pos = 32901, 1232, 4113, 81
            graph_audit(root / fit_file, 32901, 830936, 1779606)
            graph_audit(root / query_file, 4113, 114300, 251116)
            result['diagnostic'] = 'adaptive_public_train_fit_to_development'
            result['independent_holdout'] = False
        label_audit(root / y_file, fit_count, fit_pos)
        targets = label_audit(root / target_file, query_count, query_pos)
        result['execution'].update(fit_graphs=fit_count, fit_positives=fit_pos, prediction_graphs=query_count)
        check_deadline()
        temporary = Path(tempfile.mkdtemp(prefix='cpu-m01-parent-'))
        temporary.chmod(0o700)
        phase = 'source'
        result['artifact_identity'] = snapshot(Path(submission), temporary / 'source')
        phase = 'infrastructure'
        inputs = temporary / 'fit-input'
        inputs.mkdir()
        copy_input(root / fit_file, inputs / 'fit_graphs.npz')
        copy_input(root / y_file, inputs / 'fit_labels.npy')
        factory = RootFactory(temporary / 'roots')
        check_deadline()
        worker_root, uid = factory.create(source=temporary / 'source', worker_script=HERE / 'worker.py', data=inputs)
        if file_manifest(worker_root / 'submission') != result['artifact_identity']:
            raise AssetError('REQ-09:worker_source_identity')
        (worker_root / 'input').chmod(0o555)
        cpus = sorted(os.sched_getaffinity(0))[:8]
        result['execution']['cpu_affinity'] = cpus
        check_deadline()
        worker = Worker(worker_root, uid, deadline=deadline, cpus=cpus)
        phase = 'fit'
        candidate_started = True
        begin = time.monotonic()
        result['execution']['fit_calls_requested'] = 1
        reply = worker.json({'op': 'fit', 'seed': 20261101})
        result['execution']['fit_exchange_seconds'] = time.monotonic() - begin
        if reply != {'status': 'fit_complete'}:
            raise CandidateError('candidate_import_or_fit_failed', ['REQ-03', 'REQ-07'])
        check_deadline()
        phase = 'infrastructure'
        # This is the only operation that introduces private query features into the root.
        copy_input(root / query_file, worker_root / 'input/query_graphs.npz')
        result['execution']['query_staged_after_fit_response'] = True
        check_deadline()
        phase = 'predict'
        begin = time.monotonic()
        reply = worker.json({'op': 'predict'})
        result['execution']['prediction_exchange_seconds'] = time.monotonic() - begin
        if isinstance(reply, dict) and reply.get('status') == 'candidate_error':
            raise CandidateError('candidate_prediction_or_output_failed', ['REQ-05'])
        values = decode_scores(reply, query_count)
        phase = 'scoring'
        begin = time.monotonic()
        metrics = pooled_metrics(targets, values)
        result['execution']['scoring_seconds'] = time.monotonic() - begin
        check_deadline()
        result['metrics'] = metrics
        result['native_score'] = metrics['roc_auc']
        result['validity'] = True
        result['requirement_ids'] = ['REQ-01', 'REQ-02', 'REQ-03', 'REQ-04', 'REQ-05', 'REQ-07', 'REQ-08', 'REQ-09', 'REQ-10']
    except CandidateError as exc:
        result.update(validity=False, native_score=None, failure_category=exc.category, requirement_ids=exc.requirements)
    except OutputError:
        result.update(validity=False, native_score=None, failure_category='malformed_predictions', requirement_ids=['REQ-05'])
    except WorkerFailure as exc:
        code = str(exc)
        if code in {'worker_cleanup_failed', 'worker_descendants_remaining', 'worker_watchdog_cleanup_failed', 'worker_watchdog_failed'}:
            result.update(validity=None, native_score=None, failure_category='worker_cleanup_infrastructure', requirement_ids=['REQ-09'])
        elif phase in {'fit', 'predict'}:
            category = 'verifier_timeout' if code == 'worker_deadline' else 'candidate_worker_protocol_or_exit'
            result.update(validity=False, native_score=None, failure_category=category, requirement_ids=['REQ-03', 'REQ-05', 'REQ-07'])
        else:
            result.update(validity=None, native_score=None, failure_category='worker_infrastructure', requirement_ids=['REQ-09'])
    except AssetError:
        result.update(validity=None, native_score=None, failure_category='canonical_asset_or_scorer_infrastructure', requirement_ids=['REQ-01', 'REQ-02', 'REQ-09', 'REQ-10'])
    except Cancelled:
        result.update(validity=None, native_score=None, failure_category='cancelled', requirement_ids=['REQ-07'])
    except Exception:
        # Do not turn missing infrastructure, parent bugs, or filesystem failures into candidate zeros.
        result.update(validity=None, native_score=None, failure_category='parent_infrastructure', requirement_ids=['REQ-07', 'REQ-09'])
    finally:
        cleanup_begin = time.monotonic()
        try:
            if worker is not None:
                worker.close()
                result['execution']['worker'] = worker.evidence()
            if temporary is not None:
                shutil.rmtree(temporary)
            result['execution']['temporary_root_removed'] = temporary is None or not temporary.exists()
        except Exception:
            result.update(validity=None, native_score=None, failure_category='cleanup_infrastructure', requirement_ids=['REQ-09'])
        result['execution']['cleanup_seconds'] = time.monotonic() - cleanup_begin
        result['execution']['total_seconds'] = time.monotonic() - started
        result['execution']['deadline_met'] = time.monotonic() <= deadline
        if result['validity'] is True and not result['execution']['deadline_met']:
            result.update(validity=False, native_score=None, failure_category='verifier_timeout', requirement_ids=['REQ-07'])
    if result['validity'] is not True:
        result.pop('metrics', None)
    return result


def atomic_text(path, text):
    temp = path.with_name(path.name + '.tmp')
    with temp.open('w', encoding='utf-8') as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def publish(result):
    # Harbor adapter: trusted parent only. Infrastructure/cancellation has no numeric reward.
    directory = Path('/logs/verifier')
    directory.mkdir(parents=True, exist_ok=True)
    for name in ('reward.txt', 'reward.json', 'result.json'):
        (directory / name).unlink(missing_ok=True)
    text = json.dumps(result, sort_keys=True, allow_nan=False) + '\n'
    atomic_text(directory / 'result.json', text)
    if result['validity'] is True:
        atomic_text(directory / 'reward.txt', repr(result['native_score']) + '\n')
    elif result['validity'] is False:
        atomic_text(directory / 'reward.txt', '0\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--submission', default='/submission')
    p.add_argument('--mode', choices=['final', 'dev'], default='final')
    p.add_argument('--data-dir')
    args = p.parse_args()
    signal.signal(signal.SIGTERM, cancel)
    signal.signal(signal.SIGINT, cancel)
    if args.mode == 'final' and args.data_dir is not None:
        p.error('final data location is fixed')
    data = HERE / 'private' if args.mode == 'final' else Path(args.data_dir or '/task/data')
    if args.mode == 'final':
        # Remove stale adapter results before any data or candidate work.
        directory = Path('/logs/verifier')
        directory.mkdir(parents=True, exist_ok=True)
        for name in ('reward.txt', 'reward.json', 'result.json'):
            (directory / name).unlink(missing_ok=True)
    result = evaluate(args.submission, data, args.mode)
    if args.mode == 'final':
        publish(result)
    print(json.dumps(result, sort_keys=True, allow_nan=False))
    return 0 if result['validity'] is not None else 2

if __name__ == '__main__':
    raise SystemExit(main())
