"""Trusted orchestration using the caller-vendored primitives unchanged.

No candidate module, pickle, serialized model, or candidate timing enters this parent.
"""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import tempfile
import threading
import time

import numpy as np
from threadpoolctl import threadpool_limits
from sy09_metric import (InvalidOutput, grade, scores, source_identity, summarize,
                         validate_ids, validate_workloads)

HERE = Path(__file__).resolve().parent
PRIMITIVE_SHA = '4f12fdeb57e4bdea0e08892fff0435b969cd87ee6cd835fd83b2073acee608ed'
CHANNEL_SHA = '4af200d02c9c1ec31496f2a170a8e894190806c50655676a07f27abc7ae59f47'


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for part in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(part)
    return h.hexdigest()


def document(path):
    return json.loads(Path(path).read_text(), parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))


def primitives():
    runtime = HERE / 'runtime'
    p, c = runtime / 'cpu_worker.py', runtime / 'data_protocol.py'
    if sha(p) != PRIMITIVE_SHA or sha(c) != CHANNEL_SHA:
        raise Infrastructure('REQ-08: vendored primitive identity mismatch')
    spec = importlib.util.spec_from_file_location('sy09_qualified_cpu_worker', p)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module, c


class Infrastructure(RuntimeError):
    pass


class CandidateFailure(RuntimeError):
    pass


from sy09_hardware import hardware
from sy09_affinity import AffinityError, pin_search as verified_pin_search


def process_observation(worker):
    pid = worker.process.pid
    base = Path('/proc') / str(pid)
    status = (base / 'status').read_text()
    fields = {}
    for line in status.splitlines():
        key, _, value = line.partition(':')
        if key in ('VmRSS', 'VmHWM', 'Threads'):
            fields[key] = value.strip()
    threads = []
    for task in (base / 'task').iterdir():
        try:
            threads.append({'tid': int(task.name), 'affinity': sorted(os.sched_getaffinity(int(task.name)))})
        except ProcessLookupError:
            pass
    return {'process_status': fields, 'threads': threads}


def pin_search(worker, cpus):
    # The dropped-UID worker owns its thread-affinity writes. Parent observations
    # independently establish the actual single-CPU state before any timing.
    try:
        observation = verified_pin_search(worker, cpus, process_observation)
        for process in Path('/proc').iterdir():
            if not process.name.isdigit() or int(process.name) == worker.process.pid:
                continue
            try:
                fields = dict(line.split(':', 1) for line in
                              (process / 'status').read_text().splitlines() if ':' in line)
                if int(fields['Uid'].split()[0]) == worker.uid and not fields['State'].strip().startswith('Z'):
                    raise AffinityError('REQ-04: subprocess remains at search transition')
            except (FileNotFoundError, ProcessLookupError):
                continue
        observation['affinity_locked_by_seccomp_tsync'] = True
        return observation
    except AffinityError as exc:
        raise Infrastructure('REQ-04: trusted search affinity transition failed') from exc

class Sampler:
    """Trusted, low-rate resource evidence; not a claimed hard memory/thread gate."""
    def __init__(self, uid):
        self.uid = uid
        self.stop = threading.Event()
        self.samples = 0
        self.peak_sum_rss_kib = 0
        self.peak_process_hwm_kib = 0
        self.max_observed_tasks = 0
        self.error = None
        self.thread = threading.Thread(target=self.loop, daemon=True)
        self.thread.start()

    def loop(self):
        try:
            while not self.stop.is_set():
                rss, tasks = 0, 0
                for p in Path('/proc').iterdir():
                    if not p.name.isdigit():
                        continue
                    try:
                        values = dict(line.split(':', 1) for line in (p / 'status').read_text().splitlines() if ':' in line)
                        if int(values['Uid'].split()[0]) != self.uid:
                            continue
                        rss += int(values.get('VmRSS', '0').split()[0])
                        tasks += int(values.get('Threads', '0').split()[0])
                        self.peak_process_hwm_kib = max(self.peak_process_hwm_kib,
                            int(values.get('VmHWM', '0').split()[0]))
                    except (FileNotFoundError, ProcessLookupError, PermissionError):
                        continue
                self.samples += 1
                self.peak_sum_rss_kib = max(self.peak_sum_rss_kib, rss)
                self.max_observed_tasks = max(self.max_observed_tasks, tasks)
                self.stop.wait(0.05)
        except BaseException as exc:
            self.error = type(exc).__name__

    def close(self):
        self.stop.set()
        self.thread.join(timeout=2)
        return {'interval_seconds': 0.05, 'samples': self.samples,
                'sampled_peak_process_tree_rss_kib': self.peak_sum_rss_kib,
                'observed_process_hwm_kib': self.peak_process_hwm_kib,
                'max_observed_os_tasks_not_computational_thread_count': self.max_observed_tasks,
                'error': self.error, 'hard_memory_gate': False}


def request(worker, payload, baseline=False):
    try:
        response = worker.json(payload)
    except BaseException as exc:
        if baseline:
            raise Infrastructure('REQ-09: baseline transport failure') from exc
        raise CandidateFailure('REQ-01/05/09: candidate execution failure') from exc
    if not isinstance(response, dict) or response.get('ok') is not True:
        if baseline:
            raise Infrastructure('REQ-09: baseline API failure')
        raise CandidateFailure('REQ-01/09: candidate API failure')
    return response


def complete_call(worker, query_source, indices, n, baseline=False):
    # Starts before indexing, conversion, JSON serialization or delivery.
    start = time.perf_counter_ns()
    batch = np.ascontiguousarray(query_source[indices], dtype=np.float32)
    payload = json.dumps({'op': 'search', 'queries': batch.tolist()},
                         allow_nan=False, separators=(',', ':')).encode()
    encoded = time.perf_counter_ns()
    try:
        raw = worker.exchange(payload)
        received = time.perf_counter_ns()
        response = json.loads(raw, parse_constant=lambda x: (_ for _ in ()).throw(ValueError(x)))
        if not isinstance(response, dict) or response.get('ok') is not True:
            raise InvalidOutput('REQ-01: worker did not return IDs')
        ids = validate_ids(response.get('ids'), len(indices), n)
        end = time.perf_counter_ns()
    except BaseException as exc:
        if time.monotonic() >= worker.deadline:
            raise Infrastructure('REQ-05/09: total verifier deadline exhausted') from exc
        if baseline:
            raise Infrastructure('REQ-09: baseline complete-call failure') from exc
        raise CandidateFailure('REQ-01/05/09: candidate complete-call failure') from exc
    scale = 1e-9
    return batch, ids, {'query_count': len(indices),
        'complete_call_seconds': (end - start) * scale,
        'input_encoding_seconds': (encoded - start) * scale,
        'exchange_seconds': (received - encoded) * scale,
        'output_decode_schema_seconds': (end - received) * scale}


def checked_array(path, entry, dtype, shape):
    if sha(path) != entry['sha256'] or Path(path).stat().st_size != entry['bytes']:
        raise Infrastructure('REQ-02/03/08: trusted asset identity mismatch')
    array = np.load(path, mmap_mode='r', allow_pickle=False)
    if array.dtype != np.dtype(dtype) or array.shape != tuple(shape) or not array.flags.c_contiguous:
        raise Infrastructure('REQ-02/03: trusted asset layout mismatch')
    return array


def load_inputs(suite):
    public = Path('/task/public')
    assets = document(public / 'assets.json')
    entries = assets['derived']
    database = checked_array('/task/data/database.npy', entries['database.npy'], 'float32', (1183514, 100))
    train = checked_array('/task/data/development_queries.npy', entries['development_queries.npy'], 'float32', (2000, 100))
    if suite == 'final':
        private = document('/tests/private/assets.json')
        e = private['derived']
        q = checked_array('/tests/private/final_queries.npy', e['final_queries.npy'], 'float32', (6000, 100))
        d = checked_array('/tests/private/final_d10.npy', e['final_d10.npy'], 'float64', (6000,))
        neighbor_path = Path('/tests/private/final_neighbors10.npy')
        neighbors = checked_array(neighbor_path, e['final_neighbors10.npy'], 'int64', (6000, 10)) if neighbor_path.exists() else None
        workloads = private['workloads']
        input_identity = {'public': entries, 'private': e,
                          'workload_sha256': private['original_workload_sha256']}
    else:
        q = train
        d = checked_array('/task/data/development_d10.npy', entries['development_d10.npy'], 'float64', (2000,))
        neighbor_path = Path('/task/data/development_neighbors10.npy')
        neighbors = checked_array(neighbor_path, entries['development_neighbors10.npy'], 'int64', (2000, 10)) if neighbor_path.exists() else None
        workloads = assets['workloads']
        input_identity = {'public': entries, 'workload_sha256': assets['original_workload_sha256']}
    if not np.isfinite(q).all() or not np.isfinite(d).all():
        raise Infrastructure('REQ-03: nonfinite trusted query or label')
    validate_workloads(workloads, q, 6000 if suite == 'final' else 2000)
    return database, train, q, d, neighbors, workloads, input_identity


def stage_file(source, destination):
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(source, destination)
    destination.chmod(0o444)


def stage_data(directory, baseline):
    directory.mkdir()
    for name in ('database.npy', 'development_queries.npy'):
        stage_file(Path('/task/data') / name, directory / name)
    if baseline:
        for name in ('baseline.json', 'assets.json', 'control.py', 'baseline_cache.py'):
            stage_file(Path('/task/public') / name, directory / 'baseline-public' / name)
        for name in ('cache.json', 'index.faiss'):
            stage_file(Path('/task/baseline-control') / name, directory / 'baseline-cache' / name)


def calibration(worker, database, n):
    output = {}
    for mode in ('1', '64'):
        size = int(mode)
        values = []
        for _ in range(4):
            _, _, record = complete_call(worker, database, list(range(size)), n, baseline=True)
            values.append(record)
        output[mode] = values
    return output


def calibration_summary(before, after):
    out = {}
    for mode in ('1', '64'):
        a = np.asarray([r['complete_call_seconds'] for r in before[mode]])
        b = np.asarray([r['complete_call_seconds'] for r in after[mode]])
        out[mode] = {'before_seconds': a.tolist(), 'after_seconds': b.tolist(),
                     'after_over_before_mean': float(b.mean() / a.mean()),
                     'combined_cv': float(np.std(np.concatenate([a, b])) / np.mean(np.concatenate([a, b])))}
    return out


def run(suite, submission, paired=True, seed=None):
    """Fixed public/final assets; author preselection uses public assets only."""
    started = time.monotonic()
    deadline = started + 1200
    result = {'task_id': 'W2-SY09', 'suite': suite, 'validity': None,
              'quality_eligible': None, 'failure_category': None,
              'native_metric': 'Quality-qualified geometric mean complete-query-call speedup',
              'native_score': None, 'reward': None, 'execution_evidence': {},
              'diagnostics': {}, 'artifact_identity': None, 'input_identity': None}
    workers, samplers = {}, {}
    temporary = None
    current_phase = 'trusted_preparation'
    failure = None
    try:
        primitive, channel_path = primitives()
        result['artifact_identity'] = source_identity(primitive.file_manifest(submission))
        database, train, queries, d10, neighbors, workloads, identity = load_inputs(suite)
        result['input_identity'] = identity
        hw = hardware()
        lock = Path('/task/public/environment.lock')
        stable_cpu_keys = {'vendor_id', 'cpu family', 'model', 'model name', 'stepping', 'flags'}
        stable_cpu = sorted(set(line.strip() for line in hw['cpuinfo'].splitlines()
                                if line.partition(':')[0].strip() in stable_cpu_keys))
        stable_hardware = {k: hw[k] for k in ('allowed_affinity', 'topology', 'build_affinity',
                            'search_affinity', 'physical_core_identity_observed', 'exclusive_host_claim')}
        stable_hardware['cpu_identity_lines'] = stable_cpu
        result['runtime_identity'] = {'hardware': stable_hardware, 'environment_lock_sha256': sha(lock),
                                      'primitive_sha256': PRIMITIVE_SHA, 'channel_sha256': CHANNEL_SHA}
        result['execution_evidence']['hardware_observations'] = hw
        if seed is None:
            selected = document('/task/public/baseline.json')
            if selected['status'] != 'selected_from_complete_development_grid':
                raise Infrastructure('REQ-06: baseline selection incomplete')
            seed = int(selected['build_seed'])
        result['build_seed'] = seed
        temporary = Path(tempfile.mkdtemp(prefix='sy09-'))
        factory = primitive.RootFactory(temporary / 'roots')
        snapshot = temporary / 'snapshot'
        primitive.copy_regular_tree(submission, snapshot)
        if primitive.file_manifest(snapshot) != result['artifact_identity']['files']:
            raise CandidateFailure('REQ-02: source changed during snapshot')
        arms = ['baseline', 'candidate'] if paired else ['candidate']
        for arm in arms:
            prep = time.monotonic()
            staged = temporary / ('data-' + arm)
            stage_data(staged, arm == 'baseline')
            # Baseline source is not candidate source, and receives its cache only here.
            if arm == 'baseline':
                source = temporary / 'baseline-source'
                source.mkdir()
            else:
                source = snapshot
            root, uid = factory.create(source=source, worker_script=HERE / 'sy09_worker.py', data=staged)
            stage_file(channel_path, root / 'runner/data_protocol.py')
            stage_file(HERE / 'sy09_metric.py', root / 'runner/sy09_metric.py')
            stage_file(HERE / 'sy09_affinity.py', root / 'runner/sy09_affinity.py')
            result['execution_evidence'][arm] = {'root_preparation_seconds': time.monotonic() - prep}
            if time.monotonic() >= deadline:
                raise Infrastructure('REQ-05/09: verifier preparation exhausted deadline')
            current_phase = arm + '_startup'
            begin = time.monotonic()
            worker = primitive.Worker(root, uid, deadline=deadline, cpus=hw['build_affinity'])
            workers[arm] = worker
            samplers[arm] = Sampler(uid)
            # A startup failure is infrastructure, unlike a candidate import/build exception.
            hello = worker.json({'op': 'hello'})
            if hello != {'ok': True, 'protocol': 'W2-SY09/worker/v1'}:
                raise Infrastructure('REQ-09: worker bootstrap mismatch')
            current_phase = arm + '_build'
            worker.deadline = min(deadline, begin + 900) if arm == 'candidate' else deadline
            request(worker, {'op': 'initialize', 'mode': arm}, arm == 'baseline')
            build_start = time.monotonic()
            request(worker, {'op': 'build', 'seed': seed}, arm == 'baseline')
            end = time.monotonic()
            worker.deadline = deadline  # Original absolute deadline; never starts a new allowance.
            evidence = result['execution_evidence'][arm]
            evidence.update({'setup_import_build_seconds': end - begin,
                             'build_seconds': end - build_start,
                             'post_build_process': process_observation(worker)})
            if arm == 'candidate' and end - begin > 900:
                raise CandidateFailure('REQ-05: setup/import/build deadline')
            evidence['search_phase_process'] = pin_search(worker, hw['search_affinity'])
            evidence['library_limits_worker_reported_not_reward_evidence'] = request(worker, {'op': 'diagnostics'}, arm == 'baseline')
            current_phase = arm + '_warmup'
            for size in (1, 64):
                complete_call(worker, database, list(range(size)), len(database), arm == 'baseline')
        current_phase = 'baseline_calibration_before'
        before = calibration(workers['baseline'], database, len(database)) if paired else None
        records = {arm: {'1': [], '64': []} for arm in arms}
        current_phase = 'measured_calls'
        # Repeated paired measurements are distinct real batches, never repeated queries.
        with threadpool_limits(limits=1):
            for mode in ('1', '64'):
                order = workloads[mode]
                size = int(mode)
                for call_index, start in enumerate(range(0, len(order), size)):
                    indices = order[start:start + size]
                    sequence = arms if call_index % 2 == 0 else list(reversed(arms))
                    pending = []
                    for arm in sequence:
                        current_phase = arm + '_search'
                        batch, ids, record = complete_call(workers[arm], queries, indices, len(database), arm == 'baseline')
                        record['call_index'] = call_index
                        pending.append((arm, batch, ids, record))
                    # Relevance grading is outside BOTH timed calls in the pair.
                    current_phase = 'trusted_grading'
                    for arm, batch, ids, record in pending:
                        t = time.perf_counter()
                        counts, intersection = grade(database, batch, ids, d10[indices],
                            neighbors[indices] if neighbors is not None else None)
                        record.update({'grading_seconds': time.perf_counter() - t,
                                       'counts': counts, 'intersection_counts': intersection})
                        records[arm][mode].append(record)
        current_phase = 'baseline_calibration_after'
        if paired:
            after = calibration(workers['baseline'], database, len(database))
            result['diagnostics']['baseline_calibration'] = calibration_summary(before, after)
        summaries = {arm: {mode: summarize(records[arm][mode]) for mode in ('1', '64')} for arm in arms}
        result['workloads'] = summaries['candidate']
        result['diagnostics']['arms'] = summaries
        result['quality_eligible'] = all(summaries['candidate'][m]['distance_tolerant_recall'] >= 0.95 for m in ('1', '64'))
        if paired:
            if not all(summaries['baseline'][m]['distance_tolerant_recall'] >= 0.95 for m in ('1', '64')):
                raise Infrastructure('REQ-06/09: frozen baseline failed quality')
            result.update(scores(summaries['candidate'], summaries['baseline']))
        result['validity'] = True
        result['failure_category'] = None if result['quality_eligible'] else 'quality_failure'
        result['status'] = 'completed'
        result['diagnostics']['transport_boundary'] = 'Input encoding + exchange + output decode/schema; exchange includes search and IPC and is not separately attributed to candidate time.'
        result['diagnostics']['transport_only_probe'] = 'hello is a data-only bootstrap probe; no invented constant is subtracted from measured calls'
        result['diagnostics']['warmup_and_calibration_inputs'] = 'database rows 0:1 and 0:64; two warmups per arm; four baseline calibration calls per mode before and after'
        result['diagnostics']['index_size_bytes'] = None
        result['diagnostics']['index_size_note'] = 'No universal in-memory index-size ABI; source/scratch bytes and independently observed RSS are reported instead.'
        result['diagnostics']['concurrent_load'] = {'before': hw['loadavg_before'], 'after': os.getloadavg(),
            'owned_heavy_jobs': 'Only sequential worker calls; other built arm idle. Cooperative reservation, no exclusive-host claim.'}
        if time.monotonic() > deadline:
            raise Infrastructure('REQ-05/09: total verifier deadline exhausted')
    except CandidateFailure as exc:
        failure = exc
        result.update(validity=False, status='candidate_failure', failure_category='candidate_execution_or_schema',
                      native_score=None, reward=None)
        result['failure_requirement'] = str(exc)
    except BaseException as exc:
        failure = exc
        result.update(validity=None, status='infrastructure_failure', failure_category='infrastructure_failure',
                      native_score=None, reward=None)
        result['failure_requirement'] = str(exc) if isinstance(exc, Infrastructure) else 'REQ-09: trusted preparation, startup, grading, or orchestration failure'
        result['infrastructure_exception_type'] = type(exc).__name__
    finally:
        result['execution_evidence']['last_phase'] = current_phase
        for arm, sampler in samplers.items():
            result['execution_evidence'].setdefault(arm, {})['resource_samples'] = sampler.close()
        cleanup_failed = False
        for arm, worker in workers.items():
            try:
                evidence = result['execution_evidence'].setdefault(arm, {})
                try:
                    evidence['final_process'] = process_observation(worker)
                    evidence['scratch_regular_file_bytes'] = sum(p.stat().st_size for p in (worker.root / 'tmp').rglob('*') if p.is_file() and not p.is_symlink())
                except (FileNotFoundError, ProcessLookupError):
                    pass
                worker.close()
                evidence['worker'] = worker.evidence()
            except BaseException:
                cleanup_failed = True
        if temporary is not None:
            try:
                shutil.rmtree(temporary)
            except BaseException:
                cleanup_failed = True
        if cleanup_failed or time.monotonic() > deadline:
            result.update(validity=None, status='infrastructure_failure', failure_category='cleanup_or_total_deadline',
                          native_score=None, reward=None)
        result['execution_evidence']['verifier_elapsed_seconds'] = time.monotonic() - started
        result['execution_evidence']['absolute_deadline_seconds_from_start'] = 1200
        result['execution_evidence']['executed'] = True
        result['execution_evidence']['attempt_policy'] = 'one attempt; no automatic retries'
        result['execution_evidence']['thread_enforcement_scope'] = 'Build starts on at most8 logical CPUs with common library pools limited to8 under a cooperative reservation. Search threads and descendants inherit one logical CPU and a synchronized seccomp filter that rejects affinity changes; existing subprocesses are rejected at transition. OS task counts are not computational-thread counts. Physical host-core mapping and arbitrary-state purity are not claimed.'
    return result


def write_result(path, result):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
