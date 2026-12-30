"""Independent checkpoint evaluator for W5-SY06.
Run: python evaluate.py --candidate candidate.py
Run author controls: python evaluate.py --controls
Public scoring uses public_cases.json. Final scoring supplies a separate manifest.
Implement save_checkpoint(state, directory) and load_checkpoint(directory,
map_location). Preserve the complete state, close files before returning, and
perform no background I/O. The executable state schema and training recipe are
below. This direct executor is not a security sandbox and its measurements are
not formal-reward eligible. No evaluation-time installation is performed.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import random
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import time

TASK = 'W5-SY06'
REQ = {
    'interface': ['R1_interface', 'R5_baselines'],
    'recovery': ['R1_interface', 'R2_real_recovery'],
    'measurement': ['R3_workloads', 'R4_metric'],
    'runtime': ['R6_resources'],
}

class Invalid(Exception):
    pass

class Infrastructure(Exception):
    pass


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    path = Path(path)
    with open(str(path) + '.tmp', 'w') as f:
        json.dump(value, f, allow_nan=False)
        f.flush()
        os.fsync(f.fileno())
    os.replace(str(path) + '.tmp', path)


def setup():
    # Called only by main-guarded execution; the parent never imports a candidate.
    global torch, np
    import torch
    import numpy as np
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def runtime_info():
    if not torch.cuda.is_available():
        raise Infrastructure('R6_resources: CUDA unavailable')
    p = torch.cuda.get_device_properties(0)
    if torch.cuda.device_count() != 1 or not any(model in p.name.upper() for model in ('H100', 'RTX PRO 6000')) or p.total_memory < 75 * 1024**3:
        raise Infrastructure('R6_resources: declared one-H100 or RTX PRO 6000 hardware unavailable')
    if torch.__version__.split('+')[0] != '2.7.1' or torch.version.cuda != '12.8':
        raise Infrastructure('R6_resources: frozen torch/CUDA runtime unavailable')
    return {'torch': torch.__version__, 'numpy': np.__version__,
            'cuda': torch.version.cuda, 'device': p.name,
            'device_memory_bytes': p.total_memory, 'visible_cuda_devices': 1,
            'torch_threads': 8, 'python': sys.version.split()[0],
            'deterministic_algorithms': True,
            'cublas_workspace_config': os.environ.get('CUBLAS_WORKSPACE_CONFIG')}


def same(a, b):
    # R1/R2: preserve container and leaf types, not just model predictions.
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return (a.dtype == b.dtype and a.shape == b.shape and a.layout == b.layout
                and torch.equal(a.detach().cpu(), b.detach().cpu()))
    if isinstance(a, np.ndarray):
        return a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes()
    if isinstance(a, dict):
        return (len(a) == len(b) and all(k in b and type(k) is type(next(x for x in b if x == k))
                                      and same(v, b[k]) for k, v in a.items()))
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    if isinstance(a, float):
        import struct
        return struct.pack('!d', a) == struct.pack('!d', b)
    return bool(a == b)


def cpu_read(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def move(v, device):
    if isinstance(v, torch.Tensor):
        return v.to(device)
    if isinstance(v, dict):
        out = v.copy()
        for k in v:
            out[k] = move(v[k], device)
        return out
    if isinstance(v, list):
        return [move(x, device) for x in v]
    if isinstance(v, tuple):
        return tuple(move(x, device) for x in v)
    return v


def architecture(case):
    layers = []
    for _ in range(case['depth']):
        layers.extend([torch.nn.Linear(case['width'], case['width']),
                       torch.nn.GELU(), torch.nn.Dropout(0.1)])
    layers.append(torch.nn.Linear(case['width'], 16))
    model = torch.nn.Sequential(*layers).to(device='cuda:0', dtype=torch.float32)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, betas=(0.9, 0.999),
                           weight_decay=0.01, foreach=False, fused=False)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=2, gamma=0.8)
    return model, opt, sched


def train(case, model, opt, sched, count):
    losses = []
    model.train()
    for _ in range(count):
        opt.zero_grad(set_to_none=True)
        # R2: every listed RNG family contributes to real training.
        scale = 0.5 + random.random() + float(np.random.random()) + torch.rand(()).item()
        x = torch.randn(32, case['width'], device='cuda:0') * scale
        target = torch.randn(32, 16, device='cuda:0')
        loss = torch.nn.functional.mse_loss(model(x), target)
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    torch.cuda.synchronize()
    return losses


def capture(model, opt, sched, step):
    return {'model': model.state_dict(), 'optimizer': opt.state_dict(),
            'scheduler': sched.state_dict(), 'python_rng': random.getstate(),
            'numpy_rng': np.random.get_state(), 'torch_rng': torch.get_rng_state(),
            'cuda_rng': torch.cuda.get_rng_state_all(), 'completed_step': step}


def restore_rng(state):
    random.setstate(state['python_rng'])
    np.random.set_state(state['numpy_rng'])
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state_all(state['cuda_rng'])


def durable_tree(root, check_open=False):
    # R1/R4: count regular file bytes, confine links, and fsync files/directories.
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise Invalid('R1_interface: invalid checkpoint root')
    root = root.resolve()
    directories, files, links = [], [], {}
    for base, dirs, names in os.walk(root, followlinks=False):
        directories.append(Path(base))
        for name in dirs + names:
            p = Path(base) / name
            st = p.lstat()
            if stat.S_ISLNK(st.st_mode):
                try:
                    p.resolve(strict=True).relative_to(root)
                except (ValueError, OSError, RuntimeError):
                    raise Invalid('R4_metric: escaping or dangling checkpoint link')
            elif stat.S_ISREG(st.st_mode):
                files.append(p)
                key = (st.st_dev, st.st_ino)
                links[key] = (links.get(key, (0, st.st_nlink))[0] + 1, st.st_nlink)
            elif not stat.S_ISDIR(st.st_mode):
                raise Invalid('R1_interface: nonregular checkpoint object')
    if any(count != total for count, total in links.values()):
        raise Invalid('R1_interface: checkpoint hardlink outside directory')
    if check_open:
        # This is a diagnostic contract check, not an isolation boundary.
        for fd in Path('/proc/self/fd').iterdir():
            try:
                target = Path(os.readlink(fd))
                target.relative_to(root)
            except (OSError, ValueError):
                continue
            raise Invalid('R1_interface: checkpoint file left open after save')
    total = 0
    for p in files:
        with open(p, 'rb') as f:
            total += os.fstat(f.fileno()).st_size
            os.fsync(f.fileno())
    for p in reversed(directories):
        fd = os.open(p, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(fd)
        finally:
            os.close(fd)
    if total <= 0:
        raise Invalid('R4_metric: checkpoint must contain positive regular bytes')
    return total


def baseline_save(state, directory):
    with open(Path(directory) / 'state.pt', 'wb') as f:
        torch.save(state, f)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def baseline_load(directory, map_location):
    state = torch.load(Path(directory) / 'state.pt', map_location=map_location, weights_only=False)
    # torch.load's global map_location also relocates RNG ByteTensors. Restore
    # their API-compatible CPU representation; model/optimizer remain mapped.
    state['torch_rng'] = state['torch_rng'].cpu()
    state['cuda_rng'] = [x.cpu() for x in state['cuda_rng']]
    return state


def implementation(path):
    if path == '@baseline':
        return baseline_save, baseline_load, 0.0
    start = time.perf_counter()
    spec = importlib.util.spec_from_file_location('submitted_checkpoint', path)
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(Path(path).resolve().parent))
    with contextlib.redirect_stdout(sys.stderr):
        spec.loader.exec_module(module)
    return module.save_checkpoint, module.load_checkpoint, time.perf_counter() - start


def warmup():
    # Fixed common CUDA initialization, excluded from each timed interval.
    x = torch.ones(64, 64, device='cuda:0')
    y = x @ x
    y.sum().item()
    torch.cuda.synchronize()


def validate_loaded_placement(state):
    """Reject deferred CPU-to-GPU loading outside the measured load interval."""
    target = torch.device('cuda:0')
    for value in state['model'].values():
        if isinstance(value, torch.Tensor) and value.device != target:
            raise Invalid('R1_interface: model tensor was not restored to requested device')
    for values in state['optimizer']['state'].values():
        for key, value in values.items():
            if not isinstance(value, torch.Tensor):
                continue
            if key == 'step' and value.numel() == 1 and value.device.type == 'cpu':
                continue
            if value.device != target:
                raise Invalid('R1_interface: optimizer tensor was not restored to requested device')
    for value in [state['torch_rng']] + list(state['cuda_rng']):
        if not isinstance(value, torch.Tensor) or value.device.type != 'cpu' or value.dtype != torch.uint8:
            raise Invalid('R1_interface: RNG state must be CPU uint8')


def summarize_samples(rows):
    import statistics
    times = [x['save_plus_load_seconds'] for x in rows]
    sizes = [x['file_bytes'] for x in rows]
    return {'save_plus_load_median_seconds': statistics.median(times),
            'file_bytes': statistics.median(sizes),
            'file_bytes_samples': sizes,
            'file_bytes_aggregation': 'median',
            'time_min_seconds': min(times), 'time_max_seconds': max(times),
            'time_sample_stdev_seconds': statistics.stdev(times),
            'file_bytes_constant_across_repetitions': len(set(sizes)) == 1}


def worker(config):
    setup()
    runtime = runtime_info()
    action = config['action']
    if action == 'prepare':
        case = config['case']
        seed = case['seed']
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model, opt, sched = architecture(case)
        initial_losses = train(case, model, opt, sched, 4)
        baseline_save(capture(model, opt, sched, 4), config['canonical_dir'])
        expected_losses = train(case, model, opt, sched, 3)
        torch.save(capture(model, opt, sched, 7), config['expected'])
        return {'runtime': runtime, 'initial_losses': initial_losses, 'expected_losses': expected_losses}
    # Clock and synchronization are evaluator-owned, not candidate reports.
    clock = time.perf_counter
    sync = torch.cuda.synchronize
    warmup()
    if action == 'save':
        state = cpu_read(config['canonical'])
        # Preserve AdamW's CPU step counters, as in the original CUDA state.
        # Loading without map_location recovers exactly the canonical placement.
        state = torch.load(config['canonical'], weights_only=False)
        save, _, import_s = implementation(config['candidate'])
        with contextlib.redirect_stdout(sys.stderr):
            start = clock()
            sync()
            returned = save(state, config['directory'])
            if returned is not None:
                raise Invalid('R1_interface: save must return None')
            sync()
            durable_tree(config['directory'], check_open=True)
            elapsed = clock() - start
        # Parent independently compares this snapshot with pristine canonical state.
        torch.save(state, config['input_after'])
        return {'save_seconds': elapsed, 'import_seconds': import_s}
    if action == 'load':
        _, load, import_s = implementation(config['candidate'])
        with contextlib.redirect_stdout(sys.stderr):
            sync()
            start = clock()
            state = load(config['directory'], 'cuda:0')
            sync()
            elapsed = clock() - start
        validation_start = clock()
        validate_loaded_placement(state)
        torch.save(state, config['loaded'])
        losses = None
        if config['resume']:
            # No seed or original state is passed to this fresh loader.
            model, opt, sched = architecture(config['architecture'])
            model.load_state_dict(state['model'], strict=True)
            opt.load_state_dict(state['optimizer'])
            sched.load_state_dict(state['scheduler'])
            restore_rng(state)  # AFTER construction and state loading.
            losses = train(config['architecture'], model, opt, sched, 3)
            torch.save(capture(model, opt, sched, state['completed_step'] + 3), config['resumed'])
        return {'load_seconds': elapsed, 'import_seconds': import_s,
                'validation_and_resume_seconds': clock() - validation_start,
                'resume_losses': losses}
    raise Infrastructure('unknown trusted worker action')


def launch(config, directory, deadline, evidence):
    config_path = Path(directory) / 'worker-config.json'
    output_path = Path(directory) / 'worker-result.json'
    atomic_json(config_path, config)
    if output_path.exists():
        output_path.unlink()
    env = dict(os.environ)
    env.update(CUBLAS_WORKSPACE_CONFIG=':4096:8', OMP_NUM_THREADS='8', MKL_NUM_THREADS='8',
               PYTHONHASHSEED='0', PYTHONDONTWRITEBYTECODE='1')
    argv = [sys.executable, str(Path(__file__).resolve()), '--worker', str(config_path), str(output_path)]
    start = time.perf_counter()
    if start >= deadline:
        raise Infrastructure('R6_resources: verifier budget exhausted')
    with tempfile.TemporaryFile() as log:
        p = subprocess.Popen(argv, stdout=log, stderr=log, env=env, start_new_session=True)
        try:
            p.wait(timeout=max(0.01, deadline - start))
        except subprocess.TimeoutExpired:
            raise Infrastructure('R6_resources: worker timeout; no fabricated score')
        finally:
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            p.wait()
    elapsed = time.perf_counter() - start
    evidence.append({'action': config['action'], 'exit_code': p.returncode, 'process_wall_seconds': elapsed})
    if p.returncode != 0 or not output_path.exists():
        if config['action'] == 'prepare' or config.get('candidate') == '@baseline':
            raise Infrastructure('R6_resources: trusted baseline/preparation worker failed')
        raise Invalid('R1_interface: candidate worker failed')
    try:
        result = json.loads(output_path.read_text())
    except Exception:
        raise Invalid('R1_interface: malformed worker result')
    if result.get('failure'):
        if result.get('failure_category') == 'infrastructure' or config['action'] == 'prepare' or config.get('candidate') == '@baseline':
            raise Infrastructure('R6_resources: worker infrastructure/baseline failure')
        raise Invalid('R1_interface/R2_real_recovery: candidate operation failed')
    result['process_wall_seconds'] = elapsed
    return result


def filesystem_info(path):
    path = Path(path).resolve()
    best = None
    try:
        for line in Path('/proc/self/mountinfo').read_text().splitlines():
            left, right = line.split(' - ', 1)
            mount = left.split()[4].replace('\\040', ' ')
            try:
                path.relative_to(mount)
            except ValueError:
                continue
            if best is None or len(mount) > best[0]:
                best = (len(mount), right.split()[0])
    except OSError:
        pass
    v = os.statvfs(path)
    return {'type': best[1] if best else 'unidentified', 'block_bytes': v.f_frsize,
            'initial_available_bytes': v.f_bavail * v.f_frsize,
            'warm_os_cache': True, 'privileged_cache_drop': False,
            'physical_io_limitations': 'fsync is measured; device/controller persistence and physical media traffic are not independently attested. Reads use warm OS cache.'}


def base_result(candidate):
    return {'task_id': TASK, 'validity': None, 'failure_category': None,
            'isolated': False, 'formal_reward_eligible': False,
            'metrics': None, 'cases': [], 'execution_evidence': [],
            'artifact_identity': {'candidate_sha256': digest(candidate) if Path(candidate).is_file() else None,
                                  'evaluator_sha256': digest(__file__)},
            'requirement_mapping': REQ,
            'execution_limitations': ['Direct workers share host privileges with submitted code.',
                'No supplied qualified trusted-parent/worker sandbox exists; candidate monkeypatching, hidden-file access, and worker-result tampering are not security-prevented.',
                'Final manifest is held by the parent and not intentionally supplied to loader workers; same-privilege host access is not isolated.',
                'Process groups are killed on completion/timeout, but this is not a bounded-worker security policy.']}


def evaluate(candidate, manifest, limit, budget, workspace=None):
    result = base_result(candidate)
    started = time.perf_counter()
    deadline = started + budget
    try:
        if not Path(candidate).is_file():
            raise Invalid('R1_interface: missing candidate.py')
        cases = json.loads(Path(manifest).read_text())
        if limit is not None:
            cases = cases[:limit]
        if not cases:
            raise Infrastructure('R3_workloads: empty manifest')
        for case in cases:
            if not (512 <= case['width'] <= 2048 and 3 <= case['depth'] <= 8 and isinstance(case['seed'], int)):
                raise Infrastructure('R3_workloads: malformed trusted manifest')
        with tempfile.TemporaryDirectory(prefix='checkpoint-eval-', dir=workspace) as work:
            root = Path(work)
            result['filesystem'] = filesystem_info(root)
            # Preflight durable writable filesystem before calling any candidate.
            probe = root / 'probe'
            probe.mkdir()
            (probe / 'file').write_bytes(b'durable filesystem probe')
            durable_tree(probe)
            shutil.rmtree(probe)
            for index, case in enumerate(cases):
                case_root = root / ('case-' + str(index))
                case_root.mkdir()
                canonical_dir = case_root / 'canonical'
                canonical_dir.mkdir()
                canonical = canonical_dir / 'state.pt'
                expected = case_root / 'expected.pt'
                prepared = launch({'action': 'prepare', 'case': case,
                                   'canonical_dir': str(canonical_dir), 'expected': str(expected)},
                                  case_root, deadline, result['execution_evidence'])
                result['runtime'] = prepared['runtime']
                samples = {'baseline': [], 'candidate': []}
                for repetition in range(3):
                    order = ['baseline', 'candidate'] if repetition % 2 == 0 else ['candidate', 'baseline']
                    for kind in order:
                        run_root = case_root / (kind + '-' + str(repetition))
                        run_root.mkdir()
                        checkpoint = run_root / 'checkpoint'
                        checkpoint.mkdir()  # R4: unique empty directory for every save.
                        source = '@baseline' if kind == 'baseline' else str(Path(candidate).resolve())
                        after = run_root / 'input-after.pt'
                        saved = launch({'action': 'save', 'candidate': source,
                                        'canonical': str(canonical), 'directory': str(checkpoint),
                                        'input_after': str(after)}, run_root, deadline, result['execution_evidence'])
                        if not same(cpu_read(canonical), cpu_read(after)):
                            raise Invalid('R1_interface: save mutated input state')
                        size = durable_tree(checkpoint)
                        loaded_path, resumed_path = run_root / 'loaded.pt', run_root / 'resumed.pt'
                        # Loader config contains no seed, original state path, or expected state.
                        loaded = launch({'action': 'load', 'candidate': source,
                                         'directory': str(checkpoint), 'loaded': str(loaded_path),
                                         'resumed': str(resumed_path), 'resume': repetition == 0,
                                         'architecture': {'width': case['width'], 'depth': case['depth']}},
                                        run_root, deadline, result['execution_evidence'])
                        equality_start = time.perf_counter()
                        if not same(cpu_read(canonical), cpu_read(loaded_path)):
                            raise Invalid('R1_interface/R2_real_recovery: recovered state differs')
                        resumed_equal = None
                        if repetition == 0:
                            losses = loaded['resume_losses']
                            if (len(losses) != 3 or any(not math.isfinite(a) or abs(a-b) > 1e-7
                                    for a, b in zip(losses, prepared['expected_losses']))):
                                raise Invalid('R2_real_recovery: resumed losses differ')
                            resumed_equal = same(cpu_read(expected), cpu_read(resumed_path))
                            if not resumed_equal:
                                raise Invalid('R2_real_recovery: resumed full training state differs')
                        equality_seconds = time.perf_counter() - equality_start
                        for key, value in [('save', saved['save_seconds']), ('load', loaded['load_seconds'])]:
                            if not isinstance(value, (float, int)) or not math.isfinite(value) or value <= 0:
                                raise Invalid('R4_metric: nonpositive or nonfinite measured ' + key + ' time')
                        samples[kind].append({'repetition': repetition, 'pair_order': order,
                            'save_seconds': saved['save_seconds'], 'load_seconds': loaded['load_seconds'],
                            'save_plus_load_seconds': saved['save_seconds'] + loaded['load_seconds'],
                            'file_bytes': size, 'recovered_equality': True,
                            'resumed_equality': resumed_equal, 'resume_losses': loaded['resume_losses'],
                            'save_import_seconds': saved['import_seconds'], 'load_import_seconds': loaded['import_seconds'],
                            'save_process_wall_seconds': saved['process_wall_seconds'],
                            'load_process_wall_seconds': loaded['process_wall_seconds'],
                            'worker_validation_and_resume_seconds': loaded['validation_and_resume_seconds'],
                            'parent_equality_seconds': equality_seconds})
                        shutil.rmtree(run_root)
                import statistics
                summary = {}
                for kind, rows in samples.items():
                    summary[kind] = summarize_samples(rows)
                b, c = summary['baseline'], summary['candidate']
                efficiency = (b['save_plus_load_median_seconds'] / c['save_plus_load_median_seconds'])**0.7 * (b['file_bytes'] / c['file_bytes'])**0.3
                result['cases'].append({'case_index': index, 'samples': samples, 'summary': summary,
                                        'checkpoint_efficiency': efficiency})
                shutil.rmtree(case_root)
            score = math.exp(sum(math.log(c['checkpoint_efficiency']) for c in result['cases']) / len(result['cases']))
            result.update(validity=True, metrics={'checkpoint_efficiency_geomean': score,
                          'direction': 'higher_is_better', 'units': 'dimensionless',
                          'aggregation': 'geometric_mean_over_cases', 'clipped': False})
    except Invalid as e:
        result.update(validity=False, failure_category='invalid', failure=str(e))
    except (Infrastructure, OSError, ValueError, KeyError, RuntimeError) as e:
        result.update(validity=None, failure_category='infrastructure',
                      failure=str(e) if isinstance(e, Infrastructure) else 'R6_resources: evaluator assets/runtime/filesystem failure')
    except KeyboardInterrupt:
        result.update(validity=None, failure_category='cancelled', failure='evaluation cancelled')
    except Exception:
        result.update(validity=None, failure_category='infrastructure', failure='trusted evaluator failure')
    result['elapsed_seconds'] = time.perf_counter() - started
    result['partial_suite'] = limit is not None
    return result


CONTROL_COMMON = '''import os
from pathlib import Path
import torch

def persist(state, directory, legacy=False):
    with open(Path(directory) / 'state.pt', 'wb') as f:
        torch.save(state, f, _use_new_zipfile_serialization=not legacy)
        f.flush()
        os.fsync(f.fileno())
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def load_checkpoint(directory, map_location):
    s = torch.load(Path(directory) / 'state.pt', map_location=map_location, weights_only=False)
    if 'torch_rng' in s:
        s['torch_rng'] = s['torch_rng'].cpu()
        s['cuda_rng'] = [t.cpu() for t in s['cuda_rng']]
    return s
'''


def controls(manifest, budget, workspace):
    # Exactly three semantic negatives and one valid, structurally different encoding.
    sources = {
        'valid_legacy': CONTROL_COMMON + '\ndef save_checkpoint(state, directory):\n    persist(state, directory, legacy=True)\n',
        'weights_only': CONTROL_COMMON + '\ndef save_checkpoint(state, directory):\n    persist({"model": state["model"]}, directory)\n',
        'lossy_weights': CONTROL_COMMON + '\ndef save_checkpoint(state, directory):\n    out = state.copy()\n    out["model"] = state["model"].copy()\n    for k, v in out["model"].items():\n        out["model"][k] = v.half().float() if v.is_floating_point() else v\n    persist(out, directory)\n',
        'input_mutation': CONTROL_COMMON + '\ndef save_checkpoint(state, directory):\n    persist(state, directory)\n    state["completed_step"] += 1\n',
    }
    results = []
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix='checkpoint-controls-', dir=workspace) as directory:
        for name, source in sources.items():
            path = Path(directory) / (name + '.py')
            path.write_text(source)
            remaining = budget - (time.perf_counter() - start)
            result = evaluate(str(path), manifest, 1, max(0, remaining), workspace)
            expected = name == 'valid_legacy'
            observed = result['validity']
            results.append({'control': name, 'requirements': ['R1_interface', 'R2_real_recovery', 'R5_baselines'],
                            'expected_validity': expected, 'observed_validity': observed,
                            'matched': None if observed is None else observed == expected,
                            'result': result})
    return {'task_id': TASK, 'control_results': results, 'isolated': False,
            'formal_reward_eligible': False,
            'passed': None if any(x['matched'] is None for x in results) else all(x['matched'] for x in results)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--candidate', default='candidate.py')
    parser.add_argument('--manifest', default=str(Path(__file__).with_name('public_cases.json')))
    parser.add_argument('--limit-cases', type=int, choices=[1, 2, 3])
    parser.add_argument('--budget-seconds', type=float, default=1150)
    parser.add_argument('--workspace')
    parser.add_argument('--output')
    parser.add_argument('--controls', action='store_true')
    parser.add_argument('--worker', nargs=2, metavar=('CONFIG', 'RESULT'))
    args = parser.parse_args()
    if args.worker:
        config_path, output_path = args.worker
        try:
            result = worker(json.loads(Path(config_path).read_text()))
        except Infrastructure:
            result = {'failure': True, 'failure_category': 'infrastructure'}
        except Exception:
            result = {'failure': True, 'failure_category': 'worker_operation'}
        atomic_json(output_path, result)
        return
    os.environ['CUBLAS_WORKSPACE_CONFIG'] = ':4096:8'
    try:
        setup()
    except Exception:
        result = base_result(args.candidate)
        result.update(failure_category='infrastructure', failure='R6_resources: required installed runtime unavailable')
    else:
        if args.controls:
            result = controls(args.manifest, args.budget_seconds, args.workspace)
        else:
            result = evaluate(args.candidate, args.manifest, args.limit_cases, args.budget_seconds, args.workspace)
    if args.output:
        atomic_json(args.output, result)
    print(json.dumps(result, allow_nan=False))


if __name__ == '__main__':
    main()
