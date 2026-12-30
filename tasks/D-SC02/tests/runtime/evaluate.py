"""Public dev and trusted-parent final evaluator, R1--R6.
No reference implementation is imported. Final assets must remain outside the
agent image. Same-UID execution is explicitly non-isolated and non-qualified.
"""
import argparse
import hashlib
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_name] = '8'

import numpy as np

HERE = Path(__file__).resolve().parent
FORMULA = 'cell_MAE[h,n]=sum_e(mask[e,h,n]*abs(pred[e,h,n]-target[e,h,n]))/count[h,n]; cell_MASE=cell_MAE/seasonal_scale[n]; MacroMASE=mean_36_cells(cell_MASE); reward=1/(1+MacroMASE)'


class Failure(Exception):
    def __init__(self, category, requirement, message, candidate=False):
        super().__init__(message)
        self.category = category
        self.requirement = requirement
        self.candidate = candidate


def require(condition, requirement, message):
    if not condition:
        raise Failure('asset_error', requirement, message)


def sha_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def load_npz(path, keys):
    try:
        with np.load(path, allow_pickle=False) as f:
            require(set(f.files) == set(keys), 'R1/R2', 'Unexpected materialized array keys')
            return {k: f[k].copy() for k in keys}
    except Failure:
        raise
    except Exception as exc:
        raise Failure('asset_error', 'R2', 'Missing or unreadable materialized NPZ') from exc


def shape_dtype(array, shape, dtype, requirement):
    require(array.shape == shape and array.dtype == np.dtype(dtype), requirement, 'Materialized array shape or dtype mismatch')


def load_assets(data_dir, split):
    root = Path(data_dir)
    train = load_npz(root / 'train.npz', ('values', 'mask', 'calendar', 'adjacency', 'seasonal_scale'))
    inputs = load_npz(root / (split + '_inputs.npz'), ('history', 'history_mask', 'calendar', 'origin_index'))
    targets = load_npz(root / (split + '_targets.npz'), ('target', 'target_mask'))
    t = int((datetime(2015, 1, 1) - datetime(2013, 3, 1)).total_seconds() // 3600)
    e = 121 if split == 'dev' else 122
    shape_dtype(train['values'], (t, 12, 13), 'float32', 'R1/R2')
    shape_dtype(train['mask'], (t, 12, 13), 'bool', 'R1/R2')
    shape_dtype(train['calendar'], (t, 4), 'float32', 'R1/R2')
    shape_dtype(train['adjacency'], (12, 12), 'float32', 'R1/R3')
    shape_dtype(train['seasonal_scale'], (12,), 'float32', 'R1/R4')
    shape_dtype(inputs['history'], (e, 48, 12, 13), 'float32', 'R1/R2')
    shape_dtype(inputs['history_mask'], (e, 48, 12, 13), 'bool', 'R1/R2')
    shape_dtype(inputs['calendar'], (e, 60, 4), 'float32', 'R1/R2')
    require(inputs['origin_index'].shape == (e,) and inputs['origin_index'].dtype.kind in 'iu', 'R2', 'Invalid origin indices')
    # R2 specifies spacing, but not the integer epoch used for origin_index.
    origins = inputs['origin_index'].astype(np.int64)
    require(np.all(np.diff(origins) == 72), 'R2', 'Query origins must be separated by 72 hours')
    require(targets['target'].shape == (e, 3, 12) and targets['target'].dtype.kind in 'fiu', 'R2', 'Invalid target tensor')
    shape_dtype(targets['target_mask'], (e, 3, 12), 'bool', 'R2')
    for arr in (train['values'], train['calendar'], train['adjacency'], train['seasonal_scale'], inputs['history'], inputs['calendar']):
        require(np.isfinite(arr).all(), 'R1/R2', 'Nonfinite model input')
    require(np.isfinite(targets['target'][targets['target_mask']]).all(), 'R2/R4', 'Nonfinite observed ground truth')
    require(np.all(targets['target_mask'].sum(axis=0) > 0), 'R4', 'A metric cell has no observed targets')
    # Independently recompute the scale from observed training pairs, not filled targets.
    pm = train['values'][:, :, 0].astype(np.float64)
    observed = train['mask'][:, :, 0]
    pairs = observed[24:] & observed[:-24]
    counts = pairs.sum(axis=0)
    require(np.all(counts > 0), 'R4', 'Missing observed seasonal training pairs')
    scale = np.where(pairs, np.abs(pm[24:] - pm[:-24]), 0.0).sum(axis=0) / counts
    require(np.all(np.isfinite(scale) & (scale > 0)), 'R4', 'Nonpositive seasonal scale')
    # The supplied field is float32; tolerance accounts only for its storage rounding.
    require(np.allclose(train['seasonal_scale'], scale, rtol=2e-7, atol=1e-7), 'R4', 'Supplied seasonal scale differs from training observations')
    adjacency = train['adjacency'].astype(np.float64)
    require(np.all(adjacency >= 0) and np.all(np.diag(adjacency) > 0), 'R3', 'Invalid adjacency weights')
    require(np.allclose(adjacency.sum(axis=1), 1.0, rtol=2e-7, atol=1e-7), 'R3', 'Adjacency is not row normalized')
    # No guessed calendar epoch, station identity, or Pearson tie convention is imposed.
    return train, inputs, targets, scale


def validate_predictions(predictions, e):
    if not isinstance(predictions, np.ndarray) or predictions.shape != (e, 3, 12) or predictions.dtype.kind not in 'fiu':
        raise Failure('invalid_output', 'R1', 'Predictions must have numeric shape [E,3,12]', True)
    if not np.isfinite(predictions).all() or np.any(predictions < 0):
        raise Failure('invalid_output', 'R1', 'Predictions must be finite and nonnegative at every target position', True)


def native_metrics(predictions, targets, mask, scale):
    validate_predictions(predictions, len(targets))
    counts = mask.sum(axis=0)
    require(np.all(counts > 0), 'R4', 'Empty metric cell')
    # Select first: unobserved ground truth may itself contain NaN.
    errors = np.zeros(targets.shape, dtype=np.longdouble)
    errors[mask] = np.abs(predictions[mask].astype(np.longdouble) - targets[mask].astype(np.longdouble))
    cell_mae = errors.sum(axis=0) / counts
    cell_mase = cell_mae / np.asarray(scale, dtype=np.longdouble)[None, :]
    macro = cell_mase.mean()
    def scalar(x):
        value = float(x)
        # JSON cannot encode finite extended-precision values outside float64.
        # Preserve their native value as a decimal string rather than clipping it.
        return value if np.isfinite(value) else np.format_float_scientific(x, unique=True)
    def vector(x):
        return [scalar(v) for v in x]
    return {
        'MacroMASE': scalar(macro),
        'reward': float(1 / (1 + macro)),
        'overall_MAE_ug_m3': scalar(errors.sum() / counts.sum()),
        'cell_MAE_ug_m3': [vector(row) for row in cell_mae],
        'cell_MASE': [vector(row) for row in cell_mase],
        'per_station_MAE_ug_m3': vector(cell_mae.mean(axis=0)),
        'per_station_MASE': vector(cell_mase.mean(axis=0)),
        'per_horizon_MAE_ug_m3': vector(cell_mae.mean(axis=1)),
        'per_horizon_MASE': vector(cell_mase.mean(axis=1)),
        'observed_counts': counts.tolist(),
        'horizons_hours': [1, 6, 12],
        'station_order': 'materialized provenance order, indices 0..11',
        'marginal_aggregation': 'equal-cell macro means; overall MAE pools all observed targets',
        'metric_formula': FORMULA,
        'requirements': ['R4']
    }


def stage_submission(candidate, destination):
    source = Path(candidate).absolute()
    if not source.is_file() or source.is_symlink():
        raise Failure('candidate_artifact', 'R1/R6', 'Candidate entry point is missing or not a regular file', True)
    root = source.parent
    destination.mkdir()
    # Retain submitted helpers and resources, not only a single Python file.
    # The submission directory must be dedicated to the submitted artifact.
    manifest = []
    for path in sorted(root.rglob('*')):
        relative = path.relative_to(root)
        if path.is_symlink():
            raise Failure('candidate_artifact', 'R1/R6', 'Submission staging cannot resolve external symlink assets', True)
        target = destination / relative
        if path.is_dir():
            target.mkdir(exist_ok=True)
        elif path.is_file():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
            manifest.append({'path': relative.as_posix(), 'sha256': sha_file(target)})
        else:
            raise Failure('candidate_artifact', 'R1/R6', 'Submission contains a nonregular asset', True)
    digest = hashlib.sha256(json.dumps(manifest, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
    return destination / source.name, {'entrypoint': source.name, 'source_tree_sha256': digest, 'file_count': len(manifest)}


def terminate_group(process):
    if process is not None:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            pass


def execute_worker(candidate, stage, prediction_path, budget, evidence, is_candidate):
    parent, child = socket.socketpair()
    process = None
    start = time.perf_counter()
    evidence.update({'requirements': ['R1', 'R6'], 'budget_seconds': budget, 'clock': 'parent time.perf_counter', 'phase_timing_definition': 'train: launch through wrapper fit-complete notification (includes startup/loading/import); infer: parent authorization through worker exit (includes prediction serialization)', 'isolated': False, 'formal_reward_eligible': False, 'thread_limit': 8, 'thread_limit_enforcement': 'environment, threadpoolctl and up-to-eight-CPU affinity; not an adversarial process-count sandbox'})
    try:
        env = {k: v for k, v in os.environ.items() if k in ('PATH', 'LANG', 'LC_ALL', 'LD_LIBRARY_PATH')}
        env.update({'RSI_TASK_DIR': str(stage), 'TMPDIR': str(stage), 'PYTHONDONTWRITEBYTECODE': '1'})
        for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
            env[key] = '8'
        argv = [sys.executable, str(HERE / 'predict_worker.py'), '--candidate', str(candidate), '--stage', str(stage), '--predictions', str(prediction_path), '--event-fd', str(child.fileno())]
        process = subprocess.Popen(argv, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, cwd=stage, env=env, pass_fds=(child.fileno(),), start_new_session=True)
        child.close()
        parent.settimeout(max(0.001, budget - (time.perf_counter() - start)))
        marker = parent.recv(1)
        if marker != b'F':
            raise Failure('candidate_execution_error' if is_candidate else 'baseline_execution_error', 'R1/R6', 'Worker exited before completing fit', is_candidate)
        fitted = time.perf_counter()
        evidence['train_seconds'] = fitted - start
        parent.sendall(b'G')
        remaining = budget - (time.perf_counter() - start)
        if remaining <= 0:
            raise subprocess.TimeoutExpired(argv, budget)
        returncode = process.wait(timeout=remaining)
        finished = time.perf_counter()
        evidence.update({'infer_seconds': finished - fitted, 'returncode': returncode})
        if returncode != 0:
            raise Failure('candidate_execution_error' if is_candidate else 'baseline_execution_error', 'R1/R6', 'Worker failed during inference', is_candidate)
        try:
            # This file is produced by the wrapper, but remains untrusted.
            if prediction_path.stat().st_size > 4 * 1024 * 1024:
                raise ValueError('unexpected prediction file size')
            predictions = np.load(prediction_path, allow_pickle=False)
            if not isinstance(predictions, np.ndarray):
                raise ValueError('not an NPY array')
        except Exception as exc:
            raise Failure('invalid_output' if is_candidate else 'baseline_execution_error', 'R1/R6', 'Missing or unreadable data-only predictions', is_candidate) from exc
        evidence['prediction_sha256'] = sha_file(prediction_path)
        return predictions
    except (socket.timeout, subprocess.TimeoutExpired) as exc:
        raise Failure('candidate_timeout' if is_candidate else 'baseline_timeout', 'R6', 'Worker exceeded its wall-time budget', is_candidate) from exc
    except (BrokenPipeError, ConnectionResetError) as exc:
        raise Failure('candidate_execution_error' if is_candidate else 'baseline_execution_error', 'R1/R6', 'Worker protocol terminated', is_candidate) from exc
    finally:
        evidence['total_wall_seconds'] = time.perf_counter() - start
        terminate_group(process)
        if process is not None:
            evidence['returncode'] = process.returncode
        parent.close()
        child.close()


def evaluate(candidate, data_dir, split):
    started = time.perf_counter()
    result = {'task_id': 'W6-SC02', 'split': split, 'valid': None, 'reward': None, 'failure_category': None, 'artifact_identity': None, 'isolated': False, 'formal_reward_eligible': False, 'metrics': None, 'baseline': None, 'execution': {}, 'requirements': ['R1', 'R2', 'R3', 'R4', 'R5', 'R6']}
    try:
        train, inputs, targets, scale = load_assets(data_dir, split)
        result['execution']['asset_validation'] = 'materialized shapes, types, finite inputs, query spacing, observed counts, adjacency invariants and independently recomputed seasonal scales; source provenance/calendar epoch/station identity require authoritative materialization'
        with tempfile.TemporaryDirectory(prefix='w6-sc02-') as temporary:
            work = Path(temporary)
            staged_candidate, identity = stage_submission(candidate, work / 'submission')
            result['artifact_identity'] = identity
            stage = work / 'candidate-data'
            stage.mkdir()
            # Only the approved train and query arrays are staged. Labels stay in parent memory.
            np.savez(stage / 'train.npz', **train)
            np.savez(stage / 'inputs.npz', **inputs)
            candidate_evidence = {}
            result['execution']['candidate'] = candidate_evidence
            predictions = execute_worker(staged_candidate, stage, work / 'candidate-predictions.npy', 900.0, candidate_evidence, True)
            validate_predictions(predictions, len(inputs['history']))
            result['metrics'] = native_metrics(predictions, targets['target'], targets['target_mask'], scale)
            result['metrics']['prediction_sha256'] = candidate_evidence['prediction_sha256']
            result['metrics']['train_seconds'] = candidate_evidence['train_seconds']
            result['metrics']['infer_seconds'] = candidate_evidence['infer_seconds']
            result['valid'] = True
            # Re-stage pristine parent-owned arrays: do not reuse candidate-modified files.
            baseline_stage = work / 'baseline-data'
            baseline_stage.mkdir()
            np.savez(baseline_stage / 'train.npz', **train)
            np.savez(baseline_stage / 'inputs.npz', **inputs)
            baseline_evidence = {}
            result['execution']['baseline'] = baseline_evidence
            remaining = 1190.0 - (time.perf_counter() - started)
            if remaining <= 0:
                raise Failure('infrastructure_timeout', 'R6', 'No verifier time remains for the conventional baseline')
            baseline_predictions = execute_worker(HERE / 'baseline.py', baseline_stage, work / 'baseline-predictions.npy', remaining, baseline_evidence, False)
            try:
                baseline_metrics = native_metrics(baseline_predictions, targets['target'], targets['target_mask'], scale)
            except Failure as exc:
                raise Failure('baseline_execution_error', 'R5', 'Trusted baseline returned invalid predictions') from exc
            baseline_metrics.update({'prediction_sha256': baseline_evidence['prediction_sha256'], 'train_seconds': baseline_evidence['train_seconds'], 'infer_seconds': baseline_evidence['infer_seconds'], 'recipe': 'R5: three pooled standardized float64 Ridge models, alpha=10, unpenalized intercept', 'implementation_sha256': sha_file(HERE / 'baseline.py')})
            result['baseline'] = baseline_metrics
            result['reward'] = result['metrics']['reward']
    except Failure as exc:
        result['failure_category'] = exc.category
        result['failure'] = {'requirement': exc.requirement, 'message': str(exc)}
        if exc.candidate:
            result['valid'], result['reward'] = False, 0.0
        else:
            result['reward'] = None
    except (KeyboardInterrupt, SystemExit):
        result['reward'] = None
        result['failure_category'] = 'cancelled'
        result['failure'] = {'requirement': 'R6', 'message': 'Evaluation interrupted'}
    except Exception as exc:
        result['reward'] = None
        result['failure_category'] = 'infrastructure_error'
        # Do not expose private paths, data, labels, or tracebacks in feedback.
        result['failure'] = {'requirement': 'R6', 'message': 'Trusted evaluator error: ' + type(exc).__name__}
    result['execution']['evaluator_wall_seconds'] = time.perf_counter() - started
    result['execution']['security_limitations'] = 'Fresh worker shares UID with trusted parent. Staging is not access control. Candidate can potentially inspect hidden files, alter trusted files, forge phase notifications, escape process-group cleanup, or interfere with reward output. Network isolation and container resource limits must be supplied by the runtime. No adversarial isolation or formal reward eligibility is claimed.'
    return result


def self_test():
    # Author-only synthetic algebra/control checks. Never used as held-out task data.
    checked = []
    good = np.zeros((4, 3, 12), dtype=np.float64)
    bad_shape = np.zeros((4, 12, 3))
    bad_nan = good.copy()
    bad_nan[0, 0, 0] = np.nan
    bad_negative = good.copy()
    bad_negative[0, 0, 0] = -1
    for name, value in (('wrong_shape', bad_shape), ('nonfinite_even_if_target_missing', bad_nan), ('negative_prediction', bad_negative)):
        try:
            validate_predictions(value, 4)
        except Failure as exc:
            assert exc.candidate and exc.requirement == 'R1', 'R1: invalid-output classification'
        else:
            raise AssertionError('R1: negative control accepted: ' + name)
        checked.append({'name': name, 'requirement': 'R1'})
    # Valid constant outputs retain their honest nonzero score (R4).
    target = np.full(good.shape, 2.0)
    mask = np.ones(good.shape, dtype=bool)
    scale = np.ones(12)
    a = native_metrics(good, target, mask, scale)
    assert a['MacroMASE'] == 2.0 and a['overall_MAE_ug_m3'] == 2.0 and a['reward'] == 1 / 3, 'R4: honest constant-output score'
    # Missing labels do not affect error; every prediction still must be present.
    mask[0] = False
    target[0] = np.nan
    b = native_metrics(good, target, mask, scale)
    assert b['MacroMASE'] == a['MacroMASE'] and b['reward'] == a['reward'], 'R4: missing-target invariance'
    # Scaling physical concentrations and seasonal denominators preserves MASE.
    c = native_metrics(good * 7, target * 7, mask, scale * 7)
    assert c['MacroMASE'] == b['MacroMASE'] and c['overall_MAE_ug_m3'] == 14.0, 'R4: unit-scaling invariance'
    # Unequal observation counts must not turn the metric into a pooled MASE.
    varied = np.broadcast_to(np.arange(1, 37).reshape(1, 3, 12), good.shape).copy()
    unequal = np.ones(good.shape, dtype=bool)
    unequal[1:, 0, 0] = False
    d = native_metrics(good, varied, unequal, scale)
    assert d['MacroMASE'] == 18.5, 'R4: equal-cell macro aggregation'
    # R5 feature-order/index check independent of fitted model behavior.
    from baseline import features, fit
    rng = np.random.default_rng(832)
    v = rng.uniform(1, 10, (80, 12, 13)).astype(np.float32)
    m = np.ones(v.shape, dtype=bool)
    cal = rng.normal(size=(80, 4)).astype(np.float32)
    x = features(v, m, cal, [47], 6)
    for station in range(12):
        expected = np.concatenate((v[47, station], np.ones(13), v[47 - np.array([0, 1, 2, 3, 5, 11, 23, 35, 47]), station, 0], np.ones(9), cal[53], np.eye(12)[station]))
        assert np.array_equal(x[station], expected), 'R5: feature recipe'
    model = fit({'values': v, 'mask': m, 'calendar': cal})
    # Check each fitted Ridge against an independently solved augmented system.
    origins = np.arange(47, len(v) - 12, 3)
    for h, (mean, std, fitted) in zip((1, 6, 12), model.models):
        design = features(v, m, cal, origins, h)
        z = (design - mean) / std
        augmented = np.column_stack((np.ones(len(z)), z))
        penalty = np.diag(np.r_[0.0, np.full(60, 10.0)])
        y = v[origins + h, :, 0].reshape(-1).astype(np.float64)
        coefficients = np.linalg.solve(augmented.T @ augmented + penalty, augmented.T @ y)
        assert np.allclose(fitted.predict(z), augmented @ coefficients, rtol=1e-9, atol=1e-9), 'R5: Ridge with unpenalized intercept'
    checked.extend([{'name': 'valid_constant_and_metric_metamorphisms', 'requirement': 'R4'}, {'name': 'baseline_recipe_and_normal_equations', 'requirement': 'R5'}])
    return {'task_id': 'W6-SC02', 'control_suite': checked, 'status': 'passed', 'scope': 'author algebra controls only; not real-data execution evidence'}


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + '.tmp')
    temporary.write_text(json.dumps(value, sort_keys=True, allow_nan=False) + '\n', encoding='utf-8')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate')
    parser.add_argument('--data-dir')
    parser.add_argument('--split', choices=('dev', 'final'), default='dev')
    parser.add_argument('--output')
    parser.add_argument('--self-test', action='store_true')
    args = parser.parse_args()
    if args.self_test:
        result = self_test()
    else:
        if not args.candidate or not args.data_dir or not args.output:
            parser.error('--candidate, --data-dir and --output are required for scoring')
        result = evaluate(args.candidate, args.data_dir, args.split)
    if args.output:
        write_json(args.output, result)
    else:
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    if not args.self_test and result['reward'] is None:
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
