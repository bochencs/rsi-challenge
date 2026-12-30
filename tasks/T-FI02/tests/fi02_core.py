"""Independent FI02 mathematical evaluator; no candidate imports here.

Requirement mapping:
REQ-02: validated records and causal release queue.
REQ-03, REQ-08: zero-mean NLL and fixed-exposure diagnostics.
REQ-04: matrix validation, without repair.
REQ-05: a separate factory.open call for every panel.
REQ-06: transport-owned deadline and candidate error classification.
REQ-07: seven-column, zero-preserving real-control loading.

The factory used by this module is a trust boundary, not a security mechanism
implemented by this module. Final evaluation must not use the dev factory.
"""
from dataclasses import dataclass
from pathlib import Path
import csv
import math
import numpy as np
from scipy.linalg import solve_triangular

ALGORITHM_SEED = 1729
REAL_ASSETS = ['SP', 'DAX', 'FTSE', 'NIKKEI', 'BOVESPA', 'EU', 'EM']
BOOTSTRAP_SEED = 39017
BOOTSTRAP_REPLICATES = 2000


class CandidateError(Exception):
    def __init__(self, category, requirement):
        self.category = category
        self.requirement = requirement
        super().__init__(category)


class InfrastructureError(Exception):
    pass


@dataclass
class Panel:
    name: str
    assets: list
    targets: np.ndarray
    records: list


def covariance(matrix, dimension):
    """REQ-04. Return the permitted symmetrization and its factorization."""
    if not isinstance(matrix, np.ndarray) or matrix.dtype != np.dtype(np.float64):
        raise CandidateError('output_dtype_or_type', 'REQ-04')
    if matrix.shape != (dimension, dimension):
        raise CandidateError('output_shape', 'REQ-04')
    if not np.isfinite(matrix).all():
        raise CandidateError('output_nonfinite', 'REQ-04')
    with np.errstate(over='ignore', invalid='ignore'):
        magnitude = max(1.0, float(np.abs(matrix).max()))
        discrepancy = float(np.abs(matrix - matrix.T).max())
    if not math.isfinite(discrepancy) or discrepancy > magnitude * 1e-10:
        raise CandidateError('output_asymmetry', 'REQ-04')
    # Half each operand first to avoid overflowing an otherwise finite average.
    s = matrix / 2.0 + matrix.T / 2.0
    try:
        eigenvalues = np.linalg.eigvalsh(s)
        if not np.isfinite(eigenvalues).all() or eigenvalues[0] < 1e-8 - 1e-12:
            raise CandidateError('output_eigenvalue', 'REQ-04')
        factor = np.linalg.cholesky(s)
    except np.linalg.LinAlgError as exc:
        raise CandidateError('output_factorization', 'REQ-04') from exc
    with np.errstate(over='ignore', invalid='ignore'):
        condition = float(eigenvalues[-1] / eigenvalues[0])
    if not math.isfinite(condition) or not np.isfinite(factor).all():
        raise CandidateError('nonfinite_numerical_diagnostic', 'REQ-04')
    return s, factor, float(eigenvalues[0]), condition


def nll(factor, target):
    """REQ-03: nats per asset per forecast, predictive mean fixed at zero."""
    with np.errstate(over='ignore', invalid='ignore', divide='ignore'):
        standardized = solve_triangular(factor, target, lower=True, check_finite=False)
        value = (len(target) * math.log(2 * math.pi)
                 + 2 * np.log(np.diag(factor)).sum()
                 + standardized.dot(standardized)) / (2 * len(target))
    if not np.isfinite(value):
        raise CandidateError('nonfinite_score', 'REQ-04')
    return float(value)


def exposure_ratios(s, target):
    """REQ-08: unit exposures and the equal-weight exposure, not positions."""
    d = len(target)
    w = np.full(d, 1.0 / d, dtype=np.float64)
    with np.errstate(over='ignore', divide='ignore', invalid='ignore'):
        individual = np.square(target) / np.diag(s)
        equal = np.square(w.dot(target)) / w.dot(s).dot(w)
        values = np.concatenate((individual, [equal]))
    if not np.isfinite(values).all():
        raise CandidateError('nonfinite_calibration', 'REQ-04')
    return values


def check_batch(records, origin):
    """REQ-02. This also catches an accidentally off-by-one release queue."""
    if any(r['available_at'] > origin or r['event_time'] >= origin for r in records):
        raise InfrastructureError('REQ-02: noncausal observation release')


class Releases:
    def __init__(self, records):
        self.records = records
        self.position = 0

    def at(self, origin):
        start = self.position
        while self.position < len(self.records):
            if self.records[self.position]['available_at'] > origin:
                break
            self.position += 1
        batch = self.records[start:self.position]
        check_batch(batch, origin)
        return batch


def _canonical_records(assets, targets, asset, event, available, value):
    """Validate trusted staged bytes, not candidate-generated evidence."""
    columns = [np.asarray(c) for c in (asset, event, available, value)]
    if any(c.ndim != 1 for c in columns) or len({len(c) for c in columns}) != 1:
        raise InfrastructureError('REQ-02: malformed staged record columns')
    asset, event, available, value = columns
    if any(not np.issubdtype(c.dtype, np.integer) for c in (asset, event, available)):
        raise InfrastructureError('REQ-02: noninteger staged observation clock')
    total, d = targets.shape
    if (np.any(asset < 0) or np.any(asset >= d) or np.any(event < 1)
            or np.any(event > total) or np.any(available - event < 1)
            or np.any(available - event > 3) or not np.isfinite(value).all()):
        raise InfrastructureError('REQ-02: invalid staged observation')
    order = np.lexsort((asset, event, available))
    if not np.array_equal(order, np.arange(len(asset))):
        raise InfrastructureError('REQ-02: staged observations not ordered')
    keys = (event - 1) * d + asset
    if len(np.unique(keys)) != len(keys):
        raise InfrastructureError('REQ-02: duplicate staged observation')
    if not np.array_equal(value, targets[event - 1, asset]):
        raise InfrastructureError('REQ-02: staged observation/target mismatch')
    return [dict(asset_id=assets[int(a)], event_time=int(t), available_at=int(v), value=float(x))
            for a, t, v, x in zip(asset, event, available, value)]


def load_synthetic(path, count, prefix):
    try:
        with np.load(path, allow_pickle=False) as z:
            targets = z['targets'].copy()
            assets = z['asset_ids'].tolist()
            origins = z['origins'].copy()
            panel_index = z['rec_panel'].copy()
            columns = {k: z[k].copy() for k in ['rec_asset', 'rec_event', 'rec_available', 'rec_value']}
        if (targets.shape != (count, 1200, 48) or targets.dtype != np.float64
                or not np.isfinite(targets).all()
                or assets != [f'A{i:02d}' for i in range(48)]
                or not np.array_equal(origins, np.arange(1, 1201))):
            raise InfrastructureError('REQ-02: noncanonical synthetic archive')
        if (panel_index.ndim != 1 or not np.issubdtype(panel_index.dtype, np.integer)
                or np.any(panel_index < 0) or np.any(panel_index >= count)
                or any(v.ndim != 1 or len(v) != len(panel_index) for v in columns.values())):
            raise InfrastructureError('REQ-02: noncanonical panel indices')
        panels = []
        for p in range(count):
            mask = panel_index == p
            records = _canonical_records(assets, targets[p], *[
                columns[k][mask] for k in ['rec_asset', 'rec_event', 'rec_available', 'rec_value']])
            panels.append(Panel(f'{prefix}_{p + 1}', assets[:], targets[p], records))
        return panels
    except InfrastructureError:
        raise
    except Exception as exc:
        raise InfrastructureError('REQ-02: cannot load canonical synthetic data') from exc


def real_panel(targets, dates, expected_rows, name):
    if (not isinstance(targets, np.ndarray) or targets.dtype != np.float64
            or targets.shape != (expected_rows, 7) or not np.isfinite(targets).all()
            or len(dates) != expected_rows or dates[0] != '2009-01-05'
            or any(dates[i] >= dates[i + 1] for i in range(expected_rows - 1))):
        raise InfrastructureError('REQ-07: noncanonical real control')
    records = [dict(asset_id=a, event_time=t, available_at=t + 1, value=float(targets[t - 1, j]))
               for t in range(1, expected_rows + 1) for j, a in enumerate(REAL_ASSETS)]
    return Panel(name, REAL_ASSETS[:], targets, records)


def load_public_real(path):
    try:
        with Path(path).open(newline='') as f:
            reader = csv.DictReader(f)
            if reader.fieldnames != ['event_time', 'date'] + REAL_ASSETS:
                raise InfrastructureError('REQ-07: unexpected public real-control columns')
            rows = list(reader)
        if any(int(row['event_time']) != i for i, row in enumerate(rows, 1)):
            raise InfrastructureError('REQ-07: unexpected real-control row clock')
        targets = np.array([[float(r[a]) for a in REAL_ASSETS] for r in rows], dtype=np.float64)
        return real_panel(targets, [r['date'] for r in rows], 400, 'uci_public_control')
    except InfrastructureError:
        raise
    except Exception as exc:
        raise InfrastructureError('REQ-07: cannot load public real control') from exc


def load_final_real(path):
    try:
        with np.load(path, allow_pickle=False) as z:
            targets = z['uci_targets'].copy()
            dates = z['uci_dates'].tolist()
        if len(dates) != 536 or dates[-1] != '2011-02-22':
            raise InfrastructureError('REQ-07: incomplete final real control')
        return real_panel(targets, dates, 536, 'uci_final_control')
    except InfrastructureError:
        raise
    except Exception as exc:
        raise InfrastructureError('REQ-07: cannot load final real control') from exc


def loss_summary(candidate, baseline):
    c, b = float(np.mean(candidate)), float(np.mean(baseline))
    if not all(math.isfinite(v) for v in (c, b, b - c)):
        raise CandidateError('nonfinite_score_aggregation', 'REQ-04')
    return dict(candidate_nll=c, baseline_nll=b, improvement=b - c)


def run_panel(factory, panel, first, last):
    """Only assets, public algorithm seed, releases, and origins reach a worker."""
    dimension = len(panel.assets)
    releases = Releases(panel.records)
    baseline_variances = np.ones(dimension, dtype=np.float64)
    asset_index = {a: j for j, a in enumerate(panel.assets)}
    losses, baseline_losses, calibration = [], [], []
    minimum, maximum = math.inf, 0.0
    start = factory.elapsed
    # REQ-05: open creates a new model and must isolate all panel state.
    worker = factory.open(panel.assets[:], ALGORITHM_SEED)
    try:
        for origin in range(1, last + 1):
            batch = releases.at(origin)
            output = worker.step(origin, batch)
            s, factor, eigenvalue, condition = covariance(output, dimension)
            minimum, maximum = min(minimum, eigenvalue), max(maximum, condition)
            # Independently implement the public baseline recurrence. No starter import.
            for record in batch:
                j = asset_index[record['asset_id']]
                x = record['value']
                baseline_variances[j] = max(1e-6, .97 * baseline_variances[j] + .03 * x * x)
            if origin >= first:
                target = panel.targets[origin - 1]
                baseline_factor = np.diag(np.sqrt(baseline_variances))
                losses.append(nll(factor, target))
                baseline_losses.append(nll(baseline_factor, target))
                calibration.append(exposure_ratios(s, target))
    finally:
        worker.close()
    ratios = np.mean(calibration, axis=0)
    middle = len(losses) // 2
    if not np.isfinite(ratios).all():
        raise CandidateError('nonfinite_calibration_aggregation', 'REQ-04')
    result = dict(
        name=panel.name, scored_origins=[first, last], forecast_count=last,
        **loss_summary(losses, baseline_losses),
        first_half=loss_summary(losses[:middle], baseline_losses[:middle]),
        second_half=loss_summary(losses[middle:], baseline_losses[middle:]),
        calibration_exposures=panel.assets + ['equal_weight'],
        calibration_mean_ratios=ratios.tolist(),
        calibration_mean_absolute_deviation=float(np.mean(np.abs(ratios - 1))),
        minimum_eigenvalue_all_origins=minimum,
        maximum_condition_number_all_origins=maximum,
        candidate_execution_seconds=factory.elapsed - start)
    return result


def evaluate(factory, synthetic, real, suite):
    if suite == 'smoke':
        synthetic_results = [run_panel(factory, synthetic[0], 1, 40)]
        real_result = run_panel(factory, real, 1, 40)
    elif suite in ('dev', 'final'):
        synthetic_results = [run_panel(factory, p, 601, 1200) for p in synthetic]
        first, last = (301, 400) if suite == 'dev' else (401, 536)
        real_result = run_panel(factory, real, first, last)
    else:
        raise InfrastructureError('unknown evaluator suite')
    improvements = np.array([r['improvement'] for r in synthetic_results])
    rng = np.random.Generator(np.random.PCG64(BOOTSTRAP_SEED))
    draws = rng.integers(len(improvements), size=(BOOTSTRAP_REPLICATES, len(improvements)))
    interval = np.quantile(improvements[draws].mean(axis=1), [.025, .975])
    result = dict(
        valid=True, failure_category=None, suite=suite,
        metric_name='Baseline-relative held-out Gaussian covariance log-score',
        direction='higher', unit='nats per asset per forecast',
        aggregation='equal mean of synthetic panel mean losses',
        synthetic_candidate_nll=float(np.mean([r['candidate_nll'] for r in synthetic_results])),
        synthetic_baseline_nll=float(np.mean([r['baseline_nll'] for r in synthetic_results])),
        synthetic_improvement=float(improvements.mean()),
        synthetic_panels=synthetic_results,
        real_control=dict(label='small public-source control; excluded from primary score', **real_result),
        bootstrap=dict(unit='independent synthetic panel mean', replicates=BOOTSTRAP_REPLICATES,
                       rng='PCG64', seed=BOOTSTRAP_SEED, percentile_95_interval=interval.tolist(),
                       significance_gate=False),
        candidate_execution_seconds_including_initialization=factory.elapsed,
        algorithm_seed=ALGORITHM_SEED,
        requirement_ids=['REQ-02', 'REQ-03', 'REQ-04', 'REQ-05', 'REQ-06', 'REQ-07', 'REQ-08'])
    if not all(math.isfinite(result[k]) for k in
               ['synthetic_candidate_nll', 'synthetic_baseline_nll', 'synthetic_improvement']):
        raise CandidateError('nonfinite_primary_aggregation', 'REQ-04')
    return result
