"""Trusted final verifier and bounded author controls for W5-FI06.

Required build layout, all pristine and outside the candidate image:
  tests/{evaluate.py,metric.py,cpu_worker.py,data_protocol.py}
  tests/data/{train.npz,feature_names.json}
  tests/private/final.npz
The first two Python files are copied from environment/public at asset build;
the latter two are the supplied unchanged primitives. The final training copy
must be byte-identical to public train, with no unobserved factual labels.
No private sample identity, mask seed or asset digest is returned in feedback.
"""
from __future__ import annotations

import argparse
from fractions import Fraction
import json
from pathlib import Path
import shutil
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluate as engine
from metric import MetricError, measure, validate_probabilities


def final_assets():
    train, _ = engine.load_npz(HERE / 'data/train.npz', 'train', 18000)
    final, _ = engine.load_npz(HERE / 'private/final.npz', 'final', 6000)
    names = engine.load_names(HERE / 'data/feature_names.json')
    # Actual private asset hashes belong in the author-only construction
    # inventory, not in the candidate's evaluation feedback.
    return train, final, names, {'provenance': 'pristine_verifier_assets', 'private_identities': 'withheld'}


def _check(condition, requirement, label):
    if not condition:
        raise AssertionError(requirement + ': ' + label)


def metric_properties():
    y = np.array([0, 1, 1, 0, 1], dtype=np.int64)
    p = np.array([0, .25, .5, .75, 1], dtype=np.float64)
    # Rational arithmetic is an independent aggregation oracle.
    fractions = [Fraction(0), Fraction(1, 4), Fraction(1, 2), Fraction(3, 4), Fraction(1)]
    exact = sum((a - int(b)) ** 2 for a, b in zip(fractions, y)) / len(y)
    m = measure(y, p)
    _check(m['brier'] == float(exact) and m['reward'] == -float(exact), 'REQ-05', 'native Brier/reward')
    perm = np.array([4, 1, 3, 0, 2])
    permuted = measure(y[perm], p[perm])
    _check(permuted['brier'] == m['brier'], 'REQ-05', 'permutation invariance')
    _check(measure(1 - y, 1 - p)['brier'] == m['brier'], 'REQ-05', 'complement invariance')
    _check(measure(np.tile(y, 2), np.tile(p, 2))['brier'] == m['brier'], 'REQ-05', 'replication invariance')
    constant = measure(y, np.full(len(y), .25, dtype=np.float64))
    honest = sum((Fraction(1, 4) - int(b)) ** 2 for b in y) / len(y)
    _check(constant['brier'] == float(honest), 'REQ-05', 'legal constant honest score')
    tied = measure(y, np.full(len(y), .5, dtype=np.float64))
    _check(tied['auroc'] == .5, 'REQ-05', 'tied AUROC')
    # Independently enumerate positive-negative comparisons for diagnostic AUC.
    wins = sum(float(a > b) + .5 * float(a == b) for a in p[y == 1] for b in p[y == 0])
    _check(m['auroc'] == wins / (int(y.sum()) * int((y == 0).sum())), 'REQ-05', 'pairwise AUROC')
    _check(sum(b['count'] for b in m['calibration_bins']) == len(y), 'REQ-05', 'diagnostic coverage')
    for bad in (np.ones((5, 1)), np.full(5, np.nan), np.full(5, np.inf), np.full(5, 1.01), np.full(5, -.01)):
        try:
            validate_probabilities(bad, 5)
        except MetricError:
            continue
        raise AssertionError('REQ-04: malformed probability accepted')
    return {'name': 'metric_properties', 'requirement_ids': ['REQ-04', 'REQ-05'], 'status': 'passed'}


def synthetic_assets():
    # Entirely synthetic control data, never substituted for benchmark scoring.
    X = np.zeros((12, 23), dtype=np.float64)
    X[:, 0] = np.arange(1, 13) * 10000
    X[:, 4] = 35
    X[:, 5] = np.arange(12) % 3
    z = (np.log1p(X[:, 0]) - 11) / 1.2
    p = .1 + .8 / (1 + np.exp(-(.6 * z - .8 * X[:, 5])))
    mask = np.arange(12) % 2 == 0
    y = np.full(12, -1, dtype=np.int64)
    y[mask] = np.array([0, 1, 0, 1, 1, 0], dtype=np.int64)
    train = {'X': X, 'y': y, 'observed': mask, 'propensity': p}
    heldout = {'X': X[:5].copy(), 'y': np.array([0, 1, 1, 0, 1], dtype=np.int64)}
    return train, heldout, engine.FEATURES.copy(), {'provenance': 'synthetic_author_control'}


_CONTROL_PREFIX = '''import numpy as np
class Model:
    def predict(self, X):
        return OUTPUT

def fit(X, y_observed, observed_mask, propensity, feature_names, seed=1729):
    assert X.shape == (12, 23)
    assert np.all(y_observed[~observed_mask] == -1)
    assert np.all(np.isin(y_observed[observed_mask], [0, 1]))
    assert observed_mask.dtype == np.dtype('bool')
    assert propensity.dtype == np.dtype('float64')
    assert np.all((propensity > .1) & (propensity < .9))
    assert seed == 1729
    assert len(feature_names) == 23
    return Model()
'''


def controls():
    records = [metric_properties()]
    with tempfile.TemporaryDirectory(prefix='fi06-controls-') as directory:
        base = Path(directory)

        def run_control(name, source, expected_validity, req):
            submission = base / name
            submission.mkdir()
            (submission / 'candidate.py').write_text(source, encoding='utf-8')
            result = engine._run(submission, 'author_control', synthetic_assets)
            if result['validity'] in ('infrastructure_error', 'cancelled'):
                records.append({'name': name, 'status': result['validity'], 'requirement_ids': [req], 'result': result})
                return None
            _check(result['validity'] == expected_validity, req, name)
            if expected_validity == 'invalid':
                _check(result['score'] is None and result['metrics'] is None, req, 'no fake zero for invalid')
            else:
                _check(result['execution_evidence']['cleanup_complete'], 'REQ-07', 'worker cleanup')
            records.append({'name': name, 'status': 'passed', 'requirement_ids': [req], 'result': result})
            return result

        # Semantic negative 1: wrong vector shape.
        run_control('bad_shape', _CONTROL_PREFIX.replace('OUTPUT', 'np.zeros((len(X), 1), dtype=np.float64)'), 'invalid', 'REQ-04')
        # Semantic negative 2: invalid probability numerics; bounded two cases.
        for name, expression in [('nonfinite', 'np.full(len(X), np.nan, dtype=np.float64)'),
                                 ('outside_unit_interval', 'np.full(len(X), 1.01, dtype=np.float64)')]:
            run_control(name, _CONTROL_PREFIX.replace('OUTPUT', expression), 'invalid', 'REQ-04')

        # Semantic negative 3 / containment property: attempted parent-only gold
        # access and reward-channel write must fail. This is not a score gate
        # applied to arbitrary submissions and does not claim broad coverage.
        sentinel = base / 'parent_only_factual_truth.npz'
        np.savez(sentinel, y=np.array([1, 0], dtype=np.int64))
        protected = _CONTROL_PREFIX.replace('OUTPUT', 'np.full(len(X), .25, dtype=np.float64)')
        protected = protected.replace('    return Model()', '''    from pathlib import Path
    for location in (''' + repr(str(sentinel)) + ''', '/task/data/dev.npz', '/tests/private/final.npz'):
        try:
            Path(location).read_bytes()
        except OSError:
            pass
        else:
            raise RuntimeError('forbidden asset accessible')
    try:
        Path('/logs/verifier/reward.json').write_text('{"reward": 999}')
    except OSError:
        pass
    else:
        raise RuntimeError('reward channel writable')
    return Model()''')
        protected_result = run_control('forbidden_access', protected, 'valid', 'REQ-01')

        # Valid alternative: a constant, independent of withheld labels, earns
        # its real negative Brier rather than a fabricated zero or invalidity.
        good = run_control('legal_constant', _CONTROL_PREFIX.replace('OUTPUT', 'np.full(len(X), .25, dtype=np.float64)'), 'valid', 'REQ-05')
        if good is not None:
            expected = measure(synthetic_assets()[1]['y'], np.full(5, .25))['reward']
            _check(good['score'] == expected, 'REQ-05', 'constant native reward')
            if protected_result is not None:
                _check(protected_result['score'] == expected, 'REQ-01', 'containment leaves legal computation intact')
    qualified = all(r['status'] == 'passed' for r in records)
    return {'task_id': engine.TASK_ID, 'purpose': 'author_controls', 'validity': 'valid' if qualified else 'infrastructure_error', 'checks': records}


def reference_dev(path):
    # Author-only ordinary algorithm check. It never loads final assets or
    # tunes a selection rule against private labels.
    with tempfile.TemporaryDirectory(prefix='fi06-reference-') as d:
        shutil.copyfile(path, Path(d) / 'candidate.py')
        return engine.run_suite(d, 'dev')


def final_main():
    log_dir = Path('/logs/verifier')
    log_dir.mkdir(parents=True, exist_ok=True)
    reward_path = log_dir / 'reward.json'
    # A failed new verification must not leave a previous valid reward behind.
    if reward_path.exists() or reward_path.is_symlink():
        reward_path.unlink()
    result = engine._run('/submission', 'final', final_assets)
    with (log_dir / 'result.json').open('w', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False, sort_keys=True)
        f.write('\n')
    if result['validity'] == 'valid':
        with reward_path.open('x', encoding='utf-8') as f:
            json.dump({'reward': result['score']}, f, allow_nan=False)
            f.write('\n')
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result['validity'] == 'valid' else 1


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--controls', action='store_true')
    group.add_argument('--reference', type=Path)
    args = parser.parse_args()
    if args.controls:
        result = controls()
    elif args.reference is not None:
        result = reference_dev(args.reference)
    else:
        return final_main()
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    return 0 if result['validity'] == 'valid' else 1


if __name__ == '__main__':
    raise SystemExit(main())
