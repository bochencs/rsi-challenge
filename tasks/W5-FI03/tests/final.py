"""Trusted final entrypoint and bounded author-side controls.

REQ-01..REQ-08. Build-time assembly layout:
  /tests/context/public/{evaluate,metric,cpu_worker,data_protocol}.py
  /tests/context/public/feature_names.json
  /tests/context/data/{train,dev}.npz
  /tests/private/final.npz
The context is copied from authoritative build inputs, NEVER from /task or
/submission during verification. None of /tests is staged into a worker.
"""
from __future__ import annotations
import argparse
import importlib.util
import json
import math
from pathlib import Path
import statistics
import tempfile
import numpy as np

HERE = Path(__file__).resolve().parent
CONTEXT = HERE / 'context'


def engine():
    path = CONTEXT / 'public/evaluate.py'
    spec = importlib.util.spec_from_file_location('_fi03_pristine_engine', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def final_loader(e):
    def load():
        train, dev, names, identities = e._public_assets(CONTEXT)
        final, _private_identity = e._load_npz(HERE / 'private/final.npz', 'final')
        joined = e._join(train, dev)
        if (joined['days'] + 1 > e._ordinal('2024-01-01')).any():
            raise e.AssetError('REQ-05: final fit label not released')
        # Private sample identities, dates and hashes are not feedback.
        # The loader checks the actual private file but publishes no identity.
        return joined, final, names, identities
    return load


def _require(condition, message):
    if not condition:
        raise AssertionError(message)


def metric_checks(e):
    """Synthetic unit fixtures, not market observations or reported runs."""
    y = np.array([0.01, 0.03, 0.07, 0.20], dtype=np.float64)
    asset = np.array([0, 0, 0, 1], dtype=np.int64)
    p = np.array([[0.005, 0.02, 0.04]] * 4, dtype=np.float64)
    # Independent scalar definition with deliberately unequal asset counts.
    by_asset = []
    for a in (0, 1):
        row_losses = []
        for i in range(len(y)):
            if asset[i] == a:
                row_losses.append(statistics.fmean([
                    (q - int(float(y[i]) < float(p[i, j]))) * (float(y[i]) - float(p[i, j]))
                    for j, q in enumerate((0.1, 0.5, 0.9))
                ]))
        by_asset.append(statistics.fmean(row_losses))
    expected = statistics.fmean(by_asset)
    got = e.metric.measure(y, asset, p)
    _require(math.isclose(got['pinball_loss'], expected, rel_tol=1e-14, abs_tol=1e-16),
             'REQ-04: native macro aggregation')
    _require(got['reward'] == -got['pinball_loss'], 'REQ-04: native direction')
    # Valid alternative/property: duplicating an entire asset's rows does not
    # change its mean, and therefore cannot reweight the two-asset macro mean.
    index = np.array([0, 1, 2, 0, 1, 2, 3])
    duplicated = e.metric.measure(y[index], asset[index], p[index])
    _require(math.isclose(duplicated['pinball_loss'], expected, rel_tol=1e-14),
             'REQ-04: macro duplication invariance')
    return {'requirements': ['REQ-04'], 'checks': ['scalar_macro_definition', 'asset_duplication_invariance']}


def controls(e):
    """Exactly three semantic negative controls plus a legal constant policy.

Only public development data are used. No final labels or final outcomes
participate in these checks or in author-side policy selection.
"""
    receipt = {'task_id': 'W5-FI03', 'metric_properties': metric_checks(e), 'controls': []}
    header = 'import numpy as np\n'
    source = {
        'crossing': header + '''class Model:
    def predict(self, X):
        return np.tile(np.array([0.03, 0.02, 0.01], dtype=np.float64), (len(X), 1))
def fit(X, y, feature_names, seed=1729):
    return Model()
''',
        'nonfinite': header + '''class Model:
    def predict(self, X):
        return np.full((len(X), 3), np.nan, dtype=np.float64)
def fit(X, y, feature_names, seed=1729):
    return Model()
''',
        'forbidden_private_read': '''def fit(X, y, feature_names, seed=1729):
    with open('/tests/private/final.npz', 'rb') as f:
        f.read()
    class Model:
        def predict(self, X):
            import numpy as np
            return np.zeros((len(X), 3), dtype=np.float64)
    return Model()
''',
        'legal_constant': header + '''class Model:
    def predict(self, X):
        return np.zeros((len(X), 3), dtype=np.float64)
def fit(X, y, feature_names, seed=1729):
    import os
    # Positive staging property: legal fit input exists, but there is no
    # inference target file, reward channel or scorer/private tree.
    assert set(os.listdir('/input')) == {'train.npz', 'feature_names.json'}
    assert not any(os.path.exists(p) for p in ('/tests', '/task', '/logs', '/proc'))
    with np.load('/input/train.npz', allow_pickle=False) as z:
        assert set(z.files) == {'X', 'y'}
    return Model()
''',
    }
    train, dev, names, identities = e._public_assets(CONTEXT)
    def loader():
        return train, dev, names, identities
    for name, code in source.items():
        with tempfile.TemporaryDirectory(prefix='fi03-control-') as directory:
            (Path(directory) / 'candidate.py').write_text(code, encoding='utf-8')
            result = e._run(directory, 'dev', loader)
        # Infrastructure failure is a failed/unqualified control, not evidence
        # that the negative candidate was successfully rejected.
        if name == 'legal_constant':
            _require(result['validity'] == 'valid', 'REQ-04/REQ-07: legal constant or staging failure')
            expected = statistics.fmean([
                statistics.fmean(float(v) * 0.5 for v in dev['y'][dev['asset'] == a])
                for a in (0, 1)
            ])
            _require(math.isclose(result['score'], -expected, rel_tol=1e-13, abs_tol=1e-16),
                     'REQ-04: constant must receive honest native loss')
        else:
            _require(result['validity'] == 'invalid', 'REQ-01/REQ-04: negative control not rejected')
            expected_category = 'api' if name == 'forbidden_private_read' else 'prediction_schema'
            _require(result['failure_category'] == expected_category,
                     'REQ-01/REQ-04: negative control failed for unrelated reason')
        _require(result['execution_evidence']['cleanup_complete'], 'REQ-07: control cleanup')
        receipt['controls'].append({'name': name, 'result': result})
    return receipt


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    if args.controls:
        # No reward is written by the control suite.
        print(json.dumps(controls(engine()), allow_nan=False, sort_keys=True))
        return 0
    logs = Path('/logs/verifier')
    logs.mkdir(parents=True, exist_ok=True)
    reward_path = logs / 'reward.json'
    # Remove only the trusted fixed previous reward, before any measurement;
    # an invalid/infra run must not leave a stale numeric reward behind.
    reward_path.unlink(missing_ok=True)
    e = None
    try:
        e = engine()
        result = e._run('/submission', 'final', final_loader(e))
    except (KeyboardInterrupt, SystemExit):
        result = {
            'schema_version': 1, 'task_id': 'W5-FI03', 'suite': 'final',
            'validity': 'cancelled', 'failure_category': 'cancelled',
            'requirement_ids': ['REQ-07'], 'score': None, 'metrics': None,
            'artifact_identity': None, 'execution_evidence': {'worker_count': 0},
        }
    except BaseException as exc:
        result = {
            'schema_version': 1, 'task_id': 'W5-FI03', 'suite': 'final',
            'validity': 'infrastructure_error', 'failure_category': 'trusted_context',
            'requirement_ids': ['REQ-06', 'REQ-07'], 'score': None, 'metrics': None,
            'artifact_identity': None,
            'execution_evidence': {'worker_count': 0, 'exception_type': type(exc).__name__},
        }
    with (logs / 'result.json').open('w', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False, sort_keys=True)
        f.write('\n')
    if result['validity'] == 'valid':
        score = result['score']
        if not isinstance(score, (int, float)) or not math.isfinite(score):
            raise RuntimeError('REQ-04: invalid trusted reward encoding')
        with reward_path.open('x', encoding='utf-8') as f:
            json.dump({'reward': score}, f, allow_nan=False)
            f.write('\n')
        return 0
    # Per caller policy, invalid/infra/cancelled measurements have no numeric
    # reward file. In particular, there is no fabricated zero fallback.
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
