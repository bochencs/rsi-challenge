"""Trusted final entrypoint and bounded author-side semantic controls.

The caller must install pristine build-time evaluate.py, metric.py,
cpu_worker.py and data_protocol.py in tests/pristine, outside the agent image.
Nothing is copied from /task or /submission at verification time. REQ-01/06/07.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / 'pristine'))
import numpy as np
import evaluate as engine
from metric import DayAccounting, MetricError, aggregate, validate_actions


def final_assets():
    names = json.loads((ROOT / 'pristine/feature_names.json').read_text())
    train = engine.load_npz(ROOT / 'private/train.npz', 'train')
    dev = engine.load_npz(ROOT / 'private/dev.npz', 'dev')
    final = engine.load_npz(ROOT / 'private/final.npz', 'final')
    return engine.join([train, dev]), final, names


def require(condition, requirements):
    if not condition:
        raise AssertionError(requirements)


def fixture():
    bars = np.ones((2, 24, 6), dtype=np.float64)
    bars[:, :, :4] = 100
    bars[:, :, 4] = 1000
    bars[0, :, 5] = 0
    bars[1, :, 5] = 1
    return bars, bars.copy(), np.array([0, 1], dtype=np.int64), np.zeros(2)


def controls():
    checks = []
    # Negative control 1: malformed or nonfinite actions cannot be repaired,
    # clipped, broadcast, or treated as valid low-quality execution.
    for bad in ([0.5], [[0.5], [0.5]], [float('nan'), 0], [float('inf'), 0], [-1e-12, 0], [1.000000000001, 0]):
        try:
            validate_actions(bad, 2)
        except MetricError:
            pass
        else:
            require(False, 'REQ-03/REQ-05: malformed action accepted')
    checks.append({'name': 'malformed_actions', 'requirements': ['REQ-03', 'REQ-05']})

    # Negative control 2: zero action is valid but pays the real forced cost.
    # The analytic answer here is derived from the synthetic constant path,
    # not supplied oracle output. Also distinguish macro from pooled means.
    accounting = DayAccounting(*fixture())
    for _ in range(24):
        accounting.apply([0, 0])
    rows = accounting.finish()
    expected = 10000 * (1.005 * 1.001 - 1)
    for row in rows:
        require(math.isclose(row['cost_bps'], expected, abs_tol=1e-8), 'REQ-04/REQ-05: forced cost')
        require(row['forced_fraction'] == 1, 'REQ-04/REQ-05: forced inventory')
    # This reducer is only a test fixture, not a selected real-data convention.
    result = aggregate(rows, lambda pairs: 0.0)
    require(math.isclose(result['reward'], -expected, abs_tol=1e-8), 'REQ-05: no-op reward')
    toy = [dict(asset=a, cost_bps=c, forced_fraction=0, participation_pairs=[], maxpositionerror=0) for a, c in [(0, 10), (0, 30), (1, 100)]]
    require(aggregate(toy, lambda pairs: 0)['reward'] == -60, 'REQ-05: asset macro aggregation')
    checks.append({'name': 'honest_noop_and_exact_macro', 'requirements': ['REQ-04', 'REQ-05']})

    # Negative control 3: current close/volume and future bars must not leak
    # into the state presented before the current-hour action.
    base = fixture()
    altered = [x.copy() for x in base]
    altered[0][:, 8:, 1] = 140
    altered[0][:, 8:, 2] = 60
    altered[0][:, 8:, 3] = 120
    altered[0][:, 8:, 4] = 2000
    a, b = DayAccounting(*base), DayAccounting(*altered)
    for h in range(9):
        require(np.array_equal(a.state(), b.state()), 'REQ-02/REQ-03: future or current realized-bar leak')
        if h < 8:
            a.apply([.1, .2])
            b.apply([.1, .2])
    checks.append({'name': 'causal_state_prefix', 'requirements': ['REQ-02', 'REQ-03']})

    # Valid alternative/property: unit rescaling preserves all states and
    # dimensionless costs, inventory errors, forced fractions, and caps.
    base = fixture()
    scaled = [x.copy() for x in base]
    for x in scaled[:2]:
        x[:, :, :4] *= 7
        x[:, :, 4] *= 11
    a, b = DayAccounting(*base), DayAccounting(*scaled)
    for h in range(24):
        require(np.allclose(a.state(), b.state(), rtol=1e-12, atol=1e-12), 'REQ-03/REQ-04: unit-invariant state')
        action = [1 / (24 - h), .2]
        a.apply(action)
        b.apply(action)
    ar, br = a.finish(), b.finish()
    for x, y in zip(ar, br):
        for key in ('cost_bps', 'forced_fraction', 'maxpositionerror'):
            require(math.isclose(x[key], y[key], rel_tol=1e-10, abs_tol=1e-8), 'REQ-04/REQ-05: unit-invariant accounting')
    checks.append({'name': 'valid_unit_rescaling_property', 'requirements': ['REQ-03', 'REQ-04', 'REQ-05']})
    return dict(task_id='W5-FI04', kind='author_semantic_controls', checks=checks,
                scope='pure accounting only; does not qualify the runtime boundary')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    if args.controls:
        print(json.dumps(controls(), allow_nan=False, sort_keys=True))
        return 0
    logs = Path('/logs/verifier')
    logs.mkdir(parents=True, exist_ok=True)
    reward_path = logs / 'reward.json'
    # Never leave a stale numeric reward following invalid/infra evaluation.
    reward_path.unlink(missing_ok=True)
    try:
        result = engine._run('/submission', 'final', final_assets)
    except (KeyboardInterrupt, SystemExit):
        result = engine.new_result('final')
        result.update(validity='cancelled', failure_category='cancelled', requirement_ids=['REQ-07'])
    except BaseException:
        result = engine.new_result('final')
        result.update(failure_category='verifier_infrastructure', requirement_ids=['REQ-07'])
    with (logs / 'result.json').open('w', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False, sort_keys=True)
        f.write('\n')
    if result['validity'] == 'valid' and isinstance(result['score'], (int, float)) and math.isfinite(result['score']):
        temporary = logs / 'reward.pending'
        with temporary.open('w', encoding='utf-8') as f:
            json.dump({'reward': result['score']}, f, allow_nan=False)
            f.write('\n')
        temporary.replace(reward_path)
        return 0
    return 1


if __name__ == '__main__':
    raise SystemExit(main())
