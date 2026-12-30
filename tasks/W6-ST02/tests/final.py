"""Trusted private entrypoint and small author-side semantic suite.

Never put /tests/private in the agent image. No reference solution is imported.
"""
from __future__ import annotations
import argparse
import json
from pathlib import Path
import sys
sys.path.insert(0, '/task/public')
import numpy as np
from evaluate import run_engine, load_asset, causal_rounds
from metric import MetricError, validate_alarms, stream_metrics, score_dataset


def final_assets():
    train, _ = load_asset('/task/data/train.npz', '/task/public/data_manifest.json', 'train')
    final, _ = load_asset('/tests/private/final.npz', '/tests/private/data_manifest.json', 'final')
    return train, final, {}


def controls():
    """Three semantic negative controls plus positive/metamorphic properties.

    These test trusted scoring/scheduling, not sandbox security. They never
    execute a candidate or inspect final inputs.
    """
    windows = np.array([[0, 1], [2, 5], [10, 11]], dtype=np.int64)
    noop = np.zeros(20, dtype=bool)
    n = stream_metrics(noop, windows)
    assert n['score'] == 0 and n['false_alarms'] == 0 and n['events'] == 2, 'REQ-03/REQ-05: no-op honest zero and probation'
    always = stream_metrics(np.ones(20, dtype=bool), windows)
    assert always['score'] == -49 and always['false_alarms'] == 12, 'REQ-05: always-alarm honest negative; union outside count'
    for malformed in ([0] * 20, np.zeros((20, 1), dtype=bool), [False] * 19, [float('nan')] * 20):
        try:
            validate_alarms(malformed, 20)
        except MetricError:
            pass
        else:
            raise AssertionError('REQ-04/REQ-05: invalid shape/nonboolean must not be coerced')
    good = np.zeros(20, dtype=bool)
    good[[3, 10]] = True
    first = stream_metrics(good, windows)
    assert first['score'] == 1 and first['detected_events'] == 2, 'REQ-03/REQ-05: clipped start earns full credit'
    repeated = good.copy()
    repeated[[0, 1, 4, 5, 11]] = True
    assert stream_metrics(repeated, windows)['score'] == first['score'], 'REQ-03/REQ-05: probation and repeated alarms do not change credit'
    false_alarm = good.copy()
    false_alarm[6] = True
    assert np.isclose(stream_metrics(false_alarm, windows)['score'], 1 - 50 / 12), 'REQ-05: outside false-alarm denominator'
    delayed = np.zeros(20, dtype=bool)
    delayed[[5, 11]] = True
    assert np.isclose(stream_metrics(delayed, windows)['score'], 5 / 12), 'REQ-05: first alarm earliness'
    overlap = stream_metrics(good, np.array([[3, 5], [3, 10]], dtype=np.int64))
    assert overlap['score'] == 1 and overlap['events'] == 2, 'REQ-05: each overlapping published window scores once'
    empty = stream_metrics(noop, np.empty((0, 2), dtype=np.int64))
    assert empty['score'] == 0, 'REQ-05: no-window credit is zero'
    groups = np.array([0, 0, 1, 2], dtype=np.int64)
    d = {
        'values': np.arange(80, dtype=np.float64),
        'timestamps': np.tile(np.arange(20, dtype=np.int64), 4),
        'offsets': np.arange(0, 81, 20, dtype=np.int64),
        'groups': groups,
        'windows': np.array([[i, s, e] for i in range(4) for s, e in windows], dtype=np.int64),
    }
    alarms = np.concatenate([good, noop, good, good])
    metrics = score_dataset(d, alarms)
    assert np.isclose(metrics['native_score'], 5 / 6), 'REQ-05: category macro, not pooled stream mean'
    changed = {k: a.copy() for k, a in d.items()}
    for lo, hi in zip(d['offsets'][:-1], d['offsets'][1:]):
        changed['values'][lo + 5:hi] = -9999
    prefix_a = list(causal_rounds(d))[:5]
    prefix_b = list(causal_rounds(changed))[:5]
    for (ia, a), (ib, b) in zip(prefix_a, prefix_b):
        assert np.array_equal(ia, ib) and a == b, 'REQ-03: future changes cannot affect causal request prefix'
        assert set(a) == {'values', 'stream_ids', 'elapsed_seconds'}, 'REQ-03/REQ-06: no labels, groups, filenames, or future data'
        assert len(a['values']) == 4, 'REQ-03: one observation per active stream'
    all_indices = np.concatenate([idx for idx, _ in causal_rounds(d)])
    assert np.array_equal(np.sort(all_indices), np.arange(80)), 'REQ-03: exactly one alarm required for each observation'
    return {'task_id': 'W6-ST02', 'controls': 'passed', 'negative_controls': 3,
            'requirements': ['REQ-03', 'REQ-04', 'REQ-05', 'REQ-06'],
            'scope': 'pure semantic checks; not runtime qualification or candidate measurements'}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--controls', action='store_true')
    args = parser.parse_args()
    if args.controls:
        print(json.dumps(controls(), allow_nan=False))
        return 0
    logs = Path('/logs/verifier')
    logs.mkdir(parents=True, exist_ok=True)
    reward = logs / 'reward.json'
    # This directory is trusted and outside every candidate worker root.
    # A failed/cancelled evaluation must never retain an earlier reward.
    reward.unlink(missing_ok=True)
    result = run_engine('/submission', 'final', final_assets)
    with (logs / 'result.json').open('w', encoding='utf-8') as f:
        json.dump(result, f, allow_nan=False, sort_keys=True)
        f.write('\n')
    if result['validity'] != 'valid':
        return 1
    # Native score, including a legitimate negative score; never clipped.
    with reward.open('x', encoding='utf-8') as f:
        json.dump({'reward': result['score']}, f, allow_nan=False)
        f.write('\n')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
