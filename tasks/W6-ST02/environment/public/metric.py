"""Independent W6-ST02 metrics. This is not the official NAB scoring rule.
All scoring assertions implement REQ-03/REQ-05; asset assertions implement
REQ-02/REQ-03/REQ-06. No submitted code is imported here.
"""
from __future__ import annotations
import numpy as np


class MetricError(ValueError):
    pass


class AssetError(ValueError):
    pass


def validate_alarms(value, n):
    try:
        a = np.asarray(value)
    except (ValueError, TypeError) as exc:
        raise MetricError('REQ-04/REQ-05: alarm array') from exc
    if a.shape != (n,) or a.dtype != np.dtype('bool'):
        raise MetricError('REQ-04/REQ-05: expected one boolean per observation')
    return a.copy()


def validate_data(d, role=None):
    keys = {'values', 'timestamps', 'offsets', 'windows', 'groups'}
    if set(d) != keys:
        raise AssetError('REQ-06: NPZ members')
    v, t, o, w, g = (d[k] for k in ('values', 'timestamps', 'offsets', 'windows', 'groups'))
    if v.dtype != np.dtype('float64') or v.ndim != 1 or not np.isfinite(v).all():
        raise AssetError('REQ-03/REQ-06: finite float64 observations')
    if any(a.dtype != np.dtype('int64') for a in (t, o, w, g)):
        raise AssetError('REQ-04/REQ-06: int64 metadata')
    if t.shape != v.shape or o.ndim != 1 or len(o) < 2:
        raise AssetError('REQ-06: flat arrays and offsets')
    if o[0] != 0 or o[-1] != len(v) or np.any(np.diff(o) <= 0):
        raise AssetError('REQ-03/REQ-06: stream boundaries')
    n = len(o) - 1
    if g.shape != (n,) or not np.isin(g, [0, 1, 2]).all():
        raise AssetError('REQ-06: source categories')
    if w.ndim != 2 or w.shape[1] != 3:
        raise AssetError('REQ-04/REQ-06: window triples')
    for i in range(n):
        times = t[o[i]:o[i + 1]]
        if times[0] != 0 or np.any(np.diff(times) < 0):
            raise AssetError('REQ-03: nondecreasing relative elapsed seconds; stable row order')
    for stream, start, end in w:
        if stream < 0 or stream >= n or start < 0 or end < start or end >= o[stream + 1] - o[stream]:
            raise AssetError('REQ-03/REQ-04: inclusive stream-local windows')
    if role is not None:
        expected = {'train': [10, 3, 4], 'dev': [3, 1, 1], 'final': [4, 2, 2]}[role]
        if np.bincount(g, minlength=3).tolist() != expected:
            raise AssetError('REQ-02: frozen split counts')
    return d


def stream_metrics(alarms, windows):
    """Windows are inclusive local indices; overlapping windows score individually.

    Diagnostics are additive sufficient statistics. Delay is the sum of
    (first_alarm-start)/(end-start+1) over detected, scored windows only.
    """
    a = validate_alarms(alarms, len(alarms))
    n = len(a)
    probation = 15 * n // 100
    covered = np.zeros(n, dtype=bool)
    credit = 0.0
    delay = 0.0
    detected = 0
    events = 0
    for start, end in windows:
        start, end = int(start), int(end)
        if start < 0 or end < start or end >= n:
            raise AssetError('REQ-03: window bounds')
        if end < probation:
            continue
        start = max(start, probation)
        events += 1
        covered[start:end + 1] = True
        positions = np.flatnonzero(a[start:end + 1])
        if positions.size:
            fraction = int(positions[0]) / (end - start + 1)
            detected += 1
            delay += fraction
            credit += 1.0 - fraction
    outside = ~covered
    outside[:probation] = False
    outside_points = int(outside.sum())
    false_alarms = int(np.count_nonzero(a & outside))
    detection_credit = credit / events if events else 0.0
    penalty = 50.0 * false_alarms / max(1, outside_points)
    return {
        'score': detection_credit - penalty,
        'detection_credit': detection_credit,
        'false_alarm_penalty': penalty,
        'events': events,
        'detected_events': detected,
        'normalised_delay_sum_detected': delay,
        'false_alarms': false_alarms,
        'outside_points': outside_points,
        'scored_points': n - probation,
        'probation_points': probation,
        'points': n,
        'post_probation_alarms': int(a[probation:].sum()),
    }


def score_dataset(d, alarms):
    validate_data(d)
    a = validate_alarms(alarms, len(d['values']))
    rows = []
    for i, group in enumerate(d['groups']):
        lo, hi = d['offsets'][i:i + 2]
        windows = d['windows'][d['windows'][:, 0] == i, 1:]
        row = stream_metrics(a[lo:hi], windows)
        row['group'] = int(group)
        rows.append(row)
    category_scores = []
    for group in range(3):
        scores = [r['score'] for r in rows if r['group'] == group]
        if not scores:
            raise AssetError('REQ-05: each of three categories must be represented')
        category_scores.append(float(np.mean(scores)))
    names = ('events', 'detected_events', 'false_alarms', 'outside_points',
             'scored_points', 'probation_points', 'points', 'post_probation_alarms')
    counts = {name: sum(r[name] for r in rows) for name in names}
    counts['streams'] = len(rows)
    delay_sum = sum(r['normalised_delay_sum_detected'] for r in rows)
    return {
        'native_score': float(np.mean(category_scores)),
        'direction': 'maximize',
        'units': 'dimensionless credit minus false-alarm penalty',
        'aggregation': 'equal category mean of within-category stream means',
        'category_scores_AWS_AdExchange_Traffic': category_scores,
        'counts': counts,
        'event_recall': counts['detected_events'] / counts['events'] if counts['events'] else None,
        'normalised_delay_detected_windows': delay_sum / counts['detected_events'] if counts['detected_events'] else None,
        'false_alarms_per_1000_scored_points': 1000 * counts['false_alarms'] / counts['scored_points'] if counts['scored_points'] else None,
        'false_alarms_per_1000_outside_points': 1000 * counts['false_alarms'] / counts['outside_points'] if counts['outside_points'] else None,
        'diagnostic_aggregation': 'pooled counts; delay conditional on detection, denominator end-start+1; scored points exclude probation',
        'target_notice': 'Published NAB annotation windows, not physical changepoint truth; not official NAB scoring.',
    }
