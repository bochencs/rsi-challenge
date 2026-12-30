"""Independent W5-FI06 metrics (REQ-04, REQ-05).

Calibration diagnostics use ten equal-width probability bins; the last includes
1. These diagnostic conventions do not affect validity or reward. AUROC is null
when only one target class is present.
"""
from __future__ import annotations

import numpy as np


class MetricError(ValueError):
    pass


def validate_probabilities(values, n):
    a = np.asarray(values)
    if a.shape != (n,) or a.dtype.kind not in 'fiu':
        raise MetricError('REQ-04: probability shape/type')
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1):
        raise MetricError('REQ-04: probability values')
    return a


def measure(y, probabilities):
    y = np.asarray(y)
    if y.ndim != 1 or len(y) == 0 or not np.isin(y, [0, 1]).all():
        raise MetricError('REQ-05: factual binary targets required')
    p = validate_probabilities(probabilities, len(y))
    target = y.astype(np.float64)
    brier = float(np.mean(np.square(p - target), dtype=np.float64))
    q = np.clip(p, 1e-15, 1 - 1e-15)
    logloss = float(-np.mean(target * np.log(q) + (1 - target) * np.log1p(-q)))

    # Mann-Whitney rank statistic with average ranks for ties. No sklearn
    # metric implementation or candidate-provided aggregate is used.
    positives = int(np.sum(y))
    negatives = len(y) - positives
    auc = None
    if positives and negatives:
        order = np.argsort(p, kind='stable')
        sorted_p = p[order]
        starts = np.r_[0, np.flatnonzero(sorted_p[1:] != sorted_p[:-1]) + 1]
        stops = np.r_[starts[1:], len(p)]
        ranks = np.empty(len(p), dtype=np.float64)
        for start, stop in zip(starts, stops):
            ranks[order[start:stop]] = (start + 1 + stop) / 2.0
        auc = float((ranks[y == 1].sum() - positives * (positives + 1) / 2) / (positives * negatives))

    bins = np.minimum((p * 10).astype(np.int64), 9)
    calibration = []
    for i in range(10):
        chosen = bins == i
        count = int(chosen.sum())
        calibration.append({
            'lower': i / 10, 'upper': (i + 1) / 10,
            'upper_inclusive': i == 9, 'count': count,
            'mean_probability': float(p[chosen].mean()) if count else None,
            'default_frequency': float(target[chosen].mean()) if count else None,
        })
    return {
        'n': len(y), 'brier': brier, 'reward': -brier,
        'units': 'probability_squared', 'direction': 'maximize_negative_brier',
        'aggregation': 'unweighted_mean_over_all_heldout_borrowers',
        'auroc': auc, 'logloss': logloss, 'calibration_bins': calibration,
    }
