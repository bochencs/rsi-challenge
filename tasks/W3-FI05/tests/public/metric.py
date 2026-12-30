"""Trusted, model-independent metrics for W3-FI05 (REQ-02, REQ-04, REQ-05)."""
from __future__ import annotations

import math
import numpy as np


class MetricError(ValueError):
    pass


def validate_scores(scores, n):
    a = np.asarray(scores)
    if a.shape != (n,):
        raise MetricError('REQ-02: score shape must be (n,)')
    if a.dtype.kind not in 'fiu':
        raise MetricError('REQ-02: scores must be real numeric values')
    if not np.isfinite(a).all():
        raise MetricError('REQ-02: scores must be finite')
    with np.errstate(over='ignore', invalid='ignore'):
        a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise MetricError('REQ-02: scores must remain finite as float64')
    return a


def capacity(n):
    # Integer arithmetic implements ceil(.02*n), including the empty-day rule.
    return min(n, max(1, (n + 49) // 50))


def top_k(scores, ids):
    ids = np.asarray(ids)
    if ids.ndim != 1:
        raise MetricError('REQ-02: transaction IDs must be a vector')
    scores = validate_scores(scores, len(ids))
    return np.lexsort((ids, -scores))[:capacity(len(ids))]


def daily_metrics(day, y, amounts, selected):
    y, amounts, selected = np.asarray(y), np.asarray(amounts), np.asarray(selected)
    n = len(y)
    if y.shape != (n,) or amounts.shape != (n,):
        raise MetricError('REQ-02: target/amount shape')
    if not np.isin(y, [0, 1]).all() or not np.isfinite(amounts).all():
        raise MetricError('REQ-02: target/amount values')
    if selected.shape != (capacity(n),) or selected.dtype.kind not in 'iu':
        raise MetricError('REQ-04: reviewed capacity')
    if len(np.unique(selected)) != len(selected) or np.any(selected < 0) or np.any(selected >= n):
        raise MetricError('REQ-04: reviewed indices')
    missed = y.astype(bool).copy()
    missed[selected] = False
    missed_amount = math.fsum(float(v) for v in amounts[missed])
    if not math.isfinite(missed_amount):
        raise MetricError('REQ-05: diagnostic amount overflow')
    return {
        'day': int(day), 'transactions': n, 'fraud_count': int(y.sum()),
        'reviewed_count': len(selected), 'reviewed_fraud_count': int(y[selected].sum()),
        'missed_fraud_amount': missed_amount,
    }


def pooled_metrics(rows):
    total = sum(r['transactions'] for r in rows)
    fraud = sum(r['fraud_count'] for r in rows)
    reviewed = sum(r['reviewed_count'] for r in rows)
    caught = sum(r['reviewed_fraud_count'] for r in rows)
    if fraud == 0:
        raise MetricError('REQ-05: pooled recall undefined with zero fraud denominator')
    amount = math.fsum(r['missed_fraud_amount'] for r in rows)
    if not math.isfinite(amount):
        raise MetricError('REQ-05: pooled amount overflow')
    return {
        'capacity_recall': caught / fraud,
        'precision': caught / reviewed if reviewed else None,
        'transactions': total, 'fraud_count': fraud,
        'reviewed_count': reviewed, 'reviewed_fraud_count': caught,
        'missed_fraud_amount': amount, 'by_day': rows,
    }
