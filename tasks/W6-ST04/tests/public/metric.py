"""Independent population-value metric for W6-ST04, REQ-04/REQ-05.

No candidate imports, factual-outcome reward, clipping, or baseline normalization.
"""
from __future__ import annotations

import numpy as np


class MetricError(ValueError):
    pass


def validate_scores(scores, n):
    # The worker checks the original ndarray dtype before JSON serialization.
    # This check independently validates the numeric IPC representation.
    a = np.asarray(scores)
    if a.shape != (n,) or a.dtype.kind not in 'fi':
        raise MetricError('REQ-04: score shape/type')
    a = a.astype(np.float64, copy=False)
    if not np.isfinite(a).all():
        raise MetricError('REQ-05: nonfinite scores')
    return a


def validate_ids(ids, n):
    a = np.asarray(ids)
    if a.shape != (n,) or a.dtype.kind not in 'iu':
        raise MetricError('REQ-05: original integral IDs required')
    if len(np.unique(a)) != n:
        raise MetricError('REQ-05: duplicate original IDs')
    return a


def top_k(scores, ids):
    a = np.asarray(scores)
    if a.ndim != 1 or len(a) == 0:
        raise MetricError('REQ-05: nonempty population required')
    a = validate_scores(a, len(a))
    ids = validate_ids(ids, len(a))
    k = (len(a) + 4) // 5
    return np.lexsort((ids, -a))[:k]


def policy_metrics(scores, ids, mu0, mu1, propensity):
    a = np.asarray(scores)
    if a.ndim != 1 or len(a) == 0:
        raise MetricError('REQ-05: population shape')
    n = len(a)
    a = validate_scores(a, n)
    ids = validate_ids(ids, n)
    means = []
    for value in (mu0, mu1):
        v = np.asarray(value)
        if v.shape != (n,) or v.dtype.kind != 'f' or not np.isfinite(v).all():
            raise MetricError('REQ-03: potential-mean schema')
        if np.any(v < 0) or np.any(v > 1):
            raise MetricError('REQ-03: potential-mean range')
        means.append(v.astype(np.float64, copy=False))
    p = np.asarray(propensity)
    if p.shape != (n,) or not np.equal(p, 0.5).all():
        raise MetricError('REQ-03: known propensity')
    tau = means[1] - means[0]
    selected = top_k(a, ids)
    oracle = top_k(tau, ids)
    gain = float(np.sum(tau[selected], dtype=np.float64) / n)
    oracle_gain = float(np.sum(tau[oracle], dtype=np.float64) / n)
    return {
        'expected_incremental_outcome_probability_per_population_member': gain,
        'selected_mean_CATE': float(np.mean(tau[selected], dtype=np.float64)),
        'treatment_fraction': len(selected) / n,
        'selected_count': int(len(selected)),
        'population_count': n,
        'oracle_budget_gain': oracle_gain,
        'oracle_budget_regret': oracle_gain - gain,
        'known_propensity_diagnostic': {
            'specified_probability': 0.5,
            'mean_supplied_probability': float(np.mean(p)),
            'max_absolute_deviation': float(np.max(np.abs(p - 0.5))),
        },
        'direction': 'maximize',
        'units': 'expected incremental outcome probability per population member',
        'aggregation': 'one heldout population; denominator includes untreated rows',
    }


def ipw_policy_metrics(scores, ids, treatment, outcome, propensity):
    """Public development: factual randomized outcomes estimate the same gain.

    All oracle means remain private. The estimator is unbiased for a fixed
    policy under the declared independent treatment assignment, and its finite
    sample noise is reported rather than hidden behind exact-oracle feedback.
    """
    n = len(ids)
    priority = validate_scores(scores, n)
    validate_ids(ids, n)
    treatment, outcome, propensity = map(np.asarray, (treatment, outcome, propensity))
    if any(x.shape != (n,) for x in (treatment, outcome, propensity)) or not np.isin(treatment,[0,1]).all() or not np.isin(outcome,[0,1]).all() or not np.equal(propensity,.5).all():
        raise MetricError('REQ-03/REQ-06: factual randomized development schema')
    selected = top_k(priority, ids)
    contrast = treatment*outcome/propensity-(1-treatment)*outcome/(1-propensity)
    terms = np.zeros(n,dtype=np.float64)
    terms[selected] = contrast[selected]
    return {'estimated_incremental_outcome_probability_per_population_member':float(terms.mean()),
            'estimator':'factual IPW; unbiased estimand, noisy finite-sample development feedback',
            'direction':'maximize','units':'incremental outcome probability per population member',
            'selected_count':len(selected),'population_count':n,'treatment_fraction':len(selected)/n,
            'ipw_standard_error':float(terms.std(ddof=1)/np.sqrt(n)) if n>1 else 0.0,
            'oracle_means_exposed':False}
