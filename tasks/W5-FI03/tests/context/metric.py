"""Independent native FI03 metrics. Requirements: REQ-03, REQ-04.

No baseline normalization, prediction repair, or quality threshold is applied.
"""
from __future__ import annotations
import math
import numpy as np

QUANTILES = np.array([0.1, 0.5, 0.9], dtype=np.float64)


class MetricError(ValueError):
    pass


def validate_predictions(value, n):
    try:
        a = np.asarray(value)
        if a.shape != (n, 3) or a.dtype.kind not in 'fiu':
            raise MetricError('REQ-03/REQ-04: prediction shape or numeric type')
        with np.errstate(over='ignore', invalid='ignore'):
            a = a.astype(np.float64)
    except (TypeError, ValueError, OverflowError) as exc:
        raise MetricError('REQ-03/REQ-04: prediction encoding') from exc
    if not np.isfinite(a).all():
        raise MetricError('REQ-04: nonfinite predictions')
    if (a < 0).any() or (a[:, 1:] < a[:, :-1]).any():
        raise MetricError('REQ-04: negative or crossing quantiles')
    return a


def _mean(a):
    # Accumulate in extended precision to avoid overflow of the sum when
    # individual, finite float64 predictions are very large. No clipping.
    a = np.asarray(a)
    if not a.size:
        raise MetricError('REQ-04: empty aggregation')
    value = float(np.sum(a.astype(np.longdouble), dtype=np.longdouble) / a.size)
    if not math.isfinite(value):
        raise MetricError('REQ-04: nonfinite native aggregate')
    return value


def measure(y, asset, predictions):
    y, asset = np.asarray(y), np.asarray(asset)
    if y.ndim != 1 or y.dtype != np.dtype('float64'):
        raise MetricError('REQ-06: target schema')
    if asset.shape != y.shape or asset.dtype != np.dtype('int64'):
        raise MetricError('REQ-06: asset schema')
    if not np.isfinite(y).all() or (y < 0).any() or set(asset.tolist()) != {0, 1}:
        raise MetricError('REQ-02/REQ-04: target values or missing asset')
    p = validate_predictions(predictions, len(y))
    residual = y[:, None] - p
    loss = (QUANTILES[None, :] - (y[:, None] < p)) * residual
    row_loss = np.sum(loss.astype(np.longdouble), axis=1) / 3
    per_asset = {}
    for number, name in ((0, 'BTCUSDT'), (1, 'ETHUSDT')):
        take = asset == number
        yy, pp = y[take], p[take]
        per_asset[name] = {
            'rows': int(take.sum()),
            'pinball_loss': _mean(row_loss[take]),
            'coverage_0.1_0.9': _mean((yy >= pp[:, 0]) & (yy <= pp[:, 2])),
            'empirical_cdf_at_q0.1': _mean(yy <= pp[:, 0]),
            'empirical_cdf_at_q0.9': _mean(yy <= pp[:, 2]),
            'median_mae': _mean(np.abs(yy - pp[:, 1])),
        }
    native = _mean([v['pinball_loss'] for v in per_asset.values()])
    return {
        'pinball_loss': native,
        'reward': -native,
        'units': 'daily_volatility_fraction',
        'aggregation': 'mean_quantiles_then_rows_within_asset_then_equal_mean_of_two_assets',
        'per_asset': per_asset,
        'coverage_0.1_0.9': _mean([v['coverage_0.1_0.9'] for v in per_asset.values()]),
        'median_mae': _mean([v['median_mae'] for v in per_asset.values()]),
        'rows': len(y),
    }
