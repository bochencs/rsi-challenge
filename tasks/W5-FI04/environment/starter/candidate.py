"""Source-only W5-FI04 starter.

Runtime dependencies: Python 3.12.3, numpy 2.2.6.
fit receives historical days, not inference-day bars. action receives only the
current causal state. Fractions request a fraction of remaining inventory;
realized fills and forced completion are controlled by the trusted parent.
"""
import numpy as np

FEATURES = ['open', 'high', 'low', 'close', 'volume', 'asset_is_eth']


class TimeWeightedPolicy:
    def action(self, state):
        x = np.asarray(state, dtype=np.float64)
        if x.ndim != 2 or x.shape[1] != 10 or not np.isfinite(x).all():
            raise ValueError('invalid state')
        hour = np.clip(np.rint(23.0 * x[:, 0]), 0, 23).astype(np.int64)
        remaining = np.clip(x[:, 1], 0.0, 1.0)
        # Catch up to a uniform cumulative schedule using actual remaining Q.
        target = (hour + 1.0) / 24.0
        requested_q = np.maximum(0.0, target - (1.0 - remaining))
        fraction = np.divide(requested_q, remaining,
                             out=np.zeros_like(remaining), where=remaining > 0)
        fraction[hour == 23] = 1.0
        return np.clip(fraction, 0.0, 1.0)


def fit(train_days, feature_names, seed=1729):
    days = np.asarray(train_days)
    if list(feature_names) != FEATURES:
        raise ValueError('unexpected feature order')
    if days.dtype != np.dtype('float64') or days.ndim != 3 or days.shape[1:] != (24, 6):
        raise ValueError('invalid training shape or dtype')
    if len(days) == 0 or not np.isfinite(days).all():
        raise ValueError('invalid training values')
    return TimeWeightedPolicy()
