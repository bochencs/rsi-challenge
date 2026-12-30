"""Specified pooled, horizon-specific Ridge starter; no external assets."""

import numpy as np
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits


_HORIZONS = (1, 6, 12)
_LAGS = np.array([0, 1, 2, 3, 5, 11, 23, 35, 47], dtype=np.int64)
_STATIONS = 12


def _design(values, mask, calendar, origins, horizon):
    """Rows are ordered by origin, then station; features follow the contract."""
    count = len(origins)
    current = values[origins]
    current_flags = mask[origins].astype(np.float64)
    lag_indices = origins[:, None] - _LAGS[None, :]
    lag_values = values[lag_indices, :, 0].transpose(0, 2, 1)
    lag_flags = mask[lag_indices, :, 0].transpose(0, 2, 1).astype(np.float64)
    future = np.broadcast_to(
        calendar[origins + horizon, None, :], (count, _STATIONS, 4)
    )
    station = np.broadcast_to(
        np.eye(_STATIONS, dtype=np.float64), (count, _STATIONS, _STATIONS)
    )
    return np.concatenate(
        (current, current_flags, lag_values, lag_flags, future, station), axis=2
    ).reshape(count * _STATIONS, 60)


def _checked_arrays(values, mask, calendar, query=False):
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask)
    calendar = np.asarray(calendar, dtype=np.float64)
    if values.ndim != 3 or values.shape[1:] != (12, 13):
        raise ValueError('values must have shape [time,12,13]')
    if mask.shape != values.shape or mask.dtype != np.bool_:
        raise ValueError('mask must be boolean with the values shape')
    expected_time = 60 if query else len(values)
    if calendar.shape != (expected_time, 4):
        raise ValueError('invalid calendar shape')
    if query and len(values) != 48:
        raise ValueError('a query must contain exactly 48 history hours')
    if not np.isfinite(values).all() or not np.isfinite(calendar).all():
        raise ValueError('causally filled values and calendar must be finite')
    return values, mask, calendar


class Predictor:
    def __init__(self, models, means, scales):
        self.models = models
        self.means = means
        self.scales = scales

    def predict(self, history, history_mask, calendar):
        values, mask, calendar = _checked_arrays(
            history, history_mask, calendar, query=True
        )
        result = []
        with threadpool_limits(limits=8):
            for horizon, model, mean, scale in zip(
                _HORIZONS, self.models, self.means, self.scales
            ):
                x = _design(values, mask, calendar, np.array([47]), horizon)
                result.append(model.predict((x - mean) / scale))
        prediction = np.maximum(np.stack(result, axis=0), 0.0)
        if not np.isfinite(prediction).all():
            raise FloatingPointError('nonfinite Ridge prediction')
        return prediction


def fit(train):
    values, mask, calendar = _checked_arrays(
        train['values'], train['mask'], train['calendar']
    )
    origins = np.arange(47, len(values) - 12, 3, dtype=np.int64)
    if not len(origins):
        raise ValueError('training requires at least 60 hours')
    models, means, scales = [], [], []
    with threadpool_limits(limits=8):
        for horizon in _HORIZONS:
            observed = mask[origins + horizon, :, 0].reshape(-1)
            if not observed.any():
                raise ValueError('no observed targets for a horizon')
            x = _design(values, mask, calendar, origins, horizon)[observed]
            y = values[origins + horizon, :, 0].reshape(-1)[observed]
            mean = x.mean(axis=0)
            scale = np.maximum(x.std(axis=0, ddof=0), 1e-6)
            x -= mean
            x /= scale
            model = Ridge(alpha=10.0, fit_intercept=True, solver='cholesky')
            model.fit(x, y)
            models.append(model)
            means.append(mean)
            scales.append(scale)
    return Predictor(models, means, scales)
