"""R5: pooled, standardized, float64 Ridge; no held-out labels or graph features."""
import numpy as np
from sklearn.linear_model import Ridge

HORIZONS = (1, 6, 12)
LAGS = np.array([0, 1, 2, 3, 5, 11, 23, 35, 47])


def features(values, mask, calendar, origins, horizon):
    origins = np.asarray(origins, dtype=np.int64)
    count = len(origins)
    current = np.asarray(values[origins], dtype=np.float64)
    flags = np.asarray(mask[origins], dtype=np.float64)
    lag_values = values[origins[:, None] - LAGS[None, :], :, 0].transpose(0, 2, 1)
    lag_flags = mask[origins[:, None] - LAGS[None, :], :, 0].transpose(0, 2, 1)
    future = np.broadcast_to(calendar[origins + horizon, None, :], (count, 12, 4))
    station = np.broadcast_to(np.eye(12), (count, 12, 12))
    return np.concatenate((current, flags, lag_values, lag_flags, future, station), axis=2).reshape(-1, 60).astype(np.float64)


class Predictor:
    def __init__(self, models):
        self.models = models

    def predict(self, history, history_mask, calendar):
        result = []
        for horizon, (mean, std, model) in zip(HORIZONS, self.models):
            x = features(history, history_mask, calendar, [47], horizon)
            result.append(np.maximum(model.predict((x - mean) / std), 0.0))
        return np.asarray(result)


def fit(train):
    values, mask, calendar = train['values'], train['mask'], train['calendar']
    origins = np.arange(47, len(values) - 12, 3)
    models = []
    for horizon in HORIZONS:
        x = features(values, mask, calendar, origins, horizon)
        y = np.asarray(values[origins + horizon, :, 0], dtype=np.float64).reshape(-1)
        observed = mask[origins + horizon, :, 0].reshape(-1)
        x, y = x[observed], y[observed]
        if not len(y):
            raise ValueError('R5: no observed Ridge training rows')
        mean = x.mean(axis=0)
        std = np.maximum(x.std(axis=0, ddof=0), 1e-6)
        model = Ridge(alpha=10.0, fit_intercept=True, solver='cholesky')
        model.fit((x - mean) / std, y)
        models.append((mean, std, model))
    return Predictor(models)
