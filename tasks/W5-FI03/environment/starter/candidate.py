"""W5-FI03 source-only starter.

Interface
---------
fit(Xtrain, ytrain, feature_names, seed=1729) returns an object with
predict(X) -> finite float64 array of shape (len(X), 3). Columns are daily
realized-volatility quantiles (0.1, 0.5, 0.9), in fraction units, nonnegative
and nondecreasing.

The eleven float64 features, in order, are:
asset_is_eth, logRV_prev1d, logRV_mean3d, logRV_mean7d,
logRV_mean14d, return_prev1d, mean_abs_return_prev24h,
max_abs_return_prev24h, mean_log_highlow_prev24h,
log1p_basevolume_prev1d, log1p_meanbasevolume_prev7d.
Features for decision D use only bars closed strictly before D 00:00 UTC.
Training labels and preprocessing must be confined to the supplied fit data.
Dev fits on train; final fits freshly on train plus legally released dev.
There is no inference-label feedback or checkpoint-continuation interface.

Native loss averages pinball losses over the three quantiles, then rows
within each asset, then equally over BTCUSDT and ETHUSDT. Reward is its
negative, without clipping or baseline subtraction. Invalid predictions
are not repaired by the parent. Constant legal forecasts receive honest loss.

Submit candidate.py and optional local.py source helpers under /submission.
No serialized models, downloaded artifacts, lookup tables or external calls.
Candidate imports and execution occur only in the supplied isolated worker.
Public development command, once the caller supplies the FI03 evaluator:
python /task/public/evaluate.py --submission /submission --suite dev --output /tmp/dev.json
Output must be a fresh path outside /submission. One 1050-second lifecycle
covers import, fresh fit, inference, transport and cleanup; threads <= 4.

Runtime dependency: numpy==2.2.6 on Python==3.12.3. No import-time fitting.
"""
import numpy as np


class HistoricalScaleModel:
    def __init__(self, ratios):
        self.ratios = np.asarray(ratios, dtype=np.float64)

    def predict(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != 11 or not np.isfinite(X).all():
            raise ValueError('invalid feature array')
        asset = (X[:, 0] > 0.5).astype(np.int64)
        scale = np.exp(X[:, 3])
        return np.asarray(scale[:, None] * self.ratios[asset], dtype=np.float64)


def fit(Xtrain, ytrain, feature_names, seed=1729):
    X = np.asarray(Xtrain, dtype=np.float64)
    y = np.asarray(ytrain, dtype=np.float64)
    if X.ndim != 2 or X.shape[1] != 11 or y.shape != (len(X),):
        raise ValueError('invalid training shape')
    if not len(X) or not np.isfinite(X).all() or not np.isfinite(y).all() or np.any(y < 0):
        raise ValueError('invalid training values')
    if len(feature_names) != 11:
        raise ValueError('invalid feature names')
    ratios = y / np.exp(X[:, 3])
    pooled = np.quantile(ratios, [0.1, 0.5, 0.9])
    fitted = []
    for asset in (0, 1):
        selected = ratios[(X[:, 0] > 0.5) == bool(asset)]
        fitted.append(np.quantile(selected, [0.1, 0.5, 0.9]) if len(selected) else pooled)
    return HistoricalScaleModel(fitted)
