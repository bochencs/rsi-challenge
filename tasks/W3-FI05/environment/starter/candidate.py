"""W3-FI05 source-only starter.

Runtime: Python==3.12.3, numpy==2.2.6, scikit-learn==1.7.2.
Submit candidate.py and optional local .py helpers only. No installation or
training occurs on import. fit receives public training rows and returns an
object with score(X) and optionally observe(X_reviewed, y_reviewed).

Columns, in order: TX_AMOUNT, TX_TIME_SECONDS, TX_TIME_DAYS, CUSTOMER_ID,
TERMINAL_ID, TRANSACTION_ID. X is float64; y is binary int64. Scores must be
finite, shape (n,), and larger means higher review priority. score receives
one complete current day. observe receives only that day's reviewed rows,
after scoring. Fresh fit is required for each suite. Identifiers are keys,
not ordinal measurements; this starter omits the transaction identifier.

Development fits train only; final fits train plus dev. The trusted parent
selects min(n,max(1,ceil(.02*n))) rows per nonempty day, breaking score ties
by ascending TRANSACTION_ID, and owns all evaluation labels and metrics.
Public evaluation, when installed by the verifier:
python /task/public/evaluate.py --submission /submission --suite dev \
    --output /tmp/fi05-dev-001.json
Use a new output path for each experiment; keep results out of submission.

This is published controlled simulation, not real-bank evidence. The generator
code is GPL-3.0; no separate dataset license has been stated. That code license
must not be interpreted as a dataset license or redistribution clearance.
"""
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

FEATURE_NAMES = [
    'TX_AMOUNT', 'TX_TIME_SECONDS', 'TX_TIME_DAYS',
    'CUSTOMER_ID', 'TERMINAL_ID', 'TRANSACTION_ID',
]


class ReviewModel:
    def __init__(self):
        self.customers = {}
        self.terminals = {}
        self.total_count = 0
        self.total_amount = 0.0
        self.estimator = None
        self.constant = None

    def _features(self, X):
        n = len(X)
        if not n:
            return np.empty((0, 14), dtype=np.float64)
        amount = X[:, 0]
        log_amount = np.log1p(amount)
        phase = 2.0 * np.pi * (X[:, 1] % 86400.0) / 86400.0
        week = 2.0 * np.pi * (X[:, 2] % 7.0) / 7.0
        default_mean = self.total_amount / max(self.total_count, 1)
        c = np.array([self.customers.get(int(i), (0., 0., 0.))
                      for i in X[:, 3]], dtype=np.float64)
        t = np.array([self.terminals.get(int(i), (0., 0., 0.))
                      for i in X[:, 4]], dtype=np.float64)
        cmean = np.divide(c[:, 1], c[:, 0],
                          out=np.full(n, default_mean), where=c[:, 0] > 0)
        return np.column_stack((
            amount, log_amount, np.sin(phase), np.cos(phase), X[:, 2],
            np.sin(week), np.cos(week), np.log1p(c[:, 0]),
            np.log1p(cmean), log_amount - np.log1p(cmean),
            (c[:, 2] + 1.0) / (c[:, 0] + 100.0),
            np.log1p(t[:, 0]),
            (t[:, 2] + 1.0) / (t[:, 0] + 100.0),
            np.log1p(np.divide(t[:, 1], t[:, 0],
                               out=np.full(n, default_mean), where=t[:, 0] > 0)),
        ))

    def observe(self, X_reviewed, y_reviewed):
        X = np.asarray(X_reviewed, dtype=np.float64)
        y = np.asarray(y_reviewed, dtype=np.int64)
        if not len(X):
            return
        self.total_count += len(X)
        self.total_amount += float(X[:, 0].sum())
        for col, table in ((3, self.customers), (4, self.terminals)):
            keys, inverse = np.unique(X[:, col].astype(np.int64), return_inverse=True)
            counts = np.bincount(inverse)
            amounts = np.bincount(inverse, weights=X[:, 0])
            frauds = np.bincount(inverse, weights=y)
            for j, key in enumerate(keys):
                old = table.get(int(key), (0., 0., 0.))
                table[int(key)] = (old[0] + counts[j], old[1] + amounts[j],
                                   old[2] + frauds[j])

    def score(self, X):
        X = np.asarray(X, dtype=np.float64)
        if not len(X):
            return np.empty(0, dtype=np.float64)
        if self.constant is not None:
            return np.full(len(X), self.constant, dtype=np.float64)
        return self.estimator.predict_proba(self._features(X))[:, 1]


def fit(X, y, feature_names, seed=1729):
    if list(feature_names) != FEATURE_NAMES:
        raise ValueError('unexpected feature order')
    X = np.asarray(X, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    if not len(X):
        raise ValueError('empty training set')
    model = ReviewModel()
    features = np.empty((len(X), 14), dtype=np.float64)
    # Historical encodings for a training day use earlier training days only.
    for day in np.unique(X[:, 2]):
        rows = np.flatnonzero(X[:, 2] == day)
        features[rows] = model._features(X[rows])
        model.observe(X[rows], y[rows])
    if len(np.unique(y)) == 1:
        model.constant = float(y[0])
    else:
        model.estimator = HistGradientBoostingClassifier(
            learning_rate=0.08, max_iter=160, max_leaf_nodes=31,
            min_samples_leaf=30, l2_regularization=4.0,
            early_stopping=False, random_state=seed,
        )
        model.estimator.fit(features, y)
    return model
