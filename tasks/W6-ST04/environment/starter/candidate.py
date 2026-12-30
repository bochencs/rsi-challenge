"""W6-ST04 source-only starter: regularized logistic T-learner.

API:
    fit(Xtrain, Ttrain, Ytrain, propensity, feature_names, seed=1729)
    returned_model.score(X) -> finite float64 array of shape (len(X),)

X has 23 standardized, clipped credit covariates, without IDs or oracle
columns. T and Y are binary vectors; propensity is the known probability .5,
provided as a scalar or vector. Feature names follow the columns of X.
Development fits 18,000 training rows. Final execution freshly fits those
rows plus the 6,000 public development factual rows. No persisted model is
required or permitted by this source-only starter.

Higher priority is better. The trusted parent selects exactly ceil(.2*n)
rows, breaking ties by ascending original ID. Final value is the sum of
selected private expected treatment effects divided by the ENTIRE held-out
population, not by the number selected. Negative values are legitimate.
Public development feedback instead uses the noisy factual IPW estimator.
No potential means are public or supplied to this API.

One isolated candidate lifecycle has 1050 seconds, four CPU threads, and no
network or GPU. Import does not train. Only the isolated worker imports this
module. Public evaluation, when assembled by the caller:
  python /task/public/evaluate.py --submission /submission --suite dev --output /tmp/dev.json

Target image dependencies: Python 3.12.3, numpy 2.2.6, scipy 1.15.3,
scikit-learn 1.7.2. Outcomes and treatments are controlled semisynthetic data
on real covariates, NOT evidence from a real randomized credit trial.
"""
import numpy as np
from sklearn.linear_model import LogisticRegression


class Policy:
    def __init__(self, estimators):
        self.estimators = estimators

    def score(self, X):
        X = np.asarray(X, dtype=np.float64)
        if X.ndim != 2 or X.shape[1] != 23:
            raise ValueError('X must have 23 columns')
        if len(X) == 0:
            return np.empty(0, dtype=np.float64)
        probabilities = []
        for estimator in self.estimators:
            if isinstance(estimator, float):
                probabilities.append(np.full(len(X), estimator, dtype=np.float64))
            else:
                probabilities.append(estimator.predict_proba(X)[:, 1])
        return np.asarray(probabilities[1] - probabilities[0], dtype=np.float64)


def fit(Xtrain, Ttrain, Ytrain, propensity, feature_names, seed=1729):
    X = np.asarray(Xtrain, dtype=np.float64)
    T = np.asarray(Ttrain)
    Y = np.asarray(Ytrain)
    if X.ndim != 2 or X.shape[1] != 23 or len(feature_names) != 23:
        raise ValueError('feature schema')
    if T.shape != (len(X),) or Y.shape != (len(X),):
        raise ValueError('target schema')
    p = np.broadcast_to(np.asarray(propensity, dtype=np.float64), (len(X),))
    if not np.isfinite(X).all() or not np.all(p == 0.5):
        raise ValueError('invalid features or propensity')
    if not np.isin(T, [0, 1]).all() or not np.isin(Y, [0, 1]).all():
        raise ValueError('binary treatment and outcome required')
    estimators = []
    for arm in (0, 1):
        mask = T == arm
        if not mask.any():
            raise ValueError('empty treatment arm')
        if len(np.unique(Y[mask])) == 1:
            estimators.append(float((Y[mask].sum() + 0.5) / (mask.sum() + 1)))
        else:
            estimator = LogisticRegression(C=1.0, solver='lbfgs', max_iter=500,
                                           random_state=seed)
            estimator.fit(X[mask], Y[mask])
            estimators.append(estimator)
    return Policy(estimators)
