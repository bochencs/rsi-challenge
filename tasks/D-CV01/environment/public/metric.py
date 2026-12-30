"""Independent, label-owning implementation of R5/R6. No candidate imports."""
from __future__ import annotations
import numpy as np


class InvalidProbabilities(ValueError):
    pass


def probabilities(value, n):
    # Reject strings, objects, complex values and booleans rather than coercing
    # arbitrary worker output into a probability matrix. R5.
    try:
        a = np.asarray(value)
    except (ValueError, TypeError) as exc:
        raise InvalidProbabilities('R5: probability array') from exc
    if a.shape != (n, 100) or a.dtype.kind != 'f':
        raise InvalidProbabilities('R5: probability shape/type')
    a = a.astype(np.float64, copy=True)
    if not np.isfinite(a).all() or (a < 0).any():
        raise InvalidProbabilities('R5: probability numerics')
    sums = a.sum(axis=1)
    if not np.isfinite(sums).all() or np.any(np.abs(sums - 1.0) > 1e-5):
        raise InvalidProbabilities('R5: probability row sums')
    if n:
        a /= sums[:, None]
    return a


def metrics(p, y, view):
    """R6: equal weighting of 300 view/class cells, not pooled accuracy."""
    p = probabilities(p, len(y))
    y, view = np.asarray(y), np.asarray(view)
    if y.shape != (len(p),) or view.shape != y.shape:
        raise ValueError('R4/R6: target shape')
    if np.any((y < 0) | (y >= 100)) or np.any((view < 0) | (view >= 3)):
        raise ValueError('R4/R6: target range')
    cell = view * 100 + y
    counts = np.bincount(cell, minlength=300)
    if np.any(counts == 0):
        raise ValueError('R6: empty view/class cell')
    # numpy argmax uses the first (lowest-index) maximum, as required by R6.
    correct = (p.argmax(axis=1) == y).astype(np.float64)
    nll = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12))
    accuracies = np.bincount(cell, weights=correct, minlength=300) / counts
    losses = np.bincount(cell, weights=nll, minlength=300) / counts
    return {
        'raw_score': float(accuracies.mean()),
        'per_view_macroaccuracy': {
            'clean': float(accuracies[:100].mean()),
            'noise': float(accuracies[100:200].mean()),
            'blur': float(accuracies[200:].mean())
        },
        'pooled_accuracy': float(correct.mean()),
        'macroNLL': float(losses.mean()),
        'score_direction': 'higher',
        'score_units': 'fraction',
        'aggregation': 'equal mean over 3 views and 100 classes'
    }
