"""Trusted numerical metrics for R5. No candidate imports or file writes."""
import numpy as np


def _rms(x, axes):
    # Extended precision avoids overflow for poor but finite float64 predictions.
    x = np.asarray(x, dtype=np.longdouble)
    return np.sqrt(np.mean(x * x, axis=axes, dtype=np.longdouble))


def _json_number(x):
    x = np.longdouble(x)
    if not np.isfinite(x):
        raise ArithmeticError('R5: nonfinite metric computation')
    if abs(x) <= np.finfo(np.float64).max:
        return float(x)
    # Do not invalidate a finite prediction merely for extremely poor accuracy.
    return np.format_float_scientific(x, precision=18, unique=False)


def _numbers(x):
    x = np.asarray(x)
    if x.ndim == 0:
        return _json_number(x)
    return [_numbers(v) for v in x]


def compute(prediction, truth):
    """R5: equal weighting of trajectories and species, not pooled NRMSE."""
    p = np.asarray(prediction)
    y = np.asarray(truth)
    if p.shape != y.shape or p.ndim != 5 or p.shape[1:] != (32, 2, 32, 32):
        raise ValueError('R4/R5: metric shape')
    if not len(p) or not np.isfinite(p).all() or not np.isfinite(y).all():
        raise ValueError('R4/R5: metric numerics')
    p = p.astype(np.longdouble)
    y = y.astype(np.longdouble)
    d = p - y

    def window(a, b):
        numerator = _rms(d[:, a:b], (1, 3, 4))
        denominator = _rms(y[:, a:b], (1, 3, 4)) + np.longdouble('0.01')
        return np.mean(numerator / denominator, dtype=np.longdouble)

    raw = window(0, 32)
    per_step_species = np.mean(_rms(d, (3, 4)), axis=0)
    per_step_pooled = np.mean(_rms(d, (2, 3, 4)), axis=0)
    pred_mass = np.mean(p, axis=(0, 1, 3, 4), dtype=np.longdouble)
    truth_mass = np.mean(y, axis=(0, 1, 3, 4), dtype=np.longdouble)
    metrics = {
        'raw_error': _json_number(raw),
        'raw_error_direction': 'lower',
        'raw_error_units': 'dimensionless NRMSE',
        'aggregation': 'equal mean over trajectories and species',
        'short_8_nrmse': _json_number(window(0, 8)),
        'last_8_nrmse': _json_number(window(24, 32)),
        'per_step_trajectory_mean_rmse': _numbers(per_step_pooled),
        'per_step_trajectory_mean_rmse_by_species': _numbers(per_step_species),
        'physical_mass_diagnostic': {
            'definition': 'mean concentration over trajectories, forecast times and coarse cells; species order U,V',
            'predicted': _numbers(pred_mass),
            'truth': _numbers(truth_mass),
            'bias': _numbers(pred_mass - truth_mass),
            'predicted_min': _numbers(np.min(p, axis=(0, 1, 3, 4))),
            'predicted_max': _numbers(np.max(p, axis=(0, 1, 3, 4)))
        }
    }
    return metrics, float(1 / (1 + raw))
