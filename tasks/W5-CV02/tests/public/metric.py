"""Independent R5_metric implementation. All values are fractions, higher is better."""
import numpy as np


class InvalidPrediction(ValueError):
    pass


def validate_prediction(value, n):
    try:
        raw = np.asarray(value)
    except (ValueError, TypeError) as exc:
        raise InvalidPrediction('R5_metric: prediction is not a numeric array') from exc
    if raw.shape != (n, 64, 64):
        raise InvalidPrediction('R5_metric: wrong prediction shape')
    if raw.dtype.kind != 'f':
        raise InvalidPrediction('R5_metric: prediction is not numeric')
    result = raw.astype(np.float64)
    if not np.isfinite(result).all():
        raise InvalidPrediction('R5_metric: nonfinite prediction')
    if np.any(result < 0) or np.any(result > 1):
        raise InvalidPrediction('R5_metric: probability outside [0,1]')
    return result


def query_metrics(probabilities, masks):
    masks = np.asarray(masks)
    probabilities = validate_prediction(probabilities, len(masks))
    if masks.shape != probabilities.shape or not np.isin(masks, [-1, 0, 1]).all():
        raise ValueError('R3_representation: invalid authoritative masks')
    valid = masks != -1
    foreground = masks == 1
    predicted = probabilities >= 0.5
    axes = (1, 2)
    intersection = (valid & foreground & predicted).sum(axis=axes)
    union = (valid & (foreground | predicted)).sum(axis=axes)
    denominator = (valid & foreground).sum(axis=axes) + (valid & predicted).sum(axis=axes)
    correct = (valid & (foreground == predicted)).sum(axis=axes)
    count = valid.sum(axis=axes)
    def ratio(a, b):
        out = np.ones(len(b), dtype=np.float64)
        np.divide(a, b, out=out, where=b != 0)
        return out
    return {'foreground_iou': ratio(intersection, union),
            'pixel_accuracy': ratio(correct, count),
            'foreground_dice': ratio(2 * intersection, denominator)}


def aggregate(episodes):
    """episodes: iterable of (breed group, dictionary of per-query arrays)."""
    grouped = {}
    for group, values in episodes:
        grouped.setdefault(group, []).append({k: float(np.mean(v)) for k, v in values.items()})
    if not grouped:
        raise ValueError('R2_split: empty episode collection')
    names = ('foreground_iou', 'pixel_accuracy', 'foreground_dice')
    return {name: float(np.mean([np.mean([row[name] for row in rows])
                                for rows in grouped.values()])) for name in names}
