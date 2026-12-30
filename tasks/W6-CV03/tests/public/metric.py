"""Independent, tie-aware retrieval metrics. Requirements: R3, R5.

This module never imports submitted code. Ranks are computed by counting
strictly better scores and equal scores at lower gallery indices, not by
comparing a candidate against a reference implementation.
"""
import numpy as np


class InvalidScores(ValueError):
    pass


def validate_scores(scores, n_images, n_texts):
    a = np.asarray(scores)
    if a.shape != (n_images, n_texts):
        raise InvalidScores('R4/R5: score shape')
    if a.dtype.kind != 'f':
        raise InvalidScores('R4/R5: floating-point scores required')
    if not np.isfinite(a).all():
        raise InvalidScores('R5: nonfinite scores')
    return a


def validate_mapping(mapping, n_images, n_texts):
    p = np.asarray(mapping)
    if p.dtype != np.dtype('int64') or p.shape != (n_texts,):
        raise ValueError('R3: mapping dtype/shape')
    if n_images < 1 or n_texts != 5 * n_images:
        raise ValueError('R1/R3: five captions per retained image')
    if p.min() < 0 or p.max() >= n_images:
        raise ValueError('R3: mapping range')
    if not np.array_equal(np.bincount(p, minlength=n_images), np.full(n_images, 5)):
        raise ValueError('R1/R3: caption multiplicity')
    return p


def retrieval_metrics(scores, caption_image_index):
    s = np.asarray(scores)
    if s.ndim != 2:
        raise InvalidScores('R5: matrix required')
    n, m = s.shape
    validate_scores(s, n, m)
    p = validate_mapping(caption_image_index, n, m)
    columns = np.arange(m)
    image_ranks = np.empty(n, dtype=np.int64)
    for i in range(n):
        positives = np.flatnonzero(p == i)
        # positives are already in lower-gallery-index order.
        best = positives[np.argmax(s[i, positives])]
        v = s[i, best]
        image_ranks[i] = 1 + np.count_nonzero((s[i] > v) | ((s[i] == v) & (columns < best)))
    truth_scores = s[p, columns]
    text_ranks = np.ones(m, dtype=np.int64)
    for i in range(n):
        text_ranks += (s[i] > truth_scores) | ((s[i] == truth_scores) & (i < p))
    out = {}
    for name, ranks in [('image_to_text', image_ranks), ('text_to_image', text_ranks)]:
        for k in (1, 5, 10):
            out[name + '_recall_at_' + str(k)] = float(np.mean(ranks <= k))
        out[name + '_median_rank'] = float(np.median(ranks))
    out['primary'] = 0.5 * (out['image_to_text_recall_at_1'] + out['text_to_image_recall_at_1'])
    return out
