"""Source-only pooled logistic baseline with genuine support adaptation."""
import numpy as np
from scipy.ndimage import gaussian_filter, zoom
from scipy.special import expit
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def _design(images, i):
    f = np.asarray(images['features'][i], dtype=np.float32)
    f = zoom(f, (4, 4, 1), order=1, prefilter=False)
    rgb = np.asarray(images['rgb'][i], dtype=np.float32)
    yy, xx = np.mgrid[-1:1:64j, -1:1:64j].astype(np.float32)
    spatial = np.stack((xx, yy, xx * xx, yy * yy), axis=-1)
    return np.concatenate((f * np.sqrt(128.0), rgb, spatial), axis=-1).reshape(4096, -1).astype(np.float32)


def _sample(images, masks, seed, per_class):
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for i in range(len(masks)):
        y = np.asarray(masks[i]).reshape(-1)
        indices = []
        for label in (0, 1):
            choices = np.flatnonzero(y == label)
            if len(choices):
                indices.append(rng.choice(choices, min(per_class, len(choices)), replace=False))
        if indices:
            idx = np.concatenate(indices)
            xs.append(_design(images, i)[idx])
            ys.append(y[idx])
    if not xs:
        raise ValueError('no labeled pixels')
    return np.concatenate(xs), np.concatenate(ys).astype(np.int32)


def _fit(x, y, mean, scale):
    if len(np.unique(y)) < 2:
        p = (float(y.sum()) + 1.0) / (len(y) + 2.0)
        return np.zeros(x.shape[1], dtype=np.float64), float(np.log(p / (1 - p)))
    model = LogisticRegression(C=0.1, solver='lbfgs', max_iter=100, tol=1e-4)
    with threadpool_limits(limits=4):
        model.fit((x - mean) / scale, y)
    return model.coef_[0].copy(), float(model.intercept_[0])


def meta_fit(images, masks, seed):
    x, y = _sample(images, masks, seed, 64)
    mean = x.mean(axis=0, dtype=np.float64).astype(np.float32)
    scale = np.maximum(x.std(axis=0), 0.1).astype(np.float32)
    w, b = _fit(x, y, mean, scale)
    return {'mean': mean, 'scale': scale, 'w': w, 'b': b}


def adapt(base_state, support_images, support_masks, seed):
    x, y = _sample(support_images, support_masks, seed, 512)
    mean, scale = base_state['mean'], base_state['scale']
    w, b = _fit(x, y, mean, scale)
    return {'mean': mean.copy(), 'scale': scale.copy(),
            'w': 0.25 * base_state['w'] + 0.75 * w,
            'b': 0.25 * base_state['b'] + 0.75 * b}


def predict(episode_state, query_images):
    state = episode_state
    n = len(query_images['features'])
    output = np.empty((n, 64, 64), dtype=np.float32)
    with threadpool_limits(limits=4):
        for i in range(n):
            x = (_design(query_images, i) - state['mean']) / state['scale']
            p = expit(x @ state['w'] + state['b']).reshape(64, 64)
            output[i] = np.clip(gaussian_filter(p, sigma=0.8, mode='nearest'), 0, 1)
    return output
