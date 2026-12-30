"""Unadapted original CLIP cosine baseline. No training or import-time work."""
import numpy as np


def fit(image_features, text_features, caption_image_index, seed):
    # None denotes the identity adaptation; no fitted arrays are required.
    return None


def prepare(model, image_gallery, text_gallery):
    return (np.asarray(image_gallery, dtype=np.float32),
            np.ascontiguousarray(np.asarray(text_gallery, dtype=np.float32).T))


def scores(query_state, image_indices):
    images, text_transpose = query_state
    indices = np.asarray(image_indices, dtype=np.int64)
    if indices.size == 0:
        return np.empty((0, text_transpose.shape[1]), dtype=np.float32)
    return images[indices] @ text_transpose
