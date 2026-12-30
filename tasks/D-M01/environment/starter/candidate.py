"""Cheap categorical histogram and graph-size linear starter; source-only."""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

NODE_DIMS = (119, 5, 12, 12, 10, 6, 6, 2, 2)
EDGE_DIMS = (5, 6, 2)
WIDTH = 2 * (sum(NODE_DIMS) + len(NODE_DIMS) + sum(EDGE_DIMS) + len(EDGE_DIMS)) + 4


def features(graphs):
    x = np.empty((len(graphs), WIDTH), dtype=np.float64)
    for row, graph in enumerate(graphs):
        node, edge = graph['node_attr'], graph['edge_attr']
        parts = []
        for array, dims in ((node, NODE_DIMS), (edge, EDGE_DIMS)):
            hist = []
            for j, size in enumerate(dims):
                codes = array[:, j]
                # A separate overflow bin handles unseen integers, including negatives.
                codes = np.where((codes >= 0) & (codes < size), codes, size)
                hist.append(np.bincount(codes, minlength=size + 1).astype(np.float64))
            counts = np.concatenate(hist)
            parts.extend((np.log1p(counts), counts / max(1, len(array))))
        n, e = len(node), len(edge)
        parts.append(np.array([np.log1p(n), np.log1p(e / 2), e / max(1, n),
                               np.log1p(e) / max(1.0, np.log1p(n))]))
        x[row] = np.concatenate(parts)
    return x


def fit(graphs, labels, seed):
    with threadpool_limits(limits=8):
        x = features(graphs)
        scaler = StandardScaler()
        x = scaler.fit_transform(x)
        classifier = LogisticRegression(C=1.0, class_weight='balanced', solver='liblinear',
                                        max_iter=500, random_state=int(seed), tol=1e-4)
        classifier.fit(x, labels)
    return scaler, classifier


def predict(model, graphs):
    if not graphs:
        return np.empty(0, dtype=np.float64)
    scaler, classifier = model
    with threadpool_limits(limits=8):
        return np.asarray(classifier.decision_function(scaler.transform(features(graphs))),
                          dtype=np.float64)
