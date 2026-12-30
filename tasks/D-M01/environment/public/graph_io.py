"""Public, target-free graph loader. No downloads or implicit edge expansion."""
from pathlib import Path
import numpy as np

KEYS = {'node_ptr', 'edge_ptr', 'node_attr', 'edge_index', 'edge_attr'}


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def load_graphs(path):
    with np.load(Path(path), allow_pickle=False) as z:
        _require(set(z.files) == KEYS, 'unexpected graph archive keys')
        a = {k: z[k] for k in KEYS}
    for key, value in a.items():
        _require(value.dtype == np.dtype('int64'), key + ' must be int64')
    n, e = a['node_attr'], a['edge_attr']
    ix, nptr, eptr = a['edge_index'], a['node_ptr'], a['edge_ptr']
    _require(n.ndim == 2 and n.shape[1] == 9, 'node_attr shape')
    _require(e.ndim == 2 and e.shape[1] == 3, 'edge_attr shape')
    _require(ix.shape == (2, len(e)), 'edge_index shape')
    _require(nptr.ndim == eptr.ndim == 1 and len(nptr) == len(eptr) and len(nptr) >= 1,
             'pointer shape')
    for ptr, total in ((nptr, len(n)), (eptr, len(e))):
        _require(ptr[0] == 0 and ptr[-1] == total, 'pointer boundaries')
        _require(bool(np.all(ptr[1:] >= ptr[:-1])), 'pointer ordering')
    for value in a.values():
        value.setflags(write=False)
    graphs = []
    for i in range(len(nptr) - 1):
        na = n[nptr[i]:nptr[i + 1]]
        ei = ix[:, eptr[i]:eptr[i + 1]]
        ea = e[eptr[i]:eptr[i + 1]]
        _require(ei.size == 0 or (int(ei.min()) >= 0 and int(ei.max()) < len(na)),
                 'graph-local endpoint out of bounds')
        graphs.append({'node_attr': na, 'edge_index': ei, 'edge_attr': ea})
    return graphs


def load_labels(path, expected_count=None, expected_positives=None):
    y = np.load(Path(path), allow_pickle=False)
    _require(y.dtype == np.dtype('int8') and y.ndim == 1, 'label dtype/shape')
    _require(bool(np.all((y == 0) | (y == 1))), 'nonbinary label')
    if expected_count is not None:
        _require(len(y) == expected_count, 'label count')
    if expected_positives is not None:
        _require(int(y.sum()) == expected_positives, 'positive count')
    y.setflags(write=False)
    return y
