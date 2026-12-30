"""Trusted data audits and independent pooled scoring: REQ-01/02/05/10.

This module is never copied into the candidate root. No candidate module is
imported here. Binary floating scores use exact integer/exponent transport so
finite long-double scores are not accidentally rejected or tied by float64 casts.
"""
from bisect import bisect_left, bisect_right
from fractions import Fraction
import hashlib
from pathlib import Path
import numpy as np
from sklearn.metrics import roc_auc_score

PRIVATE = {
    'fit_graphs.npz': ('1fa06208d47bbe21c30314c29a89c0c44278e556ddd55210a9928d7c0318da57', 4089712),
    'fit_labels.npy': ('6da23205a68961a5e1ab7c45c52b40f17a2212eafeb268323ef948df67a1a5c9', 37142),
    'test_graphs.npz': ('bf4c3553743b593688f9760cef7f192076a2466139d2b7819712b9ac8048a417', 453771),
    'test_labels.npy': ('506bd8cb74c312727251007be2952f9a05737178f0d30ebb4763d916fe53b734', 4241)
}
PUBLIC = {
    'train_graphs.npz': ('62570129d9f3fcd8f9f8e4d4211e4d248aa2857fc42ab8d96f5d8ec36d883ec2', 3589318),
    'train_labels.npy': ('182e3b83b54d1d7ea4aff687d57124a8e18b1e2954e25536b23c3eae476da881', 33029),
    'dev_graphs.npz': ('54cd3c4b9f13b608900eebd1c88d513ac29e9ad6fb8aa0b97061b9f872e59034', 502555),
    'dev_labels.npy': ('f8e3b38cf8a7e584867230ee1bd6a67a8d06bf1c85803181dca83e2d1b861aca', 4241)
}

class AssetError(RuntimeError):
    pass

class OutputError(RuntimeError):
    pass


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def require(test, reason):
    if not test:
        raise AssetError(reason)


def identities(root, expected):
    out = {}
    for name, (sha, size) in expected.items():
        p = Path(root) / name
        require(p.is_file() and not p.is_symlink(), 'REQ-01:missing_asset')
        require(p.stat().st_size == size and digest(p) == sha, 'REQ-01:asset_identity_mismatch')
        out[name] = {'sha256': sha, 'bytes': size}
    return out


def graph_audit(path, count, nodes, edges):
    with np.load(path, allow_pickle=False) as z:
        require(set(z.files) == {'node_ptr', 'edge_ptr', 'node_attr', 'edge_index', 'edge_attr'}, 'REQ-02:keys')
        a = {k: z[k] for k in z.files}
    require(all(v.dtype == np.dtype('int64') for v in a.values()), 'REQ-02:dtype')
    n, e, ix = a['node_attr'], a['edge_attr'], a['edge_index']
    require(n.shape == (nodes, 9) and e.shape == (edges, 3) and ix.shape == (2, edges), 'REQ-02:shape')
    for key, end in [('node_ptr', nodes), ('edge_ptr', edges)]:
        p = a[key]
        require(p.shape == (count + 1,), 'REQ-02:pointer_shape')
        require(p[0] == 0 and p[-1] == end and np.all(np.diff(p) >= 0), 'REQ-02:pointers')
    for i in range(count):
        nn = int(a['node_ptr'][i + 1] - a['node_ptr'][i])
        lo, hi = map(int, a['edge_ptr'][i:i + 2])
        q, attr = ix[:, lo:hi], e[lo:hi]
        require(q.size == 0 or (q.min() >= 0 and q.max() < nn), 'REQ-02:local_endpoint')
        require((hi - lo) % 2 == 0, 'REQ-02:inverse_count')
        require(np.array_equal(q[:, 0::2], q[::-1, 1::2]), 'REQ-02:inverse_pair')
        require(np.array_equal(attr[0::2], attr[1::2]), 'REQ-02:inverse_attributes')
    return a


def label_audit(path, count, positives):
    y = np.load(path, allow_pickle=False)
    require(y.dtype == np.dtype('int8') and y.shape == (count,), 'REQ-01:labels_shape')
    require(np.all((y == 0) | (y == 1)) and int(y.sum()) == positives, 'REQ-01:labels_values')
    y.setflags(write=False)
    return y


def decode_scores(response, count):
    """Validate the bounded, data-only response; never deserialize Python objects."""
    if not isinstance(response, dict) or response.get('status') != 'predicted':
        raise OutputError('REQ-05:prediction_response')
    if response.get('empty_count') != 0:
        raise OutputError('REQ-05:empty_prediction')
    try:
        dtype = np.dtype(response['dtype'])
        if not np.issubdtype(dtype, np.floating):
            raise ValueError()
        info = np.finfo(dtype)
        precision = int(info.nmant) + 1
        # Bounds derive from the supplied runtime's floating dtypes, not a model tolerance.
        lower = int(info.minexp) - precision + 1
        upper = int(info.maxexp)
        pairs = response['scores']
        if not isinstance(pairs, list) or len(pairs) != count:
            raise ValueError()
        values = []
        for pair in pairs:
            if not isinstance(pair, list) or len(pair) != 2:
                raise ValueError()
            m, e = pair
            if type(m) is not int or type(e) is not int:
                raise ValueError()
            if abs(m).bit_length() > precision or not lower - precision <= e <= upper:
                raise ValueError()
            v = Fraction(m << e, 1) if e >= 0 else Fraction(m, 1 << -e)
            # The worker emits a finite floating number's exact binary representation.
            if abs(v) > Fraction(int(info.max.as_integer_ratio()[0]), int(info.max.as_integer_ratio()[1])):
                raise ValueError()
            values.append(v)
        return values
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise OutputError('REQ-05:malformed_numeric_payload') from exc


def pooled_metrics(labels, values):
    if len(labels) != len(values) or not len(values):
        raise OutputError('REQ-05:alignment_count')
    pos = [v for y, v in zip(labels, values) if int(y) == 1]
    neg = sorted(v for y, v in zip(labels, values) if int(y) == 0)
    if not pos or not neg:
        raise AssetError('REQ-10:auc_requires_both_classes')
    twice_wins, ties = 0, 0
    for v in pos:
        lo, hi = bisect_left(neg, v), bisect_right(neg, v)
        twice_wins += 2 * lo + hi - lo
        ties += hi - lo
    pairs = len(pos) * len(neg)
    auc = twice_wins / (2 * pairs)
    # Independent average-rank U statistic and sklearn cross-check, on exact-score ranks.
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = np.empty(len(values), dtype=np.float64)
    j = 0
    while j < len(order):
        k = j + 1
        while k < len(order) and values[order[k]] == values[order[j]]:
            k += 1
        ranks[order[j:k]] = (j + 1 + k) / 2
        j = k
    y = np.asarray(labels)
    rank_auc = (float(ranks[y == 1].sum()) - len(pos) * (len(pos) + 1) / 2) / pairs
    sk_auc = float(roc_auc_score(y, ranks))
    if abs(auc - rank_auc) > 1e-14 or abs(auc - sk_auc) > 1e-14:
        raise AssetError('REQ-10:independent_scorers_disagree')
    def exact(v):
        # Exact rational strings avoid overflow when diagnostics include long doubles.
        return {'numerator_hex': hex(v.numerator), 'denominator_hex': hex(v.denominator)}
    return {
        'roc_auc': auc, 'sklearn_rank_roc_auc': sk_auc,
        'score_min_exact': exact(min(values)), 'score_max_exact': exact(max(values)),
        'distinct_scores': len(set(values)), 'positive_negative_tie_fraction': ties / pairs,
        'positive_negative_pairs': pairs
    }
