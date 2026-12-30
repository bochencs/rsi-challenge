"""Independent REQ-01/03/06/09 metric implementation; no candidate imports."""
import hashlib
import json
import math

import numpy as np


class InvalidOutput(ValueError):
    pass


def source_identity(manifest):
    raw = json.dumps(manifest, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()
    return {'kind': 'sorted-path-content-manifest-v1',
            'sha256': hashlib.sha256(raw).hexdigest(), 'regular_files': len(manifest), 'files': manifest}


def validate_ids(value, batch, n):
    # JSON integers, not merely values that can be coerced to integers.
    if not isinstance(value, list) or len(value) != batch:
        raise InvalidOutput('REQ-01: output batch shape')
    for row in value:
        if not isinstance(row, list) or len(row) != 10:
            raise InvalidOutput('REQ-01: output width')
        if any(type(x) is not int or x < 0 or x >= n for x in row):
            raise InvalidOutput('REQ-01: integer ID domain')
        if len(set(row)) != 10:
            raise InvalidOutput('REQ-01: duplicate IDs')
    return np.asarray(value, dtype=np.int64)


def validate_array(value, batch, n):
    # Used inside the worker and in ordinary tests. The parent also checks JSON.
    if not isinstance(value, np.ndarray) or value.shape != (batch, 10):
        raise InvalidOutput('REQ-01: materialized ndarray shape')
    if value.dtype.kind not in 'iu':
        raise InvalidOutput('REQ-01: integer ndarray required')
    if np.any(value < 0) or np.any(value >= n):
        raise InvalidOutput('REQ-01: integer ID domain')
    return validate_ids(value.tolist(), batch, n)


def distances(database, queries, ids):
    q = np.asarray(queries, dtype=np.float64)
    x = np.asarray(database[ids], dtype=np.float64)
    numerator = np.sum(x * q[:, None, :], axis=2, dtype=np.float64)
    xn = np.sqrt(np.sum(x * x, axis=2, dtype=np.float64))
    qn = np.sqrt(np.sum(q * q, axis=1, dtype=np.float64))
    if np.any(xn <= 0) or np.any(qn <= 0):
        raise RuntimeError('REQ-03: trusted data contains a zero vector')
    d = 1.0 - np.clip(numerator / (xn * qn[:, None]), -1.0, 1.0)
    if not np.isfinite(d).all():
        raise RuntimeError('REQ-03: nonfinite trusted distance')
    return d


def grade(database, queries, ids, d10, neighbors=None):
    d = distances(database, queries, ids)
    counts = np.sum(d <= np.asarray(d10, dtype=np.float64)[:, None] + 0.001, axis=1)
    intersection = None
    if neighbors is not None:
        intersection = [len(set(a.tolist()) & set(b.tolist())) for a, b in zip(ids, neighbors)]
    return counts.tolist(), intersection


def workload_indices(queries):
    namespace = b'W2-SY09/workload/v0.1'
    ranked = sorted(range(len(queries)), key=lambda i: hashlib.sha256(
        namespace + np.asarray(queries[i], dtype='<f4').tobytes(order='C')).digest())
    half = len(ranked) // 2
    return {'1': ranked[:half], '64': ranked[half:]}


def validate_workloads(workloads, queries, expected):
    if len(queries) != expected or workloads != workload_indices(queries):
        raise RuntimeError('REQ-07: workload binding mismatch')
    flat = workloads['1'] + workloads['64']
    if sorted(flat) != list(range(expected)):
        raise RuntimeError('REQ-07: incomplete or repeated workload')


def summarize(records):
    counts = [x for r in records for x in r['counts']]
    times = np.asarray([r['complete_call_seconds'] for r in records], dtype=np.float64)
    ns = [r['query_count'] for r in records]
    if not counts or not np.isfinite(times).all() or np.any(times <= 0):
        raise RuntimeError('REQ-06/09: missing trusted measurement')
    intersections = [x for r in records for x in (r['intersection_counts'] or [])]
    blocks = []
    # Consecutive blocks; every sample is retained, including the final short block.
    for start in range(0, len(records), 16):
        part = records[start:start + 16]
        elapsed = sum(r['complete_call_seconds'] for r in part)
        size = sum(r['query_count'] for r in part)
        blocks.append({'first_call': start, 'call_count': len(part), 'query_count': size,
                       'seconds_per_query': elapsed / size})
    b = np.asarray([x['seconds_per_query'] for x in blocks])
    return {
        'query_count': len(counts), 'call_count': len(records), 'each_query_once': True,
        'distance_tolerant_recall': float(np.mean(counts) / 10),
        'recall': float(np.mean(counts) / 10),
        'accepted_count_distribution': np.bincount(counts, minlength=11).tolist(),
        'per_query_accepted_counts': counts,
        'id_intersection_recall_diagnostic': float(np.mean(intersections) / 10) if intersections else None,
        'complete_call_seconds': float(times.sum()),
        'complete_call_seconds_per_query': float(times.sum() / sum(ns)),
        'batch_latency_p50_ms': float(np.percentile(times, 50) * 1000),
        'batch_latency_p95_ms': float(np.percentile(times, 95) * 1000),
        'decomposition_seconds': {k: sum(r[k] for r in records) for k in
            ['input_encoding_seconds', 'exchange_seconds', 'output_decode_schema_seconds', 'grading_seconds']},
        'blocks': blocks,
        'block_seconds_per_query_std': float(np.std(b)),
        'block_seconds_per_query_cv': float(np.std(b) / np.mean(b)),
        'calls': [{k: v for k, v in r.items() if k not in ('counts', 'intersection_counts')} for r in records]
    }


def scores(candidate, baseline):
    eligible = all(candidate[m]['distance_tolerant_recall'] >= 0.95 for m in ('1', '64'))
    ratios = {m: baseline[m]['complete_call_seconds_per_query'] /
              candidate[m]['complete_call_seconds_per_query'] for m in ('1', '64')}
    s = math.sqrt(ratios['1'] * ratios['64'])
    if not math.isfinite(s) or s <= 0:
        raise RuntimeError('REQ-06/09: invalid trusted timing ratio')
    return {'quality_eligible': eligible, 'paired_workload_ratios': ratios,
            'unqualified_ratio': s, 'native_score': s if eligible else 0.0,
            'reward': max(0.0, 1.0 - 1.0 / s) if eligible else 0.0}
