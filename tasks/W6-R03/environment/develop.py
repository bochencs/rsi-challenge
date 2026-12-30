import argparse
import errno
import hashlib
import json
import math
import os
from pathlib import Path
import stat
import sys
import time

import numpy as np

TASK_ID = 'W6-R03'
HERE = Path(__file__).resolve().parent
MAX_BYTES = 16 * 1024 * 1024
SPLITS = {
    'dev': (235259, 2000, 'eec5042b7690ec551e4295ff71f2ac003d9daa3bd67fc597ed433c39a0963b1c'),
    'final': (241521, 2000, 'de751f998a6e4bd4f6e04414c630d1fd95e01fcc8994918507fef261457cf5c3'),
}


class InvalidSubmission(Exception):
    def __init__(self, category, message):
        super().__init__(message)
        self.category = category


class InfrastructureError(Exception):
    pass


def require(condition, message):
    if not condition:
        raise InvalidSubmission('model_schema', 'R3: ' + message)


def number(x):
    require(type(x) in (int, float), 'expected a JSON number')
    try:
        y = float(x)
    except (OverflowError, ValueError):
        raise InvalidSubmission('model_schema', 'R3: number not representable as finite float64')
    require(math.isfinite(y), 'nonfinite number')
    return y


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        require(key not in result, 'duplicate object key')
        result[key] = value
    return result


def reject_constant(value):
    raise InvalidSubmission('model_schema', 'R3: nonfinite JSON constant')


def validate_model(model):
    require(type(model) is dict, 'model must be an object')
    require(set(model) == {'schema_version', 'base_score', 'linear', 'trees'}, 'incorrect model keys')
    require(type(model['schema_version']) is int and model['schema_version'] == 1, 'schema_version must be integer 1')
    number(model['base_score'])
    require(type(model['linear']) is list and len(model['linear']) == 136, 'linear must have 136 entries')
    for x in model['linear']:
        number(x)
    require(type(model['trees']) is list and len(model['trees']) <= 512, 'too many trees or wrong tree container')
    fields = {'left', 'right', 'feature', 'threshold', 'value'}
    for tree in model['trees']:
        require(type(tree) is dict and set(tree) == fields, 'incorrect tree keys')
        require(all(type(tree[k]) is list for k in fields), 'tree fields must be arrays')
        n = len(tree['left'])
        require(1 <= n <= 511 and all(len(tree[k]) == n for k in fields), 'incorrect tree array lengths')
        for i in range(n):
            left, right, feature = (tree[k][i] for k in ('left', 'right', 'feature'))
            require(all(type(x) is int for x in (left, right, feature)), 'indices and features must be integers')
            number(tree['threshold'][i])
            number(tree['value'][i])
            if left == -1 and right == -1:
                require(feature == -1, 'leaf feature must be -1')
            else:
                require(0 <= left < n and 0 <= right < n and 0 <= feature < 136, 'invalid internal node')
        visited = set()
        stack = [(0, 0)]
        while stack:
            node, depth = stack.pop()
            require(node not in visited, 'cycle or shared child')
            require(depth <= 8, 'tree depth exceeds 8 edges from root')
            visited.add(node)
            if tree['left'][node] != -1:
                stack.append((tree['left'][node], depth + 1))
                stack.append((tree['right'][node], depth + 1))
        require(len(visited) == n, 'unreachable nodes')
    return model


def parse_model(blob):
    require(len(blob) <= MAX_BYTES, 'artifact exceeds 16 MiB')
    try:
        text = blob.decode('utf-8')
        model = json.loads(text, object_pairs_hook=unique_object, parse_constant=reject_constant)
        return validate_model(model)
    except InvalidSubmission:
        raise
    except (UnicodeError, ValueError, RecursionError, OverflowError):
        raise InvalidSubmission('model_schema', 'R3: malformed or excessively nested JSON')


def read_artifact(path):
    # R3: data only. Never follow a submitted symlink into verifier assets,
    # execute a submission, import from its directory, or deserialize pickle.
    flags = os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK
    try:
        fd = os.open(path, flags)
    except OSError as exc:
        if exc.errno in (errno.ENOENT, errno.ENOTDIR, errno.ELOOP, errno.EACCES):
            raise InvalidSubmission('artifact', 'R3: model artifact is missing or not readable as a regular data file')
        raise InfrastructureError('R6: artifact storage could not be opened') from exc
    with os.fdopen(fd, 'rb') as handle:
        info = os.fstat(handle.fileno())
        require(stat.S_ISREG(info.st_mode), 'artifact must be a regular data file')
        require(info.st_size <= MAX_BYTES, 'artifact exceeds 16 MiB')
        blob = handle.read(MAX_BYTES + 1)
    require(len(blob) <= MAX_BYTES, 'artifact exceeds 16 MiB')
    return blob


def load_data(path, split):
    # R1/R4: hashes come from the caller's approved derived split inventory.
    # The same open file is hashed and then decoded; candidate copies are never used.
    expected_docs, expected_queries, expected_sha = SPLITS[split]
    try:
        with open(path, 'rb') as handle:
            digest = hashlib.sha256()
            while True:
                chunk = handle.read(1024 * 1024)
                if not chunk:
                    break
                digest.update(chunk)
            actual_sha = digest.hexdigest()
            if actual_sha != expected_sha:
                raise InfrastructureError('R1/R4: trusted split checksum mismatch')
            handle.seek(0)
            with np.load(handle, allow_pickle=False) as archive:
                # The supplied contract does not fix the dev/final label field name.
                # Accept either conventional name, but never silently resolve ambiguity.
                names = [k for k in ('relevance', 'labels') if k in archive.files]
                if len(names) != 1:
                    raise InfrastructureError('R1/R4: trusted archive needs one unambiguous relevance or labels field')
                x = archive['features'].copy()
                offsets = archive['offsets'].copy()
                query_ids = archive['query_ids'].copy()
                relevance = archive[names[0]].copy()
    except InfrastructureError:
        raise
    except Exception as exc:
        raise InfrastructureError('R1/R4: trusted split could not be read') from exc
    if x.shape != (expected_docs, 136) or x.dtype != np.dtype('float32'):
        raise InfrastructureError('R1: incorrect trusted feature shape or dtype')
    if not np.isfinite(x).all() or np.any(x < 0) or np.any(x > 1):
        raise InfrastructureError('R1: invalid trusted normalized features')
    if offsets.dtype != np.dtype('int64') or offsets.shape != (expected_queries + 1,):
        raise InfrastructureError('R1: incorrect trusted offsets')
    if offsets[0] != 0 or offsets[-1] != expected_docs or np.any(np.diff(offsets) <= 0):
        raise InfrastructureError('R1: invalid trusted query partition')
    if query_ids.dtype != np.dtype('int64') or query_ids.shape != (expected_queries,) or len(np.unique(query_ids)) != expected_queries:
        raise InfrastructureError('R1: incorrect trusted query identities')
    if relevance.shape != (expected_docs,) or relevance.dtype.kind not in 'iuf':
        raise InfrastructureError('R1/R4: incorrect trusted relevance shape or dtype')
    if not np.isfinite(relevance).all() or np.any(relevance < 0) or np.any(relevance > 4) or np.any(relevance != np.floor(relevance)):
        raise InfrastructureError('R1/R4: invalid original MSLR relevance grades')
    return x, offsets, query_ids, relevance.astype(np.int64), actual_sha


def predict(model, x):
    # R3: interpretation is implemented here, not delegated to submitted code.
    x64 = np.asarray(x, dtype=np.float64)
    with np.errstate(over='ignore', invalid='ignore'):
        scores = float(model['base_score']) + x64 @ np.asarray(model['linear'], dtype=np.float64)
        for tree in model['trees']:
            left = np.asarray(tree['left'], dtype=np.int64)
            right = np.asarray(tree['right'], dtype=np.int64)
            feature = np.asarray(tree['feature'], dtype=np.int64)
            threshold = np.asarray(tree['threshold'], dtype=np.float64)
            value = np.asarray(tree['value'], dtype=np.float64)
            nodes = np.zeros(len(x64), dtype=np.int64)
            while True:
                active = np.flatnonzero(left[nodes] != -1)
                if not len(active):
                    break
                current = nodes[active]
                goes_left = x64[active, feature[current]] <= threshold[current]
                nodes[active] = np.where(goes_left, left[current], right[current])
            scores += value[nodes]
    if not np.isfinite(scores).all():
        raise InvalidSubmission('nonfinite_scores', 'R3/R4: rank scores must be finite float64')
    return scores


def ranking_metrics(scores, relevance, offsets, query_ids):
    # R4: full-catalog ranking, descending score, stable original row order.
    discounts = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))
    per_query = []
    for q, qid in enumerate(query_ids):
        lo, hi = int(offsets[q]), int(offsets[q + 1])
        labels = relevance[lo:hi]
        order = np.argsort(-scores[lo:hi], kind='stable')[:20]
        gains = np.exp2(labels[order].astype(np.float64)) - 1.0
        ideal = np.exp2(np.sort(labels)[::-1][:20].astype(np.float64)) - 1.0
        row = {'query_id': int(qid), 'documents': hi - lo}
        for k in (10, 20):
            n = min(k, hi - lo)
            dcg = float(np.dot(gains[:n], discounts[:n]))
            idcg = float(np.dot(ideal[:n], discounts[:n]))
            row['dcg_at_' + str(k)] = dcg
            row['idcg_at_' + str(k)] = idcg
            row['ndcg_at_' + str(k)] = dcg / idcg if idcg > 0 else 0.0
        per_query.append(row)
    metrics = {}
    sums = {}
    for k in (10, 20):
        key = 'ndcg_at_' + str(k)
        sums[key] = math.fsum(row[key] for row in per_query)
        metrics[key] = sums[key] / len(per_query)
    return metrics, {'query_count': len(per_query), 'sum_query_ndcg': sums, 'per_query': per_query}


def evaluate(submission, data_path, split='dev'):
    start = time.perf_counter()
    result = {
        'task_id': TASK_ID,
        'validity': None,
        'failure_category': None,
        'native_metrics': {'ndcg_at_10': None, 'ndcg_at_20': None},
        'reward': None,
        'artifact_identity': {'sha256': None},
        'execution': {'wall_seconds': None, 'split': split, 'candidate_code_executed': False, 'data_sha256': None},
        'evaluated_queries': 0,
        'sufficient_statistics': {'query_count': 0, 'sum_query_ndcg': {}, 'per_query': []},
    }
    exit_code = 0
    try:
        # Missing/corrupt authoritative data is infrastructure, not a fabricated zero,
        # including when the submission is also invalid.
        x, offsets, query_ids, relevance, data_sha = load_data(data_path, split)
        result['execution']['data_sha256'] = data_sha
        blob = read_artifact(submission)
        result['artifact_identity']['sha256'] = hashlib.sha256(blob).hexdigest()
        model = parse_model(blob)
        scores = predict(model, x)
        metrics, sufficient = ranking_metrics(scores, relevance, offsets, query_ids)
        result.update(validity=True, native_metrics=metrics, reward=metrics['ndcg_at_10'],
                      evaluated_queries=len(query_ids), sufficient_statistics=sufficient)
    except InvalidSubmission as exc:
        result.update(validity=False, reward=0.0, failure_category=exc.category, failure_detail=str(exc))
    except InfrastructureError as exc:
        result.update(failure_category='infrastructure', failure_detail=str(exc))
        exit_code = 3
    except KeyboardInterrupt:
        result.update(failure_category='cancelled', failure_detail='R4/R6: evaluation cancelled')
        exit_code = 3
    except Exception:
        # Do not expose private array values or interpreter tracebacks in feedback.
        result.update(failure_category='infrastructure', failure_detail='R4/R6: unexpected trusted evaluator failure')
        exit_code = 3
    result['execution']['wall_seconds'] = time.perf_counter() - start
    return result, exit_code


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + '.tmp')
    with open(temporary, 'w', encoding='utf-8') as handle:
        json.dump(value, handle, allow_nan=False, separators=(',', ':'))
        handle.write('\n')
    os.replace(temporary, path)


def main():
    parser = argparse.ArgumentParser(description='R1-R4 public development evaluator; no submitted code is executed.')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--output')
    parser.add_argument('--data', default=str(HERE / 'data' / 'dev.npz'))
    args = parser.parse_args()
    result, status = evaluate(args.submission, args.data, 'dev')
    try:
        if args.output:
            write_json(args.output, result)
        else:
            print(json.dumps(result, allow_nan=False, separators=(',', ':')))
    except (OSError, ValueError):
        print('R4/R6: could not publish development result', file=sys.stderr)
        return 3
    return status


if __name__ == '__main__':
    raise SystemExit(main())
