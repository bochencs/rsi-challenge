#!/usr/bin/env python3
"""Independent R1/R2/R5 scorer. No candidate Python is imported or executed.

The query adapter follows the actual authoritative construction schema.
"""
import argparse
import ast
from dataclasses import dataclass
import hashlib
import io
import json
import math
import os
from pathlib import Path
import stat
import struct
import time
import zipfile
import zlib

# R4: bound scientific-library parallelism before importing NumPy.
for _key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS',
             'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[_key] = '8'
import numpy as np

HERE = Path(__file__).resolve().parent
LIMIT = 32 * 1024 * 1024
NAMES = ('user_factors', 'item_factors', 'history_factors', 'item_bias',
         'position_weights', 'rating_weights')
DEV_DIGEST = '95ccaaa4e3b3d8f6e8324d17b423bdec267c61e044083dcf670fa8cd016a047a'


class InvalidSubmission(Exception):
    pass


class TrustedFailure(Exception):
    def __init__(self, category):
        self.category = category
        super().__init__(category)


@dataclass(frozen=True)
class Query:
    """Internal representation, NOT a proposed public JSONL schema.

    history contains (item index, integer rating, timestamp), oldest first.
    seen is the complete set of earlier observations, not just the history.
    """
    user: int
    timestamp: int
    history: tuple
    seen: frozenset
    relevant: frozenset


def decode_query(record):
    # Authoritative asset-construction JSONL schema; labels are trusted data.
    try:
        if not isinstance(record, dict) or set(record) != {'user', 'timestamp', 'history', 'excluded', 'relevant'}:
            raise ValueError('query keys')
        if not all(isinstance(record[k], list) for k in ('history','excluded','relevant')):
            raise ValueError('query lists')
        return Query(record['user'], record['timestamp'], tuple(tuple(e) for e in record['history']),
                     frozenset(record['excluded']), frozenset(record['relevant']))
    except (TypeError, KeyError, ValueError) as exc:
        raise TrustedFailure('corrupt_asset') from exc


def snapshot_model(path):
    """R2/R5: one bounded snapshot; subsequent scoring never reopens the file."""
    try:
        fd = os.open(path, os.O_RDONLY | os.O_NONBLOCK)
    except FileNotFoundError as exc:
        raise InvalidSubmission('R2: missing model') from exc
    with os.fdopen(fd, 'rb') as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode):
            raise InvalidSubmission('R2: model must be a regular NPZ file')
        if info.st_size > LIMIT:
            raise InvalidSubmission('R2: compressed artifact exceeds 32 MiB')
        blob = stream.read(LIMIT + 1)
    if len(blob) > LIMIT:
        raise InvalidSubmission('R2: artifact exceeds 32 MiB')
    return blob


def parse_npy(blob):
    """R2: inspect bounded headers before constructing arrays; never unpickle."""
    if len(blob) < 10 or blob[:6] != b'\x93NUMPY':
        raise InvalidSubmission('R2: invalid NPY signature')
    version = tuple(blob[6:8])
    if version == (1, 0):
        start = 10
        length = struct.unpack('<H', blob[8:10])[0]
        encoding = 'latin1'
    elif version in ((2, 0), (3, 0)):
        if len(blob) < 12:
            raise InvalidSubmission('R2: truncated NPY header')
        start = 12
        length = struct.unpack('<I', blob[8:12])[0]
        encoding = 'utf8' if version == (3, 0) else 'latin1'
    else:
        raise InvalidSubmission('R2: unsupported NPY version')
    end = start + length
    if end > len(blob):
        raise InvalidSubmission('R2: truncated NPY header')
    header = ast.literal_eval(blob[start:end].decode(encoding).strip())
    if not isinstance(header, dict) or set(header) != {'descr', 'fortran_order', 'shape'}:
        raise InvalidSubmission('R2: invalid NPY header fields')
    shape = header['shape']
    if not isinstance(shape, tuple) or len(shape) not in (1, 2):
        raise InvalidSubmission('R2: invalid array rank')
    if any(type(v) is not int or v <= 0 for v in shape):
        raise InvalidSubmission('R2: invalid array dimensions')
    if type(header['fortran_order']) is not bool:
        raise InvalidSubmission('R2: invalid NPY array order')
    dtype = np.dtype(header['descr'])
    if dtype.kind != 'f' or dtype.itemsize != 4 or dtype.fields is not None:
        raise InvalidSubmission('R2: arrays must be float32')
    count = math.prod(shape)
    if count * 4 != len(blob) - end:
        raise InvalidSubmission('R2: NPY payload length mismatch')
    array = np.frombuffer(blob, dtype=dtype, count=count, offset=end)
    array = array.reshape(shape, order='F' if header['fortran_order'] else 'C')
    if not np.isfinite(array).all():
        raise InvalidSubmission('R2: nonfinite model array')
    return array


def load_model(blob, nitems):
    """R2: exact unique members, bounded expansion, exact shapes and dtype."""
    if len(blob) > LIMIT:
        raise InvalidSubmission('R2: artifact exceeds 32 MiB')
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            members = archive.infolist()
            expected = {name + '.npy' for name in NAMES}
            if len(members) != len(expected) or {m.filename for m in members} != expected:
                raise InvalidSubmission('R2: NPZ must contain exactly six unique arrays')
            if sum(m.file_size for m in members) > LIMIT:
                raise InvalidSubmission('R2: expanded artifact exceeds 32 MiB')
            arrays = {}
            consumed = 0
            for member in members:
                with archive.open(member, 'r') as stream:
                    data = stream.read(LIMIT - consumed + 1)
                consumed += len(data)
                if consumed > LIMIT or len(data) != member.file_size:
                    raise InvalidSubmission('R2: invalid expanded artifact size')
                arrays[member.filename[:-4]] = parse_npy(data)
        user = arrays['user_factors']
        if user.ndim != 2 or user.shape[0] != 6040 or not 16 <= user.shape[1] <= 256:
            raise InvalidSubmission('R2: invalid user factor shape')
        d = user.shape[1]
        shapes = {'user_factors': (6040, d), 'item_factors': (nitems, d),
                  'history_factors': (nitems, d), 'item_bias': (nitems,),
                  'position_weights': (50,), 'rating_weights': (5,)}
        if any(arrays[k].shape != shapes[k] for k in NAMES):
            raise InvalidSubmission('R2: inconsistent model shapes')
        # R2: convert before multiplication, summation, and matrix operations.
        return {name: arrays[name].astype(np.float64) for name in NAMES}
    except InvalidSubmission:
        raise
    except (ValueError, TypeError, SyntaxError, UnicodeError, EOFError,
            zipfile.BadZipFile, NotImplementedError, RuntimeError,
            struct.error, zlib.error, OverflowError, RecursionError) as exc:
        raise InvalidSubmission('R2: malformed NPZ/NPY') from exc


def validate_query(q, nitems):
    """R1/R2: consistency checks on trusted decoded data, not candidate checks."""
    def integer(v):
        return type(v) is int

    def item(v):
        return integer(v) and 0 <= v < nitems

    if not isinstance(q, Query):
        raise TrustedFailure('corrupt_asset')
    if not integer(q.user) or not 0 <= q.user < 6040 or not integer(q.timestamp):
        raise TrustedFailure('corrupt_asset')
    if not isinstance(q.history, tuple) or len(q.history) > 50:
        raise TrustedFailure('corrupt_asset')
    if not isinstance(q.seen, frozenset) or not isinstance(q.relevant, frozenset):
        raise TrustedFailure('corrupt_asset')
    if not q.relevant or not all(item(v) for v in q.seen | q.relevant):
        raise TrustedFailure('corrupt_asset')
    if q.seen & q.relevant:
        raise TrustedFailure('corrupt_asset')
    previous = None
    for event in q.history:
        if not isinstance(event, tuple) or len(event) != 3:
            raise TrustedFailure('corrupt_asset')
        i, r, t = event
        if not item(i) or not integer(r) or not 1 <= r <= 5 or not integer(t):
            raise TrustedFailure('corrupt_asset')
        if t >= q.timestamp or (previous is not None and t < previous) or i not in q.seen:
            raise TrustedFailure('corrupt_asset')
        previous = t


def query_vector(model, query):
    # R2: history positions are right-aligned in the 50-position vector.
    m = len(query.history)
    vector = model['user_factors'][query.user].copy()
    if m:
        items = np.asarray([event[0] for event in query.history], dtype=np.int64)
        ratings = np.asarray([event[1] - 1 for event in query.history], dtype=np.int64)
        weights = model['position_weights'][50 - m:] * model['rating_weights'][ratings]
        history = np.sum(weights[:, None] * model['history_factors'][items], axis=0,
                         dtype=np.float64)
        vector += history / max(1.0, float(np.sum(np.abs(weights), dtype=np.float64)))
    return vector


def rank_query(model, query):
    # R1/R2: score every catalog item; exclude all seen items, not only last 50.
    scores = model['item_factors'] @ query_vector(model, query) + model['item_bias']
    if not np.isfinite(scores).all():
        raise TrustedFailure('numerical_error')
    if query.seen:
        scores[np.fromiter(query.seen, dtype=np.int64)] = -np.inf
    indices = np.arange(scores.size, dtype=np.int64)
    order = np.lexsort((indices, -scores))
    # Do not recommend excluded items if fewer than 20 candidates remain.
    return order[np.isfinite(scores[order])][:20]


def query_metrics(ranking, relevant):
    # R1: binary gain, IDCG capped at 20, full relevant-set recall denominator.
    discounts = 1.0 / np.log2(np.arange(2, 22, dtype=np.float64))
    hits = np.asarray([int(item) in relevant for item in ranking], dtype=np.float64)
    dcg = float(np.sum(hits * discounts[:len(hits)], dtype=np.float64))
    idcg = float(np.sum(discounts[:min(20, len(relevant))], dtype=np.float64))
    return dcg / idcg, float(np.sum(hits)) / len(relevant)


def evaluate_queries(model, queries, deadline):
    ndcg, recall = [], []
    nitems = model['item_bias'].size
    with np.errstate(over='raise', invalid='raise', divide='raise'):
        for query in queries:
            if time.monotonic() >= deadline:
                raise TrustedFailure('time_limit')
            validate_query(query, nitems)
            n, r = query_metrics(rank_query(model, query), query.relevant)
            ndcg.append(n)
            recall.append(r)
    if not ndcg:
        raise TrustedFailure('corrupt_asset')
    if time.monotonic() >= deadline:
        raise TrustedFailure('time_limit')
    return ndcg, recall


def read_metadata(path):
    try:
        metadata = json.loads(Path(path).read_text(encoding='utf8'))
        expected = {'n_users': 6040, 'n_items': 3633, 'train_rows': 700144,
                    'cutoff_train': 974862386, 'cutoff_dev': 976422054,
                    'max_history': 50, 'source_rows': 1000209}
        if not isinstance(metadata, dict):
            raise ValueError('R3: metadata is not an object')
        if any(type(metadata.get(k)) is not int or metadata[k] != v for k, v in expected.items()):
            raise ValueError('R3: metadata mismatch')
        ids = metadata['catalog_original_ids']
        if (not isinstance(ids, list) or len(ids) != metadata['n_items']
                or any(type(v) is not int for v in ids)
                or ids != sorted(set(ids)) or metadata['score_metric'] != 'ndcg@20'):
            raise ValueError('R3: invalid metadata')
        return metadata
    except FileNotFoundError as exc:
        raise TrustedFailure('missing_asset') from exc
    except (ValueError, TypeError, KeyError, UnicodeError) as exc:
        raise TrustedFailure('corrupt_asset') from exc


def read_queries(path, digest, query_count, relevant_count):
    # R3/R5: checksums are caller-supplied authoritative identities, not generated
    # expectations. Private expectations are supplied only by the final wrapper.
    try:
        blob = Path(path).read_bytes()
    except FileNotFoundError as exc:
        raise TrustedFailure('missing_asset') from exc
    if hashlib.sha256(blob).hexdigest() != digest:
        raise TrustedFailure('corrupt_asset')
    try:
        records = [json.loads(line) for line in blob.decode('utf8').splitlines()]
    except (ValueError, UnicodeError) as exc:
        raise TrustedFailure('corrupt_asset') from exc
    if len(records) != query_count:
        raise TrustedFailure('corrupt_asset')
    queries = [decode_query(record) for record in records]
    if sum(len(q.relevant) for q in queries) != relevant_count:
        raise TrustedFailure('corrupt_asset')
    return queries


def run_evaluation(submission, metadata_path, query_path, *, digest,
                   query_count, relevant_count, seconds):
    started = time.monotonic()
    result = {'task_id': 'W6-R02', 'validity': None, 'failure_category': None,
              'native_metrics': {'ndcg_at_20': None, 'recall_at_20': None},
              'reward': None, 'artifact_identity': {'sha256': None},
              'execution': {'wall_seconds': None, 'evaluated_queries': 0},
              'sufficient_statistics': {'per_query_ndcg': [], 'per_query_recall': []}}
    status = 3
    try:
        if not math.isfinite(seconds) or seconds <= 0:
            raise TrustedFailure('invalid_configuration')
        metadata = read_metadata(metadata_path)
        snapshot = snapshot_model(submission)
        result['artifact_identity']['sha256'] = hashlib.sha256(snapshot).hexdigest()
        model = load_model(snapshot, metadata['n_items'])
        queries = read_queries(query_path, digest, query_count, relevant_count)
        ndcg, recall = evaluate_queries(model, queries, started + seconds)
        mean_ndcg = math.fsum(ndcg) / len(ndcg)
        mean_recall = math.fsum(recall) / len(recall)
        result.update(validity=True, failure_category='valid', reward=mean_ndcg)
        result['native_metrics'] = {'ndcg_at_20': mean_ndcg, 'recall_at_20': mean_recall}
        result['sufficient_statistics'] = {'per_query_ndcg': ndcg, 'per_query_recall': recall}
        result['execution']['evaluated_queries'] = len(ndcg)
        status = 0
    except InvalidSubmission:
        result.update(validity=False, failure_category='invalid_submission', reward=0.0)
        status = 0
    except TrustedFailure as exc:
        result['failure_category'] = exc.category
    except FloatingPointError:
        result['failure_category'] = 'numerical_error'
    except MemoryError:
        result['failure_category'] = 'resource_error'
    except OSError:
        result['failure_category'] = 'infrastructure_error'
    except Exception:
        # R5: implementation failures never become candidate zeros; no hidden
        # record values or traceback are included in machine feedback.
        result['failure_category'] = 'internal_error'
    result['execution']['wall_seconds'] = time.monotonic() - started
    return result, status


def write_result(path, result):
    # The caller must place final output in a trusted, auditor-only directory.
    text = json.dumps(result, allow_nan=False, separators=(',', ':')) + '\n'
    if path is None:
        print(text, end='')
    else:
        Path(path).write_text(text, encoding='utf8')


def main():
    parser = argparse.ArgumentParser(description='R1/R2 public development evaluator')
    parser.add_argument('--submission', required=True)
    parser.add_argument('--output')
    parser.add_argument('--data-root', type=Path, default=HERE / 'data')
    parser.add_argument('--seconds', type=float, default=1100)
    args = parser.parse_args()
    result, status = run_evaluation(
        args.submission, args.data_root / 'metadata.json', args.data_root / 'dev.jsonl',
        digest=DEV_DIGEST, query_count=1317, relevant_count=2076, seconds=args.seconds)
    try:
        write_result(args.output, result)
    except OSError:
        return 3
    return status


if __name__ == '__main__':
    raise SystemExit(main())
