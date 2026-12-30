"""Public development evaluator and bounded author-side training utilities.

Evaluate:
  python /workspace/public/develop.py --data-root /workspace/data --submission /submission/student.npz

Initialize an honest, smaller ridge-distilled starter:
  python /workspace/public/develop.py --data-root /workspace/data --submission /submission/student.npz --initialize

Optionally perform actual nonlinear optimizer updates after initialization:
  python /workspace/public/develop.py --data-root /workspace/data --submission /submission/student.npz --initialize --train-epochs 2

Training reads only public corpus/fit text and their pinned teacher arrays. It
never reads development teacher vectors. Default initialization uses at most
512 rows from each of the six corpus/fit sources, rather than claiming to
reproduce an unspecified canonical full-data training cost. Nothing trains on
import. The scoring functions below are also copied into the trusted verifier.

Draft conventions needing author confirmation: BEIR title/text joining and
lexicographic ordering of string document IDs. See the returned unknowns.
"""
import os
for _key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_key] = '4'

import argparse
import hashlib
import io
import json
import math
import stat
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import scipy
import sklearn
from scipy import sparse
from sklearn.feature_extraction.text import HashingVectorizer
from sklearn.linear_model import Ridge
from threadpoolctl import threadpool_limits

TASK_ID = 'W3-DE01'
DOMAINS = ('fiqa', 'scifact', 'nfcorpus')
SHAPES = {'W1': (4096, 128), 'b1': (128,), 'W2': (128, 32), 'b2': (32,)}
CORPUS_SHA = {
    'fiqa': 'b81e8ec0b75b654713caac41632b23bed30dc46e74b6e0384ffad5db98dd5cd8',
    'scifact': '8091b74c9a55a5b6935028677bee77c006b76f238adab2f32de706fb452ffd24',
    'nfcorpus': '0a1e1b175bc203414b5d6b32b807e70245a06ad8275b1bd75bbb1627c63b3a8a',
}
DEV_SHA = {
    'fiqa': 'e93c7c2a37f08a46ac0cab6be682b3de7a8e864e1a34da6a5b1b717ade928cc2',
    'scifact': '0b89b0d4788ee84e96d0f3087ae80bf69d25fbbad3a9044e47ed1c21b585dc4a',
    'nfcorpus': '3c99f930c1d6635c7cb9cee5cce439a091b088e9623a5cf4d0acf45fceea628a',
}
FIT_SHA = {
    'fiqa': '4e736977c3a317c1a5d9dcab1f93cf95970e3fd102a0b542071d3f726ed78449',
    'scifact': '5e74496665bcd4775334cba22a465b84bd243902f2fa309a873f21430bc3e194',
    'nfcorpus': '7493c90c48ec3402c499735db4c6e1bde06a17f780a94a8cf50711abd7dcb489',
}
TEACHER_SHA = {
    ('corpora', 'fiqa'): '1c9c479b3ce0f4ba0b69ec2d9f5063f00ad0fbc173e6ec2bbdcd02fafc8e906f',
    ('corpora', 'scifact'): '17820e6341a6ac5409e471481b2d47e7350b6395d7b9d4258b2415c6d5942410',
    ('corpora', 'nfcorpus'): '869b8d9d64393325be4e76d15c42172494e7fb4d4680017cf7404d25c500ebe8',
    ('fit', 'fiqa'): 'b7c2b9d2e08585254e6bf59a15705a27975351860d8acf3bd095adf366ff398c',
    ('fit', 'scifact'): 'ef009d317b20417b762dfe0448f1b3a9a0bd60834b3a068355a85afb313edd3c',
    ('fit', 'nfcorpus'): '5df700957c1e50f40982d2850cd3661bbed5214493d1c77d6c85446fea650c77',
}


class ArtifactError(Exception):
    def __init__(self, message, requirement='REQ-04', artifact=None):
        super().__init__(message)
        self.requirement = requirement
        self.artifact = artifact


class DataError(Exception):
    def __init__(self, message, requirement='REQ-01'):
        super().__init__(message)
        self.requirement = requirement


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require_runtime():
    if sklearn.__version__ != '1.7.2':
        raise DataError('REQ-02: scikit-learn 1.7.2 is required', 'REQ-02')


def vectorizer():
    return HashingVectorizer(n_features=4096, alternate_sign=False,
        norm='l2', lowercase=True, analyzer='word',
        token_pattern=r'(?u)\b\w\w+\b', ngram_range=(1, 2),
        strip_accents=None, binary=False, dtype=np.float32)


def load_student(path):
    """REQ-03/04: bounded data-only loading, without importing candidate code."""
    identity = None
    def bad(message, requirement='REQ-04'):
        raise ArtifactError(message, requirement, identity)
    try:
        fd = os.open(os.fspath(path), os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
    except OSError:
        bad('REQ-04: submission is missing or is not an accessible regular file')
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_size > 2621440:
            bad('REQ-04: submission must be a regular file of at most 2621440 bytes')
        with os.fdopen(fd, 'rb', closefd=False) as f:
            blob = f.read(2621441)
        if len(blob) > 2621440:
            bad('REQ-04: submission grew beyond the byte limit')
    finally:
        os.close(fd)
    identity = {'sha256': digest(blob), 'bytes': len(blob)}
    result = {}
    try:
        with zipfile.ZipFile(io.BytesIO(blob)) as archive:
            entries = archive.infolist()
            expected = {name + '.npy' for name in SHAPES}
            if len(entries) != 4 or {x.filename for x in entries} != expected:
                bad('REQ-04: NPZ must contain exactly W1.npy, b1.npy, W2.npy, b2.npy')
            if any(x.flag_bits & 1 for x in entries):
                bad('REQ-04: encrypted members are not arrays')
            if sum(x.file_size for x in entries) > 2300000:
                bad('REQ-04: declared uncompressed size exceeds 2300000 bytes')
            for entry in entries:
                with archive.open(entry, 'r') as member:
                    payload = member.read(entry.file_size + 1)
                if len(payload) != entry.file_size:
                    bad('REQ-04: inconsistent ZIP member length')
                stream = io.BytesIO(payload)
                version = np.lib.format.read_magic(stream)
                if version == (1, 0):
                    shape, fortran, dtype = np.lib.format.read_array_header_1_0(stream, max_header_size=4096)
                elif version in ((2, 0), (3, 0)):
                    # Numeric float32 headers have the same ASCII representation
                    # in NPY v2 and v3; structured/object dtypes are rejected below.
                    shape, fortran, dtype = np.lib.format.read_array_header_2_0(stream, max_header_size=4096)
                else:
                    bad('REQ-04: unsupported NPY version')
                name = entry.filename[:-4]
                if tuple(shape) != SHAPES[name]:
                    bad('REQ-03: wrong parameter shape for ' + name, 'REQ-03')
                if dtype.hasobject or dtype.fields is not None or dtype.kind != 'f' or dtype.itemsize != 4:
                    bad('REQ-03: parameters must be float32 arrays', 'REQ-03')
                offset = stream.tell()
                count = math.prod(shape)
                if len(payload) - offset != count * 4:
                    bad('REQ-04: inconsistent NPY payload length')
                array = np.frombuffer(payload, dtype=dtype, count=count, offset=offset)
                array = array.reshape(shape, order='F' if fortran else 'C')
                array = np.array(array, dtype=np.float32, order='C', copy=True)
                if not np.isfinite(array).all():
                    bad('REQ-03: nonfinite parameter in ' + name, 'REQ-03')
                result[name] = array
    except ArtifactError:
        raise
    except (ValueError, OSError, EOFError, zipfile.BadZipFile, NotImplementedError, RuntimeError, OverflowError) as exc:
        bad('REQ-04: malformed NPZ/NPY: ' + type(exc).__name__)
    return result, identity


def encode(texts, model, batch_size=256):
    """REQ-02/03. Float64 arithmetic avoids overflow for finite float32 weights.

    HashingVectorizer still produces the required float32 lexical features.
    Outputs implement the specified epsilon-normalized embedding, including
    zero vectors. No candidate code, IDs, domains, or teacher arrays are inputs.
    """
    result = np.empty((len(texts), 32), dtype=np.float64)
    weights = {name: value.astype(np.float64) for name, value in model.items()}
    hv = vectorizer()
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        x = hv.transform(texts[start:end])
        h = np.asarray(x @ weights['W1']) + weights['b1']
        np.maximum(h, 0, out=h)
        y = h @ weights['W2'] + weights['b2']
        norms = np.linalg.norm(y, axis=1, keepdims=True)
        result[start:end] = y / np.maximum(norms, 1e-8)
    return result


def read_json(path, expected_sha=None):
    try:
        blob = Path(path).read_bytes()
    except OSError as exc:
        raise DataError('REQ-01/06: unavailable evaluator data') from exc
    sha = digest(blob)
    if expected_sha is not None and sha != expected_sha:
        raise DataError('REQ-01: authoritative data checksum mismatch')
    try:
        obj = json.loads(blob)
    except (ValueError, UnicodeError) as exc:
        raise DataError('REQ-01: invalid data JSON') from exc
    return obj, sha


def as_id(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise DataError('REQ-01/05: unsupported identifier representation')
    return str(value)


def record_id(row, aliases):
    values = [as_id(row[key]) for key in aliases if key in row]
    if not values or len(set(values)) != 1:
        raise DataError('REQ-01: missing or conflicting record identifier')
    return values[0]


def text_records(obj, documents=False):
    """Explicit BEIR-style adapters; unsupported structures fail, not guess.

    Accept a record list or ID->record mapping, optionally wrapped in
    corpus/documents or queries. Strings in an ID->text mapping are supported.
    Document title/text are joined with one space and stripped. Queries use
    text, or query when that is their sole text field. Preserve source row order
    here for teacher alignment; sort document IDs only inside the scorer.
    """
    wrappers = ('corpus', 'documents') if documents else ('queries',)
    if isinstance(obj, dict):
        present = [key for key in wrappers if key in obj]
        if len(present) > 1:
            raise DataError('REQ-01: ambiguous data wrapper')
        if present:
            obj = obj[present[0]]
    pairs = []
    if isinstance(obj, list):
        for row in obj:
            if not isinstance(row, dict):
                raise DataError('REQ-01: expected text records')
            aliases = ('id', '_id', 'doc_id') if documents else ('id', '_id', 'query_id')
            pairs.append((record_id(row, aliases), row))
    elif isinstance(obj, dict):
        for key, row in obj.items():
            pairs.append((as_id(key), row))
    else:
        raise DataError('REQ-01: unsupported text JSON schema')
    ids, texts = [], []
    for key, row in pairs:
        if isinstance(row, str):
            text = row
        elif isinstance(row, dict):
            aliases = ('id', '_id', 'doc_id') if documents else ('id', '_id', 'query_id')
            for alias in aliases:
                if alias in row and as_id(row[alias]) != key:
                    raise DataError('REQ-01: conflicting keyed identifier')
            if documents:
                title, body = row.get('title', ''), row.get('text', '')
                if not isinstance(title, str) or not isinstance(body, str) or not ('title' in row or 'text' in row):
                    raise DataError('REQ-01: expected document title/text strings')
                text = (title + ' ' + body).strip()
            else:
                if 'text' in row and 'query' in row and row['text'] != row['query']:
                    raise DataError('REQ-01: conflicting query text fields')
                text = row.get('text', row.get('query'))
                if not isinstance(text, str):
                    raise DataError('REQ-01: expected query text string')
        else:
            raise DataError('REQ-01: unsupported text record')
        ids.append(key)
        texts.append(text)
    if len(set(ids)) != len(ids):
        raise DataError('REQ-01: duplicate text identifiers')
    return ids, texts


def qrel_records(obj):
    if isinstance(obj, dict) and 'qrels' in obj:
        obj = obj['qrels']
    result = {}
    def add(qid, did, rel):
        qid, did = as_id(qid), as_id(did)
        if isinstance(rel, bool) or not isinstance(rel, (int, float)):
            raise DataError('REQ-01/05: nonnumeric relevance')
        rel = float(rel)
        if not math.isfinite(rel) or rel < 0:
            raise DataError('REQ-01/05: unsupported relevance values')
        bucket = result.setdefault(qid, {})
        if did in bucket and bucket[did] != rel:
            raise DataError('REQ-01: conflicting relevance judgments')
        bucket[did] = rel
    if isinstance(obj, dict):
        for qid, judgments in obj.items():
            if not isinstance(judgments, dict):
                raise DataError('REQ-01: expected query->document->relevance mapping')
            for did, rel in judgments.items():
                add(qid, did, rel)
    elif isinstance(obj, list):
        for row in obj:
            if not isinstance(row, dict):
                raise DataError('REQ-01: expected qrel records')
            qid = record_id(row, ('query_id', 'qid'))
            did = record_id(row, ('corpus_id', 'doc_id', 'docid'))
            fields = [row[k] for k in ('score', 'relevance', 'rel') if k in row]
            if not fields or any(value != fields[0] for value in fields):
                raise DataError('REQ-01: missing or conflicting relevance field')
            add(qid, did, fields[0])
    else:
        raise DataError('REQ-01: unsupported qrel JSON schema')
    return result


def load_corpora(root):
    corpora, evidence = {}, {}
    for domain in DOMAINS:
        obj, sha = read_json(Path(root) / (domain + '.json'), CORPUS_SHA[domain])
        corpora[domain] = text_records(obj, documents=True)
        evidence['corpora/' + domain + '.json'] = sha
    if sum(len(value[0]) for value in corpora.values()) != 66454:
        raise DataError('REQ-01: corpus document count mismatch')
    return corpora, evidence


def load_development(root):
    root = Path(root)
    corpora, evidence = load_corpora(root / 'corpora')
    queries, qrels = {}, {}
    for domain in DOMAINS:
        obj, sha = read_json(root / 'dev' / (domain + '.json'), DEV_SHA[domain])
        queries[domain] = text_records(obj)
        if isinstance(obj, list):
            qrels[domain] = qrel_records({row['query_id']: row['qrels'] for row in obj})
        elif isinstance(obj, dict) and 'qrels' in obj:
            qrels[domain] = qrel_records(obj['qrels'])
        else:
            raise DataError('REQ-01: development query records must include qrels')
        evidence['dev/' + domain + '.json'] = sha
    return corpora, queries, qrels, evidence


def load_private(corpus_root, private_root):
    corpora, evidence = load_corpora(corpus_root)
    queries, qrels = {}, {}
    for domain in DOMAINS:
        query_obj, query_sha = read_json(Path(private_root) / 'queries' / (domain + '.json'))
        qrel_obj, qrel_sha = read_json(Path(private_root) / 'qrels' / (domain + '.json'))
        queries[domain] = text_records(query_obj)
        qrels[domain] = qrel_records(qrel_obj)
        evidence['queries/' + domain + '.json'] = query_sha
        evidence['qrels/' + domain + '.json'] = qrel_sha
    return corpora, queries, qrels, evidence


def gain(relevance):
    try:
        value = math.expm1(math.log(2.0) * relevance)
    except OverflowError as exc:
        raise DataError('REQ-05: relevance gain overflows') from exc
    if not math.isfinite(value):
        raise DataError('REQ-05: nonfinite relevance gain')
    return value


def ndcg_at_10(ranked_ids, judgments):
    """REQ-05: IDCG includes all known positive judgments, even off-corpus."""
    discounts = [math.log2(rank + 1) for rank in range(1, 11)]
    ideal = sorted((rel for rel in judgments.values() if rel > 0), reverse=True)[:10]
    idcg = sum(gain(rel) / discounts[index] for index, rel in enumerate(ideal))
    if idcg == 0:
        return 0.0
    dcg = sum(gain(judgments.get(docid, 0.0)) / discounts[index]
              for index, docid in enumerate(ranked_ids[:10]))
    return dcg / idcg


def score_model(model, corpora, queries, qrels):
    """REQ-02/03/05/06: exhaustive domain retrieval, not reranking."""
    require_runtime()
    metrics, counts = {}, {}
    with threadpool_limits(limits=4):
        for domain in DOMAINS:
            ids, texts = corpora[domain]
            if not ids:
                raise DataError('REQ-01/05: empty corpus')
            # Stable score sorting after ascending string-ID sorting implements
            # the stated draft tie convention without inspecting labels.
            order = sorted(range(len(ids)), key=lambda i: ids[i])
            sorted_ids = [ids[i] for i in order]
            doc_embeddings = encode([texts[i] for i in order], model)
            query_ids, query_texts = queries[domain]
            if not query_ids:
                raise DataError('REQ-05/06: a domain has no evaluation queries', 'REQ-06')
            query_embeddings = encode(query_texts, model)
            total = 0.0
            for start in range(0, len(query_ids), 32):
                similarities = query_embeddings[start:start + 32] @ doc_embeddings.T
                for offset, scores in enumerate(similarities):
                    top = np.argsort(-scores, kind='stable')[:10]
                    ranked = [sorted_ids[int(i)] for i in top]
                    qid = query_ids[start + offset]
                    total += ndcg_at_10(ranked, qrels[domain].get(qid, {}))
            metrics[domain] = total / len(query_ids)
            counts[domain] = len(query_ids)
    return {'macro_ndcg_at_10': sum(metrics.values()) / len(DOMAINS),
            'per_domain_ndcg_at_10': metrics, 'query_counts': counts,
            'direction': 'higher', 'units': '0 to 1',
            'aggregation': 'unweighted mean of three domain mean query nDCG@10 values'}


def execution_evidence(start, data_hashes=None):
    return {'elapsed_seconds': time.perf_counter() - start,
            'clock': 'time.perf_counter; diagnostic only, not a scored timing claim',
            'numpy': np.__version__, 'scipy': scipy.__version__,
            'scikit_learn': sklearn.__version__, 'thread_cap': 4,
            'candidate_code_executed': False,
            'input_sha256': data_hashes or {},
            'evaluator_sha256': digest(Path(__file__).read_bytes())}


def evaluate_development(data_root, submission):
    start = time.perf_counter()
    artifact = None
    try:
        model, artifact = load_student(submission)
        corpora, queries, qrels, hashes = load_development(data_root)
        metrics = score_model(model, corpora, queries, qrels)
        return {'task_id': TASK_ID, 'valid': True, 'failure_category': None,
                'requirements': ['REQ-01', 'REQ-02', 'REQ-03', 'REQ-04', 'REQ-05', 'REQ-06'],
                'metrics': metrics, 'artifact': artifact,
                'execution': execution_evidence(start, hashes)}
    except ArtifactError as exc:
        return {'task_id': TASK_ID, 'valid': False, 'failure_category': 'invalid_artifact',
                'requirements': [exc.requirement], 'message': str(exc),
                'metrics': None, 'artifact': exc.artifact,
                'execution': execution_evidence(start)}
    except DataError as exc:
        return {'task_id': TASK_ID, 'valid': None, 'failure_category': 'data_or_runtime_error',
                'requirements': [exc.requirement], 'message': str(exc),
                'metrics': None, 'artifact': artifact,
                'execution': execution_evidence(start)}


def training_rows(data_root, rows_per_source):
    """Public-only, bounded, balanced source sampling. No development labels."""
    root = Path(data_root)
    sources = []
    for kind in ('corpora', 'fit'):
        for domain in DOMAINS:
            sha = CORPUS_SHA[domain] if kind == 'corpora' else FIT_SHA[domain]
            obj, _ = read_json(root / kind / (domain + '.json'), sha)
            _, texts = text_records(obj, documents=(kind == 'corpora'))
            teacher_path = root / 'embeddings' / kind / (domain + '.npy')
            try:
                raw = teacher_path.read_bytes()
            except OSError as exc:
                raise DataError('REQ-01: missing public training teacher array') from exc
            if digest(raw) != TEACHER_SHA[(kind, domain)]:
                raise DataError('REQ-01: training teacher checksum mismatch')
            teacher = np.load(io.BytesIO(raw), allow_pickle=False)
            if teacher.shape != (len(texts), 384) or teacher.dtype != np.float32 or not np.isfinite(teacher).all():
                raise DataError('REQ-01: teacher array/text alignment or dtype mismatch')
            count = min(rows_per_source, len(texts))
            if count < 32:
                raise DataError('REQ-01: insufficient rows for documented starter')
            indices = np.linspace(0, len(texts) - 1, count, dtype=np.int64)
            x = vectorizer().transform([texts[int(i)] for i in indices])
            sources.append((x, teacher[indices].astype(np.float64)))
    return sources


def initialize_and_train(args):
    """Author utility, not scoring. PCA/ridge are derived from public targets.

    A linear 32-output ridge map is represented exactly by 32 positive and
    32 negative ReLU channels. Remaining channels are zero, not random weak
    weights. Optional Adam updates optimize both layers with a public teacher
    squared-error target, balanced over corpus/fit and the three domains.
    """
    require_runtime()
    start = time.perf_counter()
    with threadpool_limits(limits=4):
        sources = training_rows(args.data_root, args.init_rows_per_source)
        teacher = np.vstack([t for _, t in sources])
        center = teacher.mean(axis=0)
        centered = teacher - center
        covariance = centered.T @ centered
        _, axes = np.linalg.eigh(covariance)
        axes = axes[:, -32:][:, ::-1].copy()
        # Deterministic sign choice does not change the PCA subspace.
        for col in range(32):
            pivot = int(np.argmax(np.abs(axes[:, col])))
            if axes[pivot, col] < 0:
                axes[:, col] *= -1
        target_sources = [(x, ((t - center) @ axes).astype(np.float32)) for x, t in sources]
        all_x = sparse.vstack([x for x, _ in target_sources], format='csr')
        all_t = np.vstack([t for _, t in target_sources])
        ridge = Ridge(alpha=1.0, fit_intercept=True, solver='lsqr', tol=1e-5, max_iter=200)
        ridge.fit(all_x, all_t)
        linear = ridge.coef_.T.astype(np.float32)
        intercept = np.asarray(ridge.intercept_, dtype=np.float32)
        model = {name: np.zeros(shape, dtype=np.float32) for name, shape in SHAPES.items()}
        model['W1'][:, :32] = linear
        model['W1'][:, 32:64] = -linear
        model['b1'][:32] = intercept
        model['b1'][32:64] = -intercept
        model['W2'][:32] = np.eye(32, dtype=np.float32)
        model['W2'][32:64] = -np.eye(32, dtype=np.float32)
        moments = {name: np.zeros_like(value) for name, value in model.items()}
        variances = {name: np.zeros_like(value) for name, value in model.items()}
        rng = np.random.default_rng(431)
        updates = 0
        optimizer_start = time.perf_counter()
        for _epoch in range(args.train_epochs):
            for _step in range(args.steps_per_epoch):
                if time.perf_counter() - optimizer_start >= args.train_seconds:
                    break
                batches, targets = [], []
                for x, t in target_sources:
                    indices = rng.integers(0, x.shape[0], size=16)
                    batches.append(x[indices])
                    targets.append(t[indices])
                x = sparse.vstack(batches, format='csr')
                target = np.vstack(targets)
                pre = np.asarray(x @ model['W1']) + model['b1']
                h = np.maximum(pre, 0)
                prediction = h @ model['W2'] + model['b2']
                dy = (2.0 / prediction.size) * (prediction - target)
                dh = (dy @ model['W2'].T) * (pre > 0)
                gradients = {
                    'W2': h.T @ dy + 1e-5 * model['W2'],
                    'b2': dy.sum(axis=0),
                    'W1': np.asarray(x.T @ dh) + 1e-5 * model['W1'],
                    'b1': dh.sum(axis=0),
                }
                updates += 1
                for name in model:
                    g = gradients[name].astype(np.float32)
                    moments[name] *= 0.9
                    moments[name] += 0.1 * g
                    variances[name] *= 0.999
                    variances[name] += 0.001 * g * g
                    m = moments[name] / (1.0 - 0.9 ** updates)
                    v = variances[name] / (1.0 - 0.999 ** updates)
                    model[name] -= args.learning_rate * m / (np.sqrt(v) + 1e-8)
                if not all(np.isfinite(value).all() for value in model.values()):
                    raise DataError('REQ-03: author training diverged; no submission written', 'REQ-03')
            if time.perf_counter() - optimizer_start >= args.train_seconds:
                break
        destination = Path(args.submission)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with destination.open('wb') as f:
            np.savez(f, **model)
        _, identity = load_student(destination)
    return {'task_id': TASK_ID, 'operation': 'public_pca_ridge_initialization_and_optional_adam',
            'artifact': identity, 'rows': sum(x.shape[0] for x, _ in sources),
            'rows_per_source_cap': args.init_rows_per_source,
            'optimizer_updates': updates, 'epochs_requested': args.train_epochs,
            'elapsed_seconds': time.perf_counter() - start,
            'evaluation_performed': False,
            'note': 'Training diagnostics are not reward evidence; no quality improvement is claimed.'}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', required=True)
    parser.add_argument('--submission', required=True)
    parser.add_argument('--initialize', action='store_true')
    parser.add_argument('--init-rows-per-source', type=int, default=512)
    parser.add_argument('--train-epochs', type=int, default=0)
    parser.add_argument('--steps-per-epoch', type=int, default=12)
    parser.add_argument('--train-seconds', type=float, default=600.0)
    parser.add_argument('--learning-rate', type=float, default=0.001)
    args = parser.parse_args()
    if not (64 <= args.init_rows_per_source <= 4096 and 0 <= args.train_epochs <= 20
            and 1 <= args.steps_per_epoch <= 256 and 1 <= args.train_seconds <= 3600
            and 1e-6 <= args.learning_rate <= 0.01):
        parser.error('training arguments exceed documented bounds')
    if args.train_epochs and not args.initialize:
        parser.error('--train-epochs requires --initialize; this utility always starts with its documented ridge fit')
    if args.initialize:
        try:
            result = initialize_and_train(args)
        except DataError as exc:
            result = {'task_id': TASK_ID, 'operation': 'training', 'failure_category': 'data_or_training_error',
                      'requirements': [exc.requirement], 'message': str(exc)}
            print(json.dumps(result, allow_nan=False, sort_keys=True))
            return 2
    else:
        result = evaluate_development(args.data_root, args.submission)
    print(json.dumps(result, allow_nan=False, sort_keys=True))
    if result.get('valid', True) is None:
        return 2
    return 0 if result.get('valid', True) else 1


if __name__ == '__main__':
    raise SystemExit(main())
