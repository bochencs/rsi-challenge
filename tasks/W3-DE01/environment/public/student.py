"""Public text adapter, trusted network math, and development-only evaluation."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '4'

import argparse
import io
import json
from pathlib import Path
import zipfile

import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer
from threadpoolctl import threadpool_limits

DOMAINS = ('fiqa', 'nfcorpus', 'scifact')
SHAPES = {'W1': (4096, 128), 'b1': (128,), 'W2': (128, 32), 'b2': (32,)}


def vectorizer():
    return HashingVectorizer(n_features=4096, alternate_sign=False, norm='l2',
        lowercase=True, analyzer='word', token_pattern=r'(?u)\b\w\w+\b',
        ngram_range=(1, 2), strip_accents=None, binary=False, dtype=np.float32)


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def _one(record, keys, label, required=True):
    found = [record[k] for k in keys if k in record]
    if not found:
        if required:
            raise ValueError('Missing ' + label)
        return None
    if any(value != found[0] for value in found[1:]):
        raise ValueError('Conflicting aliases for ' + label)
    return found[0]


def _id(value):
    if isinstance(value, bool) or not isinstance(value, (str, int)):
        raise ValueError('IDs must be strings or integers')
    return str(value)


def records(root, kind):
    """Read supported public JSON containers; never reorder or discard rows."""
    if kind not in ('corpora', 'queries'):
        raise ValueError(kind)
    container_keys = ('documents', 'corpus', 'corpora') if kind == 'corpora' else ('queries',)
    value = root
    if isinstance(root, dict):
        present = [k for k in container_keys if k in root]
        if len(present) > 1:
            raise ValueError('Ambiguous record containers')
        if present:
            value = root[present[0]]
        elif any(k in root for k in ('qrels', 'metadata', 'dataset', 'schema_version')):
            raise ValueError('Expected a named record container')
    entries = []
    if isinstance(value, list):
        entries = [(None, r) for r in value]
    elif isinstance(value, dict):
        entries = list(value.items())
    else:
        raise ValueError('Expected a record list or ID-keyed mapping')
    ids, texts = [], []
    id_keys = ('_id', 'id', 'doc_id', 'document_id', 'corpus_id') if kind == 'corpora' else ('_id', 'id', 'query_id', 'qid')
    text_keys = ('text', 'contents', 'body') if kind == 'corpora' else ('text', 'query')
    for mapping_id, row in entries:
        if isinstance(row, str) and mapping_id is not None:
            rid, text = mapping_id, row
        elif isinstance(row, dict):
            rid = _one(row, id_keys, 'record ID', required=mapping_id is None)
            if rid is None:
                rid = mapping_id
            elif mapping_id is not None and _id(rid) != _id(mapping_id):
                raise ValueError('Mapping key and record ID disagree')
            text = _one(row, text_keys, 'text')
            if not isinstance(text, str):
                raise ValueError('Text must be a string')
            if kind == 'corpora':
                title = row.get('title', '')
                if title is None:
                    title = ''
                if not isinstance(title, str):
                    raise ValueError('Title must be a string')
                text = (title + ' ' + text).strip()
        else:
            raise ValueError('Unsupported record representation')
        ids.append(_id(rid))
        texts.append(text)
    if not ids or len(set(ids)) != len(ids):
        raise ValueError('Empty data or duplicate IDs')
    return ids, texts


def read_records(path, kind):
    return records(read_json(path), kind)


def read_qrels(path):
    root = read_json(path)
    if isinstance(root, list):
        value = {str(row['query_id']): row['qrels'] for row in root}
    elif isinstance(root, dict) and 'qrels' in root:
        value = root['qrels']
    else:
        raise ValueError('Expected qrels in query JSON: ' + str(path))
    result = {}

    def add(qid, did, rel):
        qid, did = _id(qid), _id(did)
        if isinstance(rel, bool) or not isinstance(rel, (int, float)):
            raise ValueError('Relevance must be numeric')
        rel = float(rel)
        if not np.isfinite(rel) or rel < 0:
            raise ValueError('Invalid relevance')
        bucket = result.setdefault(qid, {})
        if did in bucket:
            raise ValueError('Duplicate qrel')
        bucket[did] = rel

    if isinstance(value, dict):
        for qid, judgments in value.items():
            if not isinstance(judgments, dict):
                raise ValueError('Expected qrels[query_id][document_id]')
            for did, rel in judgments.items():
                add(qid, did, rel)
    elif isinstance(value, list):
        for row in value:
            if not isinstance(row, dict):
                raise ValueError('Expected qrel records')
            add(_one(row, ('query_id', 'qid'), 'qrel query ID'),
                _one(row, ('corpus_id', 'doc_id', 'document_id'), 'qrel document ID'),
                _one(row, ('score', 'relevance', 'rel'), 'relevance'))
    else:
        raise ValueError('Unsupported qrels representation')
    return result


def check_arrays(model):
    if set(model) != set(SHAPES):
        raise ValueError('Expected exactly W1, b1, W2, b2')
    for name, shape in SHAPES.items():
        a = model[name]
        if a.shape != shape or a.dtype != np.dtype('float32') or not np.isfinite(a).all():
            raise ValueError('Invalid array ' + name)
    return model


def load_model(path):
    path = Path(path)
    if path.stat().st_size > 2621440:
        raise ValueError('NPZ exceeds file size limit')
    with zipfile.ZipFile(path) as z:
        infos = z.infolist()
        names = [i.filename for i in infos]
        if len(names) != 4 or set(names) != {k + '.npy' for k in SHAPES}:
            raise ValueError('Unexpected or duplicate NPZ members')
        if sum(i.file_size for i in infos) > 2300000:
            raise ValueError('NPZ exceeds uncompressed size limit')
        if any(i.flag_bits & 1 for i in infos):
            raise ValueError('Encrypted NPZ is not supported')
        model = {k: np.load(io.BytesIO(z.read(k + '.npy')), allow_pickle=False) for k in SHAPES}
    return check_arrays(model)


def save_model(path, model):
    check_arrays(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        np.savez(f, **model)
    load_model(tmp)
    os.replace(tmp, path)


def normalize(y):
    return y / np.maximum(np.sqrt(np.sum(y * y, axis=1, keepdims=True)), np.float32(1e-8))


def forward(x, model):
    h = np.maximum(x @ model['W1'] + model['b1'], np.float32(0))
    return normalize(h @ model['W2'] + model['b2'])


def encode(texts, model, batch_size=256):
    out = np.empty((len(texts), 32), dtype=np.float32)
    v = vectorizer()
    for start in range(0, len(texts), batch_size):
        end = min(start + batch_size, len(texts))
        out[start:end] = forward(v.transform(texts[start:end]), model)
    return out


def evaluate(model_path, data):
    """Use the identical trusted development/final scoring implementation."""
    from develop import load_student, load_development, score_model
    model, _ = load_student(model_path)
    corpora, queries, qrels, _ = load_development(data)
    return score_model(model, corpora, queries, qrels)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    validate = sub.add_parser('validate')
    validate.add_argument('--model', required=True)
    dev = sub.add_parser('evaluate')
    dev.add_argument('--model', required=True)
    dev.add_argument('--data', default='/workspace/data')
    args = parser.parse_args(argv)
    with threadpool_limits(limits=4):
        if args.command == 'validate':
            from develop import load_student
            load_student(args.model)
            print(json.dumps({'valid': True, 'parameters': 528544}))
        else:
            print(json.dumps(evaluate(args.model, args.data), sort_keys=True))


if __name__ == '__main__':
    main()
