"""Trusted public control cache construction/loading; not a query runner."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import time

import faiss
import numpy as np

from control import Control, build_for_config, qualify_versions


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def configuration(document):
    entry = document['selected']
    return {'build': entry['build'], 'search': entry['search']}


def load_baseline(database_vectors, public_dir='/task/public', cache_dir='/task/baseline-control'):
    """Call in the trusted baseline worker before the timed request loop.

    Then use the returned object's search through the SAME parent/worker ABI
    as the candidate. Calling this object directly in the parent is not the
    specified baseline measurement.
    """
    qualify_versions()
    public, cache = Path(public_dir), Path(cache_dir)
    document = json.loads((public / 'baseline.json').read_text())
    meta = json.loads((cache / 'cache.json').read_text())
    if meta['baseline_json_sha256'] != sha256(public / 'baseline.json'):
        raise RuntimeError('Control selection/cache mismatch')
    if meta['control_source_sha256'] != sha256(public / 'control.py'):
        raise RuntimeError('Control source/cache mismatch')
    if meta['index_sha256'] != sha256(cache / 'index.faiss'):
        raise RuntimeError('Control cache checksum mismatch')
    assets = json.loads((public / 'assets.json').read_text())
    if meta['database_sha256'] != assets['derived']['database.npy']['sha256']:
        raise RuntimeError('Database identity/cache mismatch')
    index = faiss.read_index(str(cache / 'index.faiss'))
    if index.d != 100 or index.ntotal != len(database_vectors):
        raise RuntimeError('Control cache dimensions mismatch')
    return Control(database_vectors, index, configuration(document))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('operation', choices=['build', 'starter'])
    parser.add_argument('--public', required=True)
    parser.add_argument('--data')
    parser.add_argument('--output', required=True)
    args = parser.parse_args()
    public, output = Path(args.public), Path(args.output)
    document = json.loads((public / 'baseline.json').read_text())
    if document['status'] != 'selected_from_complete_development_grid':
        raise RuntimeError('No selected qualified control')
    output.mkdir(parents=True, exist_ok=True)
    if args.operation == 'starter':
        shutil.copyfile(public / 'control.py', output / 'control.py')
        (output / 'baseline_config.json').write_text(json.dumps(configuration(document), indent=2) + '\n')
        return
    if args.data is None:
        parser.error('--data is required for build')
    if (output / 'index.faiss').exists() or (output / 'cache.json').exists():
        raise RuntimeError('Refusing to overwrite a control cache')
    data = Path(args.data)
    database = np.load(data / 'database.npy', mmap_mode='r', allow_pickle=False)
    queries = np.load(data / 'development_queries.npy', mmap_mode='r', allow_pickle=False)
    database_hash = sha256(data / 'database.npy')
    assets = json.loads((public / 'assets.json').read_text())
    if database_hash != assets['derived']['database.npy']['sha256']:
        raise RuntimeError('Wrong database')
    start = time.perf_counter()
    model = build_for_config(database, queries, int(document['build_seed']), configuration(document))
    seconds = time.perf_counter() - start
    faiss.write_index(model.index, str(output / 'index.faiss'))
    meta = {
        'schema': 'W2-SY09/control-cache/v1',
        'baseline_json_sha256': sha256(public / 'baseline.json'),
        'control_source_sha256': sha256(public / 'control.py'),
        'database_sha256': database_hash,
        'index_sha256': sha256(output / 'index.faiss'),
        'index_bytes': (output / 'index.faiss').stat().st_size,
        'image_cache_build_seconds': seconds,
        'note': 'Measured image construction, not the development selection record or candidate setup/build receipt.'
    }
    (output / 'cache.json').write_text(json.dumps(meta, indent=2) + '\n')


if __name__ == '__main__':
    main()
