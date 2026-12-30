"""Fail-closed public asset checks. This is neither a scorer nor a grader."""
import hashlib
import json
from pathlib import Path

import numpy as np

from control import matrix, norms64, qualify_versions
from baseline_cache import sha256


ROOT = Path('/task')
SOURCE = '544af1d5e84e112cd4749571dcfd8ca109818a572f850af75a3a09e093a953c4'


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def main():
    qualify_versions()
    public = ROOT / 'public'
    assets = json.loads((public / 'assets.json').read_text())
    require(assets['source']['sha256'] == SOURCE and assets['source']['bytes'] == 485413888, 'Wrong locked source identity')
    require(assets['inspection']['finite_nonzero'] is True, 'Source inspection incomplete')
    require(assets['split']['namespace'] == 'W2-SY09/query-split/v1', 'Wrong split namespace')
    require(assets['split']['counts'] == [2000, 2000, 6000], 'Wrong split counts')
    require(assets['split']['duplicate_check_passed'] is True, 'Duplicate-group check incomplete')
    require(assets['split']['frozen_before_scoring'] is True, 'Split must be frozen before scoring')
    require(assets['metric_commit'] == '2e081ad32c1eccab72dcb739ad886c310b90f715', 'Metric provenance mismatch')
    require(assets['exact_labels']['independently_qualified'] is True and bool(assets['exact_labels']['evidence_ids']), 'Exact-label qualification missing')
    require(assets['licensing']['resolved'] is True and bool(assets['licensing']['notices']), 'Resolved source/data notices missing')
    require(all(isinstance(s, str) and s.strip() for s in assets['licensing']['notices']), 'Notices must contain text')
    arrays = {}
    shapes = {'database.npy': [1183514, 100], 'development_queries.npy': [2000, 100], 'development_d10.npy': [2000]}
    for name, shape in shapes.items():
        path = ROOT / 'data' / name
        item = assets['derived'][name]
        require(sha256(path) == item['sha256'], 'Derived checksum mismatch: ' + name)
        x = np.load(path, mmap_mode='r', allow_pickle=False)
        require(list(x.shape) == shape and item['shape'] == shape, 'Wrong full-scale shape: ' + name)
        expected = np.dtype('float64') if name == 'development_d10.npy' else np.dtype('float32')
        require(x.dtype == expected and item['dtype'] == str(expected), 'Wrong dtype: ' + name)
        if x.ndim == 2:
            matrix(x)
            norms64(x)
        else:
            require(np.isfinite(x).all() and np.all((x >= 0) & (x <= 2)), 'Invalid development distances')
        arrays[name] = x
    queries = arrays['development_queries.npy']
    canonical = [np.asarray(q, dtype='<f4').tobytes(order='C') for q in queries]
    require(len(set(canonical)) == 2000, 'Duplicate development vectors')
    order = sorted(range(2000), key=lambda i: hashlib.sha256(b'W2-SY09/workload/v0.1' + canonical[i]).digest())
    workload = json.loads((public / 'workload.json').read_text())
    require(workload['batch1'] == order[:1000] and workload['batch64'] == order[1000:], 'Wrong development workload')
    lock = json.loads((public / 'environment.lock').read_text())
    require(lock['status'] == 'pinned_with_existing_runtime_evidence', 'Pinned actual runtime evidence missing')
    require(lock['runtime_evidence']['data_image_state'] == 'prepared', 'Actual data-image/import evidence missing')
    require(bool(lock['runtime_evidence']['worker_evidence_sha256']), 'Existing worker evidence missing')
    baseline = json.loads((public / 'baseline.json').read_text())
    require(baseline['status'] == 'selected_from_complete_development_grid', 'Baseline selection missing')
    require(baseline['build_seed'] == 1729, 'Build seed mismatch')
    require(baseline['public_input_sha256'] == {name: assets['derived'][name]['sha256'] for name in shapes}, 'Selection used different public inputs')
    require(baseline['workload_sha256'] == sha256(public / 'workload.json'), 'Selection used different workload')
    require(baseline['control_source_sha256'] == sha256(public / 'control.py'), 'Selection used different source')
    require(bool(baseline['runtime_identity']['hardware']), 'Actual full-grid hardware observations missing')
    require(bool(baseline['qualification_evidence_ids']), 'Existing runtime applicability references missing')
    require((public / 'evaluate.py').is_file(), 'Independent public evaluator missing')


if __name__ == '__main__':
    main()
