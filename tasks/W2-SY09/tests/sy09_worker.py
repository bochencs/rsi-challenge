"""Worker entry point. All submission execution stays behind the supplied boundary."""
import hashlib
import importlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

sys.path.insert(0, '/runner')
from data_protocol import Channel
from sy09_metric import validate_array
from sy09_affinity import apply_worker_affinity

channel = Channel()

# This bootstrap is deliberately distinct from candidate setup/import failures.
import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits
import faiss

model = None
module = None
database = None
training = None
limit = None
mode = None


def pools(n):
    global limit
    os.environ.update({k: str(n) for k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS',
        'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'BLIS_NUM_THREADS')})
    limit = threadpool_limits(limits=n)
    faiss.omp_set_num_threads(n)


def writable_source():
    target = Path('/tmp/source')
    shutil.copytree('/submission', target)
    for p in target.rglob('*'):
        p.chmod(0o755 if p.is_dir() or p.stat().st_mode & 0o111 else 0o644)
    target.chmod(0o755)
    os.chdir(target)
    sys.path.insert(0, str(target))
    return target


while True:
    try:
        request = json.loads(channel.receive())
    except EOFError:
        break
    try:
        op = request['op']
        if op == 'hello':
            channel.send({'ok': True, 'protocol': 'W2-SY09/worker/v1'})
            continue
        if op == 'initialize':
            mode = request['mode']
            pools(8)
            database = np.load('/input/database.npy', mmap_mode='r', allow_pickle=False)
            training = np.load('/input/development_queries.npy', mmap_mode='r', allow_pickle=False)
            if mode == 'candidate':
                target = writable_source()
                setup = target / 'setup.sh'
                if setup.exists():
                    subprocess.run(['/bin/sh', str(setup)], cwd=target, check=True,
                                   stdin=subprocess.DEVNULL, stdout=sys.stderr, stderr=sys.stderr)
                module = importlib.import_module('candidate')
                if not callable(getattr(module, 'build', None)):
                    raise TypeError('REQ-01: missing build')
            elif mode == 'baseline':
                sys.path.insert(0, '/input/baseline-public')
                module = importlib.import_module('baseline_cache')
            else:
                raise ValueError('invalid trusted mode')
            channel.send({'ok': True})
        elif op == 'build':
            if mode == 'candidate':
                model = module.build(database, training, int(request['seed']))
            else:
                model = module.load_baseline(database, '/input/baseline-public', '/input/baseline-cache')
            if not callable(getattr(model, 'search', None)):
                raise TypeError('REQ-01: missing search')
            pools(1)
            channel.send({'ok': True})
        elif op == 'pin_search':
            channel.send(apply_worker_affinity(request))
        elif op == 'search':
            # Thread pools were pinned once after build, before the timed phase.
            q = np.ascontiguousarray(request['queries'], dtype=np.float32)
            q.flags.writeable = False
            before = hashlib.sha256(q.tobytes()).digest()
            result = model.search(q, k=10)
            ids = validate_array(result, len(q), len(database))
            if hashlib.sha256(q.tobytes()).digest() != before:
                raise ValueError('REQ-01: query input mutation')
            channel.send({'ok': True, 'ids': ids.tolist()})
        elif op == 'diagnostics':
            channel.send({'ok': True, 'threadpools_worker_reported': threadpool_info(),
                          'faiss_threads_worker_reported': faiss.omp_get_max_threads()})
        else:
            raise ValueError('unknown trusted operation')
    except BaseException as exc:
        # Do not forward candidate-controlled exception prose into private feedback.
        channel.send({'ok': False, 'error_type': type(exc).__name__})
