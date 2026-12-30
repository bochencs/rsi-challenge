"""Pinned public control implementations. No labels or external state are used."""
import copy
import importlib.metadata
import platform

import faiss
import numpy as np
from threadpoolctl import threadpool_limits


def qualify_versions():
    expected = {'numpy': '2.2.6', 'faiss-cpu': '1.12.0', 'packaging': '25.0', 'threadpoolctl': '3.6.0'}
    if platform.python_version() != '3.12.3':
        raise RuntimeError('Python 3.12.3 is required')
    for name, version in expected.items():
        if importlib.metadata.version(name) != version:
            raise RuntimeError('Dependency mismatch: ' + name)


def matrix(x, rows=None):
    if not isinstance(x, np.ndarray) or x.dtype != np.float32 or x.ndim != 2 or x.shape[1] != 100 or not x.flags.c_contiguous:
        raise ValueError('Expected C-contiguous float32[:,100]')
    if rows is not None and len(x) != rows:
        raise ValueError('Unexpected row count')
    return x


def norms64(x):
    out = np.empty(len(x), dtype=np.float64)
    for start in range(0, len(x), 32768):
        v = np.array(x[start:start + 32768], dtype=np.float64, order='C')
        if not np.isfinite(v).all():
            raise ValueError('Nonfinite vector')
        out[start:start + len(v)] = np.sqrt(np.einsum('ij,ij->i', v, v))
    if np.any(out <= 0):
        raise ValueError('Zero vector')
    return out


def normalized32(x, norms=None):
    if norms is None:
        norms = norms64(x)
    out = np.empty(x.shape, dtype=np.float32)
    for start in range(0, len(x), 32768):
        stop = min(start + 32768, len(x))
        out[start:stop] = np.asarray(x[start:stop], dtype=np.float64) / norms[start:stop, None]
    return out


def exact_top(database, norms, query, k):
    """Full-data fallback for an insufficient approximate candidate set."""
    q = np.asarray(query, dtype=np.float64)
    qnorm = float(np.sqrt(np.dot(q, q)))
    ids = np.empty(0, dtype=np.int64)
    scores = np.empty(0, dtype=np.float64)
    for start in range(0, len(database), 32768):
        stop = min(start + 32768, len(database))
        x = np.asarray(database[start:stop], dtype=np.float64)
        s = np.clip((x @ q) / (norms[start:stop] * qnorm), -1.0, 1.0)
        take = min(k, len(s))
        local = np.argpartition(-s, take - 1)[:take]
        ids = np.concatenate((ids, local.astype(np.int64) + start))
        scores = np.concatenate((scores, s[local]))
        order = np.lexsort((ids, -scores))[:k]
        ids, scores = ids[order], scores[order]
    return ids


class Control:
    def __init__(self, database, index, config, norms=None):
        self.database = matrix(database)
        self.norms = norms64(database) if norms is None else norms
        self.index = index
        self.config = copy.deepcopy(config)
        self._single_thread_limit = threadpool_limits(limits=1)
        faiss.omp_set_num_threads(1)
        self.configure_search(config['search'])

    def configure_search(self, settings):
        self.config['search'] = copy.deepcopy(settings)
        if self.config['build']['kind'] == 'hnsw':
            self.index.hnsw.efSearch = int(settings['ef_search'])
        else:
            faiss.extract_index_ivf(self.index).nprobe = int(settings['nprobe'])

    def rerank(self, query, candidate_ids, k=10):
        ids = np.unique(np.asarray(candidate_ids, dtype=np.int64))
        ids = ids[(ids >= 0) & (ids < len(self.database))]
        if len(ids) < k:
            return exact_top(self.database, self.norms, query, k)
        q = np.asarray(query, dtype=np.float64)
        x = np.asarray(self.database[ids], dtype=np.float64)
        qnorm = float(np.sqrt(np.dot(q, q)))
        scores = np.clip((x @ q) / (self.norms[ids] * qnorm), -1.0, 1.0)
        return ids[np.lexsort((ids, -scores))[:k]]

    def search(self, query_batch, k=10):
        matrix(query_batch)
        if k != 10:
            raise ValueError('This task requires k=10')
        faiss.omp_set_num_threads(1)
        q = normalized32(query_batch)
        if self.config['build']['kind'] == 'hnsw' and self.config['search'].get('mode') == 'direct_top10':
            # HNSWFlat already compares full normalized vectors. Its mature
            # control path must not pay an unnecessary Python reranking loop.
            _, ids = self.index.search(q, 10)
            return np.ascontiguousarray(ids, dtype=np.int64)
        count = min(len(self.database), max(10, int(self.config['search']['rerank'])))
        _, ids = self.index.search(q, count)
        result = np.empty((len(q), 10), dtype=np.int64)
        for row in range(len(q)):
            result[row] = self.rerank(query_batch[row], ids[row])
        return np.ascontiguousarray(result)


def build_for_config(database_vectors, public_training_queries, seed, config):
    qualify_versions()
    database = matrix(database_vectors)
    matrix(public_training_queries)
    if len(database) < 10:
        raise ValueError('At least ten database rows are required')
    b = config['build']
    with threadpool_limits(limits=8):
        faiss.omp_set_num_threads(8)
        norms = norms64(database)
        x = normalized32(database, norms)
        if b['kind'] == 'hnsw':
            index = faiss.IndexHNSWFlat(100, int(b['M']), faiss.METRIC_INNER_PRODUCT)
            index.hnsw.efConstruction = int(b['ef_construction'])
            index.hnsw.rng = faiss.RandomGenerator(int(seed))
            index.add(x)
        elif b['kind'] == 'opq_ivfpq':
            m = int(b['pq_m'])
            nbits = int(b['pq_bits'])
            opq = faiss.OPQMatrix(100, m)
            opq.niter = int(b['opq_iterations'])
            opq.niter_pq = int(b['pq_iterations'])
            opq.niter_pq_0 = int(b['pq_iterations'])
            opq.max_train_points = int(b['training_rows'])
            opq.pq = faiss.ProductQuantizer(100, m, nbits)
            opq.pq.cp.seed = int(seed)
            opq.pq.cp.niter = int(b['pq_iterations'])
            opq.pq.cp.min_points_per_centroid = 1
            coarse = faiss.IndexFlatIP(100)
            ivf = faiss.IndexIVFPQ(coarse, 100, int(b['nlist']), m, nbits, faiss.METRIC_INNER_PRODUCT)
            ivf.by_residual = True
            ivf.use_precomputed_table = 0
            ivf.cp.seed = int(seed)
            ivf.cp.niter = int(b['coarse_iterations'])
            ivf.cp.min_points_per_centroid = 1
            ivf.cp.max_points_per_centroid = 256
            ivf.pq.cp.seed = int(seed)
            ivf.pq.cp.niter = int(b['pq_iterations'])
            ivf.pq.cp.min_points_per_centroid = 1
            index = faiss.IndexPreTransform(opq, ivf)
            count = min(len(x), int(b['training_rows']))
            sample_ids = np.sort(np.random.default_rng(int(seed)).choice(len(x), count, replace=False))
            training = np.ascontiguousarray(x[sample_ids])
            index.train(training)
            index.add(x)
        else:
            raise ValueError('Unknown control kind')
        if index.ntotal != len(database):
            raise RuntimeError('Incomplete database index')
    faiss.omp_set_num_threads(1)
    return Control(database, index, config, norms)
