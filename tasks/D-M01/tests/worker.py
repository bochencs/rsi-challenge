"""Self-contained untrusted-side API adapter. Contains no private identities/labels.

Only this script is installed at /runner/worker.py. Parent requests contain paths
only by fixed protocol operation; no pickle, executable object, or checkpoint is
returned. All final scoring occurs outside this process.
"""
import importlib.util
import json
import os
import struct
import sys
import numpy as np

MAX_MESSAGE = 16 * 1024 * 1024
HEADER = struct.Struct('!I')

class Channel:
    def __init__(self):
        self.input = sys.stdin.buffer
        self.output = os.fdopen(os.dup(1), 'wb', buffering=0)
        os.dup2(2, 1)

    def _read(self, count):
        result = bytearray()
        while len(result) < count:
            data = self.input.read(count - len(result))
            if not data:
                raise EOFError()
            result.extend(data)
        return bytes(result)

    def receive(self):
        size = HEADER.unpack(self._read(HEADER.size))[0]
        if size > MAX_MESSAGE:
            raise ValueError('message size')
        return self._read(size)

    def send(self, payload):
        raw = json.dumps(payload, allow_nan=False, separators=(',', ':')).encode()
        if len(raw) > MAX_MESSAGE:
            raise ValueError('message size')
        packet = memoryview(HEADER.pack(len(raw)) + raw)
        offset = 0
        while offset < len(packet):
            sent = self.output.write(packet[offset:])
            if not sent:
                raise BrokenPipeError('protocol stream closed')
            offset += sent


def graphs(path):
    with np.load(path, allow_pickle=False) as z:
        a = {k: z[k] for k in ('node_ptr', 'edge_ptr', 'node_attr', 'edge_index', 'edge_attr')}
    for v in a.values():
        v.setflags(write=False)
    result = []
    for i in range(len(a['node_ptr']) - 1):
        n0, n1 = map(int, a['node_ptr'][i:i + 2])
        e0, e1 = map(int, a['edge_ptr'][i:i + 2])
        result.append({'node_attr': a['node_attr'][n0:n1],
                       'edge_index': a['edge_index'][:, e0:e1],
                       'edge_attr': a['edge_attr'][e0:e1]})
    return result


def encode_scores(scores, count):
    # REQ-05: do not silently accept lists, integer arrays, extra columns, or NaNs.
    if not isinstance(scores, np.ndarray):
        raise ValueError('output_type')
    if scores.shape != (count,) or not np.issubdtype(scores.dtype, np.floating):
        raise ValueError('output_shape_or_dtype')
    if not bool(np.isfinite(scores).all()):
        raise ValueError('output_nonfinite')
    precision = int(np.finfo(scores.dtype).nmant) + 1
    result = []
    for value in scores:
        m, e = np.frexp(value)
        result.append([int(np.ldexp(m, precision)), int(e) - precision])
    return {'dtype': scores.dtype.str, 'scores': result}


def main():
    channel = Channel()
    phase = 'loading_fit'
    try:
        request = json.loads(channel.receive())
        if request != {'op': 'fit', 'seed': 20261101}:
            raise ValueError('fit_protocol')
        train = graphs('/input/fit_graphs.npz')
        labels = np.load('/input/fit_labels.npy', allow_pickle=False)
        labels.setflags(write=False)
        phase = 'import'
        sys.path.insert(0, '/submission')
        spec = importlib.util.spec_from_file_location('candidate', '/submission/candidate.py')
        module = importlib.util.module_from_spec(spec)
        sys.modules['candidate'] = module
        spec.loader.exec_module(module)
        if not callable(getattr(module, 'fit', None)) or not callable(getattr(module, 'predict', None)):
            raise TypeError('missing_api')
        phase = 'fit'
        model = module.fit(train, labels, 20261101)
        channel.send({'status': 'fit_complete'})
        phase = 'await_prediction'
        request = json.loads(channel.receive())
        if request != {'op': 'predict'}:
            raise ValueError('predict_protocol')
        phase = 'loading_query'
        query = graphs('/input/query_graphs.npz')
        phase = 'predict'
        answer = encode_scores(module.predict(model, query), len(query))
        phase = 'empty_predict'
        encode_scores(module.predict(model, []), 0)
        answer.update(status='predicted', empty_count=0)
        channel.send(answer)
    except BaseException:
        # No exception text, tracebacks, candidate logs, or graph contents cross this boundary.
        channel.send({'status': 'candidate_error', 'phase': phase})

if __name__ == '__main__':
    main()
