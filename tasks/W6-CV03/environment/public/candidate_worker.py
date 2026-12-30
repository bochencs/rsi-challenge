"""Untrusted-side driver for the supplied, unchanged CPU boundary.

R4/R6: candidate import occurs only in the fit stage. All messages from this
process, including dtype declarations and acknowledgements, remain untrusted.
The parent owns labels, metric computation, deadlines and reward files.
"""
import io
import json
import os
import struct
import sys
import numpy as np

LIMIT = 16 * 1024 * 1024
HEADER = struct.Struct('!I')


class Channel:
    def __init__(self):
        self.reader = sys.stdin.buffer
        self.writer = os.fdopen(os.dup(1), 'wb', buffering=0)
        os.dup2(2, 1)

    def read_exact(self, count):
        result = bytearray()
        while len(result) < count:
            part = self.reader.read(count - len(result))
            if not part:
                raise EOFError()
            result.extend(part)
        return bytes(result)

    def receive(self):
        size = HEADER.unpack(self.read_exact(4))[0]
        if size > LIMIT:
            raise ValueError('oversized request')
        raw = self.read_exact(size)
        with np.load(io.BytesIO(raw), allow_pickle=False) as z:
            return {key: z[key] for key in z.files}

    def send(self, value):
        raw = json.dumps(value, allow_nan=False, separators=(',', ':')).encode()
        if len(raw) > LIMIT:
            raise ValueError('oversized response')
        packet = memoryview(HEADER.pack(len(raw)) + raw)
        while packet:
            count = self.writer.write(packet)
            if not count:
                raise BrokenPipeError()
            packet = packet[count:]


def load_arrays(path):
    with np.load(path, allow_pickle=False) as z:
        arrays = {key: z[key] for key in z.files}
    for value in arrays.values():
        value.flags.writeable = False
    return arrays


def main():
    channel = Channel()
    candidate = model = state = None
    n_texts = None
    stage = 0
    while True:
        request = channel.receive()
        op = int(request['op'].item())
        if op == 0 and stage == 0:
            import importlib.util
            sys.path.insert(0, '/submission')
            spec = importlib.util.spec_from_file_location('candidate', '/submission/candidate.py')
            candidate = importlib.util.module_from_spec(spec)
            sys.modules['candidate'] = candidate
            spec.loader.exec_module(candidate)
            train = load_arrays('/input/fit.npz')
            model = candidate.fit(train['image_features'], train['text_features'], train['caption_image_index'], int(request['seed'].item()))
            del train
            stage = 1
            channel.send({'ok': True})
        elif op == 1 and stage == 1:
            gallery = load_arrays('/input/gallery.npz')
            n_texts = len(gallery['text_features'])
            state = candidate.prepare(model, gallery['image_features'], gallery['text_features'])
            stage = 2
            channel.send({'ok': True})
        elif op == 2 and stage == 2:
            indices = request['indices']
            if indices.dtype != np.dtype('int64') or indices.ndim != 1:
                raise ValueError('indices')
            answer = np.asarray(candidate.scores(state, indices))
            if answer.shape != (len(indices), n_texts) or answer.dtype.kind != 'f':
                raise ValueError('R4/R5: output shape/dtype')
            if not np.isfinite(answer).all():
                raise ValueError('R5: nonfinite output')
            # JSON is the specified score transport. Cast NumPy scalar values
            # to transport-native floating point, never to integer scores.
            wire = answer.astype(np.float64)
            if not np.isfinite(wire).all():
                raise ValueError('R6: scores not representable in JSON binary64')
            channel.send({'dtype': answer.dtype.name, 'shape': list(answer.shape), 'scores': wire.tolist()})
        else:
            raise ValueError('protocol stage')


if __name__ == '__main__':
    main()
