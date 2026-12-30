"""Untrusted-side adapter. Only the trusted parent decides validity or reward.

Each process performs either one fresh meta_fit or one isolated episode.
Only the base_state serialized by this run crosses stages. /tmp, imports,
module globals, and episode state do not cross stages. Pickle is used solely
inside untrusted workers, never deserialized by the parent.
"""
import os
import sys
sys.path.insert(0, '/runner')
from data_protocol import Channel
channel = Channel()

import json
import pickle
import numpy as np
sys.path.insert(0, '/submission')


def arrays(path):
    with np.load(path, allow_pickle=False) as archive:
        images = {name: archive[name] for name in ('features', 'rgb')}
        masks = archive['masks'] if 'masks' in archive.files else None
    return images, masks


def main():
    request = json.loads(channel.receive())
    import candidate
    if request['operation'] == 'fit':
        images, masks = arrays('/input/fit.npz')
        state = candidate.meta_fit(images, masks, request['seed'])
        with open('/export/base_state.pkl', 'wb') as stream:
            pickle.dump(state, stream, protocol=5)
        channel.send({'ok': True})
        return
    if request['operation'] != 'episode':
        raise ValueError('unknown operation')
    with open('/export/base_state.pkl', 'rb') as stream:
        base = pickle.load(stream)
    support, masks = arrays('/input/support.npz')
    state = candidate.adapt(base, support, masks, request['seed'])
    queries, unused = arrays('/input/query.npz')
    channel.send({'ok': True})
    while True:
        request = json.loads(channel.receive())
        if request['operation'] == 'stop':
            channel.send({'ok': True})
            return
        if request['operation'] != 'predict':
            raise ValueError('unknown operation')
        start, stop = request['start'], request['stop']
        batch = {key: value[start:stop] for key, value in queries.items()}
        probabilities = candidate.predict(state, batch)
        array = np.asarray(probabilities)
        channel.send({'probabilities': array.tolist(), 'shape': list(array.shape), 'dtype': array.dtype.str})


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        # Exceptions and user prints are not evidence or grading messages.
        try:
            channel.send({'error': 'candidate_execution_failed'})
        except BaseException:
            pass
        raise SystemExit(1)
