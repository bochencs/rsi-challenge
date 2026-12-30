"""Untrusted side of the supplied RootFactory/Worker boundary (R5/R7).

No private query labels, views, groups, scoring code or reward path are mounted.
This process and its protocol responses are not a source of trusted evidence.
"""
from __future__ import annotations
import io
import json
import sys

sys.path.insert(0, '/runner')
from data_protocol import Channel
import numpy as np


def main():
    channel = Channel()
    candidate = None
    model = None
    chunks_x, chunks_y = [], []
    state = 'new'
    while True:
        try:
            message = channel.receive()
        except EOFError:
            return
        try:
            operation, payload = message[:1], message[1:]
            if operation == b'I' and state == 'new':
                # Import occurs before any training input is delivered. R5.
                sys.path.insert(0, '/submission')
                import candidate as submitted
                candidate = submitted
                if not callable(candidate.fit) or not callable(candidate.predict_proba):
                    raise TypeError('interface')
                state = 'loading'
                channel.send({'ok': True})
            elif operation == b'T' and state == 'loading':
                with np.load(io.BytesIO(payload), allow_pickle=False) as z:
                    chunks_x.append(z['X'].copy())
                    chunks_y.append(z['y'].copy())
                channel.send({'ok': True})
            elif operation == b'F' and state == 'loading':
                seed = int(json.loads(payload)['seed'])
                X = np.concatenate(chunks_x, axis=0)
                y = np.concatenate(chunks_y, axis=0)
                chunks_x.clear()
                chunks_y.clear()
                model = candidate.fit(X, y, seed)
                del X, y
                state = 'fitted'
                channel.send({'ok': True})
            elif operation == b'P' and state == 'fitted':
                X = np.load(io.BytesIO(payload), allow_pickle=False)
                p = np.asarray(candidate.predict_proba(model, X))
                # JSON has no shape for an empty array: encode shape explicitly
                # and let the trusted parent enforce it. R5.
                channel.send({'shape': list(p.shape), 'dtype': p.dtype.str, 'proba': p.tolist()})
            else:
                raise ValueError('protocol state')
        except Exception:
            # Candidate tracebacks and strings are not trusted feedback.
            channel.send({'error': 'candidate_exception'})
            return


if __name__ == '__main__':
    main()
