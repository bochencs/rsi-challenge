"""Untrusted-side FI02 entrypoint; never imported by the evaluator parent."""
import importlib.util
from pathlib import Path
import sys
import numpy as np

# Python is started with -I. Only the trusted protocol is added here; candidate
# source imports are enabled separately after the protocol channel is opened.
sys.path.insert(0, '/runner')
from data_protocol import Channel


def main():
    channel = Channel()
    model = None
    dimension = None
    while True:
        try:
            raw = channel.receive()
        except EOFError:
            return 0
        try:
            import json
            message = json.loads(raw)
            if message['op'] == 'init' and model is None:
                if message['seed'] != 1729:
                    raise ValueError('algorithm seed')
                root = Path('/submission')
                sys.path.insert(0, str(root))
                spec = importlib.util.spec_from_file_location('fi02_candidate', root / 'candidate.py')
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                dimension = len(message['asset_ids'])
                model = module.create(message['asset_ids'], message['seed'], str(root / 'artifacts'))
                channel.send({'ok': True})
            elif message['op'] == 'step' and model is not None:
                model.observe(message['records'])
                matrix = model.predict(message['origin'])
                if not isinstance(matrix, np.ndarray) or matrix.dtype != np.dtype(np.float64):
                    channel.send({'ok': False, 'category': 'output_dtype_or_type'})
                    return 1
                if matrix.shape != (dimension, dimension):
                    channel.send({'ok': False, 'category': 'output_shape'})
                    return 1
                if not np.isfinite(matrix).all():
                    channel.send({'ok': False, 'category': 'output_nonfinite'})
                    return 1
                channel.send({'ok': True, 'dtype': 'float64', 'matrix': matrix.tolist()})
            else:
                raise ValueError('worker operation')
        except BaseException:
            # Candidate exception text, paths and arbitrary objects are not trusted
            # result fields. The parent independently checks the bounded response.
            channel.send({'ok': False, 'category': 'candidate_exception'})
            return 1


if __name__ == '__main__':
    sys.exit(main())
