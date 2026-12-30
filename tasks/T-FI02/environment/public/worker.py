"""Public-development feature-message worker; not a hidden-data sandbox.

The final verifier must implement and qualify its own stronger isolation.
No pickle is used on this protocol. Candidate stdout goes to stderr.
"""
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
import traceback
import numpy as np


def main():
    protocol_out = sys.stdout
    model = None
    for line in sys.stdin:
        try:
            message = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if message['op'] == 'init':
                    root = Path(message['candidate']).resolve()
                    sys.path.insert(0, str(root))
                    spec = importlib.util.spec_from_file_location('fi02_submission', root / 'candidate.py')
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    model = module.create(message['asset_ids'], message['seed'], str(root / 'artifacts'))
                    response = {'ok': True}
                elif message['op'] == 'step':
                    if model is None:
                        raise RuntimeError('Model not initialized')
                    model.observe(message['records'])
                    matrix = model.predict(message['origin'])
                    if not isinstance(matrix, np.ndarray) or matrix.dtype != np.dtype('float64'):
                        raise TypeError('predict must return a float64 numpy.ndarray')
                    if matrix.ndim != 2 or not np.isfinite(matrix).all():
                        raise ValueError('predict returned nonfinite or nonmatrix output')
                    response = {'ok': True, 'matrix': matrix.tolist()}
                else:
                    raise ValueError('Unknown operation')
            protocol_out.write(json.dumps(response, allow_nan=False, separators=(',', ':')) + '\n')
            protocol_out.flush()
        except BaseException as exc:
            traceback.print_exc(file=sys.stderr)
            protocol_out.write(json.dumps({'ok': False, 'error': type(exc).__name__ + ': ' + str(exc)}) + '\n')
            protocol_out.flush()
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
