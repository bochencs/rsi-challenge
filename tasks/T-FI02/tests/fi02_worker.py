"""Development-only worker. NOT a qualified final sandbox.

JSON is the only transport. This worker never loads targets, but its development
filesystem is not restricted and therefore it cannot enforce final isolation.
"""
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
import numpy as np


def main():
    output = sys.stdout
    model = None
    dimension = None
    for line in sys.stdin:
        try:
            message = json.loads(line)
            with contextlib.redirect_stdout(sys.stderr):
                if message['op'] == 'init':
                    root = Path(message['candidate']).resolve()
                    sys.path.insert(0, str(root))
                    spec = importlib.util.spec_from_file_location('fi02_candidate', root / 'candidate.py')
                    module = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(module)
                    dimension = len(message['asset_ids'])
                    model = module.create(message['asset_ids'], message['seed'], str(root / 'artifacts'))
                    response = {'ok': True}
                elif message['op'] == 'step' and model is not None:
                    model.observe(message['records'])
                    matrix = model.predict(message['origin'])
                    if (not isinstance(matrix, np.ndarray) or matrix.dtype != np.float64
                            or matrix.shape != (dimension, dimension) or not np.isfinite(matrix).all()):
                        raise ValueError('illegal matrix type, dtype, shape or numerics')
                    response = {'ok': True, 'dtype': 'float64', 'matrix': matrix.tolist()}
                else:
                    raise ValueError('illegal worker operation')
            output.write(json.dumps(response, allow_nan=False, separators=(',', ':')) + '\n')
            output.flush()
        except BaseException:
            # Do not send candidate exception strings into trusted result fields.
            output.write('{"ok":false}\n')
            output.flush()
            return 1
    return 0


if __name__ == '__main__':
    sys.exit(main())
