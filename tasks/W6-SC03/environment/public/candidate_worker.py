"""Untrusted-side wrapper. Trusted decisions and clocks live in evaluate.py."""
import sys
sys.path.insert(0, '/runner')
from data_protocol import Channel
import importlib.util
import json
import numpy as np


def main():
    channel = Channel()
    model = None
    module = None
    fitted = False
    while True:
        try:
            request = json.loads(channel.receive())
        except EOFError:
            return
        try:
            if request['op'] == 'fit' and not fitted:
                spec = importlib.util.spec_from_file_location('submitted_candidate', '/submission/candidate.py')
                module = importlib.util.module_from_spec(spec)
                sys.path.insert(0, '/submission')
                spec.loader.exec_module(module)
                with np.load('/input/fit.npz', allow_pickle=False) as data:
                    states = data['states'].copy()
                    params = data['params'].copy()
                model = module.fit(states, params, int(request['seed']))
                fitted = True
                channel.send({'ok': True, 'phase': 'fit'})
            elif request['op'] == 'predict' and fitted:
                n = int(request['n'])
                history = np.asarray(request['history'], dtype=np.float32).reshape(n, 4, 2, 32, 32)
                params = np.asarray(request['params'], dtype=np.float32).reshape(n, 2)
                answer = np.asarray(module.predict(model, history, params))
                if answer.dtype.kind != 'f':
                    channel.send({'ok': False, 'error': 'R4_output_dtype'})
                elif answer.shape != (n, 32, 2, 32, 32):
                    channel.send({'ok': False, 'error': 'R4_output_shape'})
                elif not np.isfinite(answer).all():
                    channel.send({'ok': False, 'error': 'R4_output_nonfinite'})
                else:
                    channel.send({'ok': True, 'shape': list(answer.shape),
                                  'dtype': answer.dtype.str,
                                  'values': answer.reshape(-1).astype(float).tolist()})
            else:
                channel.send({'ok': False, 'error': 'R4_protocol'})
        except BaseException:
            # Exception text can contain private-looking or attacker-controlled material.
            channel.send({'ok': False, 'error': 'R4_candidate_exception'})


if __name__ == '__main__':
    main()
