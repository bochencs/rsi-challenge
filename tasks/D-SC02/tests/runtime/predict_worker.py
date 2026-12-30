"""R1/R6 reusable one-fit worker. This is NOT an adversarial sandbox.
Only this wrapper is intended to write predictions and phase notifications.
The parent measures wall time and computes every metric; no worker score is read.
"""
import argparse
import importlib.util
import os
import resource
import socket
import sys
from pathlib import Path

for name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS', 'BLIS_NUM_THREADS'):
    os.environ[name] = '8'


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--candidate', required=True)
    parser.add_argument('--stage', required=True)
    parser.add_argument('--predictions', required=True)
    parser.add_argument('--event-fd', type=int, required=True)
    args = parser.parse_args()
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (8192 * 1024 * 1024, 8192 * 1024 * 1024))
    if hasattr(os, 'sched_getaffinity'):
        available = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, available[:8])
    import numpy as np
    from threadpoolctl import threadpool_limits
    stage = Path(args.stage)
    with np.load(stage / 'train.npz', allow_pickle=False) as f:
        train = {k: f[k].copy() for k in f.files}
    with np.load(stage / 'inputs.npz', allow_pickle=False) as f:
        inputs = {k: f[k].copy() for k in f.files}
    candidate = Path(args.candidate).resolve()
    sys.path.insert(0, str(candidate.parent))
    spec = importlib.util.spec_from_file_location('submitted_candidate', candidate)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    event = socket.socket(fileno=args.event_fd)
    with threadpool_limits(limits=8):
        spec.loader.exec_module(module)
        predictor = module.fit(train)
        event.sendall(b'F')
        if event.recv(1) != b'G':
            raise RuntimeError('R6: parent did not authorize inference')
        rows = []
        for i in range(len(inputs['history'])):
            prediction = predictor.predict(inputs['history'][i].copy(), inputs['history_mask'][i].copy(), inputs['calendar'][i].copy())
            prediction = np.asarray(prediction)
            if prediction.shape != (3, 12) or prediction.dtype.kind not in 'fiu':
                raise ValueError('R1: invalid prediction shape or numeric dtype')
            if not np.isfinite(prediction).all() or (prediction < 0).any():
                raise ValueError('R1: predictions must be finite and nonnegative')
            rows.append(prediction.copy())
        np.save(args.predictions, np.stack(rows), allow_pickle=False)
    event.close()


if __name__ == '__main__':
    main()
