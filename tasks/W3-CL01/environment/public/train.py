"""Scalar-temperature baseline trained only on public calibration labels."""
import argparse
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp

from calibrator import load_cache, save_artifact, zero_parameters


def fit_temperature(l, y):
    l = np.asarray(l, dtype=np.float64)
    y = np.asarray(y, dtype=np.int64)
    rows = np.arange(len(y))

    def objective(temperature):
        z = l / temperature
        return float(np.mean(logsumexp(z, axis=1) - z[rows, y]))

    result = minimize_scalar(objective, bounds=(0.05, 10.0), method='bounded',
                             options={'xatol': 1e-7, 'maxiter': 1000})
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError('temperature optimization failed: ' + str(result.message))
    # Include interval endpoints and identity as legitimate alternatives.
    candidates = [float(result.x), 0.05, 1.0, 10.0]
    return min(candidates, key=objective)


def temperature_parameters(temperature):
    parameters = zero_parameters()
    parameters['A'] = np.eye(7, dtype=np.float32) / np.float32(temperature)
    return parameters


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, default=Path('/data'))
    parser.add_argument('--output', type=Path, default=Path('/submission/calibrator.npz'))
    args = parser.parse_args()
    cache = load_cache(args.data_dir / 'calibration.npz')
    temperature = fit_temperature(cache['l'], cache['y'])
    save_artifact(args.output, temperature_parameters(temperature))
    print('Fitted calibration-only temperature:', format(temperature, '.9g'))
    print('Wrote', args.output)


if __name__ == '__main__':
    main()
