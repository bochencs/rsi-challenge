"""Frozen causal diagonal second-moment starter for FI02."""
import numpy as np


class DiagonalEW:
    def __init__(self, asset_ids):
        self.index = {a: i for i, a in enumerate(asset_ids)}
        self.variance = np.ones(len(asset_ids), dtype=np.float64)

    def observe(self, records):
        for record in records:
            i = self.index[record['asset_id']]
            value = float(record['value'])
            self.variance[i] = max(1e-6, 0.97 * self.variance[i] + 0.03 * value * value)

    def predict(self, origin):
        return np.diag(self.variance).astype(np.float64, copy=False)


def create(asset_ids: list[str], seed: int, artifact_dir: str):
    return DiagonalEW(asset_ids)
