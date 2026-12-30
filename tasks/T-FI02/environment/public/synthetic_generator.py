"""FI02 canonical controlled synthetic generator, version 1.

Canonical scale is always d=48, k=4, T=1200. NumPy 2.2.6 PCG64 is used.
SeedSequence(seed).spawn(3), in order, creates innovation, loading, and
reporting streams. Seeds for independent panels are supplied by the parent;
this module has no final seed list and exports no latent arrays.

Order fixed before calibration:
* Draw and row-normalize initial B from the loading stream.
* At event t>=2 test one loading-stream uniform for a full loading redraw.
* At every event, including t=1, update factor logs from their t=0 zeros,
  then asset logs; draw four standardized t8 factors, then 48 normal noises.
* For reporting, traverse assets in supplied A00..A47 order. An existing
  outage consumes the event. Otherwise test outage start; on a start draw
  geometric(p=1/8), count this event as its first, and suppress the record.
  If no outage starts, test permanent omission, then draw a delay if kept.
  Suppressed branches consume no additional draws. Reporting is independent
  of returns, although reporting decisions share their separate RNG stream.
* Sort exported records by (available_at, event_time, asset index).

Public panel seeds are implementation choices, not tuned outcomes. Generation
is explicit, never performed on import. Data are labeled synthetic.
"""
from pathlib import Path
import numpy as np

VERSION = 1
ASSET_IDS = [f'A{i:02d}' for i in range(48)]
TRAIN_SEEDS = (101001, 101002)
DEV_SEEDS = (202001, 202002)


def generate(seed):
    streams = np.random.SeedSequence(int(seed)).spawn(3)
    innovations, loadings, reporting = [np.random.Generator(np.random.PCG64(s)) for s in streams]
    d, k, total = 48, 4, 1200

    def draw_loadings():
        b = loadings.standard_normal((d, k))
        return b / np.linalg.norm(b, axis=1, keepdims=True)

    b = draw_loadings()
    log_h = np.zeros(k, dtype=np.float64)
    log_v = np.zeros(d, dtype=np.float64)
    remaining = np.zeros(d, dtype=np.int64)
    targets = np.empty((total, d), dtype=np.float64)
    records = []
    for t in range(1, total + 1):
        if t > 1 and loadings.random() < 0.01:
            b = draw_loadings()
        log_h = 0.97 * log_h + 0.15 * innovations.standard_normal(k)
        log_v = 0.98 * log_v + 0.12 * innovations.standard_normal(d)
        f = innovations.standard_t(8, size=k) / np.sqrt(8.0 / 6.0)
        eps = innovations.standard_normal(d)
        x = 0.6 * (b @ (np.exp(0.5 * log_h) * f)) + 0.4 * np.exp(0.5 * log_v) * eps
        targets[t - 1] = x
        for a in range(d):
            if remaining[a] > 0:
                remaining[a] -= 1
                continue
            if reporting.random() < 0.005:
                remaining[a] = reporting.geometric(1.0 / 8.0) - 1
                continue
            if reporting.random() < 0.05:
                continue
            delay = int(reporting.choice(3, p=[0.7, 0.2, 0.1]))
            records.append((t + 1 + delay, t, a, float(x[a])))
    records.sort(key=lambda r: (r[0], r[1], r[2]))
    return {
        'targets': targets,
        'asset_ids': np.asarray(ASSET_IDS, dtype='U3'),
        'rec_available': np.asarray([r[0] for r in records], dtype=np.int64),
        'rec_event': np.asarray([r[1] for r in records], dtype=np.int64),
        'rec_asset': np.asarray([r[2] for r in records], dtype=np.int64),
        'rec_value': np.asarray([r[3] for r in records], dtype=np.float64),
    }


def write_archive(path, seeds):
    """Write public panels, without object arrays, latent state, or seed fields."""
    panels = [generate(s) for s in seeds]
    if not panels:
        raise ValueError('At least one panel required')
    payload = {
        'targets': np.stack([p['targets'] for p in panels]),
        'asset_ids': panels[0]['asset_ids'],
        'origins': np.arange(1, 1201, dtype=np.int64),
        'rec_panel': np.concatenate([
            np.full(len(p['rec_value']), i, dtype=np.int64) for i, p in enumerate(panels)
        ]),
    }
    for key in ('rec_available', 'rec_event', 'rec_asset', 'rec_value'):
        payload[key] = np.concatenate([p[key] for p in panels])
    with Path(path).open('wb') as handle:
        np.savez_compressed(handle, **payload)
