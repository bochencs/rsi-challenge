"""Independent trusted execution accounting. REQ-02 through REQ-05.

No candidate imports, reported profits, reported timings, or score files are used.
RV construction and participation reduction are deliberately not guessed: those
conventions require clarification of the frozen public contract.
"""
from __future__ import annotations

import math
import numpy as np

FEATURES = ['open', 'high', 'low', 'close', 'volume', 'asset_is_eth']
STATE_FEATURES = ['hour_div23', 'remaining_divQ', 'currentopen_divarrival',
                  'previousclose_divarrival', 'previoushourvolume_divQ',
                  'previousdayvolume_divQ', 'previousdayRV', 'asset_is_eth',
                  'previousfilled_divQ', 'cumulativepaid_divQarrival']


class MetricError(ValueError):
    requirement = 'REQ-05'


class AssetError(ValueError):
    requirement = 'REQ-02'


def validate_actions(value, n):
    try:
        a = np.asarray(value)
        if a.shape != (n,) or a.dtype.kind not in 'fiu':
            raise MetricError('REQ-03/REQ-05: action shape or dtype')
        with np.errstate(over='ignore', invalid='ignore'):
            a = a.astype(np.float64, copy=True)
        if not np.isfinite(a).all() or np.any(a < 0) or np.any(a > 1):
            raise MetricError('REQ-03/REQ-05: action bounds or numerics')
        return a
    except (TypeError, OverflowError, ValueError) as exc:
        if isinstance(exc, MetricError):
            raise
        raise MetricError('REQ-03/REQ-05: malformed action') from exc


def validate_bars(days, previous, assets):
    for x in (days, previous):
        if x.dtype != np.dtype('float64') or x.ndim != 3 or x.shape[1:] != (24, 6):
            raise AssetError('REQ-02/REQ-06: bar shape or dtype')
        if not np.isfinite(x).all() or np.any(x[:, :, :4] <= 0) or np.any(x[:, :, 4] < 0):
            raise AssetError('REQ-02/REQ-05: bar values')
        if np.any(x[:, :, 1] < np.maximum(x[:, :, 0], x[:, :, 3])):
            raise AssetError('REQ-02: high below open or close')
        if np.any(x[:, :, 2] > np.minimum(x[:, :, 0], x[:, :, 3])):
            raise AssetError('REQ-02: low above open or close')
    n = len(days)
    if previous.shape != days.shape or assets.shape != (n,) or assets.dtype != np.dtype('int64'):
        raise AssetError('REQ-06: context or asset shape/dtype')
    if not np.isin(assets, [0, 1]).all():
        raise AssetError('REQ-02: missing or unknown asset')
    if not np.equal(days[:, :, 5], assets[:, None]).all() or not np.equal(previous[:, :, 5], assets[:, None]).all():
        raise AssetError('REQ-03: asset feature disagreement')
    if np.any(previous[:, :, 4].sum(axis=1) <= 0):
        raise AssetError('REQ-04/REQ-05: nonpositive Q')


class DayAccounting:
    """Two independent episodes, sharing only the current-date action batch.

The supplied RV vector must be computed by trusted code under a publicly frozen
convention. It is never accepted from the submission.
"""
    def __init__(self, bars, previous, assets, previous_rv):
        validate_bars(bars, previous, assets)
        if len(bars) != 2 or set(assets.tolist()) != {0, 1}:
            raise AssetError('REQ-02: date must contain both assets exactly once')
        rv = np.asarray(previous_rv, dtype=np.float64)
        if rv.shape != (2,) or not np.isfinite(rv).all() or np.any(rv < 0):
            raise AssetError('REQ-03: invalid trusted previous-day RV')
        self.bars = bars.copy()
        self.previous = previous.copy()
        self.assets = assets.copy()
        self.rv = rv.copy()
        self.q = .002 * previous[:, :, 4].sum(axis=1)
        self.arrival = bars[:, 0, 0].copy()
        self.remaining = self.q.copy()
        self.filled = np.zeros(2)
        self.paid = np.zeros(2)
        self.previous_fill = np.zeros(2)
        self.voluntary = np.zeros(2)
        self.participation = [[], []]
        self.hour = 0
        self.finished = False
        self.max_position_error = 0.0

    def state(self):
        if self.finished or self.hour >= 24:
            raise AssetError('REQ-03: state outside action sequence')
        h = self.hour
        previous_close = self.previous[:, -1, 3] if h == 0 else self.bars[:, h - 1, 3]
        previous_volume = self.previous[:, -1, 4] if h == 0 else self.bars[:, h - 1, 4]
        return np.column_stack((
            np.full(2, h / 23), self.remaining / self.q,
            self.bars[:, h, 0] / self.arrival,
            previous_close / self.arrival, previous_volume / self.q,
            self.previous[:, :, 4].sum(axis=1) / self.q,
            self.rv, self.assets, self.previous_fill / self.q,
            self.paid / (self.q * self.arrival))).astype(np.float64)

    def apply(self, action):
        if self.finished or self.hour >= 24:
            raise AssetError('REQ-02: extra action')
        a = validate_actions(action, 2)
        h = self.hour
        volume = self.bars[:, h, 4]
        request = a * self.remaining
        fill = np.minimum(np.minimum(request, .2 * self.q), .05 * volume)
        if np.any(fill < 0) or np.any(fill > request) or np.any(fill > .2 * self.q) or np.any(fill > .05 * volume):
            raise AssetError('REQ-04: trusted fill invariant failed')
        price = self.bars[:, h, 0] * (1 + .0005 + .001 * (fill / np.maximum(volume, 1e-12)) ** 2)
        self.paid += fill * price * 1.001
        self.remaining -= fill
        self.filled += fill
        self.voluntary += fill
        self.previous_fill = fill.copy()
        for i in range(2):
            # Preserve the raw pair; the undefined zero-volume/reduction
            # convention is not silently selected by this accounting engine.
            self.participation[i].append((float(fill[i]), float(volume[i])))
        error = np.max(np.abs(self.filled + self.remaining - self.q) / self.q)
        self.max_position_error = max(self.max_position_error, float(error))
        if np.any(self.remaining < 0) or not np.isfinite(self.paid).all():
            raise AssetError('REQ-04/REQ-05: trusted inventory/payment invariant failed')
        self.hour += 1

    def finish(self):
        if self.finished or self.hour != 24:
            raise AssetError('REQ-02/REQ-04: incomplete or repeated terminal accounting')
        forced = self.remaining.copy()
        self.paid += forced * self.bars[:, -1, 3] * (1 + .005) * 1.001
        self.filled += forced
        self.remaining[:] = 0
        error = np.max(np.abs(self.filled - self.q) / self.q)
        self.max_position_error = max(self.max_position_error, float(error))
        self.finished = True
        cost = 10000 * (self.paid / (self.q * self.arrival) - 1)
        if not np.isfinite(cost).all():
            raise AssetError('REQ-05: nonfinite trusted cost')
        return [dict(asset=int(self.assets[i]), cost_bps=float(cost[i]),
                     forced_fraction=float(forced[i] / self.q[i]),
                     participation_pairs=self.participation[i],
                     maxpositionerror=self.max_position_error) for i in range(2)]


def aggregate(rows, participation_reducer):
    """REQ-05: negative mean of the two within-asset mean costs.

participation_reducer is trusted author code, not a submitted callable. Its
public mathematical definition must be frozen before operational evaluation.
"""
    grouped = {a: [r for r in rows if r['asset'] == a] for a in (0, 1)}
    if not all(grouped.values()):
        raise AssetError('REQ-05: both assets required')
    perasset = {}
    for a, name in ((0, 'BTCUSDT'), (1, 'ETHUSDT')):
        rs = grouped[a]
        pairs = [pair for r in rs for pair in r['participation_pairs']]
        participation = float(participation_reducer(pairs))
        if not math.isfinite(participation):
            raise AssetError('REQ-05: nonfinite trusted participation diagnostic')
        perasset[name] = dict(episodes=len(rs),
            cost_bps=math.fsum(r['cost_bps'] for r in rs) / len(rs),
            forcedfraction=math.fsum(r['forced_fraction'] for r in rs) / len(rs),
            meanparticipation=participation)
    macro = math.fsum(v['cost_bps'] for v in perasset.values()) / 2
    return dict(totalcostbps=macro, reward=-macro, perasset=perasset,
                forcedfraction=math.fsum(v['forcedfraction'] for v in perasset.values()) / 2,
                meanparticipation=math.fsum(v['meanparticipation'] for v in perasset.values()) / 2,
                maxpositionerror=max(r['maxpositionerror'] for r in rows))
