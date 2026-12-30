"""Source-only W6-ST02 baseline. Requires Python 3.12.3, NumPy 2.2.6.

Submit candidate.py and optional local .py helpers only. fit(training,
seed=1729) receives values:float64[N], timestamps:int64[N] (relative seconds),
offsets:int64[S+1], windows:int64[W,3] (stream, inclusive local start/end).
Return an object with update(values, stream_ids, elapsed_seconds), accepting
float64[n], int64[n], int64[n] and returning bool[n]. Stream IDs are opaque;
each batch contains only the next observation of each currently active stream.
Keep causal state keyed by stream identifiers; current-round joint processing is allowed. No evaluation labels are supplied.

A fresh model is fitted per suite. Import, fit, causal inference, transport and
cleanup share 1050 seconds, four CPU threads, offline. Parent owns scoring.
After floor(.15*length) probation, each published window receives credit from
its first alarm, 1-delay/window_length. Repeats within windows add no credit.
False alarms outside the union of windows cost 50*FA/max(1,outside_points).
Scores average streams within category, then equally average categories.
This is not official NAB scoring or physical change-point ground truth;
annotation uncertainty and noisy observations limit interpretation.
Public development command (provided by task assembly):
python /task/public/evaluate.py --submission /submission --suite dev --output /tmp/dev.json
"""
import math
import numpy as np


class Detector:
    def __init__(self, alpha, threshold, cooldown):
        self.alpha = alpha
        self.threshold = threshold
        self.cooldown = cooldown
        self.states = {}

    def residual(self, value, stream):
        state = self.states.get(stream)
        if state is None:
            state = [[], 0.0, 0.0, 0, -1000000]
            self.states[stream] = state
        history, mean, scale, count, last = state
        state[3] = count + 1
        if count < 32:
            history.append(value)
            if count == 31:
                median = float(np.median(history))
                mad = float(np.median(np.abs(np.asarray(history) - median)))
                state[1] = median
                state[2] = max(1.4826 * mad, abs(median) * 1e-6, 1e-12)
                state[0] = None
            return 0.0, count, state
        floor = max(abs(mean) * 1e-6, 1e-12)
        scale = max(scale, floor)
        residual = value - mean
        z = abs(residual) / scale
        clipped = max(-5.0 * scale, min(5.0 * scale, residual))
        state[1] = mean + self.alpha * clipped
        state[2] = max(floor, 0.97 * scale + 0.03 * min(abs(residual) * 1.2533141373, 3.0 * scale))
        return z, count, state

    def update(self, values, stream_ids, elapsed_seconds):
        alarms = np.zeros(len(values), dtype=np.bool_)
        for i, (value, stream) in enumerate(zip(values, stream_ids)):
            z, count, state = self.residual(float(value), int(stream))
            if count >= 32 and z >= self.threshold and count - state[4] > self.cooldown:
                alarms[i] = True
                state[4] = count
        return alarms


def _alarms(z, threshold, cooldown):
    alarms = np.zeros(len(z), dtype=np.bool_)
    last = -1000000
    for j in np.flatnonzero(z >= threshold):
        if j - last > cooldown:
            alarms[j] = True
            last = int(j)
    return alarms


def _training_objective(alarms, windows):
    n = len(alarms)
    probation = (15 * n) // 100
    outside = np.ones(n, dtype=np.bool_)
    outside[:probation] = False
    credits = []
    for start, end in windows:
        if end < probation:
            continue
        start = max(int(start), probation)
        end = int(end)
        outside[start:end + 1] = False
        hits = np.flatnonzero(alarms[start:end + 1])
        credits.append(1.0 - float(hits[0]) / (end - start + 1) if hits.size else 0.0)
    credit = float(np.mean(credits)) if credits else 0.0
    return credit - 50.0 * int(np.count_nonzero(alarms & outside)) / max(1, int(outside.sum()))


def fit(training, seed=1729):
    values = training['values']
    offsets = training['offsets']
    windows = training['windows']
    streams = len(offsets) - 1
    if streams < 1:
        raise ValueError('training requires streams')
    # Only the explicitly legal training annotations calibrate this model.
    # Group metadata is deliberately not required by the fit interface.
    best_score = -math.inf
    best = None
    for alpha in (0.02, 0.05, 0.1):
        residuals = []
        local_windows = []
        detector = Detector(alpha, 6.0, 10)
        for stream in range(streams):
            x = values[int(offsets[stream]):int(offsets[stream + 1])]
            z = np.empty(len(x), dtype=np.float64)
            for j, value in enumerate(x):
                z[j] = detector.residual(float(value), stream)[0]
            residuals.append(z)
            local_windows.append(windows[windows[:, 0] == stream, 1:])
        for threshold in (3.0, 4.0, 5.0, 6.0, 8.0, 10.0, 12.0):
            for cooldown in (0, 10, 30):
                score = float(np.mean([
                    _training_objective(_alarms(z, threshold, cooldown), w)
                    for z, w in zip(residuals, local_windows)
                ]))
                if score > best_score:
                    best_score = score
                    best = (alpha, threshold, cooldown)
    # Never retain training-stream state or labels in the returned detector.
    return Detector(*best)
