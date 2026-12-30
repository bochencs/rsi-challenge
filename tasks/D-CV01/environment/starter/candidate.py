"""Competent finite-budget linear starter; optional public-only dev utility.

Importing this module defines functions only. The CLI is not the final grader.
"""
from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression
from threadpoolctl import threadpool_limits


def fit(X, y, seed):
    X = np.asarray(X, dtype=np.float64, order="C")
    y = np.asarray(y, dtype=np.int64)
    estimator = LogisticRegression(
        C=10.0,
        penalty="l2",
        solver="lbfgs",
        class_weight="balanced",
        max_iter=400,
        tol=1e-5,
        random_state=int(seed),
    )
    with threadpool_limits(limits=4):
        estimator.fit(X, y)
    return estimator


def predict_proba(model, X):
    X = np.asarray(X, dtype=np.float64, order="C")
    if len(X) == 0:
        return np.empty((0, 100), dtype=np.float64)
    with threadpool_limits(limits=4):
        p = model.predict_proba(X)
    result = np.zeros((len(X), 100), dtype=np.float64)
    result[:, model.classes_.astype(np.int64)] = p
    return result


def _validate_probabilities(value, n):
    p = np.asarray(value)
    if p.shape != (n, 100) or p.dtype.kind != "f":
        raise ValueError("predict_proba must return a floating [N,100] array")
    if not np.isfinite(p).all() or np.any(p < 0):
        raise ValueError("probabilities must be finite and nonnegative")
    p = p.astype(np.float64, copy=True)
    sums = p.sum(axis=1)
    if np.any(np.abs(sums - 1.0) > 1e-5):
        raise ValueError("probability row sums differ from one by more than 1e-5")
    if n:
        p /= sums[:, None]
    return p


def _metrics(p, y, view):
    prediction = p.argmax(axis=1)
    correct = prediction == y
    loss = -np.log(np.maximum(p[np.arange(len(y)), y], 1e-12))
    accuracies = np.empty((3, 100), dtype=np.float64)
    losses = np.empty((3, 100), dtype=np.float64)
    for v in range(3):
        for c in range(100):
            mask = (view == v) & (y == c)
            if not np.any(mask):
                raise ValueError(f"missing view/class cell: {v}/{c}")
            accuracies[v, c] = correct[mask].mean()
            losses[v, c] = loss[mask].mean()
    return {
        "macro_accuracy": float(accuracies.mean()),
        "per_view_macro_accuracy": {
            str(v): float(accuracies[v].mean()) for v in range(3)
        },
        "pooled_accuracy": float(correct.mean()),
        "macro_nll": float(losses.mean()),
    }


def _dev_main():
    import argparse
    import importlib.util
    import json
    from pathlib import Path
    import sys
    import time

    parser = argparse.ArgumentParser(description="Fresh-fit evaluation on public data only")
    parser.add_argument("--dev", action="store_true", required=True)
    parser.add_argument("--candidate", type=Path, default=Path("/submission/candidate.py"))
    parser.add_argument("--data", type=Path, default=Path("/task/data"))
    parser.add_argument("--seed", type=int, default=913)
    args = parser.parse_args()
    sys.dont_write_bytecode = True
    source = args.candidate.resolve(strict=True)
    sys.path.insert(0, str(source.parent))
    spec = importlib.util.spec_from_file_location("development_candidate", source)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load candidate source")
    candidate = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = candidate
    spec.loader.exec_module(candidate)
    with np.load(args.data / "train.npz", allow_pickle=False) as data:
        train_x = data["X"].copy()
        train_y = data["y"].copy()
    with np.load(args.data / "dev.npz", allow_pickle=False) as data:
        dev_x = data["X"].copy()
        dev_y = data["y"].copy()
        dev_view = data["view"].copy()
    started = time.perf_counter()
    model = candidate.fit(train_x, train_y, args.seed)
    fit_seconds = time.perf_counter() - started
    # Check the required edge case as well as the actual evaluation batch.
    _validate_probabilities(candidate.predict_proba(model, dev_x[:0]), 0)
    started = time.perf_counter()
    p = _validate_probabilities(candidate.predict_proba(model, dev_x), len(dev_x))
    predict_seconds = time.perf_counter() - started
    result = _metrics(p, dev_y, dev_view)
    result.update({
        "evaluation": "public-dev-in-process",
        "seed": args.seed,
        "train_feature_rows": len(train_x),
        "dev_feature_rows": len(dev_x),
        "fit_seconds": fit_seconds,
        "predict_seconds": predict_seconds,
    })
    print(json.dumps(result, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    _dev_main()
