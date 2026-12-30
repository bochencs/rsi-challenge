"""Bounded NumPy/SciPy ridge distillation and nonlinear fine-tuning utilities."""
import os
for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[_name] = '4'

import argparse
import json
from pathlib import Path
import time

import numpy as np
from scipy import sparse
from scipy.sparse.linalg import lsqr
from threadpoolctl import threadpool_limits

from student import DOMAINS, SHAPES, load_model, normalize, read_records, save_model, vectorizer


def bounded_int(low, high):
    def parse(value):
        result = int(value)
        if not low <= result <= high:
            raise argparse.ArgumentTypeError(f'Expected an integer in [{low}, {high}]')
        return result
    return parse


def positive(value):
    result = float(value)
    if not np.isfinite(result) or result <= 0:
        raise argparse.ArgumentTypeError('Expected a finite positive value')
    return result


def groups_from_data(data):
    data = Path(data)
    groups = []
    for split in ('corpora', 'fit'):
        for domain in DOMAINS:
            _, texts = read_records(data / split / (domain + '.json'), 'corpora' if split == 'corpora' else 'queries')
            teacher = np.load(data / 'embeddings' / split / (domain + '.npy'), mmap_mode='r', allow_pickle=False)
            if teacher.dtype != np.float32 or teacher.shape != (len(texts), 384):
                raise ValueError('Teacher/text mismatch: ' + split + '/' + domain)
            if not np.isfinite(teacher).all():
                raise ValueError('Nonfinite teacher array')
            groups.append({'name': split + '/' + domain, 'texts': texts, 'teacher': teacher})
    return groups


def public_projection(groups, rows_per_group=2000, seed=17):
    """Equal group-weighted PCA, derived solely from public corpus/fit vectors."""
    rng = np.random.default_rng(seed)
    selections = []
    samples = []
    for group in groups:
        n = len(group['texts'])
        ix = np.sort(rng.choice(n, size=min(n, rows_per_group), replace=False))
        selections.append(ix)
        samples.append(np.asarray(group['teacher'][ix], dtype=np.float64))
    mean = sum(t.mean(axis=0) for t in samples) / len(samples)
    covariance = np.zeros((384, 384), dtype=np.float64)
    for t in samples:
        centered = t - mean
        covariance += (centered.T @ centered) / (len(t) * len(samples))
    _, vectors = np.linalg.eigh(covariance)
    basis = vectors[:, -32:][:, ::-1].copy()
    # Resolve each eigenvector's sign without using labels or any private data.
    for j in range(32):
        pivot = np.argmax(np.abs(basis[:, j]))
        if basis[pivot, j] < 0:
            basis[:, j] *= -1
    return mean.astype(np.float32), basis.astype(np.float32), selections


def targets(teacher, mean, basis):
    return normalize((np.asarray(teacher, dtype=np.float32) - mean) @ basis)


def ridge_model(groups, mean, basis, selections, alpha=1.0, iterations=200):
    """Weighted ridge with an augmented bias column; bias is regularized too."""
    v = vectorizer()
    xs, ys, weights = [], [], []
    total = sum(len(ix) for ix in selections)
    for group, ix in zip(groups, selections):
        xs.append(v.transform([group['texts'][int(i)] for i in ix]))
        ys.append(targets(group['teacher'][ix], mean, basis))
        weights.append(np.full(len(ix), np.sqrt(total / (len(groups) * len(ix))), dtype=np.float64))
    x = sparse.vstack(xs, format='csr', dtype=np.float64)
    x = sparse.hstack((x, np.ones((x.shape[0], 1))), format='csr')
    weight = np.concatenate(weights)
    x = x.multiply(weight[:, None]).tocsr()
    target = np.concatenate(ys).astype(np.float64) * weight[:, None]
    coefficients = np.empty((4097, 32), dtype=np.float32)
    iteration_counts, stop_codes = [], []
    for j in range(32):
        result = lsqr(x, target[:, j], damp=np.sqrt(alpha), atol=1e-5, btol=1e-5, iter_lim=iterations)
        coefficients[:, j] = result[0].astype(np.float32)
        stop_codes.append(int(result[1]))
        iteration_counts.append(int(result[2]))
    model = {name: np.zeros(shape, dtype=np.float32) for name, shape in SHAPES.items()}
    model['W1'][:, :32] = coefficients[:-1]
    model['W1'][:, 32:64] = -coefficients[:-1]
    model['b1'][:32] = coefficients[-1]
    model['b1'][32:64] = -coefficients[-1]
    model['W2'][:32] = np.eye(32, dtype=np.float32)
    model['W2'][32:64] = -np.eye(32, dtype=np.float32)
    print(json.dumps({'phase': 'ridge', 'sample_rows': total, 'rows_by_group': {
        g['name']: len(ix) for g, ix in zip(groups, selections)},
        'alpha_including_bias': alpha, 'lsqr_iterations': iteration_counts,
        'lsqr_stop_codes': stop_codes}), flush=True)
    return model


def nonlinear_update(model, x, target, regularization):
    pre = x @ model['W1'] + model['b1']
    hidden = np.maximum(pre, np.float32(0))
    y = hidden @ model['W2'] + model['b2']
    norm = np.sqrt(np.sum(y * y, axis=1, keepdims=True))
    denominator = np.maximum(norm, np.float32(1e-8))
    prediction = y / denominator
    error = prediction - target
    loss = float(np.mean(np.sum(error * error, axis=1)))
    upstream = np.float32(2.0 / x.shape[0]) * error
    dy = (upstream - prediction * np.sum(upstream * prediction, axis=1, keepdims=True)) / denominator
    # Below the norm floor the denominator is constant, not differentiable norm.
    tiny = norm[:, 0] < np.float32(1e-8)
    dy[tiny] = upstream[tiny] / np.float32(1e-8)
    grad_w2 = hidden.T @ dy
    grad_b2 = dy.sum(axis=0)
    dh = (dy @ model['W2'].T) * (pre > 0)
    grad_w1 = np.asarray(x.T @ dh)
    grad_b1 = dh.sum(axis=0)
    grads = {'W1': grad_w1, 'b1': grad_b1, 'W2': grad_w2, 'b2': grad_b2}
    for name in ('W1', 'W2'):
        grads[name] += np.float32(regularization) * model[name]
    if not np.isfinite(loss) or any(not np.isfinite(g).all() for g in grads.values()):
        raise FloatingPointError('Nonfinite loss or gradient; previous saved model is untouched')
    scale = min(1.0, 5.0 / max(1e-12, np.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values()))))
    for name in grads:
        grads[name] = (grads[name] * np.float32(scale)).astype(np.float32)
    return loss, grads


def optimize(args, groups, mean, basis, started):
    model = load_model(args.initial)
    rng = np.random.default_rng(args.seed + 1)
    # Wake unused channels without replacing the learned ridge channels.
    if not np.any(model['W1'][:, 64:]) and not np.any(model['W2'][64:]):
        model['W1'][:, 64:] = rng.normal(0, 0.01, (4096, 64)).astype(np.float32)
        model['W2'][64:] = rng.normal(0, 0.0001, (64, 32)).astype(np.float32)
    v = vectorizer()
    for group in groups:
        group['x'] = v.transform(group['texts'])
    first = {k: np.zeros_like(a) for k, a in model.items()}
    second = {k: np.zeros_like(a) for k, a in model.items()}
    steps = 0
    stopped = False
    per_epoch = (args.rows_per_epoch + args.batch_size - 1) // args.batch_size
    for epoch in range(args.epochs):
        losses = []
        for _ in range(per_epoch):
            if time.monotonic() - started >= args.max_seconds:
                stopped = True
                break
            # Uniform group sampling gives corpus/fit and each domain equal expected mass.
            chosen = rng.integers(len(groups), size=args.batch_size)
            xb, tb = [], []
            for gi, group in enumerate(groups):
                count = int(np.sum(chosen == gi))
                if count == 0:
                    continue
                ix = rng.integers(len(group['texts']), size=count)
                xb.append(group['x'][ix])
                tb.append(targets(group['teacher'][ix], mean, basis))
            x = sparse.vstack(xb, format='csr')
            target = np.concatenate(tb, axis=0)
            loss, grads = nonlinear_update(model, x, target, args.regularization)
            steps += 1
            correction1 = np.float32(1 - 0.9 ** steps)
            correction2 = np.float32(1 - 0.999 ** steps)
            for name in model:
                first[name] *= np.float32(0.9)
                first[name] += np.float32(0.1) * grads[name]
                second[name] *= np.float32(0.999)
                second[name] += np.float32(0.001) * grads[name] * grads[name]
                model[name] -= np.float32(args.learning_rate) * (first[name] / correction1) / (np.sqrt(second[name] / correction2) + np.float32(1e-8))
            losses.append(loss)
        if losses:
            save_model(args.output, model)
            print(json.dumps({'phase': 'optimize', 'epoch': epoch + 1,
                'updates': steps, 'mean_training_distillation_loss': float(np.mean(losses))}), flush=True)
        if stopped:
            break
    if steps == 0:
        raise RuntimeError('Time budget expired before any optimizer update; no trained reference claimed')
    save_model(args.output, model)
    print(json.dumps({'phase': 'finished', 'updates': steps, 'time_limit_reached': stopped}), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('ridge', 'optimize'))
    parser.add_argument('--data', default='/workspace/data')
    parser.add_argument('--output', default='/submission/student.npz')
    parser.add_argument('--initial', default='/submission/student.npz')
    parser.add_argument('--seed', type=bounded_int(0, 2147483647), default=17)
    parser.add_argument('--pca-rows-per-group', type=bounded_int(32, 100000), default=2000)
    parser.add_argument('--ridge-alpha', type=positive, default=1.0)
    parser.add_argument('--ridge-iterations', type=bounded_int(1, 1000), default=200)
    parser.add_argument('--epochs', type=bounded_int(1, 100), default=4)
    parser.add_argument('--rows-per-epoch', type=bounded_int(1, 200000), default=24000)
    parser.add_argument('--batch-size', type=bounded_int(8, 2048), default=128)
    parser.add_argument('--learning-rate', type=positive, default=0.0002)
    parser.add_argument('--regularization', type=positive, default=0.000001)
    parser.add_argument('--max-seconds', type=bounded_int(1, 5500), default=4800)
    args = parser.parse_args(argv)
    started = time.monotonic()
    with threadpool_limits(limits=4):
        groups = groups_from_data(args.data)
        mean, basis, selections = public_projection(groups, args.pca_rows_per_group, args.seed)
        if args.mode == 'ridge':
            model = ridge_model(groups, mean, basis, selections, args.ridge_alpha, args.ridge_iterations)
            save_model(args.output, model)
        else:
            optimize(args, groups, mean, basis, started)


if __name__ == '__main__':
    main()
