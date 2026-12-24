"""Passive noisy deep regression with a shared bank of first-layer proposals."""

import argparse
from time import perf_counter

import numpy as np
from padic_ml import deep

from experiments.valuation.field import right_inverse
from experiments.valuation.robust import loss


def candidates(features, target, budget, rng):
    """Fit the current digit on shuffled minibatches and score every output.

    A right inverse picks the first independent examples in shuffled order.
    Nonpivot labels do not affect the fit. They still affect its score.
    """
    weights, scores = [], []
    for _ in range(budget):
        rows = rng.permutation(len(features))
        inverse = right_inverse(features[rows].T)
        if inverse is None:
            break
        w = (inverse.T @ target[rows]) % 3
        weights.append(w)
        scores.append(((features @ w - target) % 3 == 0).sum(axis=0))
    return np.asarray(weights), np.asarray(scores)


def repair(x, y, digits, budget=32, seed=0, *, whole=False, prefix=None):
    """Remove one balanced trit of label error at a fixed position.

    A rank-deficient input design returns None. At the first trit only
    the identity skip and the first affine block are visible. Passing a
    validated prefix moves this operation to its first unverified digit.
    """
    k = 0 if prefix is None else prefix.digits
    w = deep.zeros(x, 1) if prefix is None else prefix.weights
    a = deep.design(w, x, k)
    step = 3**k
    pred = deep.predict(w, x, k+1)
    target = ((y - pred) % (3*step)) // step
    ws, scores = candidates(a, target, budget, np.random.default_rng(seed))
    if not len(ws):
        return None
    if whole:
        w = ws[scores.sum(axis=1).argmax()]
    else:
        # Each channel may be correct on a different subset of examples.
        best = scores.argmax(axis=0)
        w = ws[best, :, np.arange(y.shape[1])].T
    error = (target - a @ w + 1) % 3 - 1
    return (y - step * error) % (3**digits)


def fit(x, y, depth, digits, budget=32, seed=0):
    """Spend the robust fitting budget once, then jointly train all blocks."""
    clean = repair(x, y, digits, budget, seed)
    return deep.fit(x, y if clean is None else clean, depth, digits)


def adaptive_fit(x, y, depth, digits, budget=32, seed=0):
    """Retry inconsistent digits only, assuming sparse balanced-digit errors."""
    model = deep.fit(x, y, depth, digits)
    while model.reason == 'inconsistent':
        k = model.digits
        clean = repair(x, y, digits, budget, seed+k, prefix=model)
        if clean is None:
            return model
        updated = deep.fit(x, clean, depth, digits)
        if updated.digits <= k:
            return model
        y, model = clean, updated
    return model


def masked_fit(x, y, depth, digits, corrected):
    """Control using the same first trit. Drop mismatches per output column.

    Fit retained rows exactly with the original observed labels.
    """
    w = deep.zeros(x, depth)
    if corrected is None:
        return w
    active = corrected == y
    for k in range(digits):
        a = deep.design(w, x, k)
        step = 3**k
        pred = deep.predict(w, x, k+1)
        target = ((y - pred) % (3*step)) // step
        blocks = []
        for j in range(x.shape[1]):
            keep = active[:, j]
            f, t = a[keep], target[keep, j]
            inverse = right_inverse(f.T)
            if inverse is None:
                return w
            delta = inverse.T @ t % 3
            if np.any((f @ delta - t) % 3):
                return w
            blocks.append(delta)
        delta = np.stack(blocks, axis=1)
        pos = 0
        for layer, matrix in enumerate(w[:k+1]):
            matrix += 3**(k-layer) * delta[pos:pos+len(matrix)]
            pos += len(matrix)
        active &= (deep.predict(w, x, k+1) - y) % (3*step) == 0
    return w


def data(seed, width, depth, digits, batch, rate, noise):
    """Passive independent inputs, with independent per-label corruption."""
    rng = np.random.default_rng(seed)
    q = 3**digits
    inputs = rng.integers(3*q, size=(batch + 256, width))
    weights = tuple(rng.integers(q, size=m.shape)
                    for m in deep.zeros(inputs, depth))
    labels = deep.predict(weights, inputs, digits)
    y = labels[:batch]
    amplitude = {'unit': [-1, 1], 'wide': [-2, -1, 1, 2], 'next': [-3, 3]}[noise]
    errors = rng.choice(amplitude, y.shape) * (rng.random(y.shape) < rate)
    return (inputs[:batch], (y+errors) % q, inputs[batch:], labels[batch:])


def benchmark(seed, width, depth, digits, batch, rate, noise, budget, retry):
    x, y, test, target = data(seed, width, depth, digits, batch, rate, noise)
    results = {}
    start = perf_counter()

    def record(name, w):
        nonlocal start
        ms = 1000 * (perf_counter() - start)
        pred = deep.predict(w, test, digits)
        results[name] = [np.array_equal(pred, target), (pred == target).mean(),
                         loss(pred, target, digits), ms]
        start = perf_counter()

    record('raw', deep.fit(x, y, depth, digits).weights)
    key = seed + 400000
    clean = repair(x, y, digits, budget, key, whole=True)
    record('whole', deep.fit(x, y if clean is None else clean, depth, digits).weights)
    record('repair', fit(x, y, depth, digits, budget, key).weights)
    clean = repair(x, y, digits, budget, key)
    record('mask', masked_fit(x, y, depth, digits, clean))
    if retry:
        record('adaptive', adaptive_fit(x, y, depth, digits, budget, key).weights)
    return results


def run(start, trials):
    print('width depth rows noise rate budget method perfect exact distance median_ms')
    for d, depth, batch, noise, rate, budget, retry in [
            (4, 4, 96, 'unit', .10, 32, False),
            (6, 4, 128, 'unit', .10, 32, False),
            (6, 4, 32, 'unit', .10, 32, False),
            (8, 4, 160, 'unit', .10, 32, False),
            (8, 4, 160, 'unit', .20, 32, False),
            (8, 4, 160, 'unit', .20, 128, False),
            (4, 4, 96, 'wide', .10, 32, True),
            (4, 4, 96, 'next', .10, 32, True)]:
        cases = [benchmark(s, d, depth, 5, batch, rate, noise, budget, retry)
                 for s in range(start, start+trials)]
        for name in cases[0]:
            ok, acc, dist, ms = np.asarray([r[name] for r in cases]).T
            print(d, depth, batch, noise, f'{rate:.0%}', budget, name,
                  f'{int(ok.sum())}/{trials}', f'{acc.mean():.6f}',
                  f'{dist.mean():.6f}', f'{np.median(ms):.2f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=257000)
    parser.add_argument('--trials', type=int, default=32)
    options = parser.parse_args()
    run(options.start, options.trials)
