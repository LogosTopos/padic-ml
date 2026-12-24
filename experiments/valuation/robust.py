"""Fit cubic regression on small random batches, score the full noisy batch."""
import numpy as np

from experiments.valuation.cubic import Cubic, empty, fit, prepare


def loss(pred, y, digits):
    """Mean 3-adic point distance on Z/(3**digits); exact matches cost 0."""
    gap = (y-pred) % (3**digits)
    cost = np.zeros(gap.shape)
    for k in range(digits-1, -1, -1):
        cost[gap % (3**(k+1)) != 0] = 3.**(-k)
    return cost.mean()


def consensus(x, g, y, digits, budget, seed):
    """Fixed budget; every candidate must improve full-batch point loss."""
    rng = np.random.default_rng(seed)
    best = empty(x, g)
    best_loss = loss(np.zeros_like(y), y, digits)
    size = min(len(x), x.shape[1]*g.shape[1] + 2)
    for _ in range(budget):
        idx = rng.choice(len(x), size=size, replace=False)
        a, b = x[idx], g[idx]
        candidate = fit(a, b, y[idx], digits, prepare(a, b))
        if candidate.depth < digits:
            continue
        value = loss(candidate.predict(x, g, 3**digits), y, digits)
        if value < best_loss:
            best = candidate
            best_loss = value
    return best


def trial(seed, d, width, bad, budget):
    rng = np.random.default_rng(seed)
    n = 2*d*width
    model = Cubic(rng.integers(243, size=width),
                  rng.integers(243, size=(width, d-1)), 5)
    x = rng.integers(243, size=(n+128, d))
    g = rng.integers(243, size=(n+128, width))
    y = model.predict(x, g, 243)
    contaminated = rng.choice(n, size=bad, replace=False)
    y[contaminated] += rng.choice([-1, 1], size=bad)
    a, b = x[:n], g[:n]
    exact = fit(a, b, y[:n], 5, prepare(a, b))
    robust = consensus(a, b, y[:n], 5, budget, seed+300000)
    return [np.array_equal(m.predict(x[n:], g[n:], 243), y[n:])
            for m in (exact, robust)]


if __name__ == '__main__':
    print('parameters batch corrupted exact consensus / 64')
    for dim, rank, bad in [(4, 2, 2), (8, 4, 1), (8, 4, 4), (8, 4, 8),
                           (16, 4, 8)]:
        result = np.array([trial(i, dim, rank, bad, 16) for i in range(81000, 81064)])
        print(dim*rank, 2*dim*rank, bad, *result.sum(axis=0), flush=True)
