"""CPU runs for ordinary random inputs and for paired evaluations of squares."""
import argparse
import time

import numpy as np

from experiments.valuation.lift import Squares, fit_columns, fit_samples, polarize


def teacher(rng, d, rank, digits):
    q = 3**digits
    scales = rng.integers(q, size=rank)
    rows = rng.integers(q, size=(rank, d))
    return Squares(scales, rows, digits)


def paired_labels(net, z, modulus):
    """Exactly evaluate f(e_i+z_j) and f(e_i-z_j), without storing dense inputs."""
    plus, minus = np.zeros_like(z), np.zeros_like(z)
    h = net.rows @ z % modulus
    for a, u, v in zip(net.scales, net.rows, h, strict=True):
        plus += a * ((u[:, None] + v)**2 % modulus)
        minus += a * ((u[:, None] - v)**2 % modulus)
    return plus % modulus, minus % modulus


def probe_trial(seed, d, rank, digits, pad, dtype):
    rng = np.random.default_rng(seed)
    q = 3**digits
    net = teacher(rng, d, rank, digits)
    z = rng.integers(3, size=(d, rank + pad))
    plus, minus = paired_labels(net, z, q)
    start = time.perf_counter()
    observed = polarize(plus, minus, digits)
    fit = fit_columns(z.astype(dtype), observed.astype(dtype), digits, rank)
    elapsed = time.perf_counter() - start
    x = rng.integers(q, size=(128, d))
    passed = np.array_equal(fit.predict(x, q), net.predict(x, q))
    return fit.depth, passed, elapsed


def passive(start_seed, count):
    # The two-unit F.4 draw in oracle/benchmark.py including its draw order.
    hits = 0
    for seed in range(start_seed, start_seed + count):
        rng = np.random.default_rng(seed)
        raw = rng.integers(243, size=(2, 4))
        truth = Squares(raw[:, 0].copy(), raw, 5)
        truth.rows[:, 0] = 1
        x = rng.integers(243, size=(512, 4))
        y = truth.predict(x, 243) + 243 * rng.integers(-81, 82, size=len(x))
        fit = fit_samples(x[:32], y[:32], 5, 2)
        eye = np.eye(4, dtype=x.dtype)
        hits += np.array_equal(fit.columns(eye, 243), truth.columns(eye, 243))
    return hits


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--trials', type=int, default=32)
    parser.add_argument('--max-dim', type=int, default=2048)
    parser.add_argument('--passive-count', type=int, default=1000)
    args = parser.parse_args()
    for start in (3000, 52000):
        print('passive', start, passive(start, args.passive_count), '/', args.passive_count, flush=True)
    print('d rank pad  scalar_labels  reached_K  heldout_128  median_ms  p90_ms')
    cases = [(d, 8, 6) for d in [32, 128, 512, 2048, 8192] if d <= args.max_dim]
    cases += [(min(512, args.max_dim), r, p) for r, p in [(8, 0), (8, 2), (16, 6), (32, 6)]]
    for d, r, pad in cases:
        runs = [probe_trial(60000+s, d, r, 5, pad, np.int64) for s in range(args.trials)]
        reached, success, times = np.array(runs).T
        med, p90 = np.percentile(times * 1000, [50, 90])
        print(d, r, pad, 2*d*(r+pad), sum(reached == 5), int(success.sum()),
              f'{med:.2f}', f'{p90:.2f}', flush=True)
