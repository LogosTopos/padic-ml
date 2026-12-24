"""Fit the context-linear cubic model after pooling labeled context variants.

Given y(x, a*g), multiply by a^{-1} modulo 3**K to estimate y(x,g). Outputs
are compared across scales before fitting any digits. This requires an active
observation design or a matching grid in the data.
"""
import argparse
from dataclasses import dataclass
from time import perf_counter_ns

import numpy as np

from experiments.valuation.cubic import Cubic, fit, prepare
from experiments.valuation.field import right_inverse
from experiments.valuation.robust import loss


@dataclass
class Pool:
    values: np.ndarray
    valid: np.ndarray
    calls: int


def units(digits, count):
    """Different units up to sign. The bound is 3**(digits-1)."""
    if count > 3**(digits-1):
        raise ValueError("Too many scales for the requested precision")
    i = np.arange(count)
    a = 1 + i + i // 2
    if digits >= 3 and count >= 2:
        a[1] = 4   # put the bounded-error pair first
        if count >= 3:
            a[2] = 2
    return a


def pool(labels, scales, digits, threshold=2):
    """labels[t,i,j] is the observed scalar for (x[i], scales[t] * g[j]).

    threshold=2 accepts the first duplicate per cell. threshold=0 uses all
    observations and requires a unique mode. Unresolved cells are marked.
    """
    modulus = 3**digits
    rounds, n, m = labels.shape
    value = np.zeros(n*m, dtype=labels.dtype)
    best = np.zeros(n*m, dtype=int)
    valid = np.zeros(n*m, dtype=bool)
    history = np.empty((rounds, n*m), dtype=labels.dtype)
    pending = np.arange(n*m)
    calls = 0
    for t, scale in enumerate(scales):
        calls += len(pending)
        inv = pow(int(scale), -1, modulus)
        sample = labels[t].ravel()[pending] % modulus * inv % modulus
        history[t, pending] = sample
        hits = (history[:t+1, pending] == sample).sum(axis=0)
        if threshold:
            accepted = hits >= threshold
            value[pending[accepted]] = sample[accepted]
            valid[pending[accepted]] = True
            pending = pending[~accepted]
            if not len(pending):
                break
        else:
            # The candidate updated this round is the only one whose count rose.
            better = hits > best
            valid[hits == best] = False
            best[better] = hits[better]
            value[better] = sample[better]
            valid[better] = True
    return Pool(value.reshape(n, m), valid.reshape(n, m), calls)


def bounded_pair(first, scaled, digits, a=4, bound=1):
    """Two observations y+e and a*y+f with ordinary |e|,|f| <= bound."""
    q = 3**digits
    if a <= 2*bound or q <= 2*bound*(a+1):
        raise ValueError("The context scale and precision cannot separate this error range")
    gap = (a*first - scaled + q//2) % q - q//2
    e = (gap + a//2) // a
    f = a*e - gap
    valid = (np.abs(e) <= bound) & (np.abs(f) <= bound)
    return Pool((first - e) % q, valid, 2*first.size)


def bounded_repeat(labels, digits):
    """Maximum likelihood for iid symmetric ±1 contamination below rate 2/3."""
    q = 3**digits
    shifts = (labels - labels[0] + q//2) % q - q//2
    lo, hi = shifts.min(axis=0), shifts.max(axis=0)
    votes = (shifts == lo).sum(axis=0)
    # A spread of two forces the center, even when it received no votes.
    peak = np.where(2*votes > len(labels), lo, hi)
    offset = np.where(hi-lo == 2, lo+1, peak)
    valid = (hi-lo == 2) | ((hi-lo < 2) & (2*votes != len(labels)))
    return Pool((labels[0]+offset) % q, valid, labels.size)


def fit_pool(x, g, pooled, digits):
    """Retain complete rows to preserve the Cartesian solve."""
    use = pooled.valid.all(axis=1)
    design = prepare(x[use], g, grid=True)
    return fit(x[use], g, pooled.values[use], digits, design)


def observations(net, x, g, scales, modulus):
    """Evaluate an actual forward pass at every queried context."""
    contexts = (scales[:, None, None] * g) % modulus
    out = net.predict(x, contexts.reshape(-1, g.shape[1]), modulus, grid=True)
    return out.reshape(len(x), len(scales), len(g)).transpose(1, 0, 2).copy()


def trial(seed, dim, width, rate, noise):
    rounds, digits = 8, 5
    q = 3**digits
    rng = np.random.default_rng(seed)
    teacher = Cubic(rng.integers(q, size=width),
                    rng.integers(q, size=(width, dim-1)), digits)
    x = rng.integers(q, size=(dim+6, dim))
    g = rng.integers(q, size=(width, width))
    while right_inverse(g.T) is None:
        g = rng.integers(q, size=(width, width))
    xt = rng.integers(q, size=(128, dim))
    gt = rng.integers(q, size=(128, width))
    expected = teacher.predict(xt, gt, q)

    scales = units(digits, rounds)
    panel = observations(teacher, x, g, scales, q)
    repeated = np.broadcast_to(panel[:1], panel.shape)
    dirty = rng.random(panel.shape) < rate
    error = dirty * rng.choice([-1, 1], size=panel.shape)
    if noise == 'broad':
        # Corrupt labels by a random unit, missing the correct lowest trit.
        error = dirty * (3*rng.integers(q//3, size=panel.shape) + rng.integers(1, 3, size=panel.shape))
    if noise in ('fixed', 'coherent'):
        # One common bias across readings, either after or before scaling.
        error = error[:1]
    repeated = (repeated + error) % q
    if noise == 'coherent':
        error = scales[:, None, None] * error
    panel = (panel + error) % q

    results = {}
    # Paired ablation with both raw contexts passed to the original exact fit.
    tick = perf_counter_ns()
    both = np.concatenate((g, 4*g % q))
    values = np.concatenate((panel[0], panel[1]), axis=1)
    raw = fit(x, both, values, digits, prepare(x, both, grid=True))
    ms = (perf_counter_ns() - tick) * 1e-6
    pred = raw.predict(xt, gt, q)
    results['raw-pair'] = [np.array_equal(pred, expected), loss(pred, expected, digits), 2., ms]
    same = np.ones_like(scales)
    comparisons = [
        ('repeat-mode', pool, (repeated, same, digits, 0)),
        ('scaled-mode', pool, (panel, scales, digits, 0)),
        ('repeat-two', pool, (repeated, same, digits, 2)),
        ('scaled-two', pool, (panel, scales, digits, 2)),
        ('repeat-three', pool, (repeated, same, digits, 3)),
        ('scaled-three', pool, (panel, scales, digits, 3)),
    ]
    if noise != 'broad':
        comparisons.extend([
            ('repeat-ML8', bounded_repeat, (repeated, digits)),
            ('repeat-ML2', bounded_repeat, (repeated[:2], digits)),
            ('scaled-pair', bounded_pair, (panel[0], panel[1], digits)),
        ])
    for name, method, args in comparisons:
        tick = perf_counter_ns()
        pooled = method(*args)
        model = fit_pool(x, g, pooled, digits)
        ms = (perf_counter_ns() - tick) * 1e-6
        pred = model.predict(xt, gt, q)
        results[name] = [np.array_equal(pred, expected), loss(pred, expected, digits),
                         pooled.calls / pooled.values.size, ms]
    return results


def report(start, count, d, width, rate, noise):
    runs = [trial(s, d, width, rate, noise) for s in range(start, start + count)]
    for name in runs[0]:
        success, distance, reads, ms = np.array([r[name] for r in runs]).T
        print(f'{d:3} {width:3} {rate:.0%} {noise:8} {name:12} {int(success.sum()):3}/{count}'
              f' {distance.mean():.6f} {reads.mean():.3f} {np.median(ms):.2f}', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=162000)
    parser.add_argument('--trials', type=int, default=32)
    args = parser.parse_args()
    print('d m rate noise method test_pass mean_distance reads/cell median_ms')
    for d, m, rate, noise in [(32, 8, .10, 'impulse'), (128, 64, .10, 'impulse'),
                              (256, 128, .10, 'impulse'), (128, 64, .20, 'impulse'),
                              (128, 64, .10, 'broad'), (128, 64, .10, 'fixed'),
                              (128, 64, .10, 'coherent')]:
        report(args.start, args.trials, d, m, rate, noise)
