"""One-shot congruence elimination for full-precision sketches QZ mod 3**K.

Run paired timings from the repo root with python -m experiments.valuation.direct.
"""
from time import perf_counter_ns

import numpy as np

from experiments.valuation.lift import Squares, fit_columns, polarize
from experiments.valuation.lift_bench import paired_labels, teacher


def split_unit(value, modulus):
    """Return c in {1,2}, h = 1 mod 3 with c h² = value mod 3**j."""
    c = value % 3
    h = 1
    stride = 3
    while stride < modulus:
        # The inverse derivative of c h² modulo 3 is 2c since h = 1 mod 3.
        digit = ((value - c * h * h) // stride * (2 * c)) % 3
        h += stride * digit
        stride *= 3
    return c, h


def fit_direct(probes, observed, digits, capacity):
    """Fit by full-precision symmetric pivots. Return None on a failed pivot.

    Inputs are signed integer arrays. Use the same bounded arithmetic as
    lift.fit_columns. An exact sketch fit alone cannot certify unseen directions.
    """
    modulus = 3**digits
    z = probes % modulus
    residual = observed % modulus
    gram = z.T @ residual % modulus
    scales, rows = [], []
    power = 1
    while np.any(residual):
        if len(rows) == capacity or not np.any(gram):
            return None
        # Removing a pivot of valuation s keeps all entries divisible by 3**s.
        while not np.any(gram % (3 * power)):
            power *= 3
        if np.any(residual % power):
            return None
        leading = gram // power % 3
        diagonal = np.flatnonzero(leading.diagonal())
        if len(diagonal):
            i = diagonal[0]
            col = residual[:, i]
            pivot = gram[i, i]
        else:
            # Only the leading diagonals vanish. Keep their higher digits.
            i, j = np.argwhere(leading)[0]
            col = (residual[:, i] + residual[:, j]) % modulus
            pivot = (gram[i, i] + 2 * gram[i, j] + gram[j, j]) % modulus

        # Pull out the common power before inversion. One scalar square root
        # per pivot places the output in the same convention as the digit lift.
        q = modulus // power
        inv = pow(int(pivot // power), -1, q)
        c, h = split_unit(inv, q)
        row = (col // power * h) % q
        scale = power * c
        proj = row @ z % q
        residual = (residual - (scale * row[:, None] % modulus) * proj) % modulus
        gram = (gram - (scale * proj[:, None] % modulus) * proj) % modulus
        scales.append(scale)
        rows.append(row)
    return Squares(np.asarray(scales, dtype=z.dtype),
                   np.asarray(rows, dtype=z.dtype).reshape(-1, len(z)), digits)


def paired_run(seed, d, rank=8, pad=6, digits=5):
    """Match the seed, probe and held-out draws in lift_bench.probe_trial."""
    rng = np.random.default_rng(seed)
    q = 3**digits
    net = teacher(rng, d, rank, digits)
    z = rng.integers(3, size=(d, rank + pad))
    plus, minus = paired_labels(net, z, q)
    # Alternate order. Both clocks include scalar-label polarization and fitting.
    solvers = (fit_columns, fit_direct)
    models, times = [None, None], [0, 0]
    for index in (seed % 2, 1 - seed % 2):
        start = perf_counter_ns()
        observed = polarize(plus, minus, digits)
        models[index] = solvers[index](z, observed, digits, rank)
        times[index] = (perf_counter_ns() - start) * 1e-6

    x = rng.integers(q, size=(128, d))
    y = net.predict(x, q)
    passed = []
    for model in models:
        if model is not None and model.depth == digits:
            np.testing.assert_array_equal(model.columns(z, q), observed)
        passed.append(model is not None and np.array_equal(model.predict(x, q), y))
    return *times, *passed


if __name__ == '__main__':
    print('d     lift_ms  direct_ms  median_ratio  lift_pass  direct_pass')
    for dim in (128, 512, 2048, 8192):
        runs = [paired_run(seed, dim) for seed in range(60000, 60032)]
        lift, direct, a, b = np.array(runs).T
        print(f'{dim:4}  {np.median(lift):7.2f}  {np.median(direct):9.2f}'
              f'  {np.median(lift/direct):11.2f}  {int(a.sum()):9}  {int(b.sum()):11}',
              flush=True)
