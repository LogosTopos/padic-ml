"""A reproduction of the *task distribution* in Salazar et al., App. F.4."""
import csv
from pathlib import Path

import numpy as np

from joint import P, fit, predict, quadratic_form

DIGITS = 5
MOD = P**DIGITS


def data(seed):
    rng = np.random.default_rng(seed)
    w = rng.integers(MOD, size=(2, 4))
    x = rng.integers(MOD, size=(512, 4))
    noise = MOD * rng.integers(-81, 82, size=len(x))
    return x, predict(x, w) + noise, w


def direct_quadratic(x, y):
    """Recover the 10 monomial coefficients directly, via unit pivots mod 243."""
    i, j = np.triu_indices(x.shape[1])
    aug = np.column_stack((x[:, i] * x[:, j], y)) % MOD
    for col in range(len(i)):
        choices = np.flatnonzero(aug[col:, col] % P)
        if not len(choices):
            return None
        row = col + choices[0]
        aug[[col, row]] = aug[[row, col]]
        aug[col] = aug[col] * pow(int(aug[col, col]), -1, MOD) % MOD
        factors = aug[:, col].copy()
        factors[col] = 0
        aug = (aug - factors[:, None] * aug[col]) % MOD
    matrix = np.zeros((x.shape[1], x.shape[1]), dtype=np.asarray(0).dtype)
    matrix[i, j] = aug[:len(i), -1]
    matrix[i, j] *= np.where(i == j, 1, pow(2, -1, MOD))
    matrix[j, i] = matrix[i, j]
    return matrix % MOD


def run(seed):
    x, y, teacher = data(seed)
    a, b = x[:32], y[:32]
    target = quadratic_form(teacher) % MOD
    row = {'seed': seed}
    for name, adaptive in [('uniform', False), ('adaptive', True)]:
        path = fit(a, b, DIGITS, adaptive)
        w = path[-1]
        depth = len(path) - 1
        assert np.all((predict(a, w) - b) % (P**depth) == 0)
        recovered = np.array_equal(quadratic_form(w) % MOD, target)
        heldout = np.all((predict(x[32:], w) - y[32:]) % MOD == 0)
        if recovered:
            assert heldout
        row[name + '_depth'] = depth
        row[name + '_exact'] = int(recovered)
        row[name + '_test'] = int(heldout)
    row['quadratic_exact'] = int(np.array_equal(direct_quadratic(a, b), target))
    return row


if __name__ == '__main__':
    rows = [run(seed) for seed in range(3000, 4000)]
    with Path('results.csv').open('w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in ['uniform', 'adaptive', 'quadratic']:
        print(name, sum(r[name + '_exact'] for r in rows), '/', len(rows))
    print('adaptive failures', [r['seed'] for r in rows if not r['adaptive_exact']])
