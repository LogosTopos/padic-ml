"""Joint proposals on contaminated data, checked against the whole-batch loss."""
import csv
import numpy as np

from benchmark import data, DIGITS, MOD
from joint import quadratic_form
from tree_steps import joint_fit


def run(seed):
    x, labels, teacher = data(seed)
    x, y = x[:32], labels[:32].copy()
    rng = np.random.default_rng(seed + 100_000)
    y[rng.choice(32, 4, replace=False)] += rng.choice([-1, 1], 4)
    target = quadratic_form(teacher) % MOD
    row = {'seed': seed}
    for name, adaptive, e in [('strict', True, 0), ('uniform', False, 4),
                              ('adaptive', True, 4)]:
        _, w, trace, stop = joint_fit(x, y, DIGITS, adaptive, e)
        row[name + '_depth'] = len(trace)
        row[name + '_exact'] = int(np.array_equal(quadratic_form(w) % MOD, target))
        row[name + '_stop'] = stop
    return row


if __name__ == '__main__':
    import jax
    jax.config.update('jax_enable_x64', True)
    rows = [run(s) for s in range(4000, 4200)]
    with open('noise.csv', 'w', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for name in ['strict', 'uniform', 'adaptive']:
        print(name, sum(r[name + '_exact'] for r in rows), '/', len(rows))
