"""Paired audit of digit scheduling for the two-unit Z_3 regression oracle.

Compute candidate outputs with integer network evaluations, independently of
the increment formula. Both schedules see identical data and tie priorities.
Run from the repository root with `python experiments/valuation/audit.py`.
"""

import argparse
import csv
from itertools import product
from math import gcd
from pathlib import Path

import numpy as np


DIGITS = np.array(list(product(range(3), repeat=4)), dtype=np.int64)
MOD = 3**5
SIGNATURE = 3 ** np.arange(32, dtype=np.int64)  # 32 trits fit in int64
POLICIES = ('lex', 'raw', 'distinct', 'defer')
GROUPS = ('independent', 'aligned', 'one unit', 'no units', 'blocked', 'other cancel')


def form(w):
    h = w.copy()
    h[:, 0] = 1
    return (h.T * w[:, 0]) @ h % MOD


def task(seed):
    """Same draw as oracle/benchmark.py. Teacher parameters stay outside fitting."""
    rng = np.random.default_rng(seed)
    w = rng.integers(MOD, size=(2, 4), dtype=np.int64)
    x = rng.integers(MOD, size=(512, 4), dtype=np.int64)
    y = (x[:, :1] + x[:, 1:] @ w[:, 1:].T)**2 @ w[:, 0]
    y += MOD * rng.integers(-81, 82, size=512, dtype=np.int64)
    return x[:32], y[:32], w


def stratum(w):
    a, b = w[:, 0]
    scale = gcd(a, b, MOD)
    d = w[0, 1:] - w[1, 1:]
    same = np.all(d % 3 == 0)
    if same and scale < MOD and (a + b) % (3 * scale) == 0:
        if 3 * scale < MOD and (a + b) % (9 * scale) and np.any(d % 9):
            return 'blocked'
        return 'other cancel'
    if a % 3 and b % 3:
        return 'aligned' if same else 'independent'
    return 'one unit' if a % 3 or b % 3 else 'no units'


def children(x, row, t, adaptive):
    # t = 3**k. Delayed coordinates can vary by multiples of t/gcd(t,v).
    q = t // gcd(t, row[0]) if adaptive else t
    w = row + DIGITS * [t, q, q, q]
    duplicate = np.zeros(len(w), dtype=bool)
    if adaptive:
        off = w[:, 0] == 0
        duplicate = off & np.any(DIGITS[:, 1:] != 0, axis=1)
        w[off, 1:] = 0
    h = x[:, :1] + x[:, 1:] @ w[:, 1:].T
    value = (w[:, 0] * h**2).T
    return w, value, duplicate


def fitted_form(x, y, adaptive, policy, priorities):
    w = np.zeros((2, 4), dtype=np.int64)
    for k in range(5):
        t = 3**k
        first, a, ld = children(x, w[0], t, adaptive)
        second, b, rd = children(x, w[1], t, adaptive)
        # All pairs already agree in their first k digits. Left floor division
        # incorporates the borrow for negative residuals.
        left = ((y - a) // t % 3) @ SIGNATURE
        right = (b // t % 3) @ SIGNATURE
        i, j = np.nonzero(left[:, None] == right)
        if not len(i):
            break
        if policy in ('distinct', 'defer') and adaptive:
            keep = ~(ld[i] | rd[j])
            i, j = i[keep], j[keep]
        if policy == 'defer':
            active = (first[i, 0] != 0).astype(int) + (second[j, 0] != 0)
            keep = active == active.min()
            i, j = i[keep], j[keep]
        index = 0 if policy == 'lex' else np.argmin(priorities[k, i, j])
        w = np.stack([first[i[index]], second[j[index]]])
        assert np.all((y - a[i[index]] - b[j[index]]) % (3*t) == 0)
    return form(w)


def run(start, count, repeat, checks=None):
    reference = {}
    if checks is not None:
        with checks.open() as file:
            reference = {int(r['seed']): r for r in csv.DictReader(file)}
    outcomes = np.empty((count, len(POLICIES), repeat, 2), dtype=bool)
    groups = []
    for n, seed in enumerate(range(start, start + count)):
        x, y, w = task(seed)
        target = form(w)
        groups.append(stratum(w))
        for rep in range(repeat):
            rng = np.random.default_rng([seed, rep, 20261224])
            keys = rng.random((5, len(DIGITS), len(DIGITS)))
            for p, name in enumerate(POLICIES):
                if name == 'lex' and rep:
                    outcomes[n, p, rep] = outcomes[n, p, 0]
                    continue
                for delayed in (0, 1):
                    if name == 'distinct' and not delayed:
                        # With no inactive-digit collapsing, every label is distinct.
                        outcomes[n, p, rep, 0] = outcomes[n, 1, rep, 0]
                        continue
                    got = fitted_form(x, y, delayed, name, keys)
                    ok = np.array_equal(got, target)
                    outcomes[n, p, rep, delayed] = ok
                    if name == 'lex' and seed in reference:
                        field = ('uniform_exact', 'adaptive_exact')[delayed]
                        assert ok == int(reference[seed][field])
    return outcomes, np.array(groups)


def report(outcomes, groups):
    rank = np.select([groups == 'independent', np.isin(groups, ['one unit', 'aligned'])],
                     [2, 1], default=0)
    print('rank mod 3     n    uniform  adaptive  (lex)')
    for k in (2, 1, 0):
        rows = outcomes[rank == k, 0, 0]
        uniform, adaptive = rows.sum(axis=0)
        print(f'{k:10}  {len(rows):4}   {uniform:5}    {adaptive:5}')
    print('stratum       n   policy      uniform   adaptive    paired gains / losses   delta (SE by target)')
    for g in ('all', *GROUPS):
        rows = outcomes if g == 'all' else outcomes[groups == g]
        if len(rows) == 0:
            continue
        for i, name in enumerate(POLICIES):
            results = rows[:, i, :1] if name == 'lex' else rows[:, i]
            a, b = results.sum(axis=(0, 1))
            diff = results[..., 1].astype(int) - results[..., 0]
            wins, losses = (diff > 0).sum(), (diff < 0).sum()
            se = (diff.mean(axis=1).std(ddof=1) / np.sqrt(len(rows))
                  if len(rows) > 1 else np.nan)
            attempts = results[..., 0].size
            print(f'{g:13} {len(rows):4}  {name:8} {a:4}/{attempts:<5} {b:4}/{attempts:<5}'
                  f'        +{wins:<4} / -{losses:<4}       {diff.mean():+7.2%} ({se:.2%})')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--start', type=int, default=3000)
    parser.add_argument('--count', type=int, default=1000)
    parser.add_argument('--repeat', type=int, default=3)
    parser.add_argument('--reference', type=Path, help='Check shared seeds against oracle/results.csv')
    args = parser.parse_args()
    report(*run(args.start, args.count, args.repeat, args.reference))
