"""Exact common-prefix steps for a two-unit square network over Z_3.

A row [v, u1, ..., ud] represents v * (x0 + u @ x[1:])**2.
Integers are representatives modulo 3**depth. Test sizes fit NumPy int64.
"""
from functools import cache
from itertools import product

import numpy as np

P = 3


def predict(x, w):
    h = x[:, :1] + x[:, 1:] @ w[:, 1:].T
    return (h * h) @ w[:, 0]


def quadratic_form(w):
    rows = w.copy()
    rows[:, 0] = 1
    return rows.T @ (w[:, :1] * rows)


def depths(w, k, adaptive):
    """At output depth k, shape digits beyond k-v_p(v) can still wait."""
    levels = np.full_like(w, k)
    if adaptive:
        for j in range(len(w)):
            scale = 1
            while scale <= k and w[j, 0] % (P**scale) == 0:
                levels[j, 1:] -= 1
                scale += 1
    return levels


@cache
def digit_grid(d):
    return np.array(list(product(range(P), repeat=d)), dtype=np.asarray(0).dtype)


def options(x, row, levels, adaptive):
    """List one unit's descendants and their next output digit increments."""
    digits = digit_grid(len(row))
    if adaptive and row[0] == 0:
        # Leaving v at zero leaves all shape coordinates at the Gauss point.
        digits = digits[(digits[:, 0] != 0) | np.all(digits == 0, axis=1)]
    candidates = row + digits * (P**levels)
    v = row[0]
    k, j = levels[:2]
    h = (x[:, 0] + x[:, 1:] @ row[1:]) % P
    du = (x[:, 1:] @ digits[:, 1:].T) % P
    dv = digits[:, 0]
    if j == 0:
        # New unit. At its first digit we need the whole square.
        delta = dv * (h[:, None] + du)**2
    else:
        # All terms quadratic in the increments vanish at this precision.
        unit = v // (P**(k - j)) % P
        delta = dv * h[:, None]**2 + 2 * unit * h[:, None] * du
    return candidates, (delta % P).T


def best_pair(a, b, rhs, max_misses):
    """Match on disjoint subsets, then maximize agreement among the survivors.

    Any pair missing at most e rows must match an entire subset of an (e+1)-way
    partition. Cost depends on hash collisions and can reach all pairs.
    """
    missing = (rhs - a) % P
    pairs = set()
    for block in np.array_split(np.arange(len(rhs)), max_misses + 1):
        table = {}
        for j, vec in enumerate(b[:, block]):
            table.setdefault(vec.tobytes(), []).append(j)
        for i, vec in enumerate(missing[:, block]):
            for j in table.get(vec.tobytes(), ()):
                pairs.add((i, j))
    if not pairs:
        return None
    ii, jj = np.array(sorted(pairs)).T
    misses = np.count_nonzero(missing[ii] != b[jj], axis=1)
    best = np.argmin(misses)
    if misses[best] > max_misses:
        return None
    return ii[best], jj[best]


def propose(x, y, w, k, adaptive=True, max_misses=0):
    """Select a child with maximum prefix agreement. Break ties lexicographically.

    Samples already wrong modulo 3**k cannot be repaired by a deeper child.
    They still participate in the JAX loss check.
    """
    error = y - predict(x, w)
    live = (error % (P**k) == 0)
    rhs = (error[live] // (P**k)) % P
    levels = depths(w, k, adaptive)
    left, a = options(x[live], w[0], levels[0], adaptive)
    right, b = options(x[live], w[1], levels[1], adaptive)
    if max_misses:
        pair = best_pair(a, b, rhs, max_misses)
        if pair is None:
            return None
        i, j = pair
        return np.stack((left[i], right[j]))

    # Exact matching only needs the first right child for each signature.
    index = {}
    for j, column in enumerate(b):
        index.setdefault(column.tobytes(), j)
    for i, required in enumerate((rhs - a) % P):
        j = index.get(required.tobytes())
        if j is not None:
            return np.stack((left[i], right[j]))
    return None


def fit(x, y, digits=5, adaptive=True):
    """Greedy exact lifting. Stop at the first depth with no joint match."""
    w = np.zeros((2, x.shape[1]), dtype=np.asarray(0).dtype)
    path = [w]
    for k in range(digits):
        w = propose(x, y, w, k, adaptive)
        if w is None:
            break
        path.append(w)
    return path
