"""Joint digit updates for a sum of squares over the 3-adic integers.

Each active unit is scale[i] * (rows[i] @ x)**2. Its scale is a power of
3 times a unit. Input weights may include x0 with any coefficient. At depth k
the scalar function has k correct digits. Only the visible k-s digits of
a row of scale 3**s times a unit are stored. All matrix shapes follow
rows: (rank, dim), probes: (dim, width), observed: (dim, width).
"""
from dataclasses import dataclass
import numpy as np


@dataclass
class Squares:
    scales: np.ndarray
    rows: np.ndarray
    depth: int

    def predict(self, x, modulus):
        h = x @ self.rows.T % modulus
        return ((h * h % modulus) @ self.scales) % modulus

    def columns(self, probes, modulus):
        h = self.rows @ probes % modulus
        return self.rows.T @ (self.scales[:, None] * h % modulus) % modulus


def empty(probes):
    return Squares(np.zeros(0, dtype=probes.dtype),
                   np.zeros((0, len(probes)), dtype=probes.dtype), 0)


def right_inverse(a):
    """Right inverse of a full-row-rank matrix modulo 3. Return None on rank loss."""
    m, n = a.shape
    aug = np.column_stack((a % 3, np.eye(m, dtype=a.dtype)))
    pivots = []
    for i in range(m):
        candidates = np.flatnonzero(aug[i, :n])
        # Rows already reduced by earlier pivots are tested in their given order.
        if not len(candidates):
            return None
        j = candidates[0]
        aug[i] = aug[i] * aug[i, j] % 3
        mult = aug[:, j].copy()
        mult[i] = 0
        aug = (aug - mult[:, None] * aug[i]) % 3
        pivots.append(j)
    out = np.zeros((n, m), dtype=a.dtype)
    if m:
        out[pivots] = aug[:, n:]
    return out


def split_normal(residual, z, capacity):
    """Write N Z as a sum v u (u^T Z) modulo 3, retaining only thin matrices."""
    scales, rows = [], []
    gram = z.T @ residual % 3
    while np.any(residual):
        if len(rows) >= capacity:
            return None
        diag = np.flatnonzero(gram.diagonal())
        if len(diag):
            i = diag[0]
            u = residual[:, i].copy()
            a = gram[i, i]
        else:
            # A nonzero symmetric matrix may have only off-diagonal entries.
            off = np.argwhere(gram)
            if not len(off):
                return None  # probes cannot see the restriction of this residual
            i, j = off[0]
            u = (residual[:, i] + residual[:, j]) % 3
            a = 2 * gram[i, j] % 3
        # a^{-1} = a for nonzero a in F_3.
        proj = u @ z % 3
        residual = (residual - a * u[:, None] * proj) % 3
        gram = (gram - a * proj[:, None] * proj) % 3
        scales.append(a)
        rows.append(u)
    return scales, rows


def step(model, probes, observed, capacity):
    """One joint update from Q Z mod 3**(k+1); return None if not liftable."""
    t = 3**model.depth
    modulus = 3 * t
    z = probes % 3
    error = (observed % modulus - model.columns(probes, modulus)) % modulus
    if np.any(error % t):
        return None
    residual = error // t
    u = model.rows % 3
    projected = u @ z % 3
    right = right_inverse(projected)
    if right is None:
        return None

    # C=Z right gives U C=I. For a symmetric residual R, residual=R Z.
    # The following computes L=C^T R - (C^T R C) U/2 without forming R.
    # R-U^T L-L^T U is the component on which new units can appear.
    cross = right.T @ residual.T % 3
    half = 2  # 1/2 in F_3
    linear = (cross - half * (cross @ z % 3 @ right % 3) @ u) % 3
    normal = (residual - u.T @ (linear @ z % 3) - linear.T @ projected) % 3
    born = split_normal(normal, z, capacity - len(u))
    if born is None:
        return None
    scales, rows = born
    # Each scale is 3**s or 2*3**s. The update is 3**(k-s) * L / unit.
    unit = np.where(model.scales % 2 == 0, 2, 1).astype(probes.dtype)
    stride = t // (model.scales // unit)
    refined = model.rows + stride[:, None] * (unit[:, None] * linear % 3)
    weights = model.scales
    if rows:
        refined = np.vstack((refined, rows))
        weights = np.concatenate((weights, t * np.asarray(scales, dtype=probes.dtype)))
    out = Squares(weights, refined, model.depth + 1)
    if np.any((out.columns(probes, modulus) - observed % modulus) % modulus):
        return None
    return out


def fit_columns(probes, observed, digits, capacity):
    """Fit from bilinear observations Q Z, one layer of precision at a time."""
    state = empty(probes)
    for _ in range(digits):
        candidate = step(state, probes, observed, capacity)
        if candidate is None:
            break
        state = candidate
    return state


def polarize(plus, minus, digits):
    """Obtain QZ from scalar labels f(e_i+z_j), f(e_i-z_j) for each i,j."""
    modulus = 3**digits
    return ((plus % modulus - minus % modulus) * pow(4, -1, modulus)) % modulus


def fit_samples(x, y, digits, capacity):
    """Passive, unstructured examples. Intended for small input dimension.

    At each depth infer the *one-digit* symmetric residual by a cached left
    inverse for the monomial design. Only the labeled examples enter the fit.
    """
    d = x.shape[1]
    i, j = np.triu_indices(d)
    design = (x[:, i] % 3) * (x[:, j] % 3) % 3
    z = np.eye(d, dtype=x.dtype)
    state = empty(z)
    inverse = right_inverse(design.T)
    if inverse is None:
        return state
    # Only these independent rows contribute to the matrix-vector product.
    idx = np.flatnonzero(np.any(inverse, axis=1))
    left = inverse[idx].T.copy()
    for k in range(digits):
        t = 3**k
        modulus = 3 * t
        error = (y % modulus - state.predict(x % modulus, modulus)) % modulus
        coefs = (left @ (error[idx] // t)) % 3
        symbol = np.zeros((d, d), dtype=x.dtype)
        symbol[i, j] = coefs * np.where(i == j, 1, 2) % 3
        symbol[j, i] = symbol[i, j]
        observed = state.columns(z, modulus) + t * symbol
        candidate = step(state, z, observed, capacity)
        if candidate is None or np.any(candidate.predict(x % modulus, modulus) != y % modulus):
            break
        state = candidate
    return state
