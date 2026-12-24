"""A nonlinear family with trainable readouts, projections and delayed digits.

An example is a pair (x, g), with g a vector of known context features.
One label is sum_i g_i v_i * (h_i + h_i**3),  h_i = x0 + u_i @ x[1:].
The solver never sees the target weights or their valuations.
"""
from dataclasses import dataclass
import numpy as np

from experiments.valuation.field import matmul, right_inverse


@dataclass
class Cubic:
    readout: np.ndarray
    rows: np.ndarray
    depth: int

    def predict(self, x, g, modulus, grid=False):
        h = (x[:, :1] + matmul(x[:, 1:], self.rows.T)) % modulus
        features = (h + (h*h % modulus)*h) % modulus
        values = features * self.readout % modulus
        if grid:
            return matmul(values, g.T) % modulus
        return (values * g).sum(axis=1, dtype=np.result_type(values, g)) % modulus


def empty(x, g):
    width = g.shape[1]
    return Cubic(np.zeros(width, dtype=x.dtype),
                 np.zeros((width, x.shape[1]-1), dtype=x.dtype), 0)


@dataclass
class Decoder:
    """A cached left inverse on digit residuals. Cartesian products factor."""
    left: np.ndarray
    right: np.ndarray | None
    width: int

    def coefficients(self, residual):
        if self.right is None:
            return (self.left @ residual % 3).reshape(self.width, -1)
        return (matmul(matmul(self.left, residual) % 3, self.right) % 3).T


def prepare(x, g, grid=False):
    """Compile an observation layout. The same decoder works at every digit."""
    width = g.shape[1]
    if grid:
        rx = right_inverse(x.T)
        rg = right_inverse(g.T)
        if rx is None or rg is None:
            return None
        return Decoder(rx.T.copy(), rg, width)
    design = ((g % 3)[:, :, None] * (x % 3)[:, None, :]).reshape(len(x), -1)
    inverse = right_inverse(design.T)
    if inverse is None:
        return None
    return Decoder(inverse.T.copy(), None, width)


def advance(state, coeff, adaptive=True):
    """Propose one digit. Return None when a fixed prefix cannot be extended."""
    k = state.depth
    unit = state.readout.copy()
    stride = np.full_like(unit, 3**k)
    for _ in range(k):
        divisible = unit % 3 == 0
        unit[divisible] //= 3
        stride[divisible] //= 3
    # sigma(h) = 2 h as a function on F3, but its formal derivative is 1.
    dv = 2 * coeff[:, 0] % 3
    rhs = (coeff[:, 1:] - coeff[:, :1] * (state.rows % 3)) % 3
    slope = np.where(state.readout == 0, coeff[:, 0], unit % 3)
    if not adaptive and k:
        # A shape digit at depth k is invisible if v is divisible by 3.
        slope = state.readout % 3
        stride.fill(3**k)
    if np.any(rhs[slope == 0]):
        return None
    du = (slope[:, None] * rhs) % 3
    return Cubic(state.readout + 3**k * dv, state.rows + stride[:, None]*du, k+1)


def fit(x, g, y, digits, decoder, adaptive=True):
    """Lift the complete batch. Check every predicted digit before accepting."""
    state = empty(x, g)
    if decoder is None:
        return state
    grid = decoder.right is not None
    for k in range(digits):
        t = 3**k
        modulus = 3*t
        pred = state.predict(x, g, modulus, grid)
        residual = ((y % modulus - pred) % modulus) // t
        candidate = advance(state, decoder.coefficients(residual), adaptive)
        if candidate is None:
            break
        if np.any(candidate.predict(x, g, modulus, grid) != y % modulus):
            break
        state = candidate
    return state
