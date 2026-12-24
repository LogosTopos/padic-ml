"""Mechanism checks for delayed activation, from integer formulas."""
import numpy as np
import pytest

from experiments.valuation.cubic import fit, prepare
from experiments.valuation.robust import loss


@pytest.mark.parametrize('grid', [True, False])
@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_all_visibility_depths(grid, dtype):
    rng = np.random.default_rng(83)
    x = rng.integers(243, size=(90, 7), dtype=dtype)
    g = rng.integers(243, size=(90, 6), dtype=dtype)
    if grid:
        g = g[:13]
    v = np.array([130, 6, 45, 54, 81, 0], dtype=dtype)
    w = rng.integers(243, size=(6, 6), dtype=dtype)
    h = (x[:, :1]+x[:, 1:] @ w.T) % 243
    values = (h**3 + h) % 243 * v % 243
    y = (values @ g.T if grid else (values*g).sum(axis=1, dtype=dtype)) % 243
    decoder = prepare(x, g, grid)
    net = fit(x, g, y, 5, decoder)
    assert net.depth == 5
    assert net.rows.dtype == dtype
    np.testing.assert_array_equal(net.readout, v)
    for i in range(6):
        np.testing.assert_array_equal(net.rows[i], w[i] % 3**(5-i))
    assert fit(x, g, y, 5, decoder, adaptive=False).depth == 1


def test_mismatched_examples_cannot_advance():
    x = np.array([[1, 0], [0, 1], [1, 0]])
    g = np.ones((3, 1), dtype=x.dtype)
    net = fit(x, g, np.array([2, 2, 5]), 5, prepare(x, g))
    assert net.depth == 1


def test_rank_loss_does_not_consume_any_digits():
    x = np.ones((14, 5), dtype=np.asarray(0).dtype)
    g = x[:, :2]
    assert prepare(x, g) is None


def test_point_loss_uses_first_disagreeing_digit():
    y = np.array([1, 3, 9, 27, 81, 243])
    assert loss(np.zeros_like(y), y, 5) == pytest.approx((1+1/3+1/9+1/27+1/81)/6)
