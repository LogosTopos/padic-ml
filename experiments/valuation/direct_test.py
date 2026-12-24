"""Exact tests for full-precision congruence elimination over Z/(3**K)."""
import numpy as np
import pytest

from experiments.valuation.direct import fit_direct, split_unit
from experiments.valuation.lift import fit_columns, polarize, step
from experiments.valuation.lift_bench import paired_labels, teacher


def test_split_preserves_each_unit():
    for q in (3, 9, 27, 81, 243, 729):
        for a in range(1, q):
            if a % 3:
                c, h = split_unit(a, q)
                assert c in (1, 2) and h % 3 == 1
                assert c * h**2 % q == a


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_offdiagonal_pivot_keeps_high_diagonal_digits(dtype):
    # Off-diagonal valuation 1. A pivot using only the leading diagonal
    # would divide by 9, but the cross terms are only divisible by 3.
    q = np.array([[9, 6], [6, 27]], dtype=dtype)
    z = np.eye(2, dtype=dtype)
    fit = fit_direct(z, q, 5, 2)
    np.testing.assert_array_equal(fit.columns(z, 243), q)
    assert fit.rows.dtype == fit.scales.dtype == dtype


def test_canonical_scales_can_continue_lifting():
    z = np.eye(3, dtype=int)
    q = np.array([[15, 3, 0], [3, 0, 0], [0, 0, 162]])
    fit = fit_direct(z, q, 4, 3)
    lifted = step(fit, z, q, 3)
    np.testing.assert_array_equal(lifted.columns(z, 243), q)


def test_full_rank_probes_recover_all_coefficients():
    rng = np.random.default_rng(283)
    d, r, m = 11, 4, 243
    eye = np.eye(d, dtype=int)
    for _ in range(50):
        b = rng.integers(m, size=(r, d))
        b[:, :r] = np.eye(r, dtype=int)
        z = rng.integers(m, size=(d, r + 2))
        z[:, :r] = eye[:, :r]
        a = rng.integers(m, size=(r, r)) * 3**rng.integers(5, size=r)
        q = b.T @ ((a + a.T) @ b % m) % m
        fit = fit_direct(z, q @ z % m, 5, r)
        np.testing.assert_array_equal(fit.columns(eye, m), q)


def test_zero_sketch_needs_no_rows():
    z = np.eye(3, dtype=int)
    fit = fit_direct(z, np.zeros_like(z), 5, 0)
    assert fit.rows.shape == (0, 3)
    np.testing.assert_array_equal(fit.predict(z, 243), np.zeros(3, dtype=int))


def test_capacity_is_a_hard_limit():
    z = np.eye(2, dtype=int)
    assert fit_direct(z, np.diag([1, 27]), 5, 1) is None


def test_rank_loss_can_block_both_methods():
    rng = np.random.default_rng(60002)
    net = teacher(rng, 128, 8, 5)
    z = rng.integers(3, size=(128, 14))
    observed = polarize(*paired_labels(net, z, 243), 5)
    assert fit_direct(z, observed, 5, 8) is None
    assert fit_columns(z, observed, 5, 8).depth < 5
