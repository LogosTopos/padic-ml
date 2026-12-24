"""Regression tests for the symmetric residual update and the data protocol."""
import numpy as np
import pytest

from experiments.valuation.lift import (
    empty, fit_columns, fit_samples, polarize, step,
)
from experiments.valuation.field import right_inverse
from experiments.valuation.lift_bench import paired_labels, teacher


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_polarization_uses_real_scalar_labels(dtype):
    rng = np.random.default_rng(302)
    model = teacher(rng, 7, 4, 5)
    z = rng.integers(3, size=(7, 5), dtype=dtype)
    pos, neg = paired_labels(model, z, 243)
    for j, col in enumerate(z.T):
        e = np.eye(7, dtype=dtype)
        np.testing.assert_array_equal(model.predict(e+col, 243), pos[:, j])
        np.testing.assert_array_equal(model.predict(e-col, 243), neg[:, j])
    np.testing.assert_array_equal(polarize(pos, neg, 5), model.columns(z, 243))


def test_off_diagonal_pivot():
    target = np.array([[0, 1], [1, 0]])
    z = np.eye(2, dtype=target.dtype)
    fit = fit_columns(z, target, 5, 2)
    np.testing.assert_array_equal(fit.columns(z, 243), target)


def test_new_row_waits_for_its_first_visible_digit():
    z = np.eye(3, dtype=np.asarray(0).dtype)
    q = np.diag([2, 27, 0])
    state = empty(z)
    for k, count in enumerate([1, 1, 1, 2, 2]):
        state = step(state, z, q, 2)
        assert len(state.scales) == count
        np.testing.assert_array_equal(state.columns(z, 3**(k+1)), q % 3**(k+1))


def test_insufficient_capacity_keeps_last_good_prefix():
    q = np.diag([1, 3])
    z = np.eye(2, dtype=q.dtype)
    assert fit_columns(z, q, 5, 1).depth == 1


def test_unobserved_component_cannot_be_certified():
    z = np.array([[1], [0]])
    q = np.diag([1, 3])
    fit = fit_columns(z, q @ z, 5, 2)
    assert fit.depth == 5
    assert fit.predict(np.array([[0, 1]]), 243)[0] == 0


def test_bad_sketch_stops_without_partial_digit():
    z = np.array([[1], [0]])
    observed = np.array([[0], [1]])
    assert fit_columns(z, observed, 5, 2).depth == 0


def test_inverse_rank_failure():
    assert right_inverse(np.array([[2, 0], [1, 0]])) is None


def test_later_digits_cannot_change_previous_fit():
    rng = np.random.default_rng(45)
    z = np.eye(9, dtype=np.asarray(0).dtype)
    q = teacher(rng, 9, 4, 5).columns(z, 243)
    state = fit_columns(z, q, 2, 4)
    altered = fit_columns(z, q % 9, 2, 4)
    np.testing.assert_array_equal(state.rows, altered.rows)


def test_passive_fit_from_data_with_anchor_cancellation():
    x = np.array([[1, 0], [0, 1], [1, 1], [2, 1]])
    y = x[:, 0]**2 + 2 * (x[:, 0] + 3*x[:, 1])**2
    fit = fit_samples(x, y, 5, 2)
    z = np.eye(2, dtype=x.dtype)
    np.testing.assert_array_equal(fit.columns(z, 243), [[3, 6], [6, 18]])


@pytest.mark.parametrize('dtype', [np.int32, np.int64])
def test_random_thin_sketch_with_prescribed_full_rank(dtype):
    rng = np.random.default_rng(125)
    d, r = 12, 5
    z = rng.integers(3, size=(d, r+3), dtype=dtype)
    z[:, :r] = np.eye(d, r, dtype=dtype)
    for _ in range(40):
        b = rng.integers(243, size=(r, d), dtype=dtype)
        b[:, :r] = np.eye(r, dtype=dtype)
        a = rng.integers(243, size=(r, r), dtype=dtype)
        q = b.T @ ((a+a.T) @ b % 243) % 243
        fit = fit_columns(z, q @ z, 5, r)
        assert fit.depth == 5
        np.testing.assert_array_equal(fit.columns(np.eye(d, dtype=dtype), 243), q)
