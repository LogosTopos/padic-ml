"""Checks for active noisy labels and the assumptions needed for recovery."""

from itertools import product

import numpy as np
import pytest

from experiments.valuation.cubic import Cubic
from experiments.valuation.noise_grid import (
    bounded_pair, bounded_repeat, fit_pool, observations, pool, units,
)


@pytest.mark.parametrize('a,bound', [(4, 1), (16, 7)])
def test_bounded_observations_recover_every_residue_and_error_pair(a, bound):
    y = np.arange(243)[:, None, None]
    errors = np.arange(-bound, bound+1)
    e = errors[None, :, None]
    f = errors[None, None, :]
    first, scaled = np.broadcast_arrays((y+e) % 243, (a*y+f) % 243)
    result = bounded_pair(first, scaled, 5, a, bound)
    assert result.valid.all()
    assert np.all(result.values == y)


def test_reject_insufficient_precision():
    with pytest.raises(ValueError):
        bounded_pair(np.array([0]), np.array([0]), 2)


def test_repeated_measurement_likelihood_agrees_with_exhaustive_search():
    # Work across the wraparound boundary at zero.
    errors = np.array(list(product([-1, 0, 1], repeat=5))).T
    labels = errors % 27
    likelihood = bounded_repeat(labels, 3)
    offsets = (labels[:, :, None] - np.arange(27) + 13) % 27 - 13
    scores = np.where((np.abs(offsets) <= 1).all(axis=0), (offsets == 0).sum(axis=0), -1)
    unique = (scores == scores.max(axis=1, keepdims=True)).sum(axis=1) == 1
    np.testing.assert_array_equal(likelihood.valid, unique)
    np.testing.assert_array_equal(likelihood.values[unique], np.argmax(scores, axis=1)[unique])


def test_distinct_unit_contexts_have_distinct_impulse_offsets():
    a = units(5, 81)
    assert len(np.unique(np.r_[a, -a] % 243)) == 162


def test_tied_mode_is_missing_and_repeated_winner_can_break_tie():
    panels = np.array([[8, 8], [9, 9], [8, 8], [9, 9], [7, 9]])[:, :, None]
    result = pool(panels, np.ones(5, dtype=int), 5, 0)
    assert result.valid[:, 0].tolist() == [False, True]
    assert result.values[1, 0] == 9


def test_only_cells_awaiting_an_answer_consume_more_calls():
    a = units(5, 5)
    labels = a[:, None, None] * np.array([[241, 242, 0]]) % 243
    labels[:2, 0, 1] -= 1
    labels[:, 0, 2] += 1
    result = pool(labels, a, 5)
    assert result.calls == 2 + 4 + 5
    assert result.valid.tolist() == [[True, True, False]]
    assert result.values[0, :2].tolist() == [241, 242]


def test_exact_context_intervention_fits_hidden_digits_even_with_fixed_bias():
    rng = np.random.default_rng(418)
    teacher = Cubic(np.array([1, 6, 81]), rng.integers(243, size=(3, 6)), 5)
    x = np.eye(7, dtype=int)
    g = np.eye(3, dtype=int)
    y = observations(teacher, x, g, np.array([1, 4]), 243)
    error = rng.choice([-1, 1], size=(7, 3))
    pooled = bounded_pair((y[0]+error) % 243, (y[1]+error) % 243, 5)
    fitted = fit_pool(x, g, pooled, 5)
    xx = rng.integers(243, size=(128, 7))
    gg = rng.integers(243, size=(128, 3))
    np.testing.assert_array_equal(fitted.predict(xx, gg, 243), teacher.predict(xx, gg, 243))


def test_scale_coherent_error_can_look_like_a_clean_wrong_label():
    y = np.arange(243)
    wrong = (y+1) % 243
    result = bounded_pair(wrong, 4*wrong % 243, 5)
    assert result.valid.all()
    np.testing.assert_array_equal(result.values, wrong)
