"""Checks of first-trit repair on passive, independently corrupted outputs."""

import numpy as np
from padic_ml import deep
import pytest

from experiments.valuation import deep_noise as noisy


def test_centered_correction_handles_wrap_in_both_directions():
    x = np.tile([[1], [3]], (16, 1))
    clean = np.tile([[0], [242]], (16, 1))
    y = clean.copy()
    y[0, 0], y[1, 0] = 242, 0
    np.testing.assert_array_equal(noisy.repair(x, y, 5), clean)


def test_each_channel_can_be_clean_even_if_no_row_is_clean():
    basis = np.eye(4, dtype=np.asarray(0).dtype)
    x = np.tile(np.vstack([basis, 3*basis]), (16, 1))
    y = x.copy()
    y[np.arange(len(x)), np.arange(len(x)) // 8 % 4] += 1
    assert np.all(np.any(x != y, axis=1))
    bank = dict(digits=5, budget=128, seed=7)
    assert not np.array_equal(noisy.repair(x, y, whole=True, **bank), x)
    np.testing.assert_array_equal(noisy.repair(x, y, **bank), x)


def test_rank_failure_is_not_filled_with_a_guessed_digit():
    x = np.zeros_like(np.arange(24)).reshape(12, 2)
    assert noisy.repair(x, x, 5) is None
    assert noisy.fit(x, x, 4, 5).digits == 0


def test_repair_then_fit_predicts_independent_rows_with_four_blocks():
    x, y, xt, yt = noisy.data(257000, 6, 4, 5, 128, .10, 'unit')
    params = noisy.fit(x, y, 4, 5, seed=657000)
    assert params.digits == 5
    np.testing.assert_array_equal(deep.predict(params.weights, xt, 5), yt)


def test_discarding_a_label_can_lose_a_pivot_at_later_depth():
    x, y, xt, yt = noisy.data(257000, 6, 4, 5, 32, .10, 'unit')
    cleaned = noisy.repair(x, y, 5, seed=657000)
    dropped = noisy.masked_fit(x, y, 4, 5, cleaned)
    fixed = deep.fit(x, cleaned, 4, 5)
    assert not np.array_equal(deep.predict(dropped, xt, 5), yt)
    np.testing.assert_array_equal(deep.predict(fixed.weights, xt, 5), yt)


@pytest.mark.parametrize('noise', ['wide', 'next'])
def test_later_inconsistency_can_be_repaired_at_its_own_digit(noise):
    x, y, xt, yt = noisy.data(257000, 4, 4, 5, 96, .10, noise)
    assert noisy.fit(x, y, 4, 5, seed=657000).digits == 1
    model = noisy.adaptive_fit(x, y, 4, 5, seed=657000)
    np.testing.assert_array_equal(deep.predict(model.weights, xt, 5), yt)
