"""Arithmetic targets, seen and unseen pairs, and a structural rank failure."""

import numpy as np
import pytest
from padic_ml import deep
from experiments.valuation import deep_audit as audit


@pytest.mark.parametrize(('kind', 'base', 'extra'), [
    ('two', 4374, 4131), ('static', 5103, 4617), ('deep', 6561, 5832)])
def test_refitting_all_free_trits_meets_the_uniform_bound(kind, base, extra):
  data = audit.grid()
  for modified, expected in [(False, base), (True, extra)]:
    labels = audit.task(data, modified)
    refit = audit.fit_last(data, labels, kind)
    assert audit.hits(refit, data, labels, kind).sum() == expected


def test_three_layers_fit_arithmetic_predicate_from_observations():
  data = audit.grid()
  train, test = audit.split(data)
  labels = audit.task(data)
  result = deep.fit(data[train], labels[train], depth=3, digits=3)
  assert result.digits == 3
  np.testing.assert_array_equal(
      deep.predict(result.weights, data[test], 3), labels[test])


def test_exact_lift_rejects_the_hidden_input_condition():
  data = audit.grid()
  labels = audit.task(data, extra=True)
  result = deep.fit(data, labels, depth=3, digits=3)
  assert result.digits == 2 and result.reason == 'inconsistent'


def test_structural_rank_failure_despite_a_representable_target():
  data = audit.grid()
  labels = np.zeros_like(data)
  # The points admit W0=[-I;0] and all later features vanish modulo 3.
  result = deep.fit(data, labels, depth=3, digits=3)
  assert result.digits == 1 and result.reason == 'rank'


def test_high_trit_and_cross_channel_controls_have_a_low_digit_ceiling():
  data = audit.grid()
  x, y = data.T
  first, second = audit.task(data).T
  by_low = np.bincount(9*(x % 3) + 3*(y % 3) + second % 3).reshape(9, 3)
  by_x = np.bincount(9*x + first % 9).reshape(-1, 9)
  assert by_low.max(axis=1).sum() == len(data)//3
  assert by_x.max(axis=1).sum() == 2*len(data)//3
