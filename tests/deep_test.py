"""Independent point, increment, rank and recovery checks."""

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import deep
import pytest


def _integer(weights, x):
  """Direct unreduced Python integers, also valid for negative inputs."""
  z = x.astype(object)
  h = z + np.concatenate([z, z // 3], axis=1) @ weights[0]
  for i, w in enumerate(weights[1:], start=1):
    h = h + 3**i * (((h // 3**(i-1))**2) @ w)
  return h


@pytest.mark.parametrize('depth', [1, 2, 4, 7])
def test_point_network_agrees_with_unbounded_integer_arithmetic(depth):
  rng = np.random.default_rng(602)
  x = rng.integers(-2000, 2000, (12, 3))
  w = tuple(rng.integers(-15, 12, a.shape) for a in deep.zeros(x, depth))
  exact = _integer(w, x)
  for k in range(1, 9):
    np.testing.assert_array_equal(deep.predict(w, x, k), exact % 3**k)


def test_reference_graph_handles_nontrivial_residuals():
  x = jnp.array([[2, -1], [-3, 2], [3, 6]])
  w = (np.array([[0, 1], [1, 0], [1, 1], [0, 1]]),
       np.array([[0, 0], [1, 0]]), np.array([[0, 1], [1, 0]]))
  y = jax.jit(deep.forward)(tuple(pml.array(a, p=3) for a in w), x)
  np.testing.assert_array_equal(y.center, _integer(w, np.asarray(x)))
  assert jnp.all(pml.ispadic(y))


def test_joint_increment_including_carries_and_hidden_shifts():
  rng = np.random.default_rng(240)
  x = rng.integers(-200, 200, (18, 3))
  weights = tuple(rng.integers(-100, 100, a.shape) for a in deep.zeros(x, 5))
  before = _integer(weights, x)
  for k in range(7):
    delta = tuple(rng.integers(3, size=a.shape) for a in weights[:k+1])
    new = list(weights)
    for j, update in enumerate(delta):
      new[j] = new[j] + 3**(k-j)*update
    change = _integer(new, x) - before
    np.testing.assert_array_equal(change % (3**k), 0)
    expected = deep.design(weights, x, k) @ np.vstack(delta)
    np.testing.assert_array_equal((change // 3**k) % 3, expected % 3)


def test_deep_training_recovers_each_observable_parameter_digit():
  rng = np.random.default_rng(347)
  x = rng.integers(-3**8, 3**8, (112, 8))
  teacher = tuple(rng.integers(3**(7-i), size=a.shape)
                  for i, a in enumerate(deep.zeros(x, 6)))
  y = (_integer(teacher, x) % 3**7).astype(x.dtype)
  result = deep.fit(x, y, depth=6, digits=7)
  assert result.digits == 7
  for w, expected in zip(result.weights, teacher, strict=True):
    np.testing.assert_array_equal(w, expected)


def test_rank_failure_preserves_last_identifiable_prefix():
  # Stem exactly cancels the skip. All later features vanish.
  x = np.array([[1], [3], [4], [5]])
  y = np.zeros_like(x)
  fit = deep.fit(x, y, depth=2, digits=3)
  assert (fit.reason, fit.digits) == ('rank', 1)
  np.testing.assert_array_equal(fit.weights[0], [[2], [0]])
  np.testing.assert_array_equal(fit.weights[1], 0)


def test_inconsistent_trit_preserves_earlier_constraints():
  x = np.array([[1], [3], [4], [1]])
  y = x.copy()
  y[-1, 0] += 3
  result = deep.fit(x, y, depth=1, digits=4)
  assert (result.reason, result.digits) == ('inconsistent', 1)
  np.testing.assert_array_equal(deep.predict(result.weights, x, 1), y % 3)


def test_disks_have_layer_dependent_radii_and_no_fictitious_digits():
  x = np.array([[1], [2], [3], [4]])
  y = np.array([[4], [5], [3], [7]])
  f = deep.fit(x, y, depth=4, digits=2)
  assert f.digits == 2
  for i, w in enumerate(deep.to_disks(f)):
    np.testing.assert_array_equal(w.log_radius, [-2, -1, 0, 0][i])


def test_reject_unsafe_dot_product_bound():
  x = np.array([[1, 2]], dtype=np.int32)
  with pytest.raises(OverflowError):
    deep.predict(deep.zeros(x, 1), x, 10)
