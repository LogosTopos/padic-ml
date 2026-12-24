"""Check the NumPy chart against the actual library at non-tied radii."""

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
import pytest

from experiments.valuation import muon


def _loss(disks, x, y):
  return pml.losses.softmax_cross_entropy(
      x @ disks, y, temperature=muon.TEMPERATURE
  ).mean()


@pytest.fixture(scope='module')
def chart():
  centers = np.array([[1, 0, 2], [1, 0, 1], [1, 1, 0]])
  radius = np.array([[.42, .56, .84], [.62, .71, .94], [.39, .75, .48]])
  x = np.array([[1, 2, 3], [3, 1, 2], [0, 2, 1], [1, 0, 1]])
  y = np.array([2, 1, 2, 0])
  disks = pml.array(centers, radius=radius, p=3)
  reference = jax.jit(pml.value_and_grad(_loss))(disks, jnp.array(x), jnp.array(y))
  return radius, muon.design(x, centers), np.eye(3)[y], reference


def test_chart_reproduces_cross_entropy(chart):
  radius, inputs, y, (loss, _) = chart
  probs, _, _ = muon.predict(radius, inputs)
  np.testing.assert_allclose(muon.cross_entropy(probs, y), loss, atol=1e-6)


def test_smooth_gradient_matches_library_upward_slopes(chart):
  radius, inputs, y, (_, slopes) = chart
  np.testing.assert_allclose(
      muon.gradient(radius, inputs, y), slopes.values[..., 3], atol=1e-6
  )


def test_polar_does_not_fill_nullspace():
  matrix = np.array([[3., 4.], [0., 0.]])
  np.testing.assert_allclose(muon.polar(matrix), [[.6, .8], [0., 0.]], atol=1e-12)


@pytest.mark.parametrize('method', muon.METHODS)
def test_training_keeps_radii_in_open_edge(method):
  task = muon.problem(2, 3)
  result, _ = muon.train(task, method, .1)
  assert np.all((result > 1 / 3) & (result < 1))


@pytest.mark.parametrize('method', muon.METHODS)
def test_training_reduces_empirical_loss(method):
  task = muon.problem(1, 3)
  start, _, _ = muon.predict(task.initial, task.train)
  _, loss = muon.train(task, method, .01)
  assert loss < muon.cross_entropy(start, task.labels)
