"""Compare affine slopes with independent one-sided JVPs from padic_ml."""

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
import pytest

from experiments.valuation import slope


@pytest.mark.parametrize(('loss', 'p'), [('direct', 2), ('ce', 3), ('direct', 5)])
def test_random_affine_slopes_match_jvp(loss, p):
  temperature = .7

  def objective(w, x, y):
    if loss == 'ce':
      return pml.losses.softmax_cross_entropy(
          x @ w, y, temperature=temperature
      ).mean()
    return pml.losses.direct_loss(x @ w, y).mean()

  reference = jax.jit(pml.value_and_grad(objective))
  fast = jax.jit(slope.affine_slopes, static_argnames=('loss', 'temperature'))
  for seed in range(12):
    rng = np.random.default_rng(seed)
    units = rng.choice([-1, 0, 1, p + 1, -p - 1], (4, 3))
    levels = rng.choice([-2., -1., -.5, 0., .25, 1., -np.inf], units.shape)
    if seed == 0:
      levels.fill(0.)
    w = pml.array(unit=units, valuation=rng.integers(-2, 3, units.shape),
                  log_radius=levels, p=p)
    xu = rng.choice([-1, 1, 0], (7, 4))
    xu[0] = 0
    xv = rng.integers(-1, 2, xu.shape)
    x = pml.array(unit=xu, valuation=xv, p=p)
    shape = (7, 3) if loss == 'direct' else (7,)
    y = jnp.asarray(rng.integers(3, size=shape))
    baseline, a = reference(w, x, y)
    value, b = fast(w, x, y, loss=loss, temperature=temperature)
    np.testing.assert_allclose(value, baseline, atol=1e-6)
    np.testing.assert_array_equal(b.available, a.available)
    np.testing.assert_allclose(b.values, a.values, rtol=2e-5, atol=2e-6)
    np.testing.assert_allclose(b.margins, a.margins, rtol=2e-5, atol=1e-11)
    np.testing.assert_allclose(b.vertex_down, a.vertex_down, rtol=2e-5, atol=2e-6)


def test_tied_affine_terms_have_no_individual_down_slope():
  w = pml.array([[0], [0]], p=3, radius=1.)
  _, slopes = slope.affine_slopes(w, jnp.array([[1, 1]]), jnp.array([[1]]))
  np.testing.assert_allclose(slopes.values[:, 0], [[0., 0., 0., .5]] * 2)


def test_vertex_average_uses_a_separate_best_digit_per_example():
  w = pml.array([[0]], p=3, radius=1.)
  _, slopes = slope.affine_slopes(w, jnp.array([[1], [1]]), jnp.array([[0], [1]]))
  np.testing.assert_allclose(slopes.values[0, 0], [0., 0., .5, .5])
  np.testing.assert_allclose(slopes.vertex_down, [[-.5]])


@pytest.mark.parametrize('loss', ['ce', 'direct'])
def test_integral_fast_path_with_partial_column_tile(loss):
  rng = np.random.default_rng(37)
  w = pml.array(rng.integers(-8, 9, (6, 19)), p=3,
                log_radius=rng.choice([-2., -1., -.5, 0.], (6, 19)))
  x = jnp.asarray(rng.integers(-4, 5, (11, 6)))
  y = jnp.asarray(rng.integers(19, size=11 if loss == 'ce' else (11, 19)))
  fast = jax.jit(slope.affine_slopes, static_argnames=('loss', 'integer_centers'))
  value, a = fast(w, x, y, loss=loss, integer_centers=True)
  baseline, b = fast(w, x, y, loss=loss)
  np.testing.assert_allclose(value, baseline, atol=1e-6)
  np.testing.assert_allclose(a.values, b.values, atol=1e-6)


def test_classification_slopes_drive_checked_muon_across_vertex():
  from functools import partial

  rules = pml.optimizers.MovementRules(
      domain=pml.Domain.Z_P, upward_vertex=pml.optimizers.Vertex.STOP)
  opt = pml.optimizers.muon(learning_rate=.12, rules=rules)
  loss = partial(slope.affine_loss, loss='ce')
  grad = partial(slope.affine_slopes, loss='ce')
  x = jnp.array([[1, 0], [0, 1], [1, 3], [1, 6], [6, 1], [3, 1]])
  y = jnp.array([0, 1, 0, 0, 1, 1])
  w = pml.array([[0, 0], [0, 0]], radius=1., p=3)
  state = opt.init(w)
  step = pml.optimizers.muon_step(loss, opt, value_and_grad=grad)
  for _ in range(10):
    w, state, r = step(w, state, x, y)
    assert r.after < r.before and not r.fallback
  assert jnp.min(w.log_radius) < -1
  assert pml.losses.softmax_cross_entropy(x @ w, y).mean() < .20
