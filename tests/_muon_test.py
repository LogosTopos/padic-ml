"""Acceptance and tree geometry for matrix momentum."""

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _muon
import pytest


RULES = pml.optimizers.MovementRules(
    domain=pml.Domain.Z_P, upward_vertex=pml.optimizers.Vertex.STOP)


def loss(w, x, y):
  return pml.losses.direct_loss(x @ w, y).mean()


def fit(rate=1., **kwargs):
  opt = pml.optimizers.muon(learning_rate=rate, rules=RULES, **kwargs)
  return opt, pml.optimizers.muon_step(loss, opt)


def test_polar_lifts_small_singular_mode():
  a = jnp.diag(jnp.asarray([1., .04]))
  s = np.linalg.svd(_muon.polar(a, 5), compute_uv=False)
  assert s.min() / s.max() > .5


def test_polar_preserves_rank_deficient_nullspace():
  a = jnp.asarray([[1., -1.], [0., 0.], [1., -1.]])
  np.testing.assert_allclose(_muon.polar(a, 5) @ jnp.ones(2), 0, atol=1e-6)


def test_zero_has_no_spurious_polar_direction():
  np.testing.assert_array_equal(_muon.polar(jnp.zeros((3, 5)), 5), 0)


def test_independent_arrivals_at_different_times():
  opt, _ = fit(rate=.3)
  w = pml.array([[0, 0]], radius=[[.35, .90]], p=3)
  x, y = jnp.array([[1]]), jnp.array([[0, 0]])
  slopes = pml.grad(loss)(w, x, y)
  update, _ = opt.update(slopes, opt.init(w), w)
  out = pml.optimizers.apply_updates(w, update)
  np.testing.assert_allclose(3.**out.log_radius, [[1/3, .60]], atol=1e-6)


def test_mixed_leaves_keep_constants_and_fixed_points():
  def direct(params, y):
    return pml.losses.direct_loss(params['w'] + params['b'], y).mean()

  opt, _ = fit()
  step = pml.optimizers.muon_step(direct, opt)
  params = dict(w=pml.array([[0, 0]], radius=[[1., 0.]], p=3),
                b=pml.array([0, 0], p=3), tag=jnp.array(7))
  result, _, _ = step(params, opt.init(params), jnp.array([[1, 1]]))
  assert result['tag'] == 7
  np.testing.assert_array_equal(result['w'].center, [[1, 0]])
  np.testing.assert_array_equal(result['b'].center, [0, 0])


def test_real_matrix_recovers_five_digits_without_fallback():
  x = jnp.array([[1, 3, 6], [3, 2, 9], [6, 3, 1], [4, 5, 7]])
  target = jnp.array([[19, 12, 32, 42], [41, 1, 90, 56], [73, 8, 78, 129]])
  w = pml.array(jnp.zeros_like(target), p=3, radius=1.)
  opt, step = fit()
  state = opt.init(w)
  for _ in range(5):
    w, state, r = step(w, state, x, x @ target)
    assert r.after < r.before and r.trials == 1 and not r.fallback
  np.testing.assert_array_equal(w.center, target)


def test_single_ray_recovers_from_real_adverse_tie():
  # Each anchor wants digit 0. Three tied sums want digit 1. Either
  # separate descent leaves the sums fixed, joint descent makes them worse.
  x = jnp.array([[1, 0], [0, 1], [1, 1], [1, 1], [1, 1]])
  y = jnp.array([[0], [0], [1], [1], [1]])
  w = pml.array([[0], [0]], radius=1., p=3)
  opt, step = fit()
  new, state, r = step(w, opt.init(w), x, y)
  assert r.after < r.before and r.fallback and r.trials == 6
  assert jnp.count_nonzero(new.log_radius) == 1
  np.testing.assert_array_equal(state[0], 0)


def test_flat_joint_problem_preserves_state():
  x, y = jnp.array([[1, 1]]), jnp.array([[1]])
  w = pml.array([[0], [0]], radius=1., p=3)
  _, step = fit()
  state = (jnp.ones_like(w.log_radius),)
  new, next_state, r = step(w, state, x, y)
  assert not r.accepted and r.after == r.before and r.trials == 0
  np.testing.assert_array_equal(new.log_radius, w.log_radius)
  np.testing.assert_array_equal(next_state[0], state[0])


def test_failed_search_rolls_back_parameters_and_history():
  # Artificial bad proposal points away from the desired center.
  x, y = jnp.array([[1]]), jnp.array([[1]])
  w = pml.array([[0]], radius=1., p=3)
  opt, _ = fit()
  state = (jnp.ones_like(w.log_radius),)

  def wrong_slope(w, x, y):
    return loss(w, x, y), pml.grad(loss)(w, x, 0 * y)

  step = pml.optimizers.muon_step(loss, opt, value_and_grad=wrong_slope)
  out, nxt, r = step(w, state, x, y)
  assert not r.accepted and r.trials == 10 and r.before == r.after
  np.testing.assert_array_equal(out.log_radius, w.log_radius)
  np.testing.assert_array_equal(nxt[0], state[0])


def test_optax_interface_jittable_at_other_prime():
  w = pml.array([[0, 0]], radius=1., p=5)
  slopes = pml.grad(loss)(w, jnp.array([[1]]), jnp.array([[3, 4]]))
  opt, _ = fit()
  proposal, _ = jax.jit(opt.update)(slopes, opt.init(w), w)
  np.testing.assert_array_equal(proposal.ray, [[3, 4]])


@pytest.mark.parametrize('momentum', [-1., 1.])
def test_invalid_momentum(momentum):
  with pytest.raises(ValueError):
    fit(momentum=momentum)


def test_numpy_decay_keeps_momentum_in_radius_precision():
  w = pml.array([[0]], p=3, radius=1.)
  opt, step = fit(momentum=np.float64(.95))
  _, state, _ = step(w, opt.init(w), jnp.array([[1]]), jnp.array([[2]]))
  assert state[0].dtype == w.log_radius.dtype
