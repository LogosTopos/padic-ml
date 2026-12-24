"""The joint coordinates and the checked continuous optimization path."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import affine
from padic_ml import deep


def test_basis_creates_one_observation_per_coordinate():
  a = np.array([[1, 1, 1], [2, 2, 2], [0, 1, 2], [1, 0, 1], [2, 1, 0]])
  s = deep.basis(a)
  np.testing.assert_array_equal(a[[0, 2, 3]] @ s % 3, np.eye(3))
  assert deep.basis(a[:3]) is None


def test_basis_removes_tied_downward_slopes():
  a = np.array([[1, 1], [1, 2]])
  z = pml.array([[0], [0]], p=3, radius=1.)
  target = pml.array([[1], [2]], p=3, log_radius=-1.)
  _, raw = affine.affine_slopes(z, a, target)
  _, rotated = affine.affine_slopes(z, (a @ deep.basis(a)) % 3, target)
  np.testing.assert_array_equal(raw.values[..., :3], 0.)
  np.testing.assert_allclose(rotated.values[:, 0, :3],
                             [[.25, -.25, .25], [.25, .25, -.25]])


def test_fast_integer_jvp_respects_tied_maximum():
  w = pml.array([[0], [0]], p=3, radius=1.)
  x = jnp.array([[1, 1]])
  y = pml.array([[0]], p=3, log_radius=-1.)
  objective = partial(affine.affine_loss, integer_centers=True)
  slopes = jax.jit(pml.grad(objective))(w, x, y)
  np.testing.assert_array_equal(slopes.values[:, 0], [[0., 0., 0., .5]] * 2)


def test_fixed_target_radius_blocks_shrinking_as_in_full_jvp():
  w = pml.array([[0, 1], [2, 2]], p=3, log_radius=[[-1., -.5], [-1., -2.]])
  x = jnp.array([[1, 0], [0, 1], [1, 1], [0, 0], [2, 0]])
  y = pml.array([[0, 1], [0, 2], [2, 0], [2, 0], [0, 0]], p=3, log_radius=-1.)
  def objective(w, x, y):
    return pml.losses.direct_loss(x @ w, y).mean()
  baseline, ref = jax.jit(pml.value_and_grad(objective))(w, x, y)
  value, fast = affine.affine_slopes(w, x, y, integer_centers=True)
  np.testing.assert_allclose(value, baseline, atol=1e-6)
  np.testing.assert_allclose(fast.values, ref.values, atol=1e-6)
  np.testing.assert_allclose(fast.vertex_down, ref.vertex_down, atol=1e-6)


def test_continuous_steps_alone_can_learn_all_four_trits():
  rng = np.random.default_rng(7355)
  x = rng.integers(243, size=(24, 3))
  u = rng.integers(81, size=(6, 3))
  v = rng.integers(27, size=(3, 3))
  w = rng.integers(9, size=(3, 3))
  h = x + np.column_stack((x, x//3)) @ u
  h = (h + 3 * ((h**2) @ v)) % 81
  y = (h + 9 * (((h//3)**2) @ w)) % 81
  fit = deep.hybrid(x, y, 3, 4, warmup=0)
  assert fit.verified == 4
  assert [s.trit for s in fit.stages] == [0, 1, 2, 3]
  assert all(s.accepted and s.after < s.before for s in fit.stages)
  for got, expected in zip(fit.weights, (u, v, w), strict=True):
    np.testing.assert_array_equal(got, expected)


def test_conflicting_labels_stop_before_higher_trits():
  x = np.array([[1], [3], [1], [1], [3]])
  y = x + np.array([[3], [0], [3], [0], [0]])
  f = deep.hybrid(x, y, 1, 4)
  assert (f.reason, f.verified, len(f.stages)) == ('partial', 1, 1)
  assert f.stages[0].matches == .8
  np.testing.assert_array_equal(deep.predict(f.weights, x, 1), y % 3)


def test_rank_failure_never_counts_unidentifiable_trits():
  x = np.array([[1], [3], [4], [5]])
  y = np.zeros_like(x)
  f = deep.hybrid(x, y, 2, 2)
  assert (f.reason, f.verified, f.stages) == ('rank', 1, ())


def test_partial_proposal_never_becomes_a_verified_disk_digit():
  w = (np.array([[5], [4]]), np.array([[2]]))
  disks = deep.to_disks(deep.Training(w, 1, 'partial', ()))
  np.testing.assert_array_equal(disks[0].center, [[2], [1]])
  np.testing.assert_array_equal(disks[0].log_radius, -1.)
  np.testing.assert_array_equal(disks[1].center, [[0]])
  np.testing.assert_array_equal(disks[1].log_radius, 0.)
