"""Finite-width disk training compared with the ordinary expression graph."""

from functools import partial

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _deep_disk
from padic_ml import deep
import pytest


def _reference(weights, x, y):
  target = pml.array(y, p=3, log_radius=-5.)
  return pml.losses.direct_loss(deep.forward(weights, x), target).mean()


def test_mixed_disks_match_full_graph_and_its_directional_derivatives():
  ref = jax.jit(pml.value_and_grad(_reference))
  fast = jax.jit(pml.value_and_grad(_deep_disk.loss))
  rng = np.random.default_rng(42)
  x = jnp.asarray(rng.integers(-12, 16, (8, 2)))
  y = jnp.asarray(rng.integers(-243, 243, x.shape))
  levels = [-.1, -1, -1.8, -2., -3., -4., -5., -6., 0., -np.inf]
  for _ in range(5):
    weights = tuple(
        pml.array(rng.integers(-10, 11, shape), p=3,
                  log_radius=rng.choice(levels, shape))
        for shape in ((4, 2), (2, 2), (2, 2)))
    expected, a = ref(weights, x, y)
    result, b = fast(weights, x, y)
    np.testing.assert_allclose(result, expected, atol=1e-6)
    for field in ('values', 'available', 'margins', 'vertex_down'):
      for new, old in zip(getattr(b, field), getattr(a, field), strict=True):
        np.testing.assert_allclose(new, old, rtol=2e-5, atol=1e-7)


def test_truncation_keeps_last_branch_upward_derivative_at_precision_floor():
  # h1=1 and h2=1+3*w1. At radius 1, growing w1 increases loss at 1/6.
  # Shrinking w1 cannot improve on the target radius 1/3.
  weights = (pml.array([[0], [0]], p=3), pml.array([[0]], p=3, radius=1.))
  x = jnp.asarray([[1]])
  grad = pml.grad(partial(_deep_disk.loss, digits=1))
  slopes = jax.jit(grad)(weights, x, x)
  np.testing.assert_allclose(slopes.values[1][0, 0], [0, 0, 0, 1/6], atol=1e-6)


def test_input_shift_reads_one_extra_trit_including_negative_inputs():
  w = (pml.array([[0], [1]], p=3),)
  x = np.array([[-244], [-1], [2], [245]])
  got = _deep_disk.forward(w, x)
  np.testing.assert_array_equal(got.center, [[160], [241], [2], [83]])
  np.testing.assert_array_equal(got.log_radius, -5.)


def test_large_weight_valuations_do_not_overflow_reconstruction():
  # ±3**1000 are zero modulo 243. No intermediate needs to store 3**1000.
  w = pml.array(unit=[[1], [-1]], valuation=[[1000], [1000]], p=3)
  x = jnp.asarray([[-11], [0], [7]])
  got = _deep_disk.forward((w,), x)
  np.testing.assert_array_equal(got.center, [[232], [0], [7]])


def test_accumulator_rejects_width_before_integer_wraparound():
  # 2*256*(3**2 - 1)**2 = 32768, one beyond int16.
  w = pml.array(jnp.full((512, 256), 8, dtype=jnp.int16), p=3)
  x = jnp.full((1, 256), 26, dtype=jnp.int16)
  with pytest.raises(OverflowError):
    _deep_disk.forward((w,), x, digits=2)


def test_widening_input_allows_same_wide_dot_product():
  w = pml.array(jnp.full((512, 256), 8, dtype=jnp.int16), p=3)
  x = jnp.full((1, 256), 26, dtype=jnp.int32)
  got = _deep_disk.forward((w,), x, digits=2)
  np.testing.assert_array_equal(got.center, (26 + 512 * 8 * 8) % 9)
  assert got.dtype == x.dtype


def test_signed_extremes_and_depth_match_unbounded_integer_points():
  # The reference deliberately uses Python integers for the entire expression.
  info = jnp.iinfo(jnp.int32)
  x = np.array([[info.min, info.max], [-1001, 1001]], dtype=np.int32)
  rng = np.random.default_rng(699)
  weights = tuple(rng.integers(info.min//2, info.max//2, shape, dtype=x.dtype)
                  for shape in ((4, 2), (2, 2), (2, 2), (2, 2), (2, 2)))
  z = x.astype(object)
  h = z + np.concatenate([z, z // 3], axis=1) @ weights[0]
  for i, matrix in enumerate(weights[1:], start=1):
    h = h + 3**i * ((h // 3**(i-1))**2 @ matrix)
  disks = tuple(pml.array(w, p=3) for w in weights)
  got = jax.jit(_deep_disk.forward)(disks, jnp.asarray(x))
  np.testing.assert_array_equal(got.center, (h % 243).astype(x.dtype))
