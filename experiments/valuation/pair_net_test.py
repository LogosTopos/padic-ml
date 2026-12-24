"""Independent checks of shared-weight sparse differentiation."""
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml

from experiments.valuation import pair_net


def test_repeated_ids_mixed_vertices_and_open_edges_match_full_jvp():
  params = (
      pml.array([[0, 1], [4, 2]], log_radius=[[0., -.3], [-1., -2.]], p=3),
      pml.array([[5, 3], [1, 0]], log_radius=[[-.3, -1.], [0., -2.]], p=3))
  batch = (jnp.array([0, 0, 1, 0]), jnp.array([1, 0, 0, 1]),
           jnp.array([[1], [2], [3], [0]]), jnp.array([[0], [1], [1], [0]], bool),
           jnp.array([[4, 5], [1, 7], [1, 8], [5, 2]]))
  ref, a = jax.jit(pml.value_and_grad(pair_net.loss))(params, *batch)
  val, b = jax.jit(pair_net.local_slopes)(params, *batch)
  np.testing.assert_allclose(ref, val, atol=1e-6)
  for field in ('values', 'available', 'vertex_down', 'margins'):
    for old, new in zip(getattr(a, field), getattr(b, field), strict=True):
      np.testing.assert_allclose(old, new, atol=1e-7, rtol=2e-5)


def test_split_has_no_shared_id_pair():
  train, test = pair_net.data(41, 16, 3, 32, .10)
  edges = [set(zip(np.asarray(batch[0]), np.asarray(batch[1]))) for batch in (train, test)]
  assert edges[0].isdisjoint(edges[1])


def test_point_evaluation_ignores_digits_outside_the_disk_prefix():
  w = pml.array([[1, 4, 7, 1_162_261_442]], p=3,
                log_radius=[[-1., -1., -1., -18.]])
  np.testing.assert_array_equal(pair_net.canonical(w), [[1, 1, 1, 1_162_261_442 % 81]])


def test_incompatible_square_residues_identify_first_digit_without_clean_labels():
  from experiments.valuation import unlock

  # v=1 gives residues 1 or 2. A single corrupted residue 0 is outvoted.
  batch = (None, jnp.zeros_like(jnp.arange(7)), None, None,
           jnp.array([[2], [1], [2], [1], [2], [1], [0]]), 1)
  _, v = unlock.initialize(1, batch, 'exclude')
  np.testing.assert_array_equal(v.center, [[1]])
