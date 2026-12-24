"""Finite-precision disk path for the ternary residual network.

Centers are handled as ordinary integer residues. The radius path uses
one-sided maxima, so digit slopes can still be obtained by pml.value_and_grad.
"""

import jax
import jax.numpy as jnp
import jaxtyping as jt
import numpy as np
from padic_ml import _array
from padic_ml import _numerics
from padic_ml import losses


def _log_norm(z):
  _, valuation = _numerics.decompose_int(z, 3)
  return jnp.where(z == 0, -jnp.inf, -valuation.astype(_array.LOG_RADIUS_DTYPE))


def _center(w, digits, dtype):
  """Reconstruct only the required trits, even for enormous valuations."""
  modulus = 3**digits
  scale = jnp.asarray(3, dtype=dtype) ** jnp.minimum(w.valuation, digits)
  return (w.unit.astype(dtype) % modulus * scale) % modulus


@_array.typed
def forward(
    weights: tuple[_array.PArray, ...],
    x: jt.Int[jax.Array, 'b d'] | jt.Int[np.ndarray, 'b d'],
    *,
    digits: int = 5,
) -> jt.Shaped[_array.PArray, 'b d']:
  """Forward on Z_3 disks (integral centers, radii <= 1) at K trits.

  Use exact signed integer inputs and static digits. Retain full input
  precision until x // 3. Thereafter a change at trit K cannot become
  visible below K: branch l removes l-1 trits and appends l zero trits.
  Output radii are floored at 3**-K to model this finite precision.

  Here 2*d*(3**K-1)**2 must fit the promoted center dtype. This suffices
  for every unreduced dot product and all scalar operations in this path.
  """
  if digits < 1 or any(w.p != 3 for w in weights):
    raise ValueError('Expected ternary weights and positive digits.')
  x = jnp.asarray(x)
  dtype = jnp.result_type(x, *(w.unit for w in weights))
  modulus = 3**digits
  if 2 * x.shape[1] * (modulus - 1)**2 > jnp.iinfo(dtype).max:
    raise OverflowError('Dot product bound exceeded. Reduce digits or widen inputs.')

  x = x.astype(dtype)
  z = jnp.concatenate((x, x // 3), axis=1)
  w = weights[0]
  h = (x % modulus + ((z % modulus) @ _center(w, digits, dtype)) % modulus) % modulus
  radius = _numerics.one_sided_max_reduce(
      _log_norm(z)[:, :, None] + w.log_radius, axis=1)

  # The branch at level K can still tie the radius floor when a weight
  # moves upward. Deeper branches are strictly below it on the unit disk.
  for level, w in enumerate(weights[1:digits+1], 1):
    shifted = h // 3**(level-1)
    norm = _log_norm(shifted)
    log_r = -_numerics.one_sided_max(-radius - (level-1), jnp.zeros_like(radius))
    # |2|_3 = 1. The two terms of the square are 2*c*delta and delta**2.
    square_r = _numerics.one_sided_max(norm + log_r, 2 * log_r)
    w_norm = jnp.where(w.unit == 0, -jnp.inf, -w.valuation.astype(radius.dtype))
    terms = _numerics.one_sided_max(
        2 * norm[:, :, None] + w.log_radius,
        square_r[:, :, None] + _numerics.one_sided_max(w_norm, w.log_radius),
    )
    branch = _numerics.one_sided_max_reduce(terms, axis=1) - level
    radius = _numerics.one_sided_max(radius, branch)

    if level < digits:
      q = 3**(digits-level)
      features = (shifted**2) % q
      update = (features @ _center(w, digits-level, dtype)) % q
      h = (h + 3**level * update) % modulus

  radius = _numerics.one_sided_max(radius, jnp.full_like(radius, -digits))
  return _array.array(h, p=3, log_radius=radius)


def loss(weights, x, y, *, digits=5):
  """Mean direct loss on y mod 3**digits, with integral targets."""
  out = forward(weights, x, digits=digits)
  labels = jnp.asarray(y, dtype=jnp.result_type(y, out.unit)) % (3**digits)
  target = _array.array(labels, p=3, log_radius=-digits)
  return losses.direct_loss(out, target).mean()
