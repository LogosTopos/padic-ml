"""Affine single-coordinate slopes for a joint proposal, including digit rays.

See experiments/valuation/slope.md for derivation and precision limits.
All weights share one conservative group for checked joint steps.
"""

import math

import jax
import jax.numpy as jnp
from padic_ml import _array
from padic_ml import _movement
from padic_ml import _numerics
from padic_ml import _tangent
from padic_ml import losses as objectives


def _log_norm(x):
  return jnp.where(x.unit == 0, -jnp.inf, -x.valuation.astype(x.log_radius.dtype))


def _inverse(units, p):
  """Fermat inversion, used only for nonzero residues. Small p."""
  value = jnp.ones_like(units)
  base = units % p
  n = p - 2
  while n:
    if n & 1:
      value = value * base % p
    n //= 2
    if n:
      base = base * base % p
  return value


def _digit(w):
  """The digit of the current representative at the moving vertex."""
  _, power, level, _, _ = _movement._child_parts(w)
  return jnp.where(level < w.valuation, 0, (w.unit // power) % w.p)


def _ce_coefficient(z, labels, temperature):
  """d CE / d ln(output norm) before reducing the batch."""
  top = jnp.maximum(_log_norm(z), z.log_radius)
  logits = -(math.log(z.p) / temperature) * top
  # An exact zero output uses a constant branch of the loss.
  exact = jnp.any(jnp.isposinf(logits), axis=1, keepdims=True)
  probs = jax.nn.softmax(jnp.where(exact, 0, logits), axis=1)
  label = jnp.arange(z.shape[1]) == labels[:, None]
  others = jnp.where(label, 0, probs).sum(axis=1, keepdims=True)
  return jnp.where(exact, 0, jnp.where(label, others, -probs)) / temperature


def _columns(fn, *arrays):
  """Apply fn to columns, materializing up to 16 (batch, feature) masks."""
  columns = tuple(a.T for a in arrays)
  if arrays[0].shape[1] <= 16:
    return jax.vmap(fn)(columns)
  return jax.lax.map(fn, columns, batch_size=16)


def _integer_output(w, x):
  """Dense integer fast path. Caller guarantees exact representability."""
  log_x = _log_norm(x)

  def radius(column):
    return _numerics.one_sided_max_reduce(log_x + column[0], axis=1)

  top = _columns(radius, w.log_radius).T
  return _array.array(x.center @ w.center, p=w.p, log_radius=top)


def _forward(w, x, y, loss, temperature, integer_centers):
  output = _integer_output(w, x) if integer_centers else x @ w
  if loss == 'direct':
    losses = objectives.direct_loss(output, y)
  elif loss == 'ce':
    losses = objectives.softmax_cross_entropy(output, y, temperature=temperature)
  else:
    raise ValueError("loss must be 'direct' or 'ce'")
  return output, losses


def affine_loss(w, x, y, *, loss='direct', temperature=1.0, integer_centers=False):
  """Scalar forward for line search. Same preconditions as affine_slopes."""
  x = _array.asarray(x, p=w.p)
  _, losses = _forward(w, x, y, loss, temperature, integer_centers)
  return losses.mean()


def affine_slopes(w, x, y, *, loss='direct', temperature=1.0, integer_centers=False):
  """Return (mean loss, _tangent.Slopes) for X @ W, including one-sided ties.

  W is a (d,m) PArray. X is a (B,d) exact integer array or exact PArray.
  Direct targets have shape (B,m); CE labels have shape (B,). Use static
  loss='direct' or 'ce' and static temperature under jit. Assumes small p,
  exact representability of centers, and normal-range radii and slopes.
  Static integer_centers=True uses native integer matmul. It additionally
  requires integral X and W centers, with no overflow of the dot products.
  """
  p = w.p
  x = _array.asarray(x, p=p)
  output, losses = _forward(w, x, y, loss, temperature, integer_centers)
  z = output - y if loss == 'direct' else output

  # A tied maximum admits an upward movement along each winner, but
  # shrinking any individual winner leaves its competitors unchanged.
  u = w.log_radius
  log_x = _log_norm(x)
  log_z = _log_norm(z)
  top = z.log_radius
  inside = log_z <= top
  if loss == 'direct':
    half = (p ** log_x) / 2
    coefficient = inside
  else:
    ce = _ce_coefficient(z, y, temperature)
    inv_radius = jnp.where(jnp.isfinite(u), p ** (-u), 0)
    coefficient = jnp.where(inside, ce, 0)

  def reduce_column(column):
    radii, peak, factor = column
    active = (log_x + radii == peak[:, None]) & jnp.isfinite(peak[:, None])
    if loss == 'direct':
      contribution = jnp.where(factor[:, None], half, -half)
    else:
      inv = jnp.where(jnp.isfinite(radii), p ** (-radii), 0)
      contribution = factor[:, None] * inv
    up = jnp.where(active, contribution, 0)
    return (up.sum(axis=0), jnp.abs(up).sum(axis=0),
            active.sum(axis=1) == 1, jnp.argmax(active, axis=1))

  # Every (sample, output) contributes to at most one descending weight.
  up, up_abs, unique, j = (a.T for a in _columns(reduce_column, u, top, coefficient))
  if loss == 'direct' and isinstance(y, _array.PArray):
    # A constant target disk at the same radius blocks shrinkage but
    # not growth. Its zero tangent must participate in a tie.
    unique &= output.log_radius > y.log_radius
  b = jnp.arange(x.shape[0])[:, None]
  c = jnp.arange(w.shape[1])[None, :]
  vertex = _movement.is_vertex(u)
  branching = vertex[j, c]
  residual = jnp.where(log_z == top, z.unit % p, 0)
  digit = (_digit(w)[j, c] - residual * _inverse(x.unit[b, j], p)) % p
  digit = jnp.where(branching, digit, 0)
  can_match = unique & jnp.where(branching, inside, log_z < top)
  if loss == 'direct':
    # Default slope +|x|/2 changes to -|x|/2 on the matching child.
    default = jnp.where(unique, half[b, j], 0)
    correction = jnp.where(can_match, -2 * default, 0)
  else:
    # A stationary logit contributes zero on every nonmatching ray.
    default = jnp.zeros_like(top)
    correction = jnp.where(can_match, -ce * inv_radius[j, c], 0)

  zeros = jnp.zeros_like(u)
  common = zeros.at[j, c].add(default)
  by_digit = jnp.zeros((*w.shape, p), dtype=u.dtype)
  down = common[..., None] + by_digit.at[j, c, digit].add(correction)
  if loss == 'direct':
    down_abs = jnp.broadcast_to(common[..., None], down.shape)
  else:
    down_abs = by_digit.at[j, c, digit].add(jnp.abs(correction))
  best = zeros.at[j, c].add(default + jnp.minimum(correction, 0))

  count = losses.size
  available = _tangent.available(w)
  values = jnp.concatenate([down, up[..., None]], axis=-1) / count
  absolute = jnp.concatenate([down_abs, up_abs[..., None]], axis=-1)
  margins = absolute * ((count + 40) * jnp.finfo(u.dtype).eps / (2 * count))
  return losses.mean(), _tangent.Slopes(
      values=jnp.where(available, values, 0),
      available=available,
      margins=jnp.where(available, margins, 0),
      groups=jnp.zeros((w.size,), dtype=jnp.int32),
      vertex_down=jnp.where(vertex & available[..., 0], best / count, 0),
  )
