"""Dense ternary residual networks with delayed, jointly trainable blocks.

A depth-L model takes B by d integral inputs and returns B by d outputs.
Weights are ordered from coarse to fine. Host fitting uses NumPy integers.
The JAX reference forward accepts parameter disks and exact input samples.
"""

from typing import NamedTuple

import numpy as np
from padic_ml import _array
from padic_ml import ops
from padic_ml import radix


class Fit(NamedTuple):
  """Number of verified low trits, corresponding weights and stopping reason."""

  weights: tuple[np.ndarray, ...]
  digits: int
  reason: str


def zeros(x, depth):
  """Allocate the two-scale stem and depth-1 square mixing matrices."""
  if depth < 1:
    raise ValueError('depth includes the stem and must be positive')
  d = x.shape[-1]
  return tuple(np.zeros((2*d if i == 0 else d, d), dtype=x.dtype)
               for i in range(depth))


@_array.typed
def forward(weights: tuple[_array.PArray, ...], x) -> _array.PArray:
  """Reference graph using the library's disk arithmetic, including JVPs."""
  x = _array.asarray(x, p=3)
  h = x + ops.concatenate((x, radix.shift(x)), axis=-1) @ weights[0]
  for layer, w in enumerate(weights[1:], start=1):
    z = radix.shift(h, layer - 1)
    h = h + (3**layer) * ((z**2) @ w)
  return h


def _features(h, layer):
  if layer == 0:
    return np.concatenate((h, h // 3), axis=-1)
  return h // (3**(layer-1))


def _pass(weights, x, digits, *, record=False):
  """Each residual can discard digits that its scale will shift out."""
  modulus = 3**digits
  features = []
  h = x
  for layer, w in enumerate(weights[:digits]):
    scale = 3**layer
    q = modulus // scale
    z = _features(h, layer) % q
    if layer:
      z = (z * z) % q
    if record:
      features.append(z % 3)
    h = (h % modulus + scale * ((z @ (w % q)) % q)) % modulus
  return h, features


def _check_precision(x, digits):
  # Dot products are computed before their modular reduction.
  if digits < 1 or not np.issubdtype(x.dtype, np.signedinteger):
    raise ValueError('Use positive precision and signed integer input')
  if 2 * x.shape[-1] * (3**digits - 1)**2 > np.iinfo(x.dtype).max:
    raise OverflowError('Increase the input integer width or reduce precision')


def predict(weights, x, digits):
  """Point prediction modulo 3**digits. Inputs can be negative integers."""
  x = np.asarray(x)
  _check_precision(x, digits)
  return _pass(weights, x, digits)[0]


def design(weights, x, k):
  """Coefficient matrix of the next trit, numbering output positions from 0."""
  x = np.asarray(x)
  _check_precision(x, k + 1)
  _, features = _pass(weights, x, k + 1, record=True)
  return np.concatenate(features, axis=-1)


def to_disks(result):
  """Embed a fitted prefix as disks. Unseen layers stay at the Gauss point."""
  return tuple(_array.array(w, p=3, log_radius=-float(max(result.digits-i, 0)))
               for i, w in enumerate(result.weights))


def _extend(a, left):
  """Extend a left inverse one column at a time over F_3.

  Existing features never change after their first appearance. The residual
  r of a new column z satisfies Lr=0. A nonzero row of I-AL, normalized
  to give one on z, supplies the new dual vector.
  """
  start = left.shape[0]
  out = np.empty((a.shape[1], a.shape[0]), dtype=a.dtype)
  out[:start] = left
  for i in range(start, len(out)):
    z = a[:, i]
    coeff = (out[:i] @ z) % 3
    residual = (z - a[:, :i] @ coeff) % 3
    pivots = np.flatnonzero(residual)
    if not len(pivots):
      return None
    j = pivots[0]
    row = -(a[j, :i] @ out[:i]) % 3
    row[j] += 1
    out[i] = row * residual[j] % 3
    out[:i] = (out[:i] - coeff[:, None] * out[i]) % 3
  return out


def _advance(weights, updates, k):
  """Row blocks are ordered by layer. Previously fixed trits never change."""
  start = 0
  result = list(weights)
  for layer, w in enumerate(weights[:k+1]):
    stop = start + len(w)
    result[layer] = w + (3**(k-layer)) * updates[start:stop]
    start = stop
  return tuple(result)


def fit(x, y, depth, digits):
  """Jointly fit all active matrices one output digit at a time on the CPU.

  Use exact signed integer samples x, y of the same shape (batch, width).
  A rank failure or an inconsistent batch returns the last accepted prefix.
  No hidden activations or teacher weights are needed.
  """
  x, y = np.asarray(x), np.asarray(y)
  if y.shape != x.shape or x.ndim != 2 or not np.issubdtype(y.dtype, np.signedinteger):
    raise ValueError('Expected paired integer matrices with identical shape')
  dtype = np.result_type(x, y)
  x, y = x.astype(dtype, copy=False), y.astype(dtype, copy=False)
  _check_precision(x, digits)
  weights = zeros(x, depth)
  left = np.empty((0, len(x)), dtype=dtype)
  for k in range(digits):
    q = 3**k
    pred, columns = _pass(weights, x, k + 1, record=k < depth)
    if columns:
      if sum(m.shape[1] for m in columns) > len(x):
        return Fit(weights, k, 'rank')
      a = np.concatenate(columns, axis=1)
      if 4 * len(x) > np.iinfo(dtype).max:
        raise OverflowError('Increase the integer width of the sample matrix')
      left = _extend(a, left)
      if left is None:
        return Fit(weights, k, 'rank')
    target = y % (3*q)
    residual = ((target - pred) // q) % 3
    delta = (left @ residual) % 3
    candidate = _advance(weights, delta, k)
    if not np.array_equal(predict(candidate, x, k+1), target):
      return Fit(weights, k, 'inconsistent')
    weights = candidate
  return Fit(weights, digits, 'complete')
