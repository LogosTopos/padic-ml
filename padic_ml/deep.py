"""Dense ternary residual networks with delayed, jointly trainable blocks.

A depth-L model takes B by d integral inputs and returns B by d outputs.
Weights are ordered from coarse to fine. Host fitting uses NumPy integers.
The JAX reference forward accepts parameter disks and exact input samples.
"""

from functools import lru_cache, partial
from typing import NamedTuple

import jax.numpy as jnp
import numpy as np
from padic_ml import _array
from padic_ml import _deep_disk
from padic_ml import _movement
from padic_ml import _muon
from padic_ml import affine
from padic_ml import ops
from padic_ml import radix


disk_forward = _deep_disk.forward
disk_loss = _deep_disk.loss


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
  """Embed only the verified prefix of fit or hybrid as parameter disks."""
  digits = result.digits if isinstance(result, Fit) else result.verified
  return tuple(_array.array(w % (3**max(digits-i, 0)), p=3,
                            log_radius=-float(max(digits-i, 0)))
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


def _samples(x, y, digits):
  x, y = np.asarray(x), np.asarray(y)
  if (y.shape != x.shape or x.ndim != 2 or x.dtype.kind != 'i'
      or y.dtype.kind != 'i'):
    raise ValueError('Expected paired signed integer matrices of identical shape')
  dtype = np.result_type(x, y)
  x, y = x.astype(dtype, copy=False), y.astype(dtype, copy=False)
  _check_precision(x, digits)
  if 4 * len(x) > np.iinfo(dtype).max:
    raise OverflowError('Increase the integer width of the sample matrix')
  return x, y


def fit(x, y, depth, digits):
  """Jointly fit all active matrices one output digit at a time on the CPU.

  Use exact signed integer samples x, y of the same shape (batch, width).
  A rank failure or an inconsistent batch returns the last accepted prefix.
  No hidden activations or teacher weights are needed.
  """
  x, y = _samples(x, y, digits)
  weights = zeros(x, depth)
  left = np.empty((0, len(x)), dtype=x.dtype)
  for k in range(digits):
    q = 3**k
    pred, columns = _pass(weights, x, k + 1, record=k < depth)
    if columns:
      if sum(m.shape[1] for m in columns) > len(x):
        return Fit(weights, k, 'rank')
      a = np.concatenate(columns, axis=1)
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


class Stage(NamedTuple):
  """Diagnostics for one trit of continuous training in the new basis."""

  trit: int
  before: float
  after: float
  accepted: int
  fallback: int
  matches: float


class Training(NamedTuple):
  """Candidate weights and count of exactly matched low trits."""

  weights: tuple[np.ndarray, ...]
  verified: int
  reason: str
  stages: tuple[Stage, ...]


@lru_cache(maxsize=8)
def _trainer(rate, ns_steps):
  rules = _movement.MovementRules(
      domain=_movement.Domain.Z_P, upward_vertex=_movement.Vertex.STOP)
  opt = _muon.muon(learning_rate=rate, rules=rules, ns_steps=ns_steps)
  objective = partial(affine.affine_loss, integer_centers=True)
  grad = partial(affine.affine_slopes, integer_centers=True)
  return opt, _muon.muon_step(objective, opt, value_and_grad=grad)


def basis(a):
  """Find S with A[pivots] S = I modulo 3, using only input features."""
  if a.shape[1] > len(a):
    return None
  if 4*len(a) > np.iinfo(a.dtype).max:
    raise OverflowError('Increase the integer width of the sample matrix')
  left = _extend(a % 3, np.empty((0, len(a)), dtype=a.dtype))
  if left is None:
    return None
  # The left inverse is supported exactly on the chosen independent rows.
  return left[:, np.any(left != 0, axis=0)]


def _learn_trit(features, target, rate, ns_steps, steps):
  """Fit a single quotient by disk descent. Do not solve against pivot labels."""
  opt, step = _trainer(rate, ns_steps)
  x = jnp.asarray(features)
  y = _array.array(target, p=3, log_radius=-1.)
  z = _array.array(jnp.zeros((x.shape[1], y.shape[1]), dtype=x.dtype),
                   p=3, radius=1.)
  state = opt.init(z)
  accepted = fallback = 0
  for i in range(steps):
    z, state, report = step(z, state, x, y)
    if i == 0:
      before = float(report.before)
    if not report.accepted:
      break
    accepted += 1
    fallback += int(report.fallback)
  trits = np.asarray(jnp.where(z.log_radius < 0, z.center % 3, 0))
  return trits, before, float(report.after), accepted, fallback


def hybrid(x, y, depth, digits, *, warmup=None, steps=16, learning_rate=.25,
           ns_steps=5, change_basis=True):
  """Fit a low prefix exactly, then train the remaining trits with Muon.

  Try at most warmup exact trits (default digits-1). On inconsistency
  switch to continuous steps at the first unresolved trit. Use warmup=0
  to train every trit in this way. All visible layers participate.
  If the next trit is inconsistent, return the better of its rounded
  proposal and a zero increment per output, and stop before carrying
  unverified digits into the next stage. verified counts exact trits only.
  """
  if warmup is None:
    warmup = digits - 1
  if not 0 <= warmup < digits or steps < 1:
    raise ValueError('Expected 0 <= warmup < digits and positive steps')
  x, y = _samples(x, y, digits)
  start = fit(x, y, depth, warmup) if warmup else Fit(zeros(x, depth), 0, 'complete')
  if start.reason == 'rank':
    return Training(start.weights, start.digits, start.reason, ())
  weights, trace = start.weights, []
  for k in range(start.digits, digits):
    # The design is fixed once every layer has become visible.
    rebuild = k == start.digits or k < depth
    pred, columns = _pass(weights, x, k+1, record=rebuild)
    if rebuild:
      a = np.concatenate(columns, axis=1)
      if change_basis:
        s = basis(a)
        if s is None:
          return Training(weights, k, 'rank', tuple(trace))
        a = (a @ s) % 3
    q = 3**k
    labels = y % (3*q)
    target = ((labels - pred) // q) % 3
    z, *stats = _learn_trit(a, target, learning_rate, ns_steps, steps)
    delta = (s @ z) % 3 if change_basis else z.copy()
    # Recheck rounded point predictions on the full neural network.
    # On this quotient the output columns are independent.
    trial = _advance(weights, delta, k)
    correct = predict(trial, x, k+1) == labels
    baseline = pred == labels
    worse = correct.sum(axis=0) < baseline.sum(axis=0)
    if worse.any():
      delta[:, worse] = 0
      trial = _advance(weights, delta, k)
      correct = predict(trial, x, k+1) == labels
    weights = trial
    trace.append(Stage(k, *stats, float(correct.mean())))
    if not correct.all():
      return Training(weights, k, 'partial', tuple(trace))
  return Training(weights, digits, 'complete', tuple(trace))
