"""Matrix momentum proposals on the product of disk trees."""

from collections.abc import Callable
import dataclasses
import math
from typing import Any, NamedTuple

import jax
import jax.numpy as jnp
from padic_ml import _descent
from padic_ml import _movement
from padic_ml import _tangent


class MuonReport(NamedTuple):
  """One batch, before/after loss, number of trial forwards, and accepted path."""

  before: jax.Array
  after: jax.Array
  trials: jax.Array
  accepted: jax.Array
  fallback: jax.Array


def normalized(x: jax.Array) -> jax.Array:
  """Unit Frobenius norm or zero. Scale first to avoid overflow."""
  scale = jnp.max(jnp.abs(x), initial=0.)
  x = x / jnp.where(scale > 0, scale, 1.)
  norm = jnp.linalg.norm(x.reshape(-1))
  return x / jnp.where(norm > 0, norm, 1.)


def polar(x: jax.Array, steps: int) -> jax.Array:
  """Quintic Muon iteration with the Gram matrix on the smaller side.

  The coefficients follow Keller Jordan's Muon. This is an approximate
  spectral flattening, not an exact orthogonal factor.
  """
  tall = x.shape[0] > x.shape[1]
  z = normalized(x.T if tall else x)
  for _ in range(steps):
    gram = z @ z.T
    z = 3.4445 * z + (2.0315 * (gram @ gram) - 4.775 * gram) @ z
  return z.T if tall else z


def _best(x, values, available, margins, rules):
  """Ray and signed *descent* speed. Positive means increasing radius."""
  allowed = available & _descent.ray_availability(x, rules)
  finite = jnp.isfinite(values) & jnp.isfinite(margins)
  valid = jnp.all(~allowed | finite, axis=-1)
  good = allowed & finite & (values < -margins)
  gain = jnp.where(good, -values, 0.)
  ray = jnp.argmax(gain, axis=-1).astype(x.unit.dtype)
  best = jnp.where(valid, jnp.max(gain, axis=-1), 0.)
  return ray, jnp.where(ray == x.p, best, -best)


def _directions(params, slopes, rules):
  leaves, tree = jax.tree.flatten(params, is_leaf=_movement.is_parray)
  data = zip(leaves, tree.flatten_up_to(slopes.values),
             tree.flatten_up_to(slopes.available),
             tree.flatten_up_to(slopes.margins), strict=True)
  return tree, [(_best(x, v, a, m, rules) if _movement.is_parray(x) else None)
                for x, v, a, m in data], leaves


def _proposal(params, tree, rays, speeds, rate, rules):
  return _movement.clip_with_events(
      params, tree.unflatten(rays), tree.unflatten(speeds), rate, rules,
      independent=True,
  )[0]


def muon(
    *,
    learning_rate: Any,
    rules: _movement.MovementRules,
    momentum: float = 0.95,
    ns_steps: int = 5,
) -> _descent.GradientTransformation:
  """Propose a joint update using matrix momentum on signed radial speeds.

  Use muon_step for real-loss acceptance. The raw update is a proposal:
  coordinate slopes can be non-additive. The first admissible ray wins ties.
  Only rank-two leaves use Newton-Schulz. Set ns_steps=0 for the matched
  momentum ablation. Each leaf has unit RMS speed before masking/clipping.
  State is a tuple of real arrays, one per PArray leaf in flattening order.
  """
  _descent.check_learning_rate(learning_rate)
  _movement.check_rules(rules)
  if not 0 <= momentum < 1 or not isinstance(ns_steps, int) or ns_steps < 0:
    raise ValueError('Expected 0 <= momentum < 1 and integer ns_steps >= 0.')
  rate = _descent.device_time(learning_rate)
  # A NumPy scalar must not upcast the radius history under JAX x64.
  momentum = float(momentum)

  def init(params):
    leaves = jax.tree.leaves(params, is_leaf=_movement.is_parray)
    return tuple(jnp.zeros_like(x.log_radius) for x in leaves
                 if _movement.is_parray(x))

  def update(slopes, state, params):
    tree, directions, leaves = _directions(params, slopes, rules)
    rays, speeds, moments = [], [], []
    for x, direction in zip(leaves, directions, strict=True):
      if direction is None:
        rays.append(None)
        speeds.append(None)
        continue
      ray, v = direction
      # A new branch has no canonical transport from the incoming edge.
      old = jnp.where(_movement.is_vertex(x.log_radius), 0., state[len(moments)])
      m = momentum * old + (1 - momentum) * v
      moments.append(m)
      z = momentum * m + (1 - momentum) * v
      if z.ndim == 2 and ns_steps:
        z = polar(z, ns_steps)
      z = normalized(z) * math.sqrt(z.size)
      # Mask after the matrix operation. Never invent an unavailable ray.
      speed = jnp.maximum(0., z * jnp.sign(v))
      rays.append(jnp.where(speed > 0, ray, -1))
      speeds.append(speed)
    return _proposal(params, tree, rays, speeds, rate, rules), tuple(moments)

  return _descent.GradientTransformation(init, update)


def _single(params, slopes, proposal):
  """A single steepest feasible ray has a genuine one-sided derivative."""
  tree, directions, _ = _directions(params, slopes, proposal.rules)
  gains = [jnp.abs(d[1]).ravel() for d in directions if d is not None]
  flat = jnp.concatenate(gains)
  best = jnp.argmax(flat)
  rays, speeds = [], []
  start = 0
  for direction in directions:
    if direction is None:
      rays.append(None)
      speeds.append(None)
      continue
    ray, v = direction
    active = (jnp.arange(v.size).reshape(v.shape) + start == best) & (v != 0)
    rays.append(jnp.where(active, ray, -1))
    speeds.append(active.astype(v.dtype))
    start += v.size
  return _proposal(params, tree, rays, speeds, proposal.time, proposal.rules)


def _moving(update):
  return jnp.any(jnp.stack([jnp.any(s > 0) for s in jax.tree.leaves(update.speed)]))


def muon_step(
    loss_fn: Callable,
    optimizer: _descent.GradientTransformation,
    *,
    max_backtracks: int = 4,
    value_and_grad: Callable | None = None,
) -> Callable:
  """Build step(params, state, *batch) -> (params, state, MuonReport).

  For a deterministic scalar loss and optimizer=muon(...), try the whole
  proposal, then halves, then one steepest coordinate and its halves.
  Only commit a finite strict improvement. Rejection preserves both inputs.
  A successful single-ray recovery restarts momentum. A custom slope routine
  must return the same loss and ray semantics as pml.value_and_grad(loss_fn).
  """
  if max_backtracks < 0:
    raise ValueError('max_backtracks must be non-negative.')
  grad = (
      _tangent.value_and_grad(loss_fn) if value_and_grad is None else value_and_grad
  )
  budget = max_backtracks + 1

  @jax.jit
  def step(params, state, *batch):
    before, slopes = grad(params, *batch)
    proposal, new_state = optimizer.update(slopes, state, params)
    any_move = _moving(proposal)

    def search(update):
      def cond(carry):
        i, _, _, ok = carry
        return (i < budget) & ~ok

      def trial(carry):
        i = carry[0]
        h = update.time * jnp.exp2(-i.astype(update.time.dtype))
        landed = jax.tree.map(lambda x: x & (i == 0), update.landed)
        candidate = _movement.apply_updates(
            params, dataclasses.replace(update, time=h, landed=landed))
        value = loss_fn(candidate, *batch)
        ok = jnp.isfinite(value) & (value < before)
        return i + 1, candidate, value, ok

      return jax.lax.while_loop(cond, trial, (0, params, before, False))

    empty = (0, params, before, False)
    n, joint, joint_loss, joint_ok = jax.lax.cond(
        any_move, search, lambda _: empty, proposal)

    def recover(_):
      one = _single(params, slopes, proposal)
      can_move = _moving(one)
      k, p, loss, ok = jax.lax.cond(can_move, search, lambda _: empty, one)
      return n + k, p, loss, ok

    trials, candidate, value, ok = jax.lax.cond(
        joint_ok, lambda _: (n, joint, joint_loss, joint_ok), recover, None)
    next_params = jax.lax.cond(ok, lambda: candidate, lambda: params)
    kept = jax.lax.cond(joint_ok, lambda: new_state, lambda: optimizer.init(params))
    next_state = jax.lax.cond(ok, lambda: kept, lambda: state)
    report = MuonReport(before, jnp.where(ok, value, before), trials,
                        ok, ok & ~joint_ok)
    return next_params, next_state, report

  return step
