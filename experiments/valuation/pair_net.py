"""Train a two-table, nonlinear 3-adic model from sparse observations.

Examples have a left and a right ID. A bit chooses the role of each table.
Each output uses a pair of weights, so all examples/channels can share
the same small set of JVPs before summing the repeated IDs' contributions.
"""

import argparse
from functools import partial
from time import perf_counter

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _movement
from padic_ml import _tangent

RULES = pml.optimizers.MovementRules(
    domain=pml.Domain.Z_P, upward_vertex=pml.optimizers.Vertex.STOP)


def network(u, v, shift, swap, scale=3):
  primary = pml.where(swap, v, u)
  secondary = pml.where(swap, u, v)
  return (primary + shift)**2 + scale * secondary


def loss(params, rows, cols, shift, swap, labels, scale=3):
  u, v = params
  out = network(u[rows], v[cols], shift, swap, scale)
  return pml.losses.direct_loss(out, labels).mean()


def local_slopes(params, rows, cols, shift, swap, labels, scale=3):
  """Exact single-coordinate slopes via independent output entries.

  Each example uses each weight at most once. Different examples may read
  the same weight. Aggregate each ray across the batch only after its JVP.
  """
  u, v = params
  left, right = u[rows], v[cols]
  batch_size = labels.size

  def entries(a, b):
    return pml.losses.direct_loss(network(a, b, shift, swap, scale), labels)

  def block(table, ids, selected, other, is_left):
    p = table.p
    dtype = table.log_radius.dtype

    def probe(q):
      child = _tangent.child(selected, q)
      at = pml.where(q == p, selected, child)

      def f(log_radius):
        w = pml.PArray(unit=at.unit, valuation=at.valuation,
                       log_radius=log_radius, p=p)
        return entries(w, other) if is_left else entries(other, w)

      rate = jnp.where(q == p, 1, -1).astype(dtype)
      du = rate / (p ** at.log_radius * jnp.log(jnp.asarray(p, dtype=dtype)))
      return jax.jvp(f, (at.log_radius,), (du,))[1]

    tangents = jax.vmap(probe, out_axes=-1)(jnp.arange(p + 1, dtype=table.dtype))
    available = _tangent.available(table)

    def reduce(a):
      return jax.ops.segment_sum(a, ids, num_segments=table.shape[0]) / batch_size

    values = jnp.where(available, reduce(tangents), 0.)
    rounding = (batch_size + 40) * jnp.finfo(dtype).eps / 2
    margins = jnp.where(available, reduce(jnp.abs(tangents)) * rounding, 0.)
    vertex = _movement.is_vertex(table.log_radius) & available[..., 0]
    down = jnp.where(vertex, reduce(tangents[..., :p].min(axis=-1)), 0.)
    return values, available, margins, down

  a = block(u, rows, left, right, True)
  b = block(v, cols, right, left, False)
  values, available, margins, down = zip(a, b, strict=True)
  groups = jnp.zeros(u.size + v.size, dtype=jnp.int32)
  return entries(left, right).mean(), pml.Slopes(
      values, available, margins, groups, down)


def data(seed, size, width, samples, corruption):
  """Hold out entire ID pairs. Balance left IDs, never query a clean label."""
  rng = np.random.default_rng(seed)
  u, v = rng.integers(81, size=(2, size, width))

  def sample(test):
    n = size * samples
    # Disjoint cyclic differences on the bipartite graph.
    i = np.repeat(np.arange(size), samples)
    diff = (rng.integers(size // 2, size, size=n) if test
            else rng.integers(size // 2, size=n))
    j = (i + diff) % size
    swap = rng.integers(2, size=(n, 1)).astype(bool)
    offset = rng.integers(9, size=(n, 1))
    a, b = np.where(swap, v[j], u[i]), np.where(swap, u[i], v[j])
    y = (a + offset)**2 + 3 * b
    if not test:
      y += (rng.random(y.shape) < corruption) * rng.choice([-1, 1], y.shape)
    return tuple(map(jnp.asarray, (i, j, offset, swap, y)))

  return sample(False), sample(True)


def canonical(w):
  """Zero-fill unknown digits, retaining at most four integral trits."""
  k = jnp.clip(jnp.ceil(-w.log_radius), 0, 4).astype(w.dtype)
  power = jnp.asarray(3, dtype=w.dtype)
  factor = power ** jnp.minimum(w.valuation, 4)
  return ((w.unit % 81) * factor) % (power ** k)


@jax.jit
def evaluate(params, rows, cols, shift, swap, labels, scale=3):
  u, v = params
  # The deployment metric uses canonical center predictions instead of radii.
  a, b = canonical(u)[rows], canonical(v)[cols]
  z = (jnp.where(swap, b, a) + shift)**2 + scale * jnp.where(swap, a, b)
  residue = (z - labels) % 81
  distance = pml.absolute(pml.array(residue, p=3)).mean()
  return distance, (residue % 3 == 0).mean(), (residue == 0).mean()


def build(rate, ns_steps, steps):
  opt = pml.optimizers.muon(learning_rate=rate, rules=RULES, ns_steps=ns_steps)
  step = pml.optimizers.muon_step(loss, opt, value_and_grad=local_slopes)
  return jax.jit(partial(_fit, step, steps, opt.init))


@partial(jax.jit, static_argnums=(0, 1, 2))
def _fit(step, steps, init, params, batch):
  def body(carry, _):
    w, s, report = step(*carry, *batch)
    return (w, s), report
  (w, _), trace = jax.lax.scan(body, (params, init(params)), None, length=steps)
  return w, trace


def run(args):
  params = tuple(pml.array(jnp.broadcast_to(jnp.asarray(0), (args.size, args.width)),
                           p=3, radius=1.) for _ in range(2))
  for ns in (0, 5):
    train = build(args.rate, ns, args.steps)
    warm, _ = data(811, args.size, args.width, args.samples, args.noise)
    compiled = train.lower(params, warm).compile()
    print('ns seed train0 train1 test0 test1 mod3 mod81 joint single rejected trials ms',
          flush=True)
    for seed in range(args.seed, args.seed + args.trials):
      batch, test = data(seed, args.size, args.width, args.samples, args.noise)
      jax.block_until_ready(batch)
      start = perf_counter()
      w, report = jax.block_until_ready(compiled(params, batch))
      ms = (perf_counter() - start) * 1000
      old = evaluate(params, *test)[0]
      dist, acc1, acc4 = evaluate(w, *test)
      assert jnp.all(report.after <= report.before)
      joint = (report.accepted & ~report.fallback).sum()
      print(ns, seed, *(f'{v:.7f}' for v in (
          report.before[0], report.after[-1], old, dist, acc1, acc4)),
            int(joint), int(report.fallback.sum()), int((~report.accepted).sum()),
            int(report.trials.sum()), f'{ms:.2f}', flush=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--size', type=int, default=128)
  parser.add_argument('--width', type=int, default=16)
  parser.add_argument('--samples', type=int, default=16)
  parser.add_argument('--steps', type=int, default=32)
  parser.add_argument('--rate', type=float, default=.25)
  parser.add_argument('--noise', type=float, default=.1)
  parser.add_argument('--trials', type=int, default=8)
  parser.add_argument('--seed', type=int, default=110000)
  run(parser.parse_args())
