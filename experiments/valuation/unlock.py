"""Bootstrap just one digit of V when both tables have equal output scales."""

import argparse

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml

from experiments.valuation import pair_net


def observations(seed, n, width, samples, noise):
  """Uniform offsets and a regular sparse graph with no repeated (i,j)."""
  rng = np.random.default_rng(seed)
  u, v = rng.integers(81, size=(2, n, width))
  shifts = rng.permutation(n)[:2*samples]

  def make(delta, noisy):
    i = np.repeat(np.arange(n), len(delta))
    j = (i + np.tile(delta, n)) % n
    t = rng.integers(9, size=(len(i), 1))
    labels = (u[i] + t)**2 + v[j]
    if noisy:
      labels += (rng.random(labels.shape) < noise) * rng.choice([-1, 1], labels.shape)
    return tuple(map(jnp.asarray, (i, j, t, np.zeros_like(t, bool), labels, 1)))

  return make(shifts[:samples], True), make(shifts[samples:], False)


def initialize(size, batch, strategy):
  """Use only inputs and training labels. Never inspect the hidden tables."""
  _, j, _, _, y, _ = batch
  zero = jnp.zeros((size, y.shape[1]), dtype=y.dtype)
  u = pml.array(zero, p=3, radius=1.)
  if strategy == 'root':
    return u, u
  if strategy == 'zero':
    digit = zero
  elif strategy == 'exclude':
    # q is impossible if y-q=2 (mod 3), regardless of the unknown u.
    q = jnp.arange(3, dtype=y.dtype)
    counts = jax.ops.segment_sum(((y[..., None]-q) % 3 == 2).astype(y.dtype),
                                 j, num_segments=size)
    digit = counts.argmin(axis=-1).astype(y.dtype)
  else:
    raise ValueError(strategy)
  return u, pml.array(digit, p=3, log_radius=-1.)


def run(args):
  train = pair_net.build(args.rate, 5, args.steps)
  print('strategy seed train0 train1 test_dist mod3 mod81 joint single rejected')
  for seed in range(args.seed, args.seed + args.trials):
    batch, test = observations(seed, args.size, args.width, args.samples, args.noise)
    for strategy in ('root', 'zero', 'exclude'):
      params = initialize(args.size, batch, strategy)
      w, r = train(params, batch)
      dist, acc1, acc4 = pair_net.evaluate(w, *test)
      print(strategy, seed, *(f'{v:.7f}' for v in (
          r.before[0], r.after[-1], dist, acc1, acc4)),
            int((r.accepted & ~r.fallback).sum()), int(r.fallback.sum()),
            int((~r.accepted).sum()), flush=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--size', type=int, default=64)
  parser.add_argument('--width', type=int, default=8)
  parser.add_argument('--samples', type=int, default=24)
  parser.add_argument('--steps', type=int, default=32)
  parser.add_argument('--rate', type=float, default=.25)
  parser.add_argument('--noise', type=float, default=.1)
  parser.add_argument('--trials', type=int, default=8)
  parser.add_argument('--seed', type=int, default=130000)
  args = parser.parse_args()
  if args.samples * 2 > args.size:
    parser.error('Need at least twice as many IDs as samples per ID')
  run(args)
