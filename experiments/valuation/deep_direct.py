"""Checked full-network Muon from four fitted prefixes on identical batches."""

from functools import partial

import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import deep


DEPTH = 3
DIGITS = 4


def batch(seed):
  rng = np.random.default_rng(seed)
  x = rng.integers(3**(DIGITS + 1), size=(24, 3))
  w = tuple(rng.integers(3**(DIGITS-i), size=a.shape)
            for i, a in enumerate(deep.zeros(x, DEPTH)))
  return x, deep.predict(w, x, DIGITS)


def next_prefix(params, x, y, k):
  """Canonical point predictions. At layer i only k+1-i trits can matter."""
  weights = []
  for i, w in enumerate(params[:k+1]):
    visible = jnp.clip(jnp.ceil(-w.log_radius), 0, k+1-i).astype(w.dtype)
    weights.append(np.asarray(w.center % (3**visible)))
  pred = deep.predict(tuple(weights), x, k+1)
  return np.array_equal(pred, y % (3**(k+1)))


def run():
  rules = pml.optimizers.MovementRules(
      domain=pml.Domain.Z_P, upward_vertex=pml.optimizers.Vertex.STOP)
  opt = pml.optimizers.muon(learning_rate=.25, rules=rules)
  step = pml.optimizers.muon_step(partial(deep.disk_loss, digits=DIGITS), opt)
  print('known seeds improved initially_exact ever_exact final_exact accepted_steps')
  for k in range(DIGITS):
    records = []
    for seed in range(7355, 7371):
      x, y = batch(seed)
      start = (deep.fit(x, y, DEPTH, k) if k else
               deep.Fit(deep.zeros(x, DEPTH), 0, 'start'))
      assert start.digits == k
      params = deep.to_disks(start)
      state = opt.init(params)
      xj, yj = jnp.asarray(x), jnp.asarray(y)
      exact = [next_prefix(params, x, y, k)]
      for _ in range(16):
        params, state, report = step(params, state, xj, yj)
        if not report.accepted:  # Same batch and unchanged state would repeat.
          break
        assert report.after < report.before
        exact.append(next_prefix(params, x, y, k))
      records.append([len(exact) > 1, exact[0], any(exact), exact[-1], len(exact)-1])
    print(k, len(records), *np.sum(records, axis=0), flush=True)


if __name__ == '__main__':
  run()
