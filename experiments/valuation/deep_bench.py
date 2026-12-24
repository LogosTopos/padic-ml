"""Clean recovery, quotient ablations and a deliberately misspecified task."""

import argparse
from time import perf_counter

import numpy as np
from padic_ml import deep

from experiments.valuation import deep_audit


def sample(seed, width, depth, digits, rows):
  rng = np.random.default_rng(seed)
  x = rng.integers(3**(digits+1), size=(rows, width))
  w = tuple(rng.integers(3**(digits-i), size=a.shape)
            for i, a in enumerate(deep.zeros(x, depth)))
  test = rng.integers(3**(digits+1), size=(256, width))
  return x, deep.predict(w, x, digits), test, deep.predict(w, test, digits), w


def recovery(trials):
  print('width depth digits rows trials complete rank teacher test median_ms')
  for width, depth, digits, rows in [(4, 4, 5, 64), (8, 6, 7, 112),
                                     (16, 8, 8, 256), (32, 8, 8, 448)]:
    elapsed = []
    complete = ranks = recovered = generalize = 0
    for seed in range(81000, 81000 + trials):
      x, y, test, target, w = sample(seed, width, depth, digits, rows)
      start = perf_counter()
      f = deep.fit(x, y, depth, digits)
      elapsed.append((perf_counter()-start)*1000)
      complete += f.reason == 'complete'
      ranks += f.reason == 'rank'
      recovered += all(np.array_equal(a, b) for a, b in zip(w, f.weights, strict=True))
      generalize += np.array_equal(deep.predict(f.weights, test, digits), target)
    print(width, depth, digits, rows, trials, complete, ranks, recovered,
          generalize, round(float(np.median(elapsed)), 3), flush=True)


def continuous(trials):
  print('warmup basis ns steps trials complete rank test median_accepted')
  for warmup in [3, 0]:
    for chart, ns, steps in [(False, 5, 16), (True, 5, 16),
                             (True, 0, 16), (True, 5, 1)]:
      moves = []
      complete = ranks = generalize = 0
      for seed in range(7355, 7355 + trials):
        x, y, test, target, _ = sample(seed, 3, 3, 4, 24)
        f = deep.hybrid(x, y, 3, 4, warmup=warmup, change_basis=chart,
                        ns_steps=ns, steps=steps)
        complete += f.reason == 'complete'
        ranks += f.reason == 'rank'
        generalize += np.array_equal(deep.predict(f.weights, test, 4), target)
        moves.append(sum(s.accepted for s in f.stages))
      print(warmup, chart, ns, steps, trials, complete, ranks, generalize,
            np.median(moves), flush=True)


def arithmetic():
  data = deep_audit.grid()
  train, test = deep_audit.split(data)
  print('extra basis ns steps verified accepted initial final test_rows')
  for extra in [False, True]:
    y = deep_audit.task(data, extra)
    for chart, ns, steps in [(False, 5, 16), (True, 5, 16),
                             (True, 0, 16), (True, 5, 1)]:
      f = deep.hybrid(data[train], y[train], 3, 3, change_basis=chart,
                      ns_steps=ns, steps=steps)
      p = deep.predict(f.weights, data[test], 3)
      s = f.stages[-1]
      print(extra, chart, ns, steps, f.verified, s.accepted, round(s.before, 6),
            round(s.after, 6), np.all(p == y[test], axis=1).sum(), flush=True)


def interpolate(x, y, *, vote=False):
  """Interpolate pivot labels or take the most frequent label per pivot row."""
  start = deep.fit(x, y, 3, 2)
  a = deep.design(start.weights, x, 2)
  s = deep.basis(a)
  c = (a @ s) % 3
  pivot = [np.flatnonzero((c == e).all(axis=1))[0] for e in np.eye(len(s))]
  residual = (y - deep.predict(start.weights, x, 3)) // 9 % 3
  labels = residual[pivot]
  if vote:
    for i, row in enumerate(pivot):
      group = residual[np.all(a == a[row], axis=1)]
      counts = (group[..., None] == np.arange(3)).sum(axis=0)
      labels[i] = counts.argmax(axis=1)
  delta = (s @ labels) % 3
  u, v, w = start.weights
  return u + 9*delta[:4], v + 3*delta[4:6], w + delta[6:]


def misspecified(trials):
  data = deep_audit.grid()
  y = deep_audit.task(data, extra=True)
  print('method trials mean_test_hits worst_test_hits full_domain_optima')
  for method, ns, steps in [('pivots', 0, 0), ('vote', 0, 0), ('one', 5, 1),
                            ('momentum', 0, 16), ('muon', 5, 16)]:
    hits = []
    optima = 0
    for seed in range(92000, 92000 + trials):
      order = np.random.default_rng(seed).permutation(len(data))
      train, test = order[:1024], order[1024:]
      if steps:
        w = deep.hybrid(data[train], y[train], 3, 3, ns_steps=ns, steps=steps).weights
      else:
        w = interpolate(data[train], y[train], vote=(method == 'vote'))
      correct = np.all(deep.predict(w, data, 3) == y, axis=1)
      hits.append(correct[test].sum())
      optima += int(correct.sum() == 5832)  # 8/9 of the full grid
    print(method, trials, round(float(np.mean(hits)), 2), min(hits), optima, flush=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser()
  parser.add_argument('--trials', type=int, default=64)
  parser.add_argument('--section', choices=['all', 'exact', 'hybrid'], default='all')
  args = parser.parse_args()
  if args.section != 'hybrid':
    recovery(args.trials)
  if args.section != 'exact':
    continuous(args.trials)
    arithmetic()
    misspecified(args.trials)
