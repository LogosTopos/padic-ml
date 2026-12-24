"""Greedy 3-adic gates with an exact joint choice of all digits at each leaf.

The model operates on known integer representatives, with five input and
output trits. Run this file directly to benchmark projection order and scale.
"""

import argparse
from dataclasses import dataclass
from itertools import combinations, islice, product

import numpy as np


P = 3
DIGITS = 5
MOD = P**DIGITS
COST = MOD // P
METHODS = ('low', 'axes', 'separate', 'project')
TASKS = ('residue', 'high', 'sum', 'offset', 'cross', 'carry', 'address', 'dense')


@dataclass(frozen=True)
class Gates:
  weights: np.ndarray  # [gates, input dimension]
  scale: np.ndarray  # [gates], a power of 3
  separate: bool  # drop lower digits before combining inputs


def signed_rows(d, max_support):
  """Sparse directions, up to a global sign."""
  for support in range(1, max_support + 1):
    for cols in combinations(range(d), support):
      for signs in product((-1, 1), repeat=support - 1):
        row = np.zeros(d, dtype=int)
        row[list(cols)] = (1, *signs)
        yield row


def bank(method, d=5):
  if method == 'low':
    # Match the candidate count in the 5-dimensional benchmark.
    weights = np.array(list(islice(signed_rows(d, 4), 3*d*d)))
    return Gates(weights, np.ones(len(weights), dtype=int), False)
  support = 1 if method == 'axes' else 2
  rows = np.array(list(signed_rows(d, support)))
  scales = np.repeat([1, P, P**2], len(rows))
  return Gates(np.tile(rows, (3, 1)), scales, method == 'separate')


def route(x, gates):
  """Return branch labels [gates, samples]. Floor division also handles x_i-x_j."""
  result = np.empty((len(gates.weights), len(x)), dtype=int)
  for scale in np.unique(gates.scale):
    source = x // scale if gates.separate else x
    mask = gates.scale == scale
    projections = gates.weights[mask] @ source.T
    if not gates.separate:
      projections //= scale
    result[mask] = projections % P
  return result


def loss(y, prediction):
  """Mean 3-adic distance with zero distance for equality mod 3**5."""
  gap = (y - prediction) % MOD
  distances = np.zeros_like(gap, dtype=float)
  for k in range(DIGITS - 1, -1, -1):
    distances[gap % (P**(k + 1)) != 0] = P**(-k)
  return distances.mean()


def leaf_scores(y, branches):
  """Exact optimum per child for every candidate split, in integer units.

  For each observed output y_i, compute how much loss its use as the leaf
  constant would save over distance 1. Prefix matches contribute positive
  rewards, so some observed output always attains the optimum. Prefix ids
  are compressed rather than allocating 3**DIGITS distinct histogram bins.
  """
  group = P * np.arange(len(branches))[:, None] + branches
  rewards = np.zeros_like(group)
  for k in range(1, DIGITS + 1):
    _, code = np.unique(y % (P**k), return_inverse=True)
    key = group * (code.max() + 1) + code
    counts = np.bincount(key.ravel())[key]
    weight = 1 if k == DIGITS else (P - 1) * P**(DIGITS - k - 1)
    rewards += weight * counts
  best = np.zeros(len(branches) * P, dtype=int)
  np.maximum.at(best, group.ravel(), rewards.ravel())
  return best.reshape(-1, P).sum(axis=1), rewards


@dataclass(frozen=True)
class Node:
  value: int
  gate: int = -1
  children: tuple = ()


def fit(x, y, gates, depth=3, min_leaf=8):
  """Select a scale and a projection by the actual drop in empirical loss."""
  routes = route(x, gates)

  def choose(idx, labels, current_score):
    candidates = routes[:, idx]
    viable = np.ones(len(candidates), dtype=bool)
    for branch in range(P):
      viable &= np.sum(candidates == branch, axis=1) >= min_leaf
    selected = np.flatnonzero(viable)
    if not len(selected):
      return -1
    scores, _ = leaf_scores(labels, candidates[selected])
    top = np.argmax(scores)
    return int(selected[top]) if scores[top] > current_score else -1

  def grow(idx, remaining):
    labels = y[idx]
    parent, rewards = leaf_scores(labels, np.zeros((1, len(idx)), dtype=int))
    value = int(labels[np.argmax(rewards[0])])
    if remaining == 0 or len(idx) < P * min_leaf or parent[0] == COST * len(idx):
      return Node(value)
    gate = choose(idx, labels, parent[0])
    if gate < 0:
      return Node(value)
    split = routes[gate, idx]
    children = tuple(grow(idx[split == b], remaining - 1) for b in range(P))
    return Node(value, gate, children)

  return grow(np.arange(len(y)), depth)


def predict(tree, x, gates):
  out = np.empty(len(x), dtype=int)

  def visit(node, idx):
    if node.gate < 0:
      out[idx] = node.value
      return
    w = gates.weights[node.gate]
    scale = gates.scale[node.gate]
    code = (x[idx] // scale) @ w if gates.separate else (x[idx] @ w) // scale
    for b, child in enumerate(node.children):
      visit(child, idx[code % P == b])

  visit(tree, np.arange(len(x)))
  return out


def sample(task, seed, n=384, n_test=1024):
  """Same inputs, parameters and noise realization for all compared methods."""
  rng = np.random.default_rng(seed)
  x = rng.integers(MOD, size=(n + n_test, 5))
  i, j = np.sort(rng.choice(5, 2, replace=False))
  a, b = x[:, i], x[:, j]
  scale = int(rng.choice([3, 9]))
  total = a + rng.choice([-1, 1]) * b
  if task == 'residue':
    index = total % 3
  elif task == 'high':
    index = (a // scale) % 3
  elif task in ('sum', 'cross'):
    index = (total // scale) % 3
  elif task == 'offset':
    index = ((total + rng.integers(1, scale)) // scale) % 3
  elif task == 'carry':
    index = (a % 9 + b % 9) // 9
  elif task == 'address':
    index = (b // (3**(a % 3))) % 3
  elif task == 'dense':
    index = ((x @ rng.choice([-1, 1], size=5)) // scale) % 3
  else:
    raise ValueError(task)
  labels = 3 * rng.integers(MOD // 3, size=3) + rng.permutation(3)
  y = labels[index]
  if task == 'cross':
    # The leading digit and the remaining four digits use different gates.
    high = rng.permutation(3) + 3 * rng.integers(MOD // 9, size=3)
    y = rng.permutation(3)[(a - b) % 3] + 3 * high[index]
  y[rng.choice(n, n // 10, replace=False)] += rng.choice([-1, 1], n // 10)
  return x[:n], y[:n] % MOD, x[n:], y[n:]


def benchmark(seeds):
  print('task,method,seeds,mean_distance,sd_distance,exact_fraction,'
        'delta_vs_separate,paired_se')
  banks = {method: bank(method) for method in METHODS}
  for task in TASKS:
    metrics = {method: [] for method in METHODS}
    for seed in seeds:
      x, y, test, target = sample(task, seed)
      for method, gates in banks.items():
        tree = fit(x, y, gates)
        pred = predict(tree, test, gates)
        metrics[method].append((loss(target, pred), np.mean(pred == target)))
    reference = np.array(metrics['separate'])[:, 1]
    for method in METHODS:
      scores, accuracy = np.array(metrics[method]).T
      delta = accuracy - reference
      se = delta.std(ddof=1) / np.sqrt(len(seeds)) if len(seeds) > 1 else np.nan
      print(f'{task},{method},{len(seeds)},{scores.mean():.6f},'
            f'{scores.std():.6f},{accuracy.mean():.6f},'
            f'{delta.mean():.6f},{se:.6f}', flush=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--seeds', type=int, default=32)
  args = parser.parse_args()
  benchmark(range(7300, 7300 + args.seeds))
