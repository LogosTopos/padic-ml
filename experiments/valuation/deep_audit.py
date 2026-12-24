"""Finite-domain depth separation. Enumerations are checks, not the trainer."""

from itertools import product

import numpy as np
from padic_ml import deep


def grid():
  """Both coordinates are uniform on the four-trit representatives."""
  return np.indices((81, 81)).reshape(2, -1).T


def task(data, extra=False):
  """An arithmetic predicate with an optional extra high-input condition."""
  x, y = data.T
  b = y + y//3
  a = x + 3*b*b
  flag = (a//3 % 3 != 0)
  # The extra predicate is independent of (x mod 9, y). It uses two
  # higher input trits and cannot be represented after matching mod 9.
  first = a + 9*flag + (9*(x >= 72) if extra else 0)
  return np.column_stack((first, b)) % 27


def static_forward(weights, data):
  """Same parameters, but form every nonlinear feature from the stem."""
  stem, first, second = weights
  h = data + np.column_stack((data, data//3)) @ stem
  return (h + 3 * ((h**2) @ first) + 9 * ((h//3)**2 @ second)) % 27


def witness(data, kind):
  """Coefficients attaining the uniform bounds proved in deep_audit.md."""
  u, v, w = deep.zeros(data, 3)
  u[3, 1] = 1
  v[1, 0] = 1
  if kind == 'two':
    u[2, 0] = 9
    v[1, 0] += 3
    return u, v
  w[0, 0] = 1
  if kind == 'static':
    u[2, 0] = 18
    v[1, 0] += 3
  return u, v, w


def features(weights, data, kind):
  """Features of the third output trit after the prefix has been fitted."""
  if kind == 'two':
    return deep.design(weights[:2], data, 2)
  matrix = deep.design(weights, data, 2)
  if kind == 'static':
    h = deep.predict(weights[:1], data, 3)
    matrix[:, -2:] = ((h//3)**2) % 3
  return matrix


def best_digit(matrix, digit):
  """Exhaustive optimum on <=8 trit coefficients, grouping repeated rows."""
  rows, index = np.unique(matrix, axis=0, return_inverse=True)
  counts = np.bincount(3*index.reshape(-1) + digit, minlength=3*len(rows))
  counts = counts.reshape(-1, 3)
  candidates = np.asarray(list(product(range(3), repeat=matrix.shape[1])),
                          dtype=matrix.dtype)
  pred = (candidates @ rows.T) % 3
  scores = counts[np.arange(len(rows)), pred].sum(axis=1)
  return candidates[scores.argmax()]


def fit_last(data, labels, kind):
  """Fit the common prefix and then globally refit the first output's last trit."""
  prefix = deep.fit(data, labels % 9, depth=2, digits=2)
  assert prefix.digits == 2
  layers = prefix.weights + (np.zeros_like(prefix.weights[1]),)
  pred = deep.predict(layers, data, 3)
  # The second output already agrees exactly for this task.
  assert np.array_equal(pred[:, 1], labels[:, 1])
  digit = (labels[:, 0] - pred[:, 0]) // 9 % 3
  delta = best_digit(features(layers, data, kind), digit)
  u, v, w = (a.copy() for a in layers)
  u[:, 0] += 9*delta[:4]
  v[:, 0] += 3*delta[4:6]
  if kind == 'two':
    return u, v
  w[:, 0] = delta[6:]
  return u, v, w


def hits(weights, data, labels, kind):
  if kind == 'static':
    pred = static_forward(weights, data)
  else:
    pred = deep.predict(weights, data, 3)
  return np.all(pred == labels, axis=1)


def split(data):
  train = np.random.default_rng(714).permutation(len(data))[:1024]
  test = np.ones(len(data), dtype=bool)
  test[train] = False
  return train, test


def run():
  data = grid()
  train, test = split(data)
  print('extra kind params certificate refit test_hits test_size')
  for extra in (False, True):
    labels = task(data, extra)
    result = deep.fit(data[train], labels[train], depth=3, digits=3)
    direct = hits(result.weights, data[test], labels[test], 'deep').sum()
    print(f'deep.fit extra={int(extra)} digits={result.digits} '
          f'status={result.reason} hits={direct}/{test.sum()}')
    for kind in ('two', 'static', 'deep'):
      known = witness(data, kind)
      refit = fit_last(data, labels, kind)
      learned = fit_last(data[train], labels[train], kind)
      print(int(extra), kind, sum(a.size for a in known),
            hits(known, data, labels, kind).sum(),
            hits(refit, data, labels, kind).sum(),
            hits(learned, data[test], labels[test], kind).sum(), test.sum())


if __name__ == '__main__':
  run()
