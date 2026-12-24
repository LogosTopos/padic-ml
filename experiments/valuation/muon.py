"""A controlled radius-only optimizer benchmark on 3-adic affine classifiers.

All radii stay strictly between 1/3 and 1, so the centers modulo 3 stay
fixed. NumPy computes the exact loss in that chart. The tests compare it
with padic_ml. See muon.md for the protocol and the scope of the result.
"""

import argparse
from dataclasses import dataclass

import numpy as np


FEATURES = 16
CLASSES = 8
TEMPERATURE = 0.5
METHODS = ('gd', 'momentum', 'sign', 'adam', 'muon')
RATES = tuple(0.01 * 2.0**i for i in range(-4, 6))
STEPS = 64


@dataclass(frozen=True)
class Design:
  support: np.ndarray  # [batch, active features]
  live: np.ndarray  # [batch, class], output center is 0 mod 3


@dataclass(frozen=True)
class Problem:
  initial: np.ndarray
  train: Design
  labels: np.ndarray  # empirical class frequencies per input
  test: Design
  teacher: np.ndarray  # exact class probabilities on the evaluation inputs


def design(x, centers):
  """Rows in each benchmark have a common number of unit coordinates."""
  active = x % 3 != 0
  support = np.nonzero(active)[1].reshape(len(x), -1)
  return Design(support, (x @ centers) % 3 == 0)


def predict(radius, inputs):
  # Every input has a unit. Non-units contribute at most 1/3 to the max.
  active = radius[inputs.support]
  peak = active.max(axis=1)
  # If the output center is a unit, its norm is 1 and the logit is 0.
  logits = np.where(inputs.live, -np.log(peak) / TEMPERATURE, 0)
  scores = np.exp(logits)
  return scores / scores.sum(axis=1, keepdims=True), active, peak


def problem(seed, support_size, sampled=True):
  rng = np.random.default_rng(seed)
  shape = (FEATURES, CLASSES)
  centers = rng.choice(3, size=shape, p=[0.7, 0.15, 0.15])
  goal = rng.uniform(0.36, 0.97, size=shape)
  initial = rng.uniform(0.55, 0.75, size=shape)

  def sample(n):
    if support_size == 1:
      x = np.eye(FEATURES, dtype=centers.dtype)
    else:
      order = rng.random((n, FEATURES)).argsort(axis=1)[:, :support_size]
      x = np.zeros((n, FEATURES), dtype=centers.dtype)
      x[np.arange(n)[:, None], order] = rng.integers(1, 3, size=order.shape)
    return design(x, centers)

  train, test = sample(128), sample(512)
  p_train, _, _ = predict(goal, train)
  p_test, _, _ = predict(goal, test)
  # Match the total number of training labels (2,048) in the two tasks.
  draws = 2048 // len(p_train)
  labels = rng.multinomial(draws, p_train) / draws if sampled else p_train
  return Problem(initial, train, labels, test, p_test)


def cross_entropy(probability, labels):
  return -(labels * np.log(probability)).sum() / len(labels)


def gradient(radius, inputs, labels):
  probs, active, peak = predict(radius, inputs)
  local = (labels - probs) * inputs.live / (peak * TEMPERATURE * len(labels))
  # At a tied maximum this selects equal shares for all methods. It does
  # not describe every one-sided derivative. Score the entire proposal.
  winners = active == peak[:, None, :]
  share = local / winners.sum(axis=1)
  g = np.zeros_like(radius)
  np.add.at(g, inputs.support, winners * share[:, None, :])
  return g


def polar(matrix):
  u, s, vh = np.linalg.svd(matrix, full_matrices=False)
  cutoff = max(matrix.shape) * np.finfo(s.dtype).eps * s[0]
  return (u * (s > cutoff)) @ vh


def train(task, method, rate):
  radius = task.initial.copy()
  probs, _, _ = predict(radius, task.train)
  loss = cross_entropy(probs, task.labels)
  first = np.zeros_like(radius)
  second = np.zeros_like(radius)
  for step in range(1, STEPS + 1):
    g = gradient(radius, task.train, task.labels)
    if method == 'gd':
      direction = g
    elif method == 'sign':
      direction = np.sign(g)
    else:
      first = 0.9 * first + 0.1 * g
      direction = first / (1 - 0.9**step)
      if method == 'adam':
        second = 0.99 * second + 0.01 * g**2
        direction /= np.sqrt(second / (1 - 0.99**step)) + 1e-8
      elif method == 'muon':
        direction = polar(direction)

    # A *fixed* conversion between each method's LR and initial RMS step.
    if step == 1:
      rms = np.sqrt(np.mean(direction**2))
      if rms == 0:
        break
      scale = rate / rms
    decay = 0.5 * (1 + np.cos(np.pi * (step - 1) / STEPS))
    candidate = np.clip(radius - scale * decay * direction, 0.34, 0.99)
    probs, _, _ = predict(candidate, task.train)
    new_loss = cross_entropy(probs, task.labels)
    if new_loss < loss:
      radius, loss = candidate, new_loss

  return radius, loss


def score(task, method, rate):
  radius, loss = train(task, method, rate)
  test, _, _ = predict(radius, task.test)
  kl = cross_entropy(test, task.teacher) - cross_entropy(task.teacher, task.teacher)
  return kl, loss


def benchmark(support_size, tuning_count, test_count, sampled):
  tuning = [problem(i, support_size, sampled) for i in range(tuning_count)]
  tests = [problem(20000 + i, support_size, sampled) for i in range(test_count)]
  results = {}
  regime = 'sampled' if sampled else 'exact'
  print(f'Active features = {support_size}, targets = {regime}')
  baseline = []
  for t in tests:
    initial, _, _ = predict(t.initial, t.test)
    baseline.append(cross_entropy(initial, t.teacher) - cross_entropy(t.teacher, t.teacher))
  print(f'Initial KL = {np.mean(baseline):.7f}')
  print('method        rate    train CE     test KL    test KL SE')
  for method in METHODS:
    means = [np.mean([score(t, method, r)[0] for t in tuning]) for r in RATES]
    rate = RATES[np.argmin(means)]
    runs = np.array([score(t, method, rate) for t in tests])
    kl, loss = runs.T
    results[method] = kl
    se = kl.std(ddof=1) / np.sqrt(test_count)
    print(f'{method:9} {rate:8.6f}   {loss.mean():.7f}   {kl.mean():.7f}   {se:.7f}')
  difference = results['muon'] - results['momentum']
  se = difference.std(ddof=1) / np.sqrt(test_count)
  wins = (difference < 0).sum()
  print(f'Muon minus momentum KL = {difference.mean():.7f}, paired SE = {se:.7f}')
  print(f'Muon wins against momentum = {wins}/{test_count}', flush=True)


if __name__ == '__main__':
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument('--tuning-count', type=int, default=16)
  parser.add_argument('--test-count', type=int, default=64)
  args = parser.parse_args()
  for use_samples in (True, False):
    for active_count in (1, 3):
      benchmark(active_count, args.tuning_count, args.test_count, use_samples)
