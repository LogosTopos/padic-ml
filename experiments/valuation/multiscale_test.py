"""Independent checks of the finite-precision loss, gate semantics and fitting."""

import numpy as np

from experiments.valuation import multiscale as ms


def distance_costs():
  # Unit cost equals 1/81. A table avoids using any prefix-score code.
  result = np.zeros(243, dtype=int)
  for i in range(1, 243):
    n, cost = i, 81
    while n % 3 == 0:
      n //= 3
      cost //= 3
    result[i] = cost
  return result


def test_distance_and_target_representatives():
  vals = np.arange(-243, 244)
  cost = distance_costs()
  expected = cost[vals % 243].mean() / 81
  np.testing.assert_allclose(ms.loss(vals, 0), expected)


def test_prefix_scores_match_all_243_constants():
  rng = np.random.default_rng(730)
  y = rng.integers(243, size=60)
  y[10:20] = 220
  branches = rng.integers(3, size=(11, len(y)))
  best, rewards = ms.leaf_scores(y, branches)
  cost = distance_costs()
  for t, split in enumerate(branches):
    optimum = 0
    for digit in range(3):
      mask = split == digit
      if not np.any(mask):
        continue
      costs = cost[(np.arange(243)[:, None] - y[mask]) % 243].sum(axis=1)
      np.testing.assert_array_equal(
          rewards[t, mask], 81 * mask.sum() - costs[y[mask]])
      optimum += costs.min()
    assert len(y) * 81 - best[t] == optimum


def test_joint_choice_beats_digit_majority():
  # Six scattered samples in residue zero, five coincident samples in residue one.
  y = np.array([0, 3, 6, 9, 12, 15, 1, 1, 1, 1, 1])
  x = np.zeros((len(y), 5), dtype=int)
  model = ms.fit(x, y, ms.bank('project'))
  assert model.value == 1
  assert ms.loss(y, 1) < min(ms.loss(y, z) for z in range(0, 243, 3))


def test_projection_keeps_carries_and_borrows():
  x = np.array([[2, 1], [0, 1], [2, 4], [8, 1], [6, 9]])
  add_sub = np.array([[1, 1], [1, -1]])
  scales = np.array([3, 3])
  joint = ms.route(x, ms.Gates(add_sub, scales, False))
  separate = ms.route(x, ms.Gates(add_sub, scales, True))
  np.testing.assert_array_equal(joint, [[1, 0, 2, 0, 2], [0, 2, 2, 2, 2]])
  assert joint[0, 0] != separate[0, 0]
  assert joint[1, 1] != separate[1, 1]


def test_gates_respect_input_precision():
  rng = np.random.default_rng(523)
  x = rng.integers(243, size=(48, 5))
  shifted = x + 27 * rng.integers(-5, 6, size=x.shape)
  for method in ms.METHODS:
    gates = ms.bank(method)
    np.testing.assert_array_equal(ms.route(x, gates), ms.route(shifted, gates))


def test_learned_cross_scale_routing_on_new_points():
  x, y, test, target = ms.sample('cross', 7300)
  gates = ms.bank('project')
  tree = ms.fit(x, y, gates)
  predictions = ms.predict(tree, test, gates)
  np.testing.assert_array_equal(predictions, target)
