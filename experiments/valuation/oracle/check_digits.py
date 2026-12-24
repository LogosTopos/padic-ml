"""Independent checks of the residue formulas, including the first digit."""
import numpy as np

from joint import P, depths, options, predict, propose


def test_digits():
    rng = np.random.default_rng(1618)
    for k in range(5):
        x = rng.integers(243, size=(32, 4))
        for s in range(k + 1):
            # s=k means the readout has not turned on yet.
            w = rng.integers(P**(k-s), size=(2, 4))
            w[:, 0] = P**s if s < k else 0
            levels = depths(w, k, True)
            rows, increments = options(x, w[0], levels[0], True)
            old = predict(x, w[:1])
            for row, inc in zip(rows, increments, strict=True):
                change = predict(x, row[None]) - old
                assert np.all((change - inc * P**k) % P**(k+1) == 0)


def test_vote():
    rng = np.random.default_rng(2718)
    for k in range(3):
        x = rng.integers(243, size=(15, 3))
        w = rng.integers(P**k, size=(2, 3))
        w[:, 0] = int(k > 0)
        levels = depths(w, k, True)
        left, _ = options(x, w[0], levels[0], True)
        right, _ = options(x, w[1], levels[1], True)
        # Brute force every pair using actual integer forward passes.
        pairs = np.array([(u, v) for u in left for v in right])
        preds = np.array([predict(x, pair) for pair in pairs])
        for trial in range(8):
            y = preds[rng.integers(len(pairs))].copy()
            y[:trial] += P**k
            bad = np.sum((preds - y) % P**(k+1) != 0, axis=1)
            for e in (0, 2, 4):
                result = propose(x, y, w, k, max_misses=e)
                if min(bad) > e:
                    assert result is None
                else:
                    np.testing.assert_array_equal(result, pairs[np.argmin(bad)])


if __name__ == '__main__':
    test_digits()
    test_vote()
    print('Digit increments and vote selection agree with exhaustive checks.')
