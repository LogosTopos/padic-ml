"""A fixed pReLU feature separates points invisible to integral polynomials."""
import numpy as np

from joint import P, digit_grid, fit, predict, quadratic_form


def shift(values):
    """Sum pReLU((x-a)/p) over residues a, on exact integral inputs."""
    out = np.zeros_like(values)
    for a in range(P):
        mask = (values % P == a)
        out[mask] = (values[mask] - a) // P
    return out


def features(x):
    return np.column_stack((x, shift(x[:, 1])))


def target(x):
    return (x[:, 0] + x[:, 1] // P)**2 + (x[:, 0] + x[:, 2] + x[:, 3])**2


if __name__ == '__main__':
    # Train with fresh, exact inputs. No parameter or projection is given to fit.
    rng = np.random.default_rng(42)
    x = rng.integers(3**6, size=(32, 4))
    w = fit(features(x), target(x))[-1]
    expected = np.array([[1, 0, 0, 0, 1], [1, 0, 1, 1, 0]])
    assert np.all((quadratic_form(w) - quadratic_form(expected)) % (P**5) == 0)

    # Every input prefix (x0,x1,x2,x3) mod 3 occurs three times, once per x1 digit.
    grid = digit_grid(5)
    test = grid[:, :4].copy()
    test[:, 1] += P * grid[:, 4]
    y = target(test)
    # An integral polynomial has constant output mod 3 in each triple.
    counts = (y.reshape(-1, 3, 1) % P == np.arange(P)).sum(axis=1)
    ceiling = counts.max(axis=1).sum()
    actual = np.count_nonzero((predict(features(test), w) - y) % P == 0)
    assert (ceiling, actual) == (162, 243)
    print('Any integral polynomial on the original input, mod 3: at most', ceiling, '/ 243')
    print('Two squares with a fixed shift feature, mod 3:', actual, '/ 243')
    print('Learned rows [v, u1, u2, u3, u_shift]:', w.tolist())
