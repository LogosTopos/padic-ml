"""Learning an unknown unit weight before a radix shift with upstream SGD."""
import argparse

import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml

from experiments.valuation.radix import shift


P = 3
DIGITS = 5
MOD = P**DIGITS
BATCH = 16
RULES = pml.optimizers.MovementRules(
    domain=pml.Domain.Z_P, upward_vertex=pml.optimizers.Vertex.STOP
)
# Aim for a complete edge even when just one of the 16 examples can move.
OPT = pml.optimizers.sgd(learning_rate=2 * BATCH * MOD, key=0, rules=RULES)


def loss(w, x, y, s):
    prediction = shift(w * x, s)
    targets = pml.array(y, p=P, log_radius=-float(DIGITS))
    return pml.losses.direct_loss(prediction, targets).mean()


def pairs(x, y, s):
    """Greedy disjoint pairs with v_p(x_j - x_i) = s. No label-based selection.

    At each key, all pending samples share their next trit. When another
    trit appears, consume one pending sample instead of adding the new one.
    Empty slots are padded with constant zero predictions.
    """
    pending = {}
    scale = P**s
    dx, dy = np.zeros_like(x), np.zeros_like(y)
    n = 0
    for j, value in enumerate(x):
        group = pending.setdefault(value % scale, [])
        if group and (value - x[group[-1]]) % (P * scale):
            i = group.pop()
            dx[n] = value - x[i]
            dy[n] = y[j] - y[i]
            n += 1
        else:
            group.append(j)
    return dx, dy, n


@jax.jit
def step(k, carry):
    weight, state, x, y, s, dx, dy, use_pair = carry
    use_aux = use_pair & (k < s)
    inputs = jnp.where(use_aux, dx, x)
    labels = jnp.where(use_aux, dy, y)
    _, slopes = pml.value_and_grad(loss)(weight, inputs, labels, s)
    update, state = OPT.update(slopes, state, weight)
    weight = pml.optimizers.apply_updates(weight, update)
    return weight, state, x, y, s, dx, dy, use_pair


def fit(x, y, s, dx, dy, use_pair):
    w = pml.array(jnp.zeros((), dtype=x.dtype), p=P, radius=1.)
    initial = (w, OPT.init(w), x, y, s, dx, dy, use_pair)
    trained = jax.lax.fori_loop(0, s + DIGITS, step, initial)[0]
    return trained.center, -trained.log_radius


fit_batch = jax.jit(jax.vmap(fit, in_axes=(0, 0, None, 0, 0, 0)))


def sample(seed, s, units, corrupt=0, n_test=512):
    rng = np.random.default_rng(seed)
    scale = P**s
    bound = scale * MOD
    w = P * rng.integers(bound // P) + rng.integers(1, P)
    size = BATCH + n_test
    if units:
        x = P * rng.integers(bound // P, size=size) + rng.integers(1, P, size=size)
    else:
        x = rng.integers(bound, size=size)
    y = (x * w // scale) % MOD
    if corrupt:
        idx = rng.choice(BATCH, size=corrupt, replace=False)
        y[idx] = (y[idx] + rng.choice([-1, 1], size=corrupt)) % MOD
    return x[:BATCH], y[:BATCH], x[BATCH:], y[BATCH:], w


def run(seeds, s, units, corrupt):
    cases = [sample(seed, s, units, corrupt) for seed in seeds]
    x, y, test, target, teacher = map(np.stack, zip(*cases))
    matches = [pairs(a, b, s) for a, b in zip(x, y)]
    dx, dy, n = map(np.stack, zip(*matches))
    for method in ('plain', 'single', 'disjoint'):
        use = (n > 0) & (method != 'plain')
        live = np.arange(BATCH) < (1 if method == 'single' else BATCH)
        w, depth = fit_batch(x, y, s, dx * live, dy * live, use)
        pred = np.array(w)[:, None] * test // (P**s) % MOD
        recovered = (np.array(w) == teacher) & (np.array(depth) == DIGITS + s)
        exact = (pred == target).mean()
        print(f'{units},{corrupt},{s},{method},{len(seeds)},{(n > 0).sum()},'
              f'{n.mean():.3f},{recovered.sum()},{exact:.6f},{np.mean(depth):.3f}',
              flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--seeds', type=int, default=64)
    args = parser.parse_args()
    print('unit_inputs,corrupt,s,method,seeds,pair_available,mean_pairs,'
          'recovered,test_exact,depth')
    for unit_inputs in [True, False]:
        for corrupt_labels in [0, 2]:
            for places in range(1, 5):
                run(range(8200, 8200 + args.seeds), places, unit_inputs, corrupt_labels)
