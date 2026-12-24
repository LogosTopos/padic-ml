"""End-to-end checks against the original JAX library, on CPU."""
import csv
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml

from benchmark import data, MOD
from joint import depths, quadratic_form
from tree_steps import edge_muon, joint_fit, RULES


def affine_loss(w, x, y):
    return pml.losses.direct_loss(x @ w, y).mean()


def check_tie():
    w = pml.array([0, 0], radius=1., p=2)
    x = jnp.array([[1, 1]])
    slopes = jax.jit(pml.value_and_grad(affine_loss))
    for target in [0, 1]:
        y = jnp.array([target])
        before, s = slopes(w, x, y)
        np.testing.assert_allclose(s.values, [[0, 0, .5], [0, 0, .5]], atol=1e-6)
        measured = []
        for a, b in [(0, 0), (0, 1), (1, 0), (1, 1)]:
            update = pml.optimizers.Update(
                ray=jnp.array([a, b]), speed=jnp.ones(2),
                time=.5, rules=RULES, landed=jnp.ones(2, dtype=bool))
            child = pml.optimizers.apply_updates(w, update)
            measured.append(float(affine_loss(child, x, y)))
        expected = [.25 if (a+b)%2 == target else .75 for a,b in [(0,0),(0,1),(1,0),(1,1)]]
        np.testing.assert_allclose(measured, expected, atol=1e-6)
        print('target', target, 'parent', float(before), 'slopes', s.values.tolist(),
              'children', measured, flush=True)


def check_smooth():
    w = pml.array([[0, 0], [0, 0]], radius=[[.73,.61],[.58,.68]], p=3)
    x, y = jnp.array([[1,3],[3,1]]), jnp.array([[0,0],[0,1]])
    step = jax.jit(edge_muon, static_argnums=0)
    m = jnp.zeros_like(w.log_radius)
    v, m, l0, l1 = step(affine_loss, w, m, .1, x, y)
    expected = np.array([[-1,-1],[-1,1]]) / np.sqrt(2)
    np.testing.assert_allclose((3**v.log_radius - 3**w.log_radius)/.1, expected, atol=2e-6)
    assert float(l1) < float(l0)
    v, m, _, _ = step(affine_loss, v, m, 1., x, y)
    assert np.any(np.array(v.log_radius) == -1)
    np.testing.assert_array_equal(m, np.zeros((2, 2)))
    print('smooth loss', float(l0), '->', float(l1), 'then clipped at a vertex', flush=True)


def check_network(seed, adaptive):
    x, y, teacher = data(seed)
    disks, w, trace, _ = joint_fit(x[:32], y[:32], adaptive=adaptive)
    np.testing.assert_array_equal(-np.array(disks.log_radius), depths(w, len(trace), adaptive))
    center = np.array(disks.unit) * 3**np.array(disks.valuation)
    np.testing.assert_array_equal(center, w)
    exact = np.array_equal(quadratic_form(w) % MOD, quadratic_form(teacher) % MOD)
    return exact, trace


if __name__ == '__main__':
    check_tie()
    check_smooth()
    with open('results.csv') as file:
        rows = list(csv.DictReader(file))
    for name in ['uniform', 'adaptive']:
        count = 0
        mismatches = []
        for r in rows:
            seed = int(r['seed'])
            ok, trace = check_network(seed, name == 'adaptive')
            if seed == 3000:
                print(name, 'seed 3000 direct loss trace', trace, flush=True)
            count += int(ok)
            if ok != bool(int(r[name + '_exact'])) or len(trace) != int(r[name + '_depth']):
                mismatches.append(seed)
        print(name, 'JAX exact', count, 'of', len(rows), 'differences', mismatches, flush=True)
        assert not mismatches
