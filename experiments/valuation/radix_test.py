"""Check radix shifts, one-sided differentiation and same-bucket auxiliary fits."""
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
import pytest

from experiments.valuation import radix
from experiments.valuation import radix_bench as bench


@pytest.mark.parametrize('p', [2, 3, 5])
def test_floor_including_signed_inputs(p):
    x = np.arange(-600, 601)
    d = pml.array(x, p=p)
    out = jax.jit(radix.shift)(d, 2)
    np.testing.assert_array_equal(out.center, x // (p**2))
    assert np.all(pml.ispadic(out))


@pytest.mark.parametrize('p', [2, 3])
@pytest.mark.parametrize('dtype', [jnp.int8, jnp.int16, jnp.int32])
def test_capacity_boundary_and_dtype(p, dtype):
    k = pml.pinfo(p, dtype).digits
    x = pml.array(jnp.array([1, -1, 0], dtype=dtype), p=p)
    q = jax.jit(radix.shift)(x, k)
    np.testing.assert_array_equal(q.center, [0, -1, 0])
    assert q.unit.dtype == q.valuation.dtype == dtype
    assert q.log_radius.dtype == x.log_radius.dtype


def test_no_large_power_materialized():
    a = pml.array(unit=[1, -1, 1, -1], valuation=[1000, 1000, -1000, -1000], p=3)
    b = radix.shift(a, 2)
    np.testing.assert_array_equal(b.unit, [1, -1, 0, -1])
    np.testing.assert_array_equal(b.valuation, [998, 998, 0, 0])


def test_representative_independence_and_tight_image_at_vertices():
    # Two representatives of D(c,p^-k) chosen to attain the image diameter.
    c = np.arange(-15, 16)[:, None]
    k = np.arange(6)[None, :]
    a = pml.array(c + 0*k, log_radius=-1. * k, p=3)
    b = pml.array(c + 3**np.maximum(k, 2), log_radius=-1. * k, p=3)
    za, zb = radix.shift(a, 2), radix.shift(b, 2)
    np.testing.assert_array_equal(za.log_radius, zb.log_radius)
    depth = np.maximum(k-2, 0)
    np.testing.assert_array_equal(-za.log_radius, np.broadcast_to(depth, a.shape))
    np.testing.assert_array_equal(zb.center - za.center, np.broadcast_to(3**depth, a.shape))


def test_capped_log_radius_has_one_sided_derivatives():
    centers = pml.array([0, 0, 0], p=3)
    levels = jnp.array([-1.5, -1., -.5], dtype=centers.log_radius.dtype)

    def out(z):
        return radix.shift(pml.array(centers.center, log_radius=z, p=3), 1).log_radius

    for sign, expected in [(1, [1, 0, 0]), (-1, [-1, -1, 0])]:
        _, d = jax.jvp(out, (levels,), (sign * jnp.ones_like(levels),))
        np.testing.assert_array_equal(d, expected)


def test_pml_child_directions_survive_at_boundary():
    def loss(w):
        return pml.losses.direct_loss(radix.shift(w), jnp.ones((1,), dtype=w.dtype)).mean()

    evaluate = jax.jit(pml.value_and_grad(loss))
    for center in [1, 4, -2]:
        _, slopes = evaluate(pml.array(center, p=3, log_radius=-1.))
        np.testing.assert_allclose(slopes.values, [1.5, -1.5, 1.5, 0.], atol=1e-6)
    _, root = evaluate(pml.array(0, p=3, radius=1.))
    np.testing.assert_array_equal(root.values, np.zeros(4))


def test_same_bucket_differences_cancel_the_lost_digits():
    for s in range(1, 5):
        x, y, _, _, w = bench.sample(8200, s, True)
        dx, dy, count = bench.pairs(x, y, s)
        assert np.all(dx[:count] % (3**s) == 0)
        assert np.all(dx[:count] % (3**(s+1)) != 0)
        assert np.all((w * (dx // (3**s)) - dy) % bench.MOD == 0)


def test_pair_then_raw_sgd_learns_pre_shift_weight():
    x, y, test, target, w = bench.sample(8200, 2, True)
    dx, dy, count = bench.pairs(x, y, 2)
    assert count > 0
    learned, depth = bench.fit_batch(
        np.stack([x, x]), np.stack([y, y]), 2, np.stack([dx, dx]),
        np.stack([dy, dy]), np.array([False, True]))
    np.testing.assert_array_equal(depth, [0, 7])
    np.testing.assert_array_equal(learned, [0, w])
    forecast = radix.shift(pml.array(learned[1], p=3) * jnp.asarray(test), 2)
    np.testing.assert_array_equal(forecast.center % bench.MOD, target)


def test_separate_disk_arithmetic_loses_shared_dependence():
    # The true remainder z - 3*S_1(z) is constant on this disk.
    z = pml.array(11, p=3, log_radius=-2.)
    remainder = z - 3 * radix.shift(z)
    assert int(remainder.center) == 2
    assert float(remainder.log_radius) == -2.


@pytest.mark.parametrize('p', [2, 3, 5])
def test_divisible_is_shift_difference_on_points(p):
    z = pml.array(np.arange(-100, 100), p=p)
    direct = radix.divisible(z, 2)
    expanded = radix.shift(z, 2) - radix.shift(z-1, 2)
    np.testing.assert_array_equal(direct.center, expanded.center)


def test_divisible_tight_on_all_prefixes():
    # Enumerate every descendant modulo 81, including early prefix failures.
    x = np.arange(81)[:, None]
    k = np.arange(5)[None, :]
    level = x % (3**k)
    for s in range(1, 5):
        out = radix.divisible(pml.array(x + 0*k, p=3, log_radius=-k*1.), s)
        members = np.arange(81) % (3**k[..., None]) == level[..., None]
        matches = np.arange(81) % (3**s) == 0
        any_in = (members & matches).any(axis=-1)
        any_out = (members & ~matches).any(axis=-1)
        np.testing.assert_array_equal(out.log_radius == 0, any_in & any_out)
        resolved = np.isneginf(out.log_radius)
        np.testing.assert_array_equal(out.center[resolved], any_in[resolved])


def test_fusion_resolves_dependency_erased_by_independent_disks():
    z = pml.array(9, p=3, log_radius=-2.)
    expanded = radix.shift(z, 2) - radix.shift(z-1, 2)
    assert expanded.log_radius == 0.
    direct = radix.divisible(z, 2)
    assert direct.center == 1 and pml.ispadic(direct)


def test_divisible_can_choose_child_at_last_unknown_digit():
    def loss(w):
        return pml.losses.direct_loss(radix.divisible(w-2), jnp.array([1])).mean()
    w = pml.array(0, p=3, radius=1.)
    slopes = jax.jit(pml.grad(loss))(w)
    np.testing.assert_allclose(slopes.values, [1.5, 1.5, -1.5, 0.], atol=1e-6)
