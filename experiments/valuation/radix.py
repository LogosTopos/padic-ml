"""Drop low p-adic digits on PArray disks, including one-sided JVPs."""

import jax
import jax.numpy as jnp
import jaxtyping as jt
import padic_ml as pml
from padic_ml import _array
from padic_ml import _numerics


@_array.typed
def shift(
    x: jt.Shaped[pml.PArray, '*N'], places: int | jt.Int[jax.Array, ''] = 1
) -> jt.Shaped[pml.PArray, '*N']:
    """Keep the digits at positions >= places, rebased at position zero.

    For integral c, S_s(c)=(c - (c mod p**s))/p**s. For Q_p inputs the
    same digit rule also drops all negative positions. places is a scalar
    integer satisfying 0 <= places <= pml.pinfo(x.p, x.dtype).digits.

    D(c,r) maps to D(S_s(c), min(1, p**s r)). At log_p r = -s a child
    representative determines the output branch, so retain its center.
    """
    s = jnp.asarray(places, dtype=x.dtype)
    k = pml.pinfo(x.p, x.dtype).digits
    v = x.valuation
    # Keep powers entirely in the valuation. Clip before subtraction,
    # including for a negative valuation near the signed integer minimum.
    dropped = s - jnp.clip(v, s - k, s)
    # p**k can exceed the signed dtype for p=2. At that point floor
    # division of a stored unit is just sign extension.
    divisor = jnp.asarray(x.p, dtype=x.dtype) ** jnp.minimum(dropped, k - 1)
    q = jnp.where(dropped == k, jnp.where(x.unit < 0, -1, 0), x.unit // divisor)
    unit, extra = _numerics.decompose_int(q, x.p)
    valuation = jnp.maximum(v, s) - s + extra

    z = x.log_radius + s.astype(x.log_radius.dtype)
    radius = -_numerics.one_sided_max(-z, jnp.zeros_like(z))
    return pml.PArray(unit=unit, valuation=valuation, log_radius=radius, p=x.p)


@_array.typed
def divisible(
    x: jt.Shaped[pml.PArray, '*N'], places: int = 1
) -> jt.Shaped[pml.PArray, '*N']:
    """Indicator of p**places Z_p. Call divisible(x-a, s) for a coset.

    Tight at all vertices. On an edge joining a mixed vertex to a constant
    child, map the physical distance from the child quadratically to a radius.
    This gives zero derivative where the child becomes an exact point.
    """
    if places < 1:
        raise ValueError('places must be positive')
    dtype = x.log_radius.dtype
    p = jnp.asarray(x.p, dtype=dtype)
    norm = jnp.where(x.unit == 0, -jnp.inf, -x.valuation.astype(dtype))
    log_threshold = jnp.maximum(norm, 1 - places)
    delta = x.log_radius - log_threshold
    t = -_numerics.one_sided_max(-delta, jnp.zeros_like(delta))
    fraction = 1 + p / (p-1) * jnp.expm1(t * jnp.log(p))
    live = (t > -1) & (fraction > 0)
    log_r = 2 * jnp.log(jnp.where(live, fraction, 1.)) / jnp.log(p)
    log_r = jnp.where(live, log_r, -jnp.inf)
    unit = ((x.unit == 0) | (x.valuation >= places)).astype(x.dtype)
    return pml.PArray(unit=unit, valuation=jnp.zeros_like(unit),
                      log_radius=_numerics.mask_nan(jnp.isnan(delta), log_r), p=x.p)
