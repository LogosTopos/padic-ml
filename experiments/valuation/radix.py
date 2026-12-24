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
