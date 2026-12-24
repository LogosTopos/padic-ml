"""Bridge the cubic host proposal to actual padic_ml disk updates (paired x,g)."""
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml

from experiments.valuation.cubic import advance, empty, prepare


RULES = pml.optimizers.MovementRules(
    domain=pml.Domain.Z_P, upward_vertex=pml.optimizers.Vertex.STOP
)


def levels(state):
    """One column for v followed by d-1 columns for the input row."""
    v = state.readout
    k = state.depth
    visible = np.full_like(v, k)
    for j in range(1, k+1):
        visible -= (v % (3**j) == 0)
    return np.column_stack((np.full_like(v, k),
                            np.broadcast_to(visible[:, None], state.rows.shape)))


def rays(state, candidate):
    old = levels(state)
    change = np.column_stack((candidate.readout - state.readout,
                              candidate.rows - state.rows))
    return np.where(levels(candidate) > old, change // (3**old), -1)


def loss(disks, x, g, y):
    h = x[:, :1] + x[:, 1:] @ disks[:, 1:].T
    values = (h + h**3) * disks[:, 0]
    out = pml.sum(values * g, axis=1)
    return pml.losses.direct_loss(out, y).mean()


@jax.jit
def move(disks, ray, x, g, y):
    live = ray >= 0
    speed = jnp.where(live, 3**disks.log_radius * (2/3), 0)
    update = pml.optimizers.Update(ray=ray, speed=speed, time=1.,
                                   rules=RULES, landed=live)
    new = pml.optimizers.apply_updates(disks, update)
    return new, loss(disks, x, g, y), loss(new, x, g, y)


def train(x, g, y, digits=5):
    """Stop at the last strictly better verified disk, with a loss trace."""
    state = empty(x, g)
    decoder = prepare(x, g)
    disks = pml.array(np.zeros_like(levels(state)), p=3, radius=1.)
    trace = []
    if decoder is None:
        return state, disks, trace
    labels = y % (3**digits)
    for k in range(digits):
        t = 3**k
        error = (labels - state.predict(x, g, 3*t)) % (3*t)
        proposed = advance(state, decoder.coefficients(error // t))
        if proposed is None or np.any((proposed.predict(x, g, 3*t) - labels) % (3*t)):
            break
        directions = jnp.asarray(rays(state, proposed), dtype=disks.unit.dtype)
        new, before, after = move(disks, directions, x, g, labels)
        if not float(after) < float(before):
            break
        state, disks = proposed, new
        trace.append((float(before), float(after)))
    return state, disks, trace
