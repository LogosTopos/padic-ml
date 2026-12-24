"""Two small padic-ml (d2239f8) adapters. One PArray matrix per block."""
import jax
import jax.numpy as jnp
import numpy as np
import padic_ml as pml
from padic_ml import _movement

from joint import P, depths, propose

RULES = pml.optimizers.MovementRules(
    domain=pml.Domain.Z_P, upward_vertex=pml.optimizers.Vertex.STOP
)


def edge_muon(loss_fn, w, moment, lr, *batch, beta=0.9):
    """One smooth open-cell step, clipped to the first parameter vertex.

    Caller selects a differentiable chart (no ties or vertices). Uses the
    gradient of the physical radii, not that of the stored log-radii.
    The same-batch loss vetoes bad trials. Clear momentum upon a vertex hit.
    """
    before, slopes = pml.value_and_grad(loss_fn)(w, *batch)
    g = slopes.values[..., w.p]  # up = +dr
    m = beta * moment + (1 - beta) * g
    u, s, vh = jnp.linalg.svd(m, full_matrices=False)
    threshold = max(m.shape) * jnp.finfo(s.dtype).eps * s[0]
    direction = -(u * (s > threshold)) @ vh
    ray = jnp.where(direction > 0, w.p, 0).astype(w.unit.dtype)
    move = _movement.clip(w, ray, jnp.abs(direction), lr, RULES)
    candidate = pml.optimizers.apply_updates(w, move)
    after = loss_fn(candidate, *batch)
    accept = after < before
    out = jax.tree.map(lambda a, b: jnp.where(accept, a, b), candidate, w)
    retain = accept & ~jnp.any(move.landed)
    return out, jnp.where(retain, m, jnp.zeros_like(m)), before, jnp.where(accept, after, before)


def square_loss(w, x, y):
    h = x[:, :1] + x[:, 1:] @ w[:, 1:].T
    return pml.losses.direct_loss((h**2) @ w[:, 0], y).mean()


@jax.jit
def joint_move(disks, rays, x, y):
    """Follow selected child rays to the next vertex, leaving -1 stationary."""
    r = P**disks.log_radius
    moving = rays >= 0
    update = pml.optimizers.Update(
        ray=rays, speed=jnp.where(moving, r * (1 - 1 / P), 0),
        time=1.0, rules=RULES, landed=moving,
    )
    new = pml.optimizers.apply_updates(disks, update)
    return new, square_loss(disks, x, y), square_loss(new, x, y)


def joint_fit(x, y, digits=5, adaptive=True, max_misses=0):
    """Host residue proposals, device disk moves. Accept strict loss decreases."""
    w = np.zeros((2, x.shape[1]), dtype=np.asarray(0).dtype)
    disks = pml.array(w, radius=1., p=P)
    # Preserve the low digits when the host label exceeds the device dtype.
    device_labels = y if jax.config.x64_enabled else y % (P**digits)
    trace = []
    for k in range(digits):
        z = propose(x, y, w, k, adaptive, max_misses)
        if z is None:
            return disks, w, trace, "no proposal"
        old, new = depths(w, k, adaptive), depths(z, k + 1, adaptive)
        rays = np.where(new > old, (z - w) // (P**old), -1)
        candidate, before, after = joint_move(
            disks, jnp.asarray(rays, dtype=disks.unit.dtype), x, device_labels)
        if not float(after) < float(before):
            return disks, w, trace, "loss veto"
        disks, w = candidate, z
        trace.append((float(before), float(after)))
    return disks, w, trace, "finished"
