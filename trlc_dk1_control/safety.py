"""Joint-limit virtual wall.

A restoring spring-damper torque that engages as a joint enters a margin band
before its hard limit and pushes it back inside.  This is the *only* joint-limit
protection when running with zero position stiffness (gravity-comp float, kp=0),
where the position-target clamp does nothing.  It also acts as a backstop in
normal impedance teleop.

The wall is a one-sided spring: zero torque while the joint is comfortably inside
its range, then a force that grows linearly with how far the joint has pushed
into the margin band (penetration), plus damping to bleed off energy so the joint
doesn't bounce off the wall.  The resulting torque is added to tau_ff and then
clipped by the existing per-joint torque limits.
"""

from __future__ import annotations

import numpy as np


def joint_limit_barrier(
    pos: np.ndarray,
    vel: np.ndarray,
    limits: np.ndarray,
    margin: float,
    k_wall: float,
    d_wall: float,
) -> np.ndarray:
    """Compute restoring torque keeping joints inside their limits.

    Args:
        pos: Joint positions (rad), shape (N,).
        vel: Joint velocities (rad/s), shape (N,).
        limits: Per-joint [min, max] hard limits (rad), shape (N, 2).
        margin: Width of the wall band (rad). The wall starts this far inside
            each hard limit and reaches full penetration torque at the limit.
        k_wall: Wall stiffness (Nm/rad) — restoring torque per rad of penetration.
        d_wall: Wall damping (Nm/(rad/s)) — applied only while inside the band, to
            remove energy and prevent bouncing.

    Returns:
        Restoring torque (Nm), shape (N,), to be *added* to tau_ff. Zero for any
        joint that is outside the margin band on both sides.
    """
    lo = limits[:, 0] + margin
    hi = limits[:, 1] - margin
    over = np.clip(pos - hi, 0.0, None)    # > 0 when inside the upper band
    under = np.clip(pos - lo, None, 0.0)   # < 0 when inside the lower band
    penetration = over + under             # signed; at most one term is non-zero
    active = penetration != 0.0
    return -k_wall * penetration - d_wall * vel * active