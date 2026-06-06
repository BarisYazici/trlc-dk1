"""Friction feedforward compensation (Coulomb + optional Stribeck/static).

Static, model-based feedforward: a per-joint torque pushed *in the direction of
motion* to cancel the friction that opposes it.  The base term is Coulomb
friction (``Fc * sign(vel)``), the same idea i2rt uses, with one deliberate
difference: we replace the discontinuous ``sign`` with a linear ramp through zero
velocity.

Why the ramp:
  ``sign(q̇)`` flips ±1 on velocity *noise* near standstill, injecting ±Fc torque
  and causing chattering / limit cycles.  ``clip(q̇ / v_eps, -1, 1)`` gives a
  dead-band-free linear region in [-v_eps, v_eps] and saturates to ±Fc outside it,
  so a stationary-but-noisy joint sees a small, smoothly-varying torque instead
  of a bang-bang one.

Optional static (stiction) term — the Stribeck model:
  Real joints need a higher breakaway torque ``Fs`` to *start* moving than the
  ``Fc`` needed to *keep* moving (``Fs >= Fc``).  The excess decays toward Fc as
  the joint speeds up:

      F(v) = [ Fc + (Fs - Fc) * exp(-(v/vs)^2) ] * smooth_sign(v)

  This is controlled by ``static_ratio = Fs/Fc`` (1.0 = pure Coulomb) and the
  Stribeck velocity ``stribeck_vel = vs``.  WARNING: the Stribeck dip is a region
  of *negative damping* — the classic cause of stick-slip limit cycles.  Raise
  ``static_ratio`` cautiously from 1.0 and keep kd damping.  Because the comp is
  multiplied by ``smooth_sign`` (zero at v=0), it cannot inject a breakaway kick
  from dead rest — it only boosts low-speed motion.

This is NOT a friction *observer* (Franka-style): there is no online estimation
of the friction as a disturbance residual.  The coefficients are fixed offline.
Tune ``scale`` from below (under-compensation is always stable; over-compensation
can drive a limit cycle).
"""

from __future__ import annotations

import numpy as np


def friction_comp(
    vel: np.ndarray,
    coulomb: np.ndarray,
    scale: float,
    vel_threshold: float,
    static_ratio: float = 1.0,
    stribeck_vel: float = 0.15,
) -> np.ndarray:
    """Compute feedforward friction compensation torque (Coulomb + Stribeck).

    Args:
        vel: Measured joint velocities (rad/s), shape (N,).
        coulomb: Per-joint Coulomb friction magnitude Fc (Nm), shape (N,).
        scale: Global de-rating factor in [0, 1]. Start conservative (<1) so the
            compensation under-shoots true friction; over-compensation can be
            unstable.
        vel_threshold: Half-width of the linear smoothing band (rad/s). Inside
            ±vel_threshold the comp ramps linearly with velocity; outside it
            saturates.
        static_ratio: Fs/Fc, the static-to-Coulomb ratio (>= 1.0). 1.0 disables
            the static term (pure Coulomb). Values >1 add a Stribeck breakaway
            bump near zero velocity. Tune up cautiously — this term can drive
            stick-slip limit cycles.
        stribeck_vel: Characteristic velocity vs (rad/s) over which the static
            bump decays toward Coulomb. Make it a few× vel_threshold so the bump
            persists across the smoothing band.

    Returns:
        Feedforward torque (Nm), shape (N,), to be *added* to the motor command.
    """
    smooth_sign = np.clip(vel / vel_threshold, -1.0, 1.0)
    # Stribeck magnitude: Fc + (Fs - Fc) * exp(-(v/vs)^2). When static_ratio == 1
    # the excess is zero and this collapses to pure Coulomb (Fc).
    excess = coulomb * (static_ratio - 1.0)              # (Fs - Fc) per joint
    magnitude = coulomb + excess * np.exp(-((vel / stribeck_vel) ** 2))
    return scale * magnitude * smooth_sign
