"""Tests for trlc_dk1_control.friction.

Runs without pytest:  python tests/test_friction.py
(also works under pytest if available).

Pure math — no hardware required.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trlc_dk1_control.friction import friction_comp

COULOMB = np.array([0.3, 0.3, 0.3, 0.06, 0.06, 0.06])
VEL_THRESHOLD = 0.08


def test_zero_velocity_gives_zero_comp():
    tau = friction_comp(
        np.zeros(6), COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD
    )
    assert np.allclose(tau, 0.0)


def test_above_threshold_is_full_coulomb_in_direction_of_motion():
    # Positive velocity well above the smoothing band -> +c (helps motion)
    vel = np.full(6, 1.0)
    tau = friction_comp(vel, COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD)
    assert np.allclose(tau, COULOMB)

    # Negative velocity -> -c
    tau_neg = friction_comp(-vel, COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD)
    assert np.allclose(tau_neg, -COULOMB)


def test_linear_ramp_inside_deadband():
    # At half the threshold velocity, comp is half of full Coulomb (linear ramp)
    vel = np.full(6, VEL_THRESHOLD / 2)
    tau = friction_comp(vel, COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD)
    assert np.allclose(tau, 0.5 * COULOMB)


def test_saturates_at_threshold():
    # Exactly at threshold -> full Coulomb; beyond -> still full (clipped)
    at = friction_comp(
        np.full(6, VEL_THRESHOLD), COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD
    )
    beyond = friction_comp(
        np.full(6, 10.0), COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD
    )
    assert np.allclose(at, COULOMB)
    assert np.allclose(beyond, COULOMB)


def test_scale_under_compensates():
    # scale < 1 reduces magnitude proportionally (the conservative tuning knob)
    vel = np.full(6, 1.0)
    tau = friction_comp(vel, COULOMB, scale=0.6, vel_threshold=VEL_THRESHOLD)
    assert np.allclose(tau, 0.6 * COULOMB)


def test_per_joint_independence():
    # Mixed-sign velocities produce per-joint signed comp
    vel = np.array([1.0, -1.0, 0.0, 1.0, -1.0, 0.0])
    tau = friction_comp(vel, COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD)
    expected = np.array([0.3, -0.3, 0.0, 0.06, -0.06, 0.0])
    assert np.allclose(tau, expected)


def test_static_ratio_one_is_pure_coulomb():
    # static_ratio=1.0 must reproduce the Coulomb-only result everywhere
    vel = np.array([0.02, 0.05, 0.5, -0.03, -0.2, 1.0])
    base = friction_comp(vel, COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD)
    with_static = friction_comp(
        vel, COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD, static_ratio=1.0
    )
    assert np.allclose(base, with_static)


def test_static_bump_decays_at_high_speed():
    # Far above the Stribeck velocity the static excess vanishes -> back to Coulomb
    vel = np.full(6, 2.0)
    tau = friction_comp(
        vel, COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD,
        static_ratio=2.0, stribeck_vel=0.15,
    )
    assert np.allclose(tau, COULOMB, atol=1e-3)


def test_static_boosts_low_speed_comp():
    # At low speed (inside the bump) static_ratio>1 gives a larger magnitude than
    # pure Coulomb, in the same direction.
    vel = np.full(6, VEL_THRESHOLD)  # smooth_sign saturates to 1 here
    base = friction_comp(vel, COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD)
    boosted = friction_comp(
        vel, COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD,
        static_ratio=2.0, stribeck_vel=0.15,
    )
    assert np.all(boosted > base)


def test_static_exact_value_at_stribeck_velocity():
    # At v == stribeck_vel, exp(-1) = 0.367879..., and smooth_sign saturates to 1.
    vs = 0.15
    vel = np.full(6, vs)
    tau = friction_comp(
        vel, COULOMB, scale=1.0, vel_threshold=VEL_THRESHOLD,
        static_ratio=2.0, stribeck_vel=vs,
    )
    expected = COULOMB * (1.0 + (2.0 - 1.0) * np.exp(-1.0))
    assert np.allclose(tau, expected)


if __name__ == "__main__":
    test_zero_velocity_gives_zero_comp()
    test_above_threshold_is_full_coulomb_in_direction_of_motion()
    test_linear_ramp_inside_deadband()
    test_saturates_at_threshold()
    test_scale_under_compensates()
    test_per_joint_independence()
    test_static_ratio_one_is_pure_coulomb()
    test_static_bump_decays_at_high_speed()
    test_static_boosts_low_speed_comp()
    test_static_exact_value_at_stribeck_velocity()
    print("all friction tests passed")
