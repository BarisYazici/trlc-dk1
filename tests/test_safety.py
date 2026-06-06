"""Tests for trlc_dk1_control.safety (joint-limit virtual wall).

Runs without pytest:  python tests/test_safety.py
Pure math — no hardware required.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from trlc_dk1_control.safety import joint_limit_barrier

# Two joints, symmetric ±1.0 rad limits, 0.2 rad wall band.
LIMITS = np.array([[-1.0, 1.0], [-1.0, 1.0]])
MARGIN = 0.2
K_WALL = 100.0
D_WALL = 2.0


def test_inside_range_gives_zero():
    tau = joint_limit_barrier(
        np.array([0.0, 0.5]), np.zeros(2), LIMITS, MARGIN, K_WALL, D_WALL
    )
    assert np.allclose(tau, 0.0)


def test_just_inside_band_edge_still_zero():
    # Exactly at the band edge (limit - margin = 0.8) -> no penetration yet
    tau = joint_limit_barrier(
        np.array([0.8, -0.8]), np.zeros(2), LIMITS, MARGIN, K_WALL, D_WALL
    )
    assert np.allclose(tau, 0.0)


def test_upper_band_pushes_back_negative():
    # 0.1 rad into the upper band -> restoring torque = -k_wall * 0.1
    tau = joint_limit_barrier(
        np.array([0.9, 0.0]), np.zeros(2), LIMITS, MARGIN, K_WALL, D_WALL
    )
    assert np.isclose(tau[0], -K_WALL * 0.1)
    assert np.isclose(tau[1], 0.0)


def test_lower_band_pushes_back_positive():
    tau = joint_limit_barrier(
        np.array([-0.9, 0.0]), np.zeros(2), LIMITS, MARGIN, K_WALL, D_WALL
    )
    assert np.isclose(tau[0], +K_WALL * 0.1)


def test_damping_only_inside_band():
    # Inside band, moving outward (vel>0): spring + damping both oppose
    tau_in = joint_limit_barrier(
        np.array([0.9, 0.0]), np.array([1.0, 1.0]), LIMITS, MARGIN, K_WALL, D_WALL
    )
    assert np.isclose(tau_in[0], -K_WALL * 0.1 - D_WALL * 1.0)
    # Joint 1 is well inside range -> velocity must NOT produce any torque
    assert np.isclose(tau_in[1], 0.0)


if __name__ == "__main__":
    test_inside_range_gives_zero()
    test_just_inside_band_edge_still_zero()
    test_upper_band_pushes_back_negative()
    test_lower_band_pushes_back_positive()
    test_damping_only_inside_band()
    print("all safety tests passed")
