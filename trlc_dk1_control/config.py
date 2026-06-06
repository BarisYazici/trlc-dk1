from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

_REPO_ROOT = Path(__file__).parent.parent
_DEFAULT_URDF = str(_REPO_ROOT / "urdf" / "follower" / "TRLC-DK1-Follower.urdf")


DM4310_IDX = 0  # Limit_Param[0] = [12.5, 30, 10]
DM4340_IDX = 2  # Limit_Param[2] = [12.5, 8, 28]

DM4310_Q_MAX = 12.5  # rad
DM4310_DQ_MAX = 30.0  # rad/s
DM4310_T_MAX = 10.0  # Nm

DM4340_Q_MAX = 12.5  # rad
DM4340_DQ_MAX = 8.0  # rad/s  (52.5 rpm)
DM4340_T_MAX = 28.0  # Nm

# MIT gain ranges (from DM_CAN.py float_to_uint constraints)
KP_MAX = 500.0
KD_MAX = 5.0


@dataclass
class DK1RobotConfig:
    """All tunable parameters for the TRLC-DK1 control stack."""

    # Serial communication
    serial_port: str = "/dev/ttyACM0"
    serial_timeout: float = 0.005  # 5 ms — must be short for 250 Hz loop

    # Thread rates
    motor_thread_hz: float = 250.0
    server_thread_hz: float = 300.0

    # MIT PD gains for 6 arm joints [j1, j2, j3, j4, j5, j6]
    arm_kp: np.ndarray = field(
        default_factory=lambda: np.array([200.0, 200.0, 200.0, 20.0, 20.0, 10.0])
    )
    arm_kd: np.ndarray = field(
        default_factory=lambda: np.array([5.0, 5.0, 4.0, 1.0, 1.0, 1.0])
    )

    # Joint position limits (radians), shape (6, 2) — [min, max] per joint
    # Joints 1-3 (DM4340): physically limited by arm geometry; use conservative ±π
    # Joints 4-5 (DM4310): taken from follower.py JOINT_LIMITS
    # Joint 6   (DM4310): full ±π
    joint_pos_limits: np.ndarray = field(
        default_factory=lambda: np.array(
            [
                [-math.pi, math.pi],  # joint_1
                [-math.pi, math.pi],  # joint_2
                [-math.pi, math.pi],  # joint_3
                [-100 * math.pi / 180, 100 * math.pi / 180],  # joint_4
                [-90 * math.pi / 180, 90 * math.pi / 180],  # joint_5
                [-math.pi, math.pi],  # joint_6
            ]
        )
    )

    # Joint torque limits (Nm) per joint — matches motor T_MAX
    joint_torque_limits: np.ndarray = field(
        default_factory=lambda: np.array([28.0, 28.0, 28.0, 10.0, 10.0, 10.0])
    )

    # URDF path (used for kinematics / visualisation)
    urdf_path: str = _DEFAULT_URDF

    # Gravity compensation
    mjcf_path: str = _DEFAULT_URDF  # path to MuJoCo XML; empty = gravity comp disabled
    gravity_comp_scale: float = 1.0  # tune empirically

    # Coulomb friction feedforward compensation (model-based, not an observer).
    # Per-joint breakaway torque (Nm) pushed in the direction of motion.
    # Seed values from i2rt for the same DM4340/DM4310 motors; refine per-joint.
    coulomb_friction: np.ndarray = field(
        default_factory=lambda: np.array([0.3, 0.3, 0.3, 0.06, 0.06, 0.06])
    )
    # Global de-rating: start <1 so we under-compensate (over-compensation can
    # drive a limit cycle). Raise on the bench until the arm floats without buzz.
    friction_comp_scale: float = 0.6
    # Half-width of the linear smoothing band (rad/s) replacing sign(q̇).
    friction_vel_threshold: float = 0.08
    # Static (stiction) friction via the Stribeck model. static_friction_ratio is
    # Fs/Fc: 1.0 = pure Coulomb, >1 adds a breakaway bump near zero velocity that
    # decays over stribeck_vel. WARNING: the Stribeck dip is negative damping and
    # can drive stick-slip — raise from 1.0 cautiously (try 1.2–1.5) and keep kd.
    static_friction_ratio: float = 1.0
    stribeck_vel: float = 0.15  # rad/s — decay velocity of the static→Coulomb bump

    # Joint-limit virtual wall. The only limit protection in float/kp=0 mode
    # (the q_des clamp does nothing without stiffness). OFF by default; the
    # gravity-comp float script turns it on. Restoring spring-damper torque that
    # ramps up as a joint enters the margin band before its hard limit, and that
    # stays active even in over-current damping (a safety wall must not switch off
    # exactly when a joint is being forced into its limit).
    joint_limit_wall_enabled: bool = False
    joint_limit_kp: float = 100.0  # Nm/rad — wall stiffness
    joint_limit_kd: float = 20.0  # Nm/(rad/s) — wall damping (in band only)
    joint_limit_margin: float = 0.20  # rad — wall engages this far inside the limit

    # Safety watchdog
    command_timeout_s: float = (
        0.5  # hold position (damping only) after this idle period
    )
    overcurrent_threshold: int = (
        20  # consecutive over-limit torque counts before damping
    )

    # Gripper parameters
    gripper_open_pos: float = 0.0  # rad (set by auto-calibration at startup)
    gripper_closed_pos: float = -4.7  # rad
    max_gripper_torque_nm: float = 1.0
    DM4310_TORQUE_CONSTANT: float = 0.945  # Nm/A
    EMIT_VELOCITY_SCALE: float = 100.0  # rad/s multiplier for EMIT mode
    EMIT_CURRENT_SCALE: float = 1000.0  # A multiplier for EMIT mode


def DK1_DEFAULT_CONFIG(
    serial_port: str, mjcf_path: str = _DEFAULT_URDF
) -> DK1RobotConfig:
    """Return a default DK1RobotConfig for the standard 6-DOF arm + gripper."""
    return DK1RobotConfig(
        serial_port=serial_port,
        mjcf_path=mjcf_path,
    )
