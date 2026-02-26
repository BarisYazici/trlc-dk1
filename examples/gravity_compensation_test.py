"""
Gravity compensation test — isolate feedforward torque quality.

Sends MIT commands with kp=0, kd=0, tau=gravity_from_pinocchio.
If the URDF is correct, the arm should float in place (zero-g feel).
You can push it by hand — it should stay wherever you leave it.

Watch the printed model vs measured torque to see where the URDF is wrong.

Usage:
    uv run python examples/gravity_compensation_test.py \
        --port /dev/ttyACM3 \
        --urdf /path/to/TRLC-DK1-Follower.urdf
"""

import argparse
import time
import signal
import sys

import numpy as np
import pinocchio as pin

from lerobot_robot_trlc_dk1.motors.DM_Control_Python.DM_CAN import (
    Motor, DM_Motor_Type, MotorControl, Control_Type, DM_variable,
)
from lerobot_robot_trlc_dk1.follower import JOINT_NAMES, TORQUE_LIMITS
import serial


MOTORS = {
    "joint_1": Motor(DM_Motor_Type.DM4340, 0x01, 0x11),
    "joint_2": Motor(DM_Motor_Type.DM4340, 0x02, 0x12),
    "joint_3": Motor(DM_Motor_Type.DM4340, 0x03, 0x13),
    "joint_4": Motor(DM_Motor_Type.DM4310, 0x04, 0x14),
    "joint_5": Motor(DM_Motor_Type.DM4310, 0x05, 0x15),
    "joint_6": Motor(DM_Motor_Type.DM4310, 0x06, 0x16),
}


def main():
    parser = argparse.ArgumentParser(description="Gravity compensation test")
    parser.add_argument("--port", required=True, help="Serial port (e.g. /dev/ttyACM3)")
    parser.add_argument("--urdf", required=True, help="Path to URDF file")
    args = parser.parse_args()

    # Load Pinocchio model
    model = pin.buildModelFromUrdf(args.urdf)
    data = model.createData()
    print(f"Loaded URDF: {model.nq} DOF")
    for i, name in enumerate(model.names[1:]):
        print(f"  q[{i}] = {name}")

    # Connect to motors
    ser = serial.Serial(args.port, 921600, timeout=0.5)
    time.sleep(0.5)
    control = MotorControl(ser)

    for name, motor in MOTORS.items():
        control.addMotor(motor)
        for _ in range(3):
            control.refresh_motor_status(motor)
            time.sleep(0.01)
        if control.read_motor_param(motor, DM_variable.CTRL_MODE) is None:
            print(f"ERROR: {name} not responding")
            sys.exit(1)
        control.switchControlMode(motor, Control_Type.MIT)
        control.enable(motor)
        print(f"{name} enabled in MIT mode")

    # Graceful shutdown
    def shutdown(sig=None, frame=None):
        print("\nDisabling motors...")
        for motor in MOTORS.values():
            control.disable(motor)
        ser.close()
        sys.exit(0)

    signal.signal(signal.SIGINT, shutdown)

    print("\n--- Gravity compensation active (kp=0, kd=0) ---")
    print("Push the arm by hand. It should float if the URDF is correct.")
    print("Press Ctrl+C to stop.\n")
    print(f"{'joint':<10} {'q (deg)':>8} {'tau_model':>10} {'tau_meas':>10} {'error':>8}")
    print("-" * 50)

    try:
        while True:
            # Read current state
            q = np.zeros(model.nq)
            dq = np.zeros(model.nq)
            tau_measured = np.zeros(6)

            for i, name in enumerate(JOINT_NAMES):
                control.refresh_motor_status(MOTORS[name])
                if i < model.nq:
                    q[i] = MOTORS[name].getPosition()
                    dq[i] = MOTORS[name].getVelocity()
                tau_measured[i] = MOTORS[name].getTorque()

            # Compute gravity + Coriolis feedforward
            tau_ff = pin.nonLinearEffects(model, data, q, dq)

            # Send: kp=0, kd=0, only feedforward torque
            for i, name in enumerate(JOINT_NAMES):
                tau_cmd = float(np.clip(
                    tau_ff[i] if i < len(tau_ff) else 0.0,
                    -TORQUE_LIMITS[name],
                    TORQUE_LIMITS[name],
                ))
                control.controlMIT(MOTORS[name], kp=0.0, kd=0.0, q=0.0, dq=0.0, tau=tau_cmd)

            for i, name in enumerate(JOINT_NAMES):
                tau_model_i = tau_ff[i] if i < len(tau_ff) else 0.0
                error = tau_model_i - tau_measured[i]
                print(f"{name:<10} {np.degrees(q[i]) if i < model.nq else 0:>8.1f} "
                      f"{tau_model_i:>10.2f} {tau_measured[i]:>10.2f} {error:>8.2f}")
            print(f"\033[{len(JOINT_NAMES)}A", end="")

            time.sleep(0.02)

    except KeyboardInterrupt:
        shutdown()
    except Exception as e:
        print(f"\nError: {e}")
        shutdown()
        raise


if __name__ == "__main__":
    main()
