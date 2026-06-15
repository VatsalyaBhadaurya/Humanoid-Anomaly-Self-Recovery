"""Safety Supervisor (SYSTEM_BLUEPRINT.md §14).

Hard, deterministic rules evaluated directly on raw decoded signals -
independent of the AE/VAE model. This is the system's floor: it must keep
working even if the anomaly scorer is unavailable or wrong.

NOTE: this software layer is a *second* layer of defense. Hardware E-stop
and overcurrent/overtemp protection circuits (assumption A9) are independent
and take precedence physically.
"""
from __future__ import annotations

from collections import deque
from typing import Deque, List

from sar.schema import CANSchema

_ARM_JOINT_SUFFIXES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_pitch", "wrist_yaw"]
_ARM_JOINTS = [f"arm_{side}_{j}" for side in ("l", "r") for j in _ARM_JOINT_SUFFIXES]

JOINT_TEMP_SIGNALS = [
    "torso_yaw_temp",
    *[f"{j}_temp" for j in _ARM_JOINTS],
    "head_pan_temp", "head_tilt_temp",
]

ARM_MOTOR_CURRENT_SIGNALS = [f"{j}_motor_current" for j in _ARM_JOINTS]

MOTOR_CURRENT_SIGNALS = ["base_left_current", "base_right_current"]
MOTOR_TEMP_SIGNALS = ["base_left_temp", "base_right_temp"]


class SafetySupervisor:
    def __init__(self, schema: CANSchema):
        self.limits = schema.safety_limits
        self.heartbeat_violation_times: Deque[float] = deque()
        self.timeout_violation_times: Deque[float] = deque()

    def evaluate(self, row, heartbeat_age: float) -> dict:
        verdict = {
            "estop": bool(row["estop_active"]),
            "force_safe_stop": False,
            "block_recovery": False,
            "operator_required": False,
            "violations": [],
        }

        if verdict["estop"]:
            verdict["violations"].append("estop_active")
            verdict["force_safe_stop"] = True

        for sig in MOTOR_CURRENT_SIGNALS:
            if abs(row[sig]) > self.limits["motor_overcurrent_mA"]:
                verdict["violations"].append(f"overcurrent:{sig}")
                verdict["force_safe_stop"] = True
                verdict["block_recovery"] = True

        if abs(row["pack_current"]) > self.limits["pack_overcurrent_mA"]:
            verdict["violations"].append("overcurrent:pack_current")
            verdict["force_safe_stop"] = True
            verdict["block_recovery"] = True

        for sig in ARM_MOTOR_CURRENT_SIGNALS:
            if abs(row[sig]) > self.limits["joint_motor_overcurrent_mA"]:
                verdict["violations"].append(f"overcurrent:{sig}")
                verdict["force_safe_stop"] = True
                verdict["block_recovery"] = True

        for sig in MOTOR_TEMP_SIGNALS:
            if row[sig] > self.limits["motor_overtemp_C"]:
                verdict["violations"].append(f"overtemp:{sig}")
                verdict["force_safe_stop"] = True
                verdict["block_recovery"] = True

        for sig in JOINT_TEMP_SIGNALS:
            if row[sig] > self.limits["joint_overtemp_C"]:
                verdict["violations"].append(f"overtemp:{sig}")
                verdict["force_safe_stop"] = True
                verdict["block_recovery"] = True

        if row["bms_temp"] > self.limits["battery_overtemp_C"]:
            verdict["violations"].append("overtemp:bms_temp")
            verdict["force_safe_stop"] = True
            verdict["block_recovery"] = True

        t = float(row["t"])
        if heartbeat_age > self.limits["heartbeat_stale_s"]:
            verdict["violations"].append("heartbeat_stale")
            self.heartbeat_violation_times.append(t)

        window = self.limits["heartbeat_repeat_window_s"]
        while self.heartbeat_violation_times and t - self.heartbeat_violation_times[0] > window:
            self.heartbeat_violation_times.popleft()

        if len(self.heartbeat_violation_times) > self.limits["heartbeat_repeat_count"]:
            verdict["violations"].append("repeated_heartbeat_loss")
            verdict["force_safe_stop"] = True
            verdict["block_recovery"] = True
            verdict["operator_required"] = True

        return verdict
