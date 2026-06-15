"""Recovery policy engine (SYSTEM_BLUEPRINT.md §12).

A bounded policy-table lookup, not arbitrary automation. Every action has
explicit preconditions, cooldown, and retry limits. The Safety Supervisor's
verdict (sar.runtime.safety) is checked *before* this engine proposes
anything, and overrides it (force_safe_stop / block_recovery).

Explicitly forbidden (BLUEPRINT §12.4), enforced structurally here:
  - no unrestricted shell execution: only the fixed ACTIONS below are ever
    returned, never a free-form command.
  - no restart/reinit-class action while the robot is in motion: the
    `requires_stationary` precondition downgrades these to SAFE_STOP.
  - no repeated blind restart loops: cooldown + retry_limit per fault
    category, escalating to operator_required when exhausted.
"""
from __future__ import annotations

from typing import Optional, Tuple

WARNING = "warning"
CRITICAL = "critical"

ACTIONS = (
    "CAN_INTERFACE_RESET",
    "CONTROLLER_SERVICE_RESTART",
    "MOTOR_NODE_REINIT",
    "SWITCH_TO_DEGRADED_MODE",
    "BLOCK_MOTION_COMMANDS",
    "SAFE_STOP",
)

# fault_type -> policy (BLUEPRINT §12.3)
POLICY_TABLE = {
    "can_comm_anomaly":     {"trigger": WARNING,  "action": "CAN_INTERFACE_RESET",       "cooldown_s": 60,  "retry_limit": 2, "requires_stationary": True},
    "heartbeat_loss":       {"trigger": CRITICAL, "action": "CONTROLLER_SERVICE_RESTART", "cooldown_s": 120, "retry_limit": 1, "requires_stationary": True},
    "intermittent_timeout": {"trigger": WARNING,  "action": "CONTROLLER_SERVICE_RESTART", "cooldown_s": 120, "retry_limit": 1, "requires_stationary": True},
    "stuck_signal":         {"trigger": WARNING,  "action": "MOTOR_NODE_REINIT",          "cooldown_s": 90,  "retry_limit": 1, "requires_stationary": True},
    "encoder_mismatch":     {"trigger": WARNING,  "action": "SWITCH_TO_DEGRADED_MODE",    "cooldown_s": None, "retry_limit": None, "requires_stationary": False},
    "torque_mismatch":      {"trigger": WARNING,  "action": "SWITCH_TO_DEGRADED_MODE",    "cooldown_s": None, "retry_limit": None, "requires_stationary": False},
    "rising_current":       {"trigger": CRITICAL, "action": "SWITCH_TO_DEGRADED_MODE",    "cooldown_s": None, "retry_limit": None, "requires_stationary": False},
    "rising_temperature":   {"trigger": CRITICAL, "action": "SWITCH_TO_DEGRADED_MODE",    "cooldown_s": None, "retry_limit": None, "requires_stationary": False},
    "sensor_drift":         {"trigger": None, "action": None},
    "noise_burst":          {"trigger": None, "action": None},
    "desync":               {"trigger": None, "action": None},
    "unknown":              {"trigger": None, "action": None},
}

STATIONARY_RPM_EPS = 5.0
STATIONARY_VEL_EPS = 5.0
_ARM_JOINT_SUFFIXES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_pitch", "wrist_yaw"]
JOINT_VEL_SIGNALS = [
    "torso_yaw_vel",
    *[f"arm_{side}_{j}_vel" for side in ("l", "r") for j in _ARM_JOINT_SUFFIXES],
    "head_pan_vel", "head_tilt_vel",
]


def _is_stationary(row) -> bool:
    if abs(row["base_left_rpm"]) > STATIONARY_RPM_EPS or abs(row["base_right_rpm"]) > STATIONARY_RPM_EPS:
        return False
    for sig in JOINT_VEL_SIGNALS:
        if abs(row[sig]) > STATIONARY_VEL_EPS:
            return False
    return True


class RecoveryOrchestrator:
    def __init__(self):
        # fault_type -> (last_attempt_t, attempt_count)
        self.history: dict[str, Tuple[float, int]] = {}

    def decide(self, diagnosis: str, severity_band: str, row, safety_verdict: dict) -> Tuple[Optional[str], str]:
        """Return (action_or_None, reason). action is one of ACTIONS,
        "OPERATOR_REQUIRED_ESCALATION", or None."""
        if safety_verdict["force_safe_stop"]:
            return "SAFE_STOP", "safety_supervisor_override"
        if safety_verdict["block_recovery"]:
            return None, "blocked_by_safety_supervisor"

        policy = POLICY_TABLE.get(diagnosis, POLICY_TABLE["unknown"])
        if policy["action"] is None:
            return None, "no_automated_action_for_diagnosis"

        if severity_band != policy["trigger"]:
            return None, "below_policy_trigger"

        if policy.get("requires_stationary") and not _is_stationary(row):
            return "SAFE_STOP", "hazardous_motion_forbids_restart_class_action"

        retry_limit = policy["retry_limit"]
        if retry_limit is None:
            # "state" actions (degraded mode) are not retry-limited - they
            # represent an ongoing posture, not a one-shot remediation attempt.
            return policy["action"], "policy_match_state_action"

        t = float(row["t"])
        last_t, count = self.history.get(diagnosis, (None, 0))
        if last_t is not None and (t - last_t) < policy["cooldown_s"]:
            return None, "cooldown_active"
        if count >= retry_limit:
            return "OPERATOR_REQUIRED_ESCALATION", "retry_limit_exceeded"

        self.history[diagnosis] = (t, count + 1)
        return policy["action"], "policy_match_retry_action"
