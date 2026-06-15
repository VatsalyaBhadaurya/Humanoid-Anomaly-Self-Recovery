"""8-state anomaly/recovery state machine (SYSTEM_BLUEPRINT.md §15)."""
from __future__ import annotations

from typing import Optional


class State:
    NORMAL = "normal"
    OBSERVE = "observe"
    WARNING = "warning"
    CRITICAL = "critical"
    DEGRADED = "degraded"
    RECOVERY_IN_PROGRESS = "recovery_in_progress"
    SAFE_STOP = "safe_stop"
    OPERATOR_REQUIRED = "operator_required"


class AnomalyStateMachine:
    def __init__(self):
        self.state = State.NORMAL
        self._pending_action: Optional[str] = None

    def step(self, severity_band: str, safety_verdict: dict,
             recovery_action: Optional[str] = None, recovery_reason: Optional[str] = None) -> str:
        # E-stop / hard safety conditions override everything (§14, §15).
        if safety_verdict.get("estop") or safety_verdict.get("force_safe_stop"):
            self.state = State.SAFE_STOP
            return self.state
        if safety_verdict.get("operator_required"):
            self.state = State.OPERATOR_REQUIRED
            return self.state

        # terminal-ish states require explicit operator action to leave.
        if self.state in (State.SAFE_STOP, State.OPERATOR_REQUIRED):
            return self.state

        if self.state == State.RECOVERY_IN_PROGRESS:
            if recovery_reason == "recovery_success":
                self.state = State.DEGRADED if self._pending_action == "SWITCH_TO_DEGRADED_MODE" else State.NORMAL
                self._pending_action = None
            elif recovery_reason in ("recovery_failed", "retry_limit_exceeded"):
                self.state = State.OPERATOR_REQUIRED
                self._pending_action = None
            # else: stay in recovery_in_progress awaiting confirmation
            return self.state

        if self.state == State.DEGRADED:
            if severity_band == "normal":
                self.state = State.NORMAL
            elif severity_band in (State.WARNING, State.CRITICAL):
                self.state = severity_band
            return self.state

        # normal escalation ladder
        if severity_band == "normal":
            self.state = State.NORMAL
        elif severity_band == "observe":
            if self.state in (State.NORMAL, State.OBSERVE):
                self.state = State.OBSERVE
        elif severity_band == "warning":
            self.state = State.WARNING
        elif severity_band == "critical":
            self.state = State.CRITICAL

        if self.state == State.CRITICAL and recovery_action is not None:
            if recovery_action == "OPERATOR_REQUIRED_ESCALATION":
                self.state = State.OPERATOR_REQUIRED
            else:
                self.state = State.RECOVERY_IN_PROGRESS
                self._pending_action = recovery_action

        return self.state

    def operator_clear(self):
        """Operator acknowledges/clears safe_stop or operator_required (§15.2)."""
        self.state = State.OBSERVE
        self._pending_action = None
