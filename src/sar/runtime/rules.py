"""Rules engine: EWMA smoothing + K-of-N persistence/hysteresis (BLUEPRINT §8.7, §9)
plus a lightweight heuristic diagnosis layer mapping top reconstruction-error
contributors to a fault-type category used by the recovery policy table (§12.3).

The diagnosis heuristic is intentionally simple for the prototype: it inspects
the *names* of the top-contributing engineered features (which encode both the
signal and the statistic, e.g. "base_left_current_slope") and pattern-matches
against the synthetic fault catalogue. It is expected to be refined in Phase 2+
using the ground-truth fault_type/fault_severity labels retained in the
synthetic dataset (BLUEPRINT §3.11).
"""
from __future__ import annotations

from collections import deque
from typing import List, Optional, Tuple

NORMAL = "normal"
OBSERVE = "observe"
WARNING = "warning"
CRITICAL = "critical"


class RulesEngine:
    def __init__(self, threshold_config: dict):
        self.cfg = threshold_config
        persist = threshold_config["persistence"]
        self.ewma_alpha = persist["ewma_alpha"]
        self.warn_k, self.warn_n = persist["warning_k_of_n"]
        self.crit_k, self.crit_n = persist["critical_k_of_n"]
        self.hysteresis_ratio = persist["hysteresis_ratio"]

        self.ewma: Optional[float] = None
        self.warn_hist: deque = deque(maxlen=self.warn_n)
        self.crit_hist: deque = deque(maxlen=self.crit_n)
        self.band = NORMAL

    def _thresholds_for_mode(self, mode: int) -> Tuple[float, float]:
        t = self.cfg["thresholds_by_mode"].get(str(mode), self.cfg["global"])
        return t["warning"], t["critical"]

    def update(self, raw_score: float, mode: int) -> Tuple[str, float]:
        if self.ewma is None:
            self.ewma = raw_score
        else:
            self.ewma = self.ewma_alpha * raw_score + (1 - self.ewma_alpha) * self.ewma

        warn_thr, crit_thr = self._thresholds_for_mode(mode)
        warn_exit = warn_thr * self.hysteresis_ratio
        crit_exit = crit_thr * self.hysteresis_ratio

        # use the exit (lower) threshold for "still above" checks once a band
        # has been entered - this is the hysteresis mechanism.
        warn_cmp = warn_exit if self.band in (WARNING, CRITICAL) else warn_thr
        crit_cmp = crit_exit if self.band == CRITICAL else crit_thr

        self.warn_hist.append(self.ewma >= warn_cmp)
        self.crit_hist.append(self.ewma >= crit_cmp)

        warn_persist = sum(self.warn_hist) >= self.warn_k
        crit_persist = sum(self.crit_hist) >= self.crit_k

        if crit_persist:
            self.band = CRITICAL
        elif warn_persist:
            self.band = WARNING
        elif self.ewma >= warn_thr * 0.5:
            self.band = OBSERVE
        else:
            self.band = NORMAL

        return self.band, self.ewma


def _base_channel(feature_name: str) -> Tuple[str, str]:
    """Split 'base_left_current_slope' -> ('base_left_current', 'slope')."""
    for stat in ("mean", "std", "min", "max", "slope", "last"):
        suffix = f"_{stat}"
        if feature_name.endswith(suffix):
            return feature_name[: -len(suffix)], stat
    return feature_name, ""


def diagnose(top_contributors: List[Tuple[str, float]]) -> str:
    """Map top reconstruction-error contributors to a recovery-policy fault category."""
    for name, _err in top_contributors:
        if name.startswith("mode_"):
            continue
        channel, stat = _base_channel(name)

        if channel == "heartbeat_age":
            return "heartbeat_loss" if stat in ("max", "last") else "intermittent_timeout"
        if "desync" in channel:
            return "desync"
        if "encoder_residual" in channel:
            return "encoder_mismatch"
        if channel.endswith("_torque") and stat in ("mean", "last", "max", "min"):
            return "torque_mismatch"
        if channel.endswith("_temp") and stat == "slope":
            return "rising_temperature"
        if channel.endswith("_current") and stat == "slope":
            return "rising_current"
        if "cmd_residual" in channel:
            return "can_comm_anomaly"
        if stat == "std":
            return "noise_burst"
        if stat in ("min", "max") and channel.endswith(("_rpm", "_pos")):
            return "stuck_signal"

    return "unknown"
