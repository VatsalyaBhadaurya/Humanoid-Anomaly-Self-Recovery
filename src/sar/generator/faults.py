"""Fault injection transforms (SYSTEM_BLUEPRINT.md §3.5 / §4.6).

Each transform operates on the 20Hz resampled scenario DataFrame and
mutates a contiguous time window `[t_start, t_start+duration)` for one or
more target signals. Severity scales the magnitude of the injected effect.

Faults are injected into otherwise-healthy scenarios (BLUEPRINT §3.9):
training/validation healthy windows never overlap a fault window.
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np
import pandas as pd

SEVERITY_SCALE = {"mild": 0.35, "moderate": 0.65, "severe": 1.0}

ALL_FAULT_TYPES = [
    "can_packet_delay",
    "can_packet_loss",
    "stuck_signal",
    "sensor_drift",
    "noise_burst",
    "intermittent_timeout",
    "rising_current",
    "rising_temperature",
    "encoder_mismatch",
    "torque_mismatch",
    "heartbeat_loss",
    "comm_jitter",
    "desync",
]

# Fault types deliberately withheld from train/val threshold tuning,
# used only in the held-out test set (BLUEPRINT §3.5 "unseen fault types").
UNSEEN_FAULT_TYPES = [
    "combined_drift_current",   # drift + rising_current on the same motor
    "cascading_load_imbalance", # packet loss on one wheel -> current spike on the other
    "imu_stuck_turn",           # stuck-at on IMU signal never seen during a turn
]


def _mask(df: pd.DataFrame, t_start: float, duration: float) -> pd.Series:
    return (df["t"] >= t_start) & (df["t"] < t_start + duration)


def _mark(df: pd.DataFrame, mask: pd.Series, fault_type: str, severity: str):
    df.loc[mask, "fault_active"] = True
    df.loc[mask, "fault_type"] = fault_type
    df.loc[mask, "fault_severity"] = severity
    df.loc[mask, "label_anomaly"] = True


# ---------------------------------------------------------------------------
# individual transforms
# ---------------------------------------------------------------------------

def f_can_packet_delay(df, t_start, duration, severity, targets, rng):
    scale = SEVERITY_SCALE[severity]
    shift_samples = max(1, int(round(scale * 10)))  # up to 0.5s @ 20Hz
    mask = _mask(df, t_start, duration)
    for sig in targets:
        shifted = df[sig].shift(shift_samples)
        df.loc[mask, sig] = shifted[mask].fillna(method="bfill")
    _mark(df, mask, "can_packet_delay", severity)


def f_can_packet_loss(df, t_start, duration, severity, targets, rng):
    mask = _mask(df, t_start, duration)
    for sig in targets:
        df.loc[mask, sig] = df[sig].ffill()[mask]
    _mark(df, mask, "can_packet_loss", severity)


def f_stuck_signal(df, t_start, duration, severity, targets, rng):
    mask = _mask(df, t_start, duration)
    for sig in targets:
        first_idx = df.index[mask][0]
        df.loc[mask, sig] = df.loc[first_idx, sig]
    _mark(df, mask, "stuck_signal", severity)


def f_sensor_drift(df, t_start, duration, severity, targets, rng):
    scale = SEVERITY_SCALE[severity]
    mask = _mask(df, t_start, duration)
    elapsed = (df.loc[mask, "t"] - t_start).values
    for sig in targets:
        # ~0.4 units/s at "severe" for a unit-normalized drift; signal-specific
        # callers should pass signals where this magnitude is meaningful
        # (encoder counts, temps, positions).
        drift_rate = 0.4 * scale
        df.loc[mask, sig] = df.loc[mask, sig].values + drift_rate * elapsed
    _mark(df, mask, "sensor_drift", severity)


def f_noise_burst(df, t_start, duration, severity, targets, rng):
    scale = SEVERITY_SCALE[severity]
    mask = _mask(df, t_start, duration)
    n = int(mask.sum())
    for sig in targets:
        base_std = df[sig].diff().std() or 1.0
        extra = rng.normal(0, base_std * (3 + 15 * scale), size=n)
        df.loc[mask, sig] = df.loc[mask, sig].values + extra
    _mark(df, mask, "noise_burst", severity)


def f_intermittent_timeout(df, t_start, duration, severity, targets, rng):
    scale = SEVERITY_SCALE[severity]
    mask = _mask(df, t_start, duration)
    idx = df.index[mask]
    freeze_prob = 0.15 + 0.35 * scale
    frozen_val = None
    for i in idx:
        if rng.random() < freeze_prob:
            if frozen_val is None:
                frozen_val = df.loc[i, "heartbeat_counter"]
            df.loc[i, "heartbeat_counter"] = frozen_val
        else:
            frozen_val = None
    _mark(df, mask, "intermittent_timeout", severity)


def f_rising_current(df, t_start, duration, severity, targets, rng):
    scale = SEVERITY_SCALE[severity]
    mask = _mask(df, t_start, duration)
    elapsed = (df.loc[mask, "t"] - t_start).values
    ramp_total = 1500.0 + 6500.0 * scale  # mA over the full duration
    rate = ramp_total / max(duration, 1e-6)
    for sig in targets:
        df.loc[mask, sig] = df.loc[mask, sig].values + rate * elapsed
    _mark(df, mask, "rising_current", severity)


def f_rising_temperature(df, t_start, duration, severity, targets, rng):
    scale = SEVERITY_SCALE[severity]
    mask = _mask(df, t_start, duration)
    elapsed = (df.loc[mask, "t"] - t_start).values
    ramp_total = 10.0 + 35.0 * scale  # degrees C over the full duration
    rate = ramp_total / max(duration, 1e-6)
    for sig in targets:
        df.loc[mask, sig] = df.loc[mask, sig].values + rate * elapsed
    _mark(df, mask, "rising_temperature", severity)


def f_encoder_mismatch(df, t_start, duration, severity, targets, rng):
    scale = SEVERITY_SCALE[severity]
    mask = _mask(df, t_start, duration)
    mismatch_ratio = 1.0 - (0.3 + 0.6 * scale)  # encoder reads 70%->10% of true value
    for sig in targets:
        df.loc[mask, sig] = df.loc[mask, sig].values * mismatch_ratio
    _mark(df, mask, "encoder_mismatch", severity)


def f_torque_mismatch(df, t_start, duration, severity, targets, rng):
    scale = SEVERITY_SCALE[severity]
    mask = _mask(df, t_start, duration)
    bias = (3.0 + 12.0 * scale) * np.sign(rng.normal())
    for sig in targets:
        df.loc[mask, sig] = df.loc[mask, sig].values + bias
    _mark(df, mask, "torque_mismatch", severity)


def f_heartbeat_loss(df, t_start, duration, severity, targets, rng):
    mask = _mask(df, t_start, duration)
    idx = df.index[mask]
    if len(idx) == 0:
        return
    frozen_counter = df.loc[idx[0], "heartbeat_counter"]
    df.loc[mask, "heartbeat_counter"] = frozen_counter
    _mark(df, mask, "heartbeat_loss", severity)


def f_comm_jitter(df, t_start, duration, severity, targets, rng):
    scale = SEVERITY_SCALE[severity]
    mask = _mask(df, t_start, duration)
    n = int(mask.sum())
    for sig in targets:
        base_std = df[sig].diff().std() or 1.0
        extra = rng.normal(0, base_std * (1 + 4 * scale), size=n)
        df.loc[mask, sig] = df.loc[mask, sig].values + extra
    _mark(df, mask, "comm_jitter", severity)


def f_desync(df, t_start, duration, severity, targets, rng):
    """targets = [signal_to_shift]; shift relative to its pair by +/- k samples."""
    scale = SEVERITY_SCALE[severity]
    shift_samples = max(1, int(round(scale * 6)))  # up to ~0.3s @ 20Hz
    mask = _mask(df, t_start, duration)
    for sig in targets:
        shifted = df[sig].shift(shift_samples)
        df.loc[mask, sig] = shifted[mask].fillna(method="bfill")
    _mark(df, mask, "desync", severity)


# ---------------------------------------------------------------------------
# unseen / combined faults (test-only)
# ---------------------------------------------------------------------------

def f_combined_drift_current(df, t_start, duration, severity, targets, rng):
    """drift + rising current on the same motor (e.g. bearing wear signature)."""
    drift_targets = [t for t in targets if "temp" in t]
    current_targets = [t for t in targets if "current" in t]
    f_sensor_drift(df, t_start, duration, severity, drift_targets, rng)
    f_rising_current(df, t_start, duration, severity, current_targets, rng)
    mask = _mask(df, t_start, duration)
    _mark(df, mask, "combined_drift_current", severity)


def f_cascading_load_imbalance(df, t_start, duration, severity, targets, rng):
    """packet loss on one wheel triggers compensatory current spike on the other."""
    loss_target = [targets[0]]
    spike_target = [targets[1]]
    f_can_packet_loss(df, t_start, duration, severity, loss_target, rng)
    scale = SEVERITY_SCALE[severity]
    mask = _mask(df, t_start, duration)
    for sig in spike_target:
        df.loc[mask, sig] = df.loc[mask, sig].values * (1.0 + 0.8 * scale)
    _mark(df, mask, "cascading_load_imbalance", severity)


def f_imu_stuck_turn(df, t_start, duration, severity, targets, rng):
    f_stuck_signal(df, t_start, duration, severity, targets, rng)
    mask = _mask(df, t_start, duration)
    _mark(df, mask, "imu_stuck_turn", severity)


FAULT_FUNCS = {
    "can_packet_delay": f_can_packet_delay,
    "can_packet_loss": f_can_packet_loss,
    "stuck_signal": f_stuck_signal,
    "sensor_drift": f_sensor_drift,
    "noise_burst": f_noise_burst,
    "intermittent_timeout": f_intermittent_timeout,
    "rising_current": f_rising_current,
    "rising_temperature": f_rising_temperature,
    "encoder_mismatch": f_encoder_mismatch,
    "torque_mismatch": f_torque_mismatch,
    "heartbeat_loss": f_heartbeat_loss,
    "comm_jitter": f_comm_jitter,
    "desync": f_desync,
    "combined_drift_current": f_combined_drift_current,
    "cascading_load_imbalance": f_cascading_load_imbalance,
    "imu_stuck_turn": f_imu_stuck_turn,
}


def inject_fault(
    df: pd.DataFrame,
    fault_type: str,
    severity: str,
    t_start: float,
    duration: float,
    targets: Sequence[str],
    rng: np.random.Generator,
) -> pd.DataFrame:
    """Apply a fault transform in-place and return the (same) DataFrame."""
    if fault_type not in FAULT_FUNCS:
        raise ValueError(f"Unknown fault_type: {fault_type}")
    FAULT_FUNCS[fault_type](df, t_start, duration, severity, list(targets), rng)
    return df


# Default target-signal sets per fault type, used by the dataset builder
# when a scenario doesn't specify explicit targets.
DEFAULT_TARGETS = {
    "can_packet_delay": ["base_left_rpm"],
    "can_packet_loss": ["base_right_current"],
    "stuck_signal": ["arm_l_shoulder_pitch_pos"],
    "sensor_drift": ["base_left_temp"],
    "noise_burst": ["gyro_z"],
    "intermittent_timeout": ["heartbeat_counter"],
    "rising_current": ["base_left_current"],
    "rising_temperature": ["base_right_temp"],
    "encoder_mismatch": ["base_left_encoder_delta"],
    "torque_mismatch": ["arm_r_elbow_torque"],
    "heartbeat_loss": ["heartbeat_counter"],
    "comm_jitter": ["base_left_rpm", "base_right_rpm", "gyro_z"],
    "desync": ["base_right_rpm"],
    "combined_drift_current": ["base_left_temp", "base_left_current"],
    "cascading_load_imbalance": ["base_left_current", "base_right_current"],
    "imu_stuck_turn": ["gyro_z"],
}
