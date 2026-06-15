"""Feature engineering pipeline (SYSTEM_BLUEPRINT.md §6).

resampled_20hz scenario df
   -> derive residual / consistency signals
   -> sliding window (2.0s / 40 samples)
   -> per-window stats (mean/std/min/max/slope/last) per channel
   -> + dominant-mode one-hot
   -> normalization (z-score from healthy-train stats, +/-5 sigma clip)
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd

SAMPLE_RATE_HZ = 20.0
WINDOW_SECONDS = 2.0
WINDOW_SIZE = int(WINDOW_SECONDS * SAMPLE_RATE_HZ)  # 40
TRAIN_STRIDE = int(1.0 * SAMPLE_RATE_HZ)            # 20 (50% overlap)
RUNTIME_STRIDE = int(0.5 * SAMPLE_RATE_HZ)          # 10
N_MODES = 8

DT = 1.0 / SAMPLE_RATE_HZ

# fixed (non-jittered) kinematic constants, matching RobotSimulator's
# nominal diff-drive geometry - used to compute the cmd-vs-actual residual.
WHEEL_RADIUS_MM = 75.0
TRACK_WIDTH_MM = 420.0
NOMINAL_GEAR_RATIO = 20.0

# 6-DOF arm joints: shoulder pitch/roll/yaw, elbow, wrist pitch/yaw. Each
# reports joint-side state (pos/vel/torque/temp) plus motor-side current.
_ARM_JOINT_SUFFIXES = ["shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_pitch", "wrist_yaw"]
_ARM_SIGNAL_SUFFIXES = ["pos", "vel", "torque", "temp", "motor_current"]
_ARM_CHANNELS = [
    f"arm_{side}_{joint}_{sig}"
    for side in ("l", "r")
    for joint in _ARM_JOINT_SUFFIXES
    for sig in _ARM_SIGNAL_SUFFIXES
]

CONTINUOUS_CHANNELS = [
    "base_left_current", "base_left_rpm", "base_left_temp", "base_left_encoder_delta",
    "base_right_current", "base_right_rpm", "base_right_temp", "base_right_encoder_delta",
    "torso_yaw_pos", "torso_yaw_vel", "torso_yaw_torque", "torso_yaw_temp",
    *_ARM_CHANNELS,
    "head_pan_pos", "head_pan_vel", "head_pan_torque", "head_pan_temp",
    "head_tilt_pos", "head_tilt_vel", "head_tilt_torque", "head_tilt_temp",
    "pack_voltage", "pack_current", "soc", "bms_temp",
    "accel_x", "accel_y", "gyro_z",
    "cmd_linear_vel", "cmd_angular_vel",
]

RESIDUAL_CHANNELS = [
    "encoder_residual_left", "encoder_residual_right",
    "cmd_residual_left", "cmd_residual_right",
    "lr_rpm_desync",
    "arm_lr_shoulder_pitch_desync",
    "arm_lr_elbow_desync",
    "arm_lr_wrist_pitch_desync",
]

DERIVED_CHANNELS = RESIDUAL_CHANNELS + ["heartbeat_age"]
ALL_CHANNELS = CONTINUOUS_CHANNELS + DERIVED_CHANNELS

STATS = ["mean", "std", "min", "max", "slope", "last"]


def _diff_drive_target(cmd_linear: np.ndarray, cmd_angular: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    v = cmd_linear
    w = np.radians(cmd_angular / 1000.0)
    v_left = v - w * TRACK_WIDTH_MM / 2.0
    v_right = v + w * TRACK_WIDTH_MM / 2.0
    rpm_left = (v_left / (2 * np.pi * WHEEL_RADIUS_MM)) * 60.0
    rpm_right = (v_right / (2 * np.pi * WHEEL_RADIUS_MM)) * 60.0
    return rpm_left, rpm_right


def _heartbeat_age(t: np.ndarray, counter: np.ndarray) -> np.ndarray:
    age = np.zeros(len(t))
    last_change_t = t[0]
    for i in range(1, len(t)):
        if counter[i] != counter[i - 1]:
            last_change_t = t[i]
        age[i] = t[i] - last_change_t
    return age


def add_derived_signals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["encoder_residual_left"] = df["base_left_encoder_delta"] - NOMINAL_GEAR_RATIO * df["base_left_rpm"] * DT
    df["encoder_residual_right"] = df["base_right_encoder_delta"] - NOMINAL_GEAR_RATIO * df["base_right_rpm"] * DT

    target_l, target_r = _diff_drive_target(df["cmd_linear_vel"].values, df["cmd_angular_vel"].values)
    df["cmd_residual_left"] = df["base_left_rpm"].values - target_l
    df["cmd_residual_right"] = df["base_right_rpm"].values - target_r

    df["lr_rpm_desync"] = df["base_left_rpm"] - df["base_right_rpm"]
    df["arm_lr_shoulder_pitch_desync"] = df["arm_l_shoulder_pitch_pos"] - df["arm_r_shoulder_pitch_pos"]
    df["arm_lr_elbow_desync"] = df["arm_l_elbow_pos"] - df["arm_r_elbow_pos"]
    df["arm_lr_wrist_pitch_desync"] = df["arm_l_wrist_pitch_pos"] - df["arm_r_wrist_pitch_pos"]

    df["heartbeat_age"] = _heartbeat_age(df["t"].values, df["heartbeat_counter"].values)
    return df


def feature_names() -> List[str]:
    names = []
    for ch in ALL_CHANNELS:
        for s in STATS:
            names.append(f"{ch}_{s}")
    for m in range(N_MODES):
        names.append(f"mode_{m}")
    return names


def _window_stats(arr: np.ndarray, t: np.ndarray) -> List[float]:
    mean = float(arr.mean())
    std = float(arr.std())
    mn = float(arr.min())
    mx = float(arr.max())
    A = np.vstack([t - t[0], np.ones_like(t)]).T
    slope = float(np.linalg.lstsq(A, arr, rcond=None)[0][0])
    last = float(arr[-1])
    return [mean, std, mn, mx, slope, last]


def _dominant_categorical(series: pd.Series) -> Optional[str]:
    vals = series.dropna()
    if len(vals) == 0:
        return None
    return vals.mode().iloc[0]


def extract_windows(
    df: pd.DataFrame,
    window_size: int = WINDOW_SIZE,
    stride: int = TRAIN_STRIDE,
) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    """Slide a window over one scenario's resampled_20hz df and extract features.

    Returns (X, feature_names, meta_df) where meta_df has one row per window
    with scenario_id, window time bounds, dominant_mode, and labels.
    """
    df = add_derived_signals(df)
    names = feature_names()

    rows = []
    meta = []
    n = len(df)
    for start in range(0, n - window_size + 1, stride):
        end = start + window_size
        w = df.iloc[start:end]
        t = w["t"].values
        feat: List[float] = []
        for ch in ALL_CHANNELS:
            feat.extend(_window_stats(w[ch].values.astype(float), t))

        modes = w["robot_mode"].values.astype(int)
        dominant_mode = int(np.bincount(modes, minlength=N_MODES).argmax())
        onehot = [0.0] * N_MODES
        onehot[dominant_mode] = 1.0
        feat.extend(onehot)

        rows.append(feat)
        meta.append({
            "scenario_id": w["scenario_id"].iloc[0],
            "start_t": float(t[0]),
            "end_t": float(t[-1]),
            "dominant_mode": dominant_mode,
            "label_anomaly": bool(w["label_anomaly"].any()),
            "fault_type": _dominant_categorical(w["fault_type"]),
            "fault_severity": _dominant_categorical(w["fault_severity"]),
        })

    X = np.asarray(rows, dtype=np.float64)
    meta_df = pd.DataFrame(meta)
    assert X.shape[1] == len(names)
    return X, names, meta_df


MODE_ONEHOT_START = len(ALL_CHANNELS) * len(STATS)


@dataclass
class NormalizationStats:
    mean: np.ndarray
    std: np.ndarray
    feature_names: List[str]
    clip_sigma: float = 5.0

    @classmethod
    def fit(cls, X: np.ndarray, names: List[str], clip_sigma: float = 5.0) -> "NormalizationStats":
        mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[std == 0] = 1.0
        # mode one-hot columns are already 0/1 - leave them unnormalized.
        mean[MODE_ONEHOT_START:] = 0.0
        std[MODE_ONEHOT_START:] = 1.0
        return cls(mean=mean, std=std, feature_names=names, clip_sigma=clip_sigma)

    def apply(self, X: np.ndarray) -> np.ndarray:
        lo = self.mean - self.clip_sigma * self.std
        hi = self.mean + self.clip_sigma * self.std
        Xc = np.clip(X, lo, hi)
        return (Xc - self.mean) / self.std

    def to_dict(self) -> dict:
        return {
            "mean": self.mean.tolist(),
            "std": self.std.tolist(),
            "feature_names": self.feature_names,
            "clip_sigma": self.clip_sigma,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "NormalizationStats":
        return cls(
            mean=np.asarray(d["mean"], dtype=np.float64),
            std=np.asarray(d["std"], dtype=np.float64),
            feature_names=d["feature_names"],
            clip_sigma=d.get("clip_sigma", 5.0),
        )
