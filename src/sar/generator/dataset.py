"""Dataset builder: simulator -> 20Hz resampled scenario tables -> manifest.

Implements SYSTEM_BLUEPRINT.md §3.6-3.9:
  - resamples the 100Hz simulator output to the 20Hz common grid
  - applies per-signal sensor quantization from the CAN schema
  - injects faults into a subset of scenarios
  - writes one parquet file per scenario plus a manifest.csv describing
    the train/val/test split and (for fault scenarios) ground-truth
    fault_type/severity for diagnosis evaluation.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional, Sequence

import numpy as np
import pandas as pd

from sar.schema import CANSchema
from sar.generator.simulator import RobotSimulator
from sar.generator import faults

SLOW_FAULTS = {"sensor_drift", "rising_current", "rising_temperature", "combined_drift_current"}
MEDIUM_FAULTS = {"intermittent_timeout"}


@dataclass
class ScenarioSpec:
    scenario_id: str
    seed: int
    split: str
    fault_type: Optional[str] = None
    fault_severity: Optional[str] = None


def _quantize_series(s: pd.Series, sig) -> pd.Series:
    clipped = s.clip(sig.min, sig.max)
    if sig.scale == 0:
        return clipped
    return ((clipped - sig.offset) / sig.scale).round() * sig.scale + sig.offset


def to_resampled_20hz(sim_df: pd.DataFrame, schema: CANSchema) -> pd.DataFrame:
    """Decimate 100Hz simulator output to the 20Hz common grid and quantize."""
    df = sim_df.iloc[::5].reset_index(drop=True).copy()

    df["robot_mode"] = df["robot_mode"].map(schema.mode_name_to_id).astype(int)
    df["cmd_mode"] = df["cmd_mode"].map(schema.mode_name_to_id).astype(int)
    df["uptime_s"] = df["t"]
    df["heartbeat_counter"] = (np.floor(df["t"] * 10).astype(int)) % 256

    for name, sig in schema.signals.items():
        if name in df.columns and name not in ("robot_mode", "cmd_mode", "uptime_s", "heartbeat_counter"):
            df[name] = _quantize_series(df[name], sig)

    df["fault_active"] = False
    df["fault_type"] = None
    df["fault_severity"] = None
    df["label_anomaly"] = False
    return df


def _duration_for_fault(fault_type: str, rng: np.random.Generator) -> float:
    if fault_type in SLOW_FAULTS:
        return float(rng.uniform(30, 90))
    if fault_type in MEDIUM_FAULTS:
        return float(rng.uniform(5, 15))
    return float(rng.uniform(1, 5))


def build_scenario(spec: ScenarioSpec, schema: CANSchema) -> pd.DataFrame:
    sim = RobotSimulator(seed=spec.seed)
    sim_df = pd.DataFrame(sim.run())
    df = to_resampled_20hz(sim_df, schema)
    df["scenario_id"] = spec.scenario_id

    if spec.fault_type is not None:
        rng = np.random.default_rng(spec.seed * 7919 + 1)
        duration = _duration_for_fault(spec.fault_type, rng)
        total_t = float(df["t"].iloc[-1])
        margin = 8.0
        max_start = max(margin + 0.1, total_t - duration - margin)
        t_start = float(rng.uniform(margin, max_start))

        targets = [t for t in faults.DEFAULT_TARGETS[spec.fault_type] if t in df.columns]
        faults.inject_fault(df, spec.fault_type, spec.fault_severity, t_start, duration, targets, rng)

    return df


def generate_dataset(
    out_dir: str | Path,
    n_healthy_train: int = 24,
    n_healthy_val: int = 10,
    n_healthy_test: int = 6,
    fault_test_severities: Sequence[str] = ("mild", "moderate", "severe"),
    seed: int = 0,
) -> pd.DataFrame:
    out_dir = Path(out_dir)
    scenarios_dir = out_dir / "scenarios"
    scenarios_dir.mkdir(parents=True, exist_ok=True)

    schema = CANSchema()
    manifest: List[dict] = []
    seed_counter = seed * 100000

    def _add(spec: ScenarioSpec):
        nonlocal seed_counter
        df = build_scenario(spec, schema)
        path = scenarios_dir / f"{spec.scenario_id}.parquet"
        df.to_parquet(path)
        manifest.append({
            "scenario_id": spec.scenario_id,
            "split": spec.split,
            "fault_type": spec.fault_type,
            "fault_severity": spec.fault_severity,
            "duration_s": float(df["t"].iloc[-1]),
            "n_rows": len(df),
            "path": str(path.relative_to(out_dir)),
        })

    for i in range(n_healthy_train):
        seed_counter += 1
        _add(ScenarioSpec(f"healthy_train_{i:03d}", seed_counter, "train"))

    for i in range(n_healthy_val):
        seed_counter += 1
        _add(ScenarioSpec(f"healthy_val_{i:03d}", seed_counter, "val"))

    for i in range(n_healthy_test):
        seed_counter += 1
        _add(ScenarioSpec(f"healthy_test_{i:03d}", seed_counter, "test"))

    # val: one mild example of each standard fault type, for sanity checking
    # (never used to fit model weights or thresholds directly, §8.5).
    for ft in faults.ALL_FAULT_TYPES:
        seed_counter += 1
        _add(ScenarioSpec(f"fault_val_{ft}", seed_counter, "val", ft, "mild"))

    # test: full fault catalogue x severities
    for ft in faults.ALL_FAULT_TYPES:
        for sev in fault_test_severities:
            seed_counter += 1
            _add(ScenarioSpec(f"fault_test_{ft}_{sev}", seed_counter, "test", ft, sev))

    # test: unseen fault types (severe only, robustness check §16.3)
    for ft in faults.UNSEEN_FAULT_TYPES:
        seed_counter += 1
        _add(ScenarioSpec(f"fault_test_unseen_{ft}", seed_counter, "test", ft, "severe"))

    manifest_df = pd.DataFrame(manifest)
    manifest_df.to_csv(out_dir / "manifest.csv", index=False)
    return manifest_df
