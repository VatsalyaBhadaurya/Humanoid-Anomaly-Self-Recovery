"""Phase 1 offline replay runner (SYSTEM_BLUEPRINT.md §17 Phase 1, §10).

Feeds one scenario's resampled_20hz table through the same components the
live runtime would use: feature/window builder -> anomaly scorer ->
rules engine (persistence/hysteresis + diagnosis) -> safety supervisor ->
recovery orchestrator -> state machine. Recovery actions are *not* actually
dispatched anywhere (Phase 1 is dry-run / log-only) - the resulting
"recovery_success"/"recovery_failed" outcomes below are a simplified
simulation for demo purposes only (real outcomes come from the control
interface confirming the action took effect).
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from sar.schema import CANSchema
from sar.features.pipeline import (
    add_derived_signals, ALL_CHANNELS, N_MODES, WINDOW_SIZE, RUNTIME_STRIDE, _window_stats,
)
from sar.models.inference import ScoringModel
from sar.runtime.rules import RulesEngine, diagnose
from sar.runtime.safety import SafetySupervisor
from sar.runtime.recovery import RecoveryOrchestrator
from sar.runtime.state_machine import AnomalyStateMachine, State

RECOVERY_TIMEOUT_S = 10.0
OPERATOR_CLEAR_AFTER_N_CLEAN = 6  # consecutive clean windows before simulated operator clear


def replay_scenario(df: pd.DataFrame, scorer: ScoringModel, threshold_config: dict, schema: CANSchema,
                     verbose: bool = True) -> List[dict]:
    df = add_derived_signals(df)

    rules = RulesEngine(threshold_config)
    safety = SafetySupervisor(schema)
    recovery = RecoveryOrchestrator()
    sm = AnomalyStateMachine()

    events: List[dict] = []
    recovery_entry_t = None
    clean_streak = 0
    prev_state = sm.state

    n = len(df)
    for start in range(0, n - WINDOW_SIZE + 1, RUNTIME_STRIDE):
        end = start + WINDOW_SIZE
        w = df.iloc[start:end]
        last_row = w.iloc[-1]
        t_now = float(last_row["t"])

        safety_verdict = safety.evaluate(last_row, float(last_row["heartbeat_age"]))

        t_arr = w["t"].values
        feat: List[float] = []
        for ch in ALL_CHANNELS:
            feat.extend(_window_stats(w[ch].values.astype(float), t_arr))
        dominant_mode = int(np.bincount(w["robot_mode"].values.astype(int), minlength=N_MODES).argmax())
        onehot = [0.0] * N_MODES
        onehot[dominant_mode] = 1.0
        feat.extend(onehot)

        X = np.asarray([feat], dtype=np.float64)
        scores, feat_err = scorer.score(X)
        band, ewma = rules.update(float(scores[0]), dominant_mode)

        diagnosis = "unknown"
        if band in ("warning", "critical"):
            top = scorer.top_contributors(feat_err[0], n=5)
            diagnosis = diagnose(top)

        if sm.state == State.RECOVERY_IN_PROGRESS:
            if recovery_entry_t is None:
                recovery_entry_t = t_now
            if band == "normal":
                recovery_reason = "recovery_success"
            elif t_now - recovery_entry_t > RECOVERY_TIMEOUT_S:
                recovery_reason = "recovery_failed"
            else:
                recovery_reason = None
            action, reason = None, "recovery_in_progress"
        else:
            recovery_entry_t = None
            action, reason = recovery.decide(diagnosis, band, last_row, safety_verdict)
            recovery_reason = None

        new_state = sm.step(band, safety_verdict, action, recovery_reason)

        # simulated operator clear from terminal states once conditions are clean
        if new_state in (State.SAFE_STOP, State.OPERATOR_REQUIRED):
            if band == "normal" and not safety_verdict["violations"]:
                clean_streak += 1
                if clean_streak >= OPERATOR_CLEAR_AFTER_N_CLEAN:
                    sm.operator_clear()
                    new_state = sm.state
                    clean_streak = 0
            else:
                clean_streak = 0
        else:
            clean_streak = 0

        event = {
            "t": t_now,
            "mode": dominant_mode,
            "score": float(scores[0]),
            "ewma": ewma,
            "band": band,
            "diagnosis": diagnosis,
            "action": action,
            "action_reason": reason,
            "safety_violations": safety_verdict["violations"],
            "state": new_state,
        }
        events.append(event)

        if verbose and new_state != prev_state:
            print(f"t={t_now:7.2f}s mode={dominant_mode} band={band:8s} score={scores[0]:.4f} "
                  f"diagnosis={diagnosis:18s} action={str(action):28s} "
                  f"STATE: {prev_state} -> {new_state}"
                  + (f"  [safety: {','.join(safety_verdict['violations'])}]" if safety_verdict["violations"] else ""))
        prev_state = new_state

    return events


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--scenario-id", required=True)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest = pd.read_csv(data_dir / "manifest.csv")
    row = manifest[manifest["scenario_id"] == args.scenario_id].iloc[0]
    df = pd.read_parquet(data_dir / row["path"])

    schema = CANSchema()
    scorer = ScoringModel.load(args.artifacts_dir)
    import json
    with open(Path(args.artifacts_dir) / "threshold_config.json") as f:
        threshold_config = json.load(f)

    print(f"Replaying {args.scenario_id} (fault_type={row['fault_type']}, severity={row['fault_severity']})")
    events = replay_scenario(df, scorer, threshold_config, schema)

    bands = pd.Series([e["band"] for e in events]).value_counts()
    states = pd.Series([e["state"] for e in events]).value_counts()
    print("\nSeverity band counts:\n", bands)
    print("\nState counts:\n", states)


if __name__ == "__main__":
    main()
