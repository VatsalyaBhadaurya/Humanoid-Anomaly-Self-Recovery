"""Mode-stratified threshold calibration (SYSTEM_BLUEPRINT.md §8.6-8.7, §9).

Computes per-`dominant_mode` warning/critical reconstruction-error
thresholds from healthy validation windows, and stores the
persistence/hysteresis/EWMA config used by the runtime rules engine.

Usage:
    python -m sar.models.threshold --data-dir data --artifacts-dir artifacts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from sar.features.pipeline import N_MODES, RUNTIME_STRIDE
from sar.models.inference import ScoringModel
from sar.models.train import load_split_windows

DEFAULT_PERSISTENCE_CONFIG = {
    "ewma_alpha": 0.3,
    "warning_k_of_n": [3, 5],
    "critical_k_of_n": [2, 3],
    "hysteresis_ratio": 0.8,
    "mode_transition_grace_s": 1.5,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--warning-pct", type=float, default=99.0)
    parser.add_argument("--critical-pct", type=float, default=99.9)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest = pd.read_csv(data_dir / "manifest.csv")

    X_val, names, meta_val = load_split_windows(
        manifest, data_dir, "val", healthy_only=True, stride=RUNTIME_STRIDE
    )
    print(f"Loaded {X_val.shape[0]} healthy validation windows")

    scorer = ScoringModel.load(args.artifacts_dir)
    scores, _ = scorer.score(X_val)
    meta_val = meta_val.copy()
    meta_val["score"] = scores

    thresholds = {}
    global_warning = float(np.percentile(scores, args.warning_pct))
    global_critical = float(np.percentile(scores, args.critical_pct))

    for mode in range(N_MODES):
        mode_scores = meta_val.loc[meta_val["dominant_mode"] == mode, "score"].values
        if len(mode_scores) < 20:
            # not enough healthy samples for this mode - fall back to global
            warning, critical = global_warning, global_critical
            n = len(mode_scores)
        else:
            warning = float(np.percentile(mode_scores, args.warning_pct))
            critical = float(np.percentile(mode_scores, args.critical_pct))
            n = len(mode_scores)
        thresholds[str(mode)] = {"warning": warning, "critical": critical, "n_samples": n}

    config = {
        "schema_version": scorer.schema_version,
        "thresholds_by_mode": thresholds,
        "global": {"warning": global_warning, "critical": global_critical},
        "persistence": DEFAULT_PERSISTENCE_CONFIG,
    }

    artifacts_dir = Path(args.artifacts_dir)
    with open(artifacts_dir / "threshold_config.json", "w") as f:
        json.dump(config, f, indent=2)

    print(f"global warning={global_warning:.5f} critical={global_critical:.5f}")
    for mode, t in thresholds.items():
        print(f"  mode={mode}: warning={t['warning']:.5f} critical={t['critical']:.5f} (n={t['n_samples']})")
    print(f"Saved threshold config to {artifacts_dir / 'threshold_config.json'}")


if __name__ == "__main__":
    main()
