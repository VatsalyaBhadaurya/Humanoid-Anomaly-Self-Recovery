"""Shared helpers for loading trained artifacts and scoring windows."""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import torch

from sar.features.pipeline import NormalizationStats
from sar.models.dense_ae import DenseAutoencoder


class ScoringModel:
    def __init__(self, model: DenseAutoencoder, norm: NormalizationStats, feature_names: List[str], schema_version: str):
        self.model = model
        self.norm = norm
        self.feature_names = feature_names
        self.schema_version = schema_version
        self.model.eval()

    @classmethod
    def load(cls, artifacts_dir: str | Path) -> "ScoringModel":
        artifacts_dir = Path(artifacts_dir)
        with open(artifacts_dir / "model_config.json") as f:
            config = json.load(f)
        with open(artifacts_dir / "normalization_stats.json") as f:
            norm_dict = json.load(f)
        norm = NormalizationStats.from_dict(norm_dict)

        model = DenseAutoencoder(input_dim=config["input_dim"], hidden_dims=config["hidden_dims"])
        model.load_state_dict(torch.load(artifacts_dir / "dense_ae.pt", map_location="cpu", weights_only=True))
        return cls(model, norm, norm.feature_names, config["schema_version"])

    def score(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Return (per_window_score, per_window_per_feature_error)."""
        Xn = self.norm.apply(X)
        with torch.no_grad():
            t = torch.tensor(Xn, dtype=torch.float32)
            feat_err = self.model.per_feature_error(t).numpy()
        scores = feat_err.mean(axis=1)
        return scores, feat_err

    def top_contributors(self, feat_err_row: np.ndarray, n: int = 5) -> List[Tuple[str, float]]:
        idx = np.argsort(feat_err_row)[::-1][:n]
        return [(self.feature_names[i], float(feat_err_row[i])) for i in idx]
