"""Train the Dense Autoencoder on healthy-only window features (BLUEPRINT §8).

Usage:
    python -m sar.models.train --data-dir data --artifacts-dir artifacts
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from sar.schema import CANSchema
from sar.features.pipeline import extract_windows, NormalizationStats, TRAIN_STRIDE
from sar.models.dense_ae import DenseAutoencoder


def load_split_windows(manifest: pd.DataFrame, data_dir: Path, split: str,
                        healthy_only: bool, stride: int) -> Tuple[np.ndarray, List[str], pd.DataFrame]:
    Xs, metas = [], []
    names: List[str] = []
    rows = manifest[manifest["split"] == split]
    for _, row in rows.iterrows():
        if healthy_only and isinstance(row["fault_type"], str) and row["fault_type"]:
            continue
        df = pd.read_parquet(data_dir / row["path"])
        X, names, meta = extract_windows(df, stride=stride)
        if healthy_only:
            mask = ~meta["label_anomaly"].values
            X, meta = X[mask], meta[mask]
        Xs.append(X)
        metas.append(meta)
    if not Xs:
        raise RuntimeError(f"No windows found for split={split} healthy_only={healthy_only}")
    return np.concatenate(Xs, axis=0), names, pd.concat(metas, ignore_index=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--artifacts-dir", default="artifacts")
    parser.add_argument("--hidden-dims", default="128,32")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    manifest = pd.read_csv(data_dir / "manifest.csv")

    X_train, names, _ = load_split_windows(manifest, data_dir, "train", healthy_only=True, stride=TRAIN_STRIDE)
    print(f"Loaded {X_train.shape[0]} healthy training windows, {X_train.shape[1]} features")

    norm = NormalizationStats.fit(X_train, names)
    X_train_norm = norm.apply(X_train)

    hidden_dims = tuple(int(x) for x in args.hidden_dims.split(","))
    model = DenseAutoencoder(input_dim=X_train_norm.shape[1], hidden_dims=hidden_dims)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = torch.nn.MSELoss()

    ds = TensorDataset(torch.tensor(X_train_norm, dtype=torch.float32))
    dl = DataLoader(ds, batch_size=args.batch_size, shuffle=True)

    model.train()
    for epoch in range(args.epochs):
        total_loss = 0.0
        for (batch,) in dl:
            batch = batch.to(device)
            opt.zero_grad()
            recon = model(batch)
            loss = loss_fn(recon, batch)
            loss.backward()
            opt.step()
            total_loss += loss.item() * batch.size(0)
        avg_loss = total_loss / len(ds)
        if (epoch + 1) % 5 == 0 or epoch == 0:
            print(f"epoch {epoch + 1:3d}/{args.epochs}  recon_mse={avg_loss:.5f}")

    artifacts_dir = Path(args.artifacts_dir)
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), artifacts_dir / "dense_ae.pt")
    with open(artifacts_dir / "normalization_stats.json", "w") as f:
        json.dump(norm.to_dict(), f)
    with open(artifacts_dir / "model_config.json", "w") as f:
        json.dump({
            "input_dim": X_train_norm.shape[1],
            "hidden_dims": list(hidden_dims),
            "schema_version": CANSchema().version,
        }, f, indent=2)

    print(f"Saved model + normalization stats + config to {artifacts_dir}")


if __name__ == "__main__":
    main()
