"""Dense Autoencoder (SYSTEM_BLUEPRINT.md §7, Phase 1 recommended model).

Input: window-level statistical + residual feature vector (see
sar.features.pipeline). Trained on healthy windows only with MSE
reconstruction loss.
"""
from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


class DenseAutoencoder(nn.Module):
    def __init__(self, input_dim: int, hidden_dims: Sequence[int] = (128, 32)):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = tuple(hidden_dims)

        enc_dims = [input_dim] + list(hidden_dims)
        enc_layers = []
        for i in range(len(enc_dims) - 1):
            enc_layers.append(nn.Linear(enc_dims[i], enc_dims[i + 1]))
            if i < len(enc_dims) - 2:
                enc_layers.append(nn.ReLU())
        self.encoder = nn.Sequential(*enc_layers)

        dec_dims = list(reversed(hidden_dims)) + [input_dim]
        dec_layers = []
        for i in range(len(dec_dims) - 1):
            dec_layers.append(nn.Linear(dec_dims[i], dec_dims[i + 1]))
            if i < len(dec_dims) - 2:
                dec_layers.append(nn.ReLU())
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.encoder(x)
        return self.decoder(z)

    def reconstruction_error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample mean squared reconstruction error."""
        recon = self.forward(x)
        return ((recon - x) ** 2).mean(dim=1)

    def per_feature_error(self, x: torch.Tensor) -> torch.Tensor:
        """Per-sample, per-feature squared error (for top-contributor reporting)."""
        recon = self.forward(x)
        return (recon - x) ** 2
