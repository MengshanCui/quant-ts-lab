"""CNN/LSTM backbone extracted from the author's larger research platform."""
from __future__ import annotations
import torch
from torch import nn

class FusedCNNLSTMEncoder(nn.Module):
    """Encode a past window while exposing both temporal and paper features."""

    def __init__(self, features: int = 5, hidden: int = 64, lookback: int = 20, dropout: float = 0.1) -> None:
        super().__init__()
        if lookback < 2:
            raise ValueError("lookback must be at least 2")
        self.features = int(features)
        self.hidden = int(hidden)
        self.lookback = int(lookback)
        self.pool_length = self.lookback // 2
        self.cnn_front = nn.Sequential(
            nn.Conv1d(self.features, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),
        )
        # This second convolution preserves the original CNN-LSTM path after
        # the paper-inspired front end; it is deliberately not removed.
        self.cnn_temporal = nn.Sequential(
            nn.Conv1d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.lstm = nn.LSTM(64, self.hidden, num_layers=1, batch_first=True)
        self.dropout = nn.Dropout(float(dropout))
        self.direction_dim = self.pool_length * 64

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if x.ndim != 3 or x.shape[-1] != self.features:
            raise ValueError(f"Expected [batch,time,{self.features}], got {tuple(x.shape)}")
        if x.shape[1] != self.lookback:
            raise ValueError(f"Expected lookback {self.lookback}, got {x.shape[1]}")
        pooled = self.cnn_front(x.transpose(1, 2))
        direction_features = pooled.flatten(start_dim=1)
        temporal = self.cnn_temporal(pooled).transpose(1, 2)
        sequence, _ = self.lstm(temporal)
        embedding = self.dropout(sequence[:, -1])
        return sequence, embedding, direction_features
