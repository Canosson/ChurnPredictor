"""LSTM architecture for churn prediction.

Input : (batch, WINDOW_DAYS=5, n_features=8)
Output: (batch, 1) — raw logit (use BCEWithLogitsLoss during training,
        sigmoid at inference time)

Two stacked LSTM layers give enough capacity to model the 5-step sequence
without overfitting the ~25k training samples.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ChurnLSTM(nn.Module):
    """Two-layer LSTM with dropout for binary churn classification."""

    def __init__(
        self,
        input_size: int = 8,
        hidden_size: int = 64,
        num_layers: int = 2,
        dropout: float = 0.3,
    ) -> None:
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (batch, seq_len, input_size)

        Returns:
            logits: (batch, 1)
        """
        _, (h_n, _) = self.lstm(x)
        last_hidden = h_n[-1]  # top layer's final hidden state
        out = self.dropout(last_hidden)
        return self.fc(out)
