"""
linear_baseline.py
──────────────────
LinearBaseline: the simplest possible learnable benchmark.

Architecture
────────────
  Input   : (batch, sequence_length=24, n_features=6)
  Flatten : (batch, 144)
  Linear  : (batch, 144) → (batch, 1)
  Squeeze : (batch,)  scalar prediction per stock

This model has no temporal structure whatsoever — it treats the 24 monthly
observations as a flat 144-dimensional vector and learns a single linear
projection to a predicted relative return.

Role in the comparison table
─────────────────────────────
  LinearBaseline is the "dumb" ceiling: if more complex models (LSTM, CfC)
  cannot beat a flat linear projection, there is no marginal value in using
  sequence models at all.  In practice it sets the lower-bound IC.

  It is also useful as a sanity check during training — it should converge
  in a few epochs and produce a stable (if low) IC.

Parameters
──────────
  sequence_length : int  (default 24)   must match the Dataset's setting
  n_features      : int  (default 6)    must match FEATURE_COLS in dataset.py
  dropout         : float (default 0.0) optional input dropout for ablations
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LinearBaseline(nn.Module):
    """
    Flat linear projection from the full factor history to a scalar
    predicted relative return.

    Forward
    ───────
    x : (batch, sequence_length, n_features)
        Z-scored factor values for each of the past L months.

    Returns
    ───────
    out : (batch,)
        Predicted cross-sectional z-scored return for month T+1.
    """

    def __init__(
        self,
        sequence_length: int = 24,
        n_features: int = 6,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()

        self.sequence_length = sequence_length
        self.n_features = n_features
        self.input_dim = sequence_length * n_features   # 24 × 6 = 144

        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.linear  = nn.Linear(self.input_dim, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """Xavier uniform init — standard for linear layers in regression."""
        nn.init.xavier_uniform_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ──────────
        x : (batch, sequence_length, n_features)

        Returns
        ───────
        (batch,) — one scalar prediction per sample
        """
        # (batch, L, F) → (batch, L*F)
        x = x.flatten(start_dim=1)
        x = self.dropout(x)
        # (batch, 144) → (batch, 1) → (batch,)
        return self.linear(x).squeeze(-1)

    def __repr__(self) -> str:
        return (
            f"LinearBaseline("
            f"seq_len={self.sequence_length}, "
            f"n_features={self.n_features}, "
            f"params={sum(p.numel() for p in self.parameters()):,})"
        )


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = LinearBaseline(sequence_length=24, n_features=6)
    print(model)

    batch = torch.randn(32, 24, 6)
    out   = model(batch)
    print(f"Input  shape : {tuple(batch.shape)}")
    print(f"Output shape : {tuple(out.shape)}")   # expect (32,)
    assert out.shape == (32,), f"Expected (32,), got {out.shape}"
    print("✅ LinearBaseline smoke-test passed.")
