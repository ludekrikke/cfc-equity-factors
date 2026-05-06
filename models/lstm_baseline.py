"""
lstm_baseline.py
────────────────
LSTMBaseline: a standard recurrent sequence model.

Architecture
────────────
  Input   : (batch, sequence_length=24, n_features=6)
  LSTM    : input_size=6, hidden_size=32, batch_first=True
              → output (batch, 24, 32)  [all hidden states]
              → h_n    (1, batch, 32)   [final hidden state]
  Dropout : applied to the final hidden state
  Linear  : (batch, 32) → (batch, 1)
  Squeeze : (batch,)

Role in the comparison table
─────────────────────────────
  LSTMBaseline is the primary "serious" baseline.  It is the model that the
  CfC architecture is most directly compared against.  A well-tuned LSTM is
  a strong competitor — if CfC cannot beat it on IC/ICIR, that is a genuine
  and publishable negative result.

  Key architectural difference from CfC:
    • LSTM operates in discrete steps (one observation per month).
    • CfC models the continuous-time ODE dynamics between observations,
      so it can capture the *rate of change* of factor signals rather
      than just their level at each month-end.

  This distinction is the entire research hypothesis of the project.

Parameters
──────────
  n_features   : int   (default 6)   must match FEATURE_COLS in dataset.py
  hidden_size  : int   (default 32)  LSTM internal state dimension
  num_layers   : int   (default 1)   stacked LSTM layers
  dropout      : float (default 0.1) applied between LSTM layers (if
                                     num_layers > 1) and before the
                                     final linear projection
  bidirectional: bool  (default False)
                       MUST remain False for live-trading use — a
                       bidirectional LSTM reads future time steps and
                       would introduce lookahead bias.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LSTMBaseline(nn.Module):
    """
    Single- or multi-layer LSTM that maps a factor sequence to a scalar
    predicted relative return.

    The final hidden state h_n (representing the model's compressed view
    of all 24 months of factor history) is projected to a scalar via a
    linear layer.

    Forward
    ───────
    x : (batch, sequence_length, n_features)
        Z-scored factor values for the past L months.

    Returns
    ───────
    out : (batch,)
        Predicted cross-sectional z-scored return for month T+1.
    """

    def __init__(
        self,
        n_features:    int   = 6,
        hidden_size:   int   = 32,
        num_layers:    int   = 1,
        dropout:       float = 0.1,
        bidirectional: bool  = False,
    ) -> None:
        super().__init__()

        if bidirectional:
            raise ValueError(
                "bidirectional=True would let the LSTM read future time steps "
                "and introduce lookahead bias.  Keep bidirectional=False."
            )

        self.n_features   = n_features
        self.hidden_size  = hidden_size
        self.num_layers   = num_layers
        self.dropout_rate = dropout

        # LSTM — batch_first=True means input shape is (batch, seq, features)
        # dropout inside nn.LSTM only applies between layers when num_layers>1
        self.lstm = nn.LSTM(
            input_size   = n_features,
            hidden_size  = hidden_size,
            num_layers   = num_layers,
            batch_first  = True,
            dropout      = dropout if num_layers > 1 else 0.0,
            bidirectional= False,
        )

        # Applied to the extracted final hidden state before projection
        self.dropout = nn.Dropout(p=dropout)

        # Project hidden state → scalar prediction
        self.fc = nn.Linear(hidden_size, 1)

        self._init_weights()

    def _init_weights(self) -> None:
        """
        Orthogonal init for LSTM weight matrices (standard for RNNs —
        reduces vanishing/exploding gradients at the start of training).
        Xavier uniform for the output projection.
        """
        for name, param in self.lstm.named_parameters():
            if "weight_ih" in name:
                nn.init.xavier_uniform_(param.data)
            elif "weight_hh" in name:
                nn.init.orthogonal_(param.data)
            elif "bias" in name:
                nn.init.zeros_(param.data)
                # Set forget-gate bias to 1 — a well-known trick that helps
                # LSTMs remember long-range context early in training
                n = param.size(0)
                param.data[n // 4 : n // 2].fill_(1.0)

        nn.init.xavier_uniform_(self.fc.weight)
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ──────────
        x : (batch, sequence_length, n_features)

        Returns
        ───────
        (batch,) — one scalar prediction per sample
        """
        # lstm_out : (batch, seq_len, hidden_size)  — all time-step outputs
        # h_n      : (num_layers, batch, hidden_size) — final hidden states
        # c_n      : (num_layers, batch, hidden_size) — final cell states
        _, (h_n, _) = self.lstm(x)

        # Take the final layer's hidden state → (batch, hidden_size)
        # h_n[-1] selects the top layer when num_layers > 1
        final_hidden = h_n[-1]

        # Regularise, then project → (batch, 1) → (batch,)
        out = self.fc(self.dropout(final_hidden))
        return out.squeeze(-1)

    def __repr__(self) -> str:
        return (
            f"LSTMBaseline("
            f"n_features={self.n_features}, "
            f"hidden_size={self.hidden_size}, "
            f"num_layers={self.num_layers}, "
            f"dropout={self.dropout_rate}, "
            f"params={sum(p.numel() for p in self.parameters()):,})"
        )


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    model = LSTMBaseline(n_features=6, hidden_size=32, num_layers=1, dropout=0.1)
    print(model)

    batch = torch.randn(32, 24, 6)
    out   = model(batch)
    print(f"Input  shape : {tuple(batch.shape)}")
    print(f"Output shape : {tuple(out.shape)}")   # expect (32,)
    assert out.shape == (32,), f"Expected (32,), got {out.shape}"

    # Confirm bidirectional guard
    try:
        _ = LSTMBaseline(bidirectional=True)
        raise AssertionError("Should have raised ValueError")
    except ValueError as e:
        print(f"✅ Bidirectional guard works: {e}")

    print("✅ LSTMBaseline smoke-test passed.")
