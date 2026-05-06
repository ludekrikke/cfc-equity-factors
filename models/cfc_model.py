"""
cfc_model.py
────────────
CfCModel: the proposed architecture and central contribution of this project.

Architecture
────────────
  Input     : (batch, sequence_length=24, n_features=6)
  CfC (NCP) : AutoNCP wiring — units=64 neurons, output_size=1
                → final hidden state mapped to 1 output neuron
  Squeeze   : (batch, 1) → (batch,)

What is a CfC?
──────────────
  A Closed-form Continuous-time (CfC) network solves the neural ODE that
  describes how a liquid neural network's state evolves over time, but
  uses a closed-form approximation instead of a numerical ODE solver.
  This gives it the dynamics of a continuous-time model with the training
  speed of a standard recurrent network.

  The key property that motivates its use here:
    LSTM / GRU operate in discrete monthly steps.
    CfC models the RATE OF CHANGE of the hidden state between steps.

  In financial factor terms: momentum is not just the level of a score —
  it is whether momentum is accelerating or decelerating.  A stock that
  had +1.5σ momentum three months ago and now has +0.5σ momentum is
  fundamentally different from one that has been consistently at +0.5σ.
  The CfC can represent this difference structurally; the LSTM cannot.

AutoNCP wiring
──────────────
  AutoNCP automatically constructs a sparse Neural Circuit Policy wiring
  with biologically-inspired inter-neuron connectivity.  It partitions
  neurons into motor (output), command, inter, and sensory layers.

    units=64     — total neuron count in the circuit
    output_size=1 — one motor neuron produces the scalar prediction

  The sparsity in AutoNCP serves as a structural regulariser: not every
  input connects to every neuron, which reduces overfitting on the small
  cross-sectional equity universe.

ncps API note
─────────────
  CfC.forward(input, hx=None, timespans=None) returns (output, hx_new).
  With return_sequences=False (default in newer ncps), output has shape
  (batch, output_size).  We handle both return_sequences variants below.
"""

from __future__ import annotations

import torch
import torch.nn as nn

try:
    from ncps.torch import CfC
    from ncps.wirings import AutoNCP
except ImportError as e:
    raise ImportError(
        "ncps is not installed.  Run:  pip install ncps>=0.0.7\n"
        f"Original error: {e}"
    )


class CfCModel(nn.Module):
    """
    Closed-form Continuous-time network with AutoNCP wiring.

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
        n_features:  int   = 6,
        units:       int   = 64,
        output_size: int   = 1,
        return_sequences: bool = False,
    ) -> None:
        super().__init__()

        self.n_features      = n_features
        self.units           = units
        self.output_size     = output_size
        self.return_sequences = return_sequences

        # ── AutoNCP wiring ────────────────────────────────────────────────
        # Constructs the sparse inter-neuron connectivity graph.
        # units=64 total neurons; output_size=1 motor neuron.
        wiring = AutoNCP(
            units       = units,
            output_size = output_size,
        )

        # ── CfC cell with NCP wiring ──────────────────────────────────────
        # input_size must match n_features (the 6 z-scored factors).
        # The second positional argument 'units' accepts either an int
        # (plain CfC) or an AbstractWiring instance (NCP-structured CfC).
        # In ncps >= 0.0.7 the keyword was renamed from 'wiring' to 'units'.
        # return_sequences=False → only the final time-step output is
        # returned, giving shape (batch, output_size).
        self.rnn = CfC(
            input_size       = n_features,
            units            = wiring,
            return_sequences = return_sequences,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ──────────
        x : (batch, sequence_length, n_features)

        Returns
        ───────
        (batch,) — one scalar prediction per sample
        """
        # ncps CfC returns (output, new_hidden_state)
        # With return_sequences=False: output shape is (batch, output_size)
        # With return_sequences=True:  output shape is (batch, seq_len, output_size)
        out, _ = self.rnn(x)

        if self.return_sequences:
            # Take only the final time step: (batch, seq_len, 1) → (batch, 1)
            out = out[:, -1, :]

        # (batch, 1) → (batch,)
        return out.squeeze(-1)

    def __repr__(self) -> str:
        return (
            f"CfCModel("
            f"n_features={self.n_features}, "
            f"units={self.units}, "
            f"output_size={self.output_size}, "
            f"params={sum(p.numel() for p in self.parameters()):,})"
        )


# ── Quick smoke-test ──────────────────────────────────────────────────────────
if __name__ == "__main__":
    import time

    model = CfCModel(n_features=6, units=64, output_size=1)
    print(model)
    print(f"\nParameter count: {sum(p.numel() for p in model.parameters()):,}")

    # Print wiring summary (build() is called internally by CfC.__init__)
    print("\nAutoNCP neuron breakdown:")
    wiring = AutoNCP(units=64, output_size=1)
    wiring.build(6)    # materialise adjacency so attributes are populated
    for attr in ("num_sensory_neurons", "num_inter_neurons",
                 "num_command_neurons", "num_motor_neurons",
                 "_num_sensory_neurons", "_num_inter_neurons",
                 "_num_command_neurons", "_num_motor_neurons"):
        val = getattr(wiring, attr, None)
        if val is not None:
            clean = attr.lstrip("_")
            print(f"  {clean:<24}: {val}")

    # Forward pass
    batch = torch.randn(32, 24, 6)
    t0    = time.perf_counter()
    out   = model(batch)
    elapsed = (time.perf_counter() - t0) * 1000

    print(f"\nInput  shape : {tuple(batch.shape)}")
    print(f"Output shape : {tuple(out.shape)}")   # expect (32,)
    print(f"Forward time : {elapsed:.1f} ms  (batch=32, seq=24)")

    assert out.shape == (32,), f"Expected (32,), got {out.shape}"

    # Check gradients flow
    loss = out.mean()
    loss.backward()
    grad_norms = [
        p.grad.norm().item()
        for p in model.parameters()
        if p.grad is not None
    ]
    assert len(grad_norms) > 0, "No gradients computed!"
    print(f"Gradient norms: min={min(grad_norms):.4f}  max={max(grad_norms):.4f}")

    print("\n✅ CfCModel smoke-test passed.")
