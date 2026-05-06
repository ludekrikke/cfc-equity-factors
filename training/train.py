"""
train.py
────────
Core training and evaluation functions for the CfC equity factor project.

Exports
───────
  train_one_epoch(model, dataloader, optimizer, criterion, device)
      → TrainResult(loss, grad_norm)

  evaluate(model, dataloader, criterion, device)
      → EvalResult(loss, ic, icir, predictions, targets)

  build_dataloaders(df, config)
      → (train_loader, val_loader)

  run_training(model, train_loader, val_loader, config, device)
      → history dict with per-epoch metrics

Design notes
────────────
  Loss function — MSE on z-scored returns
  ─────────────────────────────────────────
  Targets are cross-sectionally z-scored returns (mean=0, std=1 per month).
  MSE(pred, target) on these normalised values is equivalent to minimising
  mean squared rank error, because the z-score is a monotone transformation
  of rank within each cross-section.  This is the standard approach in
  academic quant ML and is computationally cheap.  A differentiable rank
  loss (torchsort) can be substituted later without changing this file.

  Gradient clipping
  ─────────────────
  Applied at max_grad_norm=1.0 to protect against occasional spiky
  gradients from volatile factor values during financial crises (2008,
  2020).  This is especially important for the LSTM and CfC models.

  IC computation in evaluate()
  ─────────────────────────────
  After each validation pass, we compute the Spearman rank correlation
  (IC) between predictions and targets.  This is the primary financial
  metric and is computed here purely for monitoring — the model is still
  optimised on MSE.  A positive IC after just a few epochs is a strong
  signal that the model is learning something real.
"""

from __future__ import annotations

import logging
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ── Ensure the project root (cfc-equity-factors/) is on sys.path ─────────────
# This makes `features` and `models` importable regardless of the working
# directory or how this file is invoked (python training/train.py,
# python -m training.train, or imported from walk_forward.py).
_PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from scipy.stats import spearmanr
from torch.utils.data import DataLoader

log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# Result containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class TrainResult:
    loss:      float
    grad_norm: float   # mean gradient norm across batches (monitor for explosion)


@dataclass
class EvalResult:
    loss:        float
    ic:          float          # Spearman rank correlation vs targets
    icir:        float          # IC / std(IC) — approximated from batch-level ICs
    predictions: np.ndarray     # all model outputs for this epoch
    targets:     np.ndarray     # all targets for this epoch


@dataclass
class TrainingHistory:
    """Accumulates per-epoch metrics for a single training run."""
    train_loss:  list[float] = field(default_factory=list)
    val_loss:    list[float] = field(default_factory=list)
    val_ic:      list[float] = field(default_factory=list)
    val_icir:    list[float] = field(default_factory=list)
    grad_norms:  list[float] = field(default_factory=list)
    epoch_secs:  list[float] = field(default_factory=list)

    def best_val_loss_epoch(self) -> int:
        return int(np.argmin(self.val_loss))

    def best_val_ic_epoch(self) -> int:
        return int(np.argmax(self.val_ic))


# ─────────────────────────────────────────────────────────────────────────────
# Core training loop
# ─────────────────────────────────────────────────────────────────────────────

def train_one_epoch(
    model:      nn.Module,
    dataloader: DataLoader,
    optimizer:  torch.optim.Optimizer,
    criterion:  nn.Module,
    device:     torch.device,
    max_grad_norm: float = 1.0,
) -> TrainResult:
    """
    Run one full pass over the training DataLoader.

    Parameters
    ──────────
    model          : any nn.Module with forward(x) → (batch,) predictions
    dataloader     : yields (X, y) batches; X shape (batch, 24, 6)
    optimizer      : e.g. Adam or AdamW
    criterion      : loss function, typically nn.MSELoss()
    device         : torch.device('cpu') or torch.device('cuda')
    max_grad_norm  : gradient clipping threshold (default 1.0)

    Returns
    ───────
    TrainResult(loss=mean_batch_loss, grad_norm=mean_grad_norm)
    """
    model.train()

    total_loss  = 0.0
    total_gnorm = 0.0
    n_batches   = 0

    for X, y in dataloader:
        X = X.to(device, non_blocking=True)   # (batch, 24, 6)
        y = y.to(device, non_blocking=True)   # (batch,)

        optimizer.zero_grad(set_to_none=True)

        # Forward pass
        pred = model(X)                        # (batch,)
        loss = criterion(pred, y)

        # Backward pass
        loss.backward()

        # Gradient clipping — protects against exploding gradients in
        # recurrent models during high-volatility market periods
        grad_norm = nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=max_grad_norm
        ).item()

        optimizer.step()

        total_loss  += loss.item()
        total_gnorm += grad_norm
        n_batches   += 1

    if n_batches == 0:
        raise RuntimeError("DataLoader yielded no batches — check dataset size.")

    return TrainResult(
        loss      = total_loss  / n_batches,
        grad_norm = total_gnorm / n_batches,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation loop
# ─────────────────────────────────────────────────────────────────────────────

def evaluate(
    model:      nn.Module,
    dataloader: DataLoader,
    criterion:  nn.Module,
    device:     torch.device,
) -> EvalResult:
    """
    Run one full pass over the validation/test DataLoader with no gradient
    computation.  Computes MSE loss and Spearman IC.

    Parameters
    ──────────
    model      : nn.Module (eval mode is set internally)
    dataloader : yields (X, y) batches
    criterion  : loss function (same as used in training)
    device     : torch.device

    Returns
    ───────
    EvalResult with:
      loss        — mean MSE across all batches
      ic          — Spearman rank correlation between all predictions and targets
      icir        — IC / std(batch-level ICs); std across batches approximates
                    IC stability (a proper per-month ICIR is computed in
                    evaluation/ic_analysis.py after the full backtest)
      predictions — numpy array of all model outputs
      targets     — numpy array of all ground-truth targets
    """
    model.eval()

    total_loss   = 0.0
    n_batches    = 0
    all_preds:   list[np.ndarray] = []
    all_targets: list[np.ndarray] = []
    batch_ics:   list[float]      = []

    with torch.no_grad():
        for X, y in dataloader:
            X = X.to(device, non_blocking=True)
            y = y.to(device, non_blocking=True)

            pred = model(X)                    # (batch,)
            loss = criterion(pred, y)

            total_loss += loss.item()
            n_batches  += 1

            pred_np = pred.cpu().numpy()
            y_np    = y.cpu().numpy()

            all_preds.append(pred_np)
            all_targets.append(y_np)

            # Batch-level IC (approximate — proper per-month IC computed later)
            if len(pred_np) > 5:
                ic_val, _ = spearmanr(pred_np, y_np)
                if not np.isnan(ic_val):
                    batch_ics.append(ic_val)

    if n_batches == 0:
        raise RuntimeError("DataLoader yielded no batches — check dataset size.")

    predictions = np.concatenate(all_preds)
    targets_arr = np.concatenate(all_targets)

    # Global IC across the entire eval set
    ic_global, _ = spearmanr(predictions, targets_arr)
    ic_global = float(ic_global) if not np.isnan(ic_global) else 0.0

    # ICIR from batch-level ICs (rough stability estimate)
    icir = (
        float(np.mean(batch_ics) / (np.std(batch_ics) + 1e-8))
        if len(batch_ics) > 1
        else 0.0
    )

    return EvalResult(
        loss        = total_loss / n_batches,
        ic          = ic_global,
        icir        = icir,
        predictions = predictions,
        targets     = targets_arr,
    )


# ─────────────────────────────────────────────────────────────────────────────
# DataLoader factory
# ─────────────────────────────────────────────────────────────────────────────

def build_dataloaders(
    df:         pd.DataFrame,
    train_start: str,
    train_end:   str,
    val_start:   str,
    val_end:     str,
    batch_size:  int  = 64,
    sequence_length: int = 24,
    num_workers: int  = 0,
) -> tuple[DataLoader, DataLoader]:
    """
    Instantiate PanelDataset for train and val windows and wrap in
    DataLoaders.

    The full DataFrame is passed to both datasets — split boundaries are
    enforced by start_date / end_date on the target side only.
    See features/dataset.py for the full lookahead-bias guarantee.

    Parameters
    ──────────
    df             : full factors.parquet DataFrame
    train_start/end: target date boundaries for the training set
    val_start/end  : target date boundaries for the validation set
    batch_size     : mini-batch size (default 64)
    sequence_length: lookback window (must match model input, default 24)
    num_workers    : DataLoader workers (0 = main process, safe on Windows)

    Returns
    ───────
    (train_loader, val_loader)
    """
    # Import here to avoid circular imports when train.py is imported
    # as a library module from walk_forward.py
    from features.dataset import PanelDataset

    train_ds = PanelDataset(
        df, sequence_length=sequence_length,
        start_date=train_start, end_date=train_end,
    )
    val_ds = PanelDataset(
        df, sequence_length=sequence_length,
        start_date=val_start, end_date=val_end,
    )

    train_loader = DataLoader(
        train_ds,
        batch_size  = batch_size,
        shuffle     = True,          # shuffle within each epoch (safe: no time leakage
                                     # because split boundary is on targets, not features)
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size  = batch_size * 2,  # no gradient storage → larger batches OK
        shuffle     = False,
        num_workers = num_workers,
        pin_memory  = True,
        drop_last   = False,
    )

    log.info(
        "DataLoaders ready — train: %s samples (%s batches)  |  "
        "val: %s samples (%s batches)",
        f"{len(train_ds):,}", f"{len(train_loader):,}",
        f"{len(val_ds):,}",   f"{len(val_loader):,}",
    )
    return train_loader, val_loader


# ─────────────────────────────────────────────────────────────────────────────
# Full training run orchestrator
# ─────────────────────────────────────────────────────────────────────────────

def run_training(
    model:        nn.Module,
    train_loader: DataLoader,
    val_loader:   DataLoader,
    n_epochs:     int   = 50,
    lr:           float = 1e-3,
    weight_decay: float = 1e-4,
    max_grad_norm: float = 1.0,
    patience:     int   = 10,
    device:       torch.device | None = None,
    verbose:      bool  = True,
) -> tuple[nn.Module, TrainingHistory]:
    """
    Train a model for up to n_epochs with early stopping on val loss.

    Parameters
    ──────────
    model        : nn.Module (moved to device internally)
    train_loader : training DataLoader
    val_loader   : validation DataLoader
    n_epochs     : maximum number of training epochs (default 50)
    lr           : AdamW learning rate (default 1e-3)
    weight_decay : L2 regularisation (default 1e-4)
    max_grad_norm: gradient clipping threshold (default 1.0)
    patience     : early-stopping patience in epochs (default 10)
    device       : if None, auto-selects CUDA → MPS → CPU
    verbose      : print per-epoch summary line (default True)

    Returns
    ───────
    (best_model, history)
      best_model : model weights restored to best validation loss epoch
      history    : TrainingHistory with per-epoch metrics
    """
    if device is None:
        device = _auto_device()

    model = model.to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    # Cosine annealing — reduces LR smoothly from lr to lr/100 over n_epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr / 100
    )

    history    = TrainingHistory()
    best_val   = float("inf")
    best_state = None
    no_improve = 0

    if verbose:
        log.info(
            "Starting training on %s | model: %s | epochs: %d | patience: %d",
            device, model.__class__.__name__, n_epochs, patience,
        )
        _print_header()

    for epoch in range(1, n_epochs + 1):
        t0 = time.perf_counter()

        # ── Train ────────────────────────────────────────────────────────
        train_res = train_one_epoch(
            model, train_loader, optimizer, criterion, device, max_grad_norm
        )

        # ── Validate ─────────────────────────────────────────────────────
        val_res = evaluate(model, val_loader, criterion, device)

        scheduler.step()
        elapsed = time.perf_counter() - t0

        # ── Record ───────────────────────────────────────────────────────
        history.train_loss.append(train_res.loss)
        history.val_loss.append(val_res.loss)
        history.val_ic.append(val_res.ic)
        history.val_icir.append(val_res.icir)
        history.grad_norms.append(train_res.grad_norm)
        history.epoch_secs.append(elapsed)

        # ── Early stopping ───────────────────────────────────────────────
        if val_res.loss < best_val:
            best_val   = val_res.loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            improved   = "✓"
        else:
            no_improve += 1
            improved   = ""

        if verbose:
            _print_epoch_row(epoch, train_res, val_res, elapsed, improved)

        if no_improve >= patience:
            if verbose:
                log.info(
                    "Early stopping at epoch %d (no val improvement for %d epochs).",
                    epoch, patience,
                )
            break

    # Restore best weights
    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    if verbose:
        best_ep = history.best_val_loss_epoch() + 1
        log.info(
            "Training complete. Best val loss at epoch %d "
            "(val_loss=%.6f, val_IC=%.4f)",
            best_ep,
            history.val_loss[best_ep - 1],
            history.val_ic[best_ep - 1],
        )

    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _auto_device() -> torch.device:
    """Select the best available compute device."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _print_header() -> None:
    log.info(
        "%-6s  %-10s  %-10s  %-8s  %-8s  %-8s  %s",
        "Epoch", "TrainLoss", "ValLoss", "ValIC", "ValICIR",
        "GradNorm", "Secs",
    )
    log.info("─" * 68)


def _print_epoch_row(
    epoch:     int,
    train_res: TrainResult,
    val_res:   EvalResult,
    elapsed:   float,
    improved:  str,
) -> None:
    log.info(
        "%-6d  %-10.6f  %-10.6f  %-8.4f  %-8.4f  %-8.4f  %.1fs  %s",
        epoch,
        train_res.loss,
        val_res.loss,
        val_res.ic,
        val_res.icir,
        train_res.grad_norm,
        elapsed,
        improved,
    )


# ─────────────────────────────────────────────────────────────────────────────
# Cross-sectional (date-grouped) training — required for turnover loss
# ─────────────────────────────────────────────────────────────────────────────

def build_cs_batches(dataset) -> list[dict]:
    """
    Group all valid training samples by date and return them as a list of
    cross-sectional batches in chronological order.

    The standard DataLoader shuffles individual (stock, month) samples, which
    destroys temporal order and makes it impossible to compare consecutive
    months' predictions inside the loss function.  Date-grouped batching
    solves this: one 'batch' = all valid stocks for a single month-end date.

    Parameters
    ──────────
    dataset : PanelDataset instance

    Returns
    ───────
    list of dicts, each containing:
      "X"          : (n_stocks, 24, n_features) float32 tensor
      "y"          : (n_stocks,) float32 tensor
      "ticker_ids" : list[int]  — ticker_pos indices (for prev_preds lookup)
      "date"       : pd.Timestamp  — the month-end date of this cross-section
    """
    from collections import defaultdict

    # Group valid sample indices by date position
    date_to_sample_idx: dict[int, list[int]] = defaultdict(list)
    for i, samp in enumerate(dataset._valid):
        date_to_sample_idx[samp.date_pos].append(i)

    batches = []
    for date_pos in sorted(date_to_sample_idx.keys()):
        sample_indices = date_to_sample_idx[date_pos]
        ticker_positions = [dataset._valid[i].ticker_pos for i in sample_indices]

        # Vectorised slice: much faster than calling __getitem__ n times.
        # _feat shape: (n_dates, n_tickers, n_features)
        # We want rows (date_pos-23 : date_pos+1), selected tickers.
        feat_slice = dataset._feat[
            date_pos - (dataset.sequence_length - 1) : date_pos + 1,
            :,
            :
        ]  # (seq_len, n_tickers, n_feat)

        # Index by valid ticker positions → (seq_len, n_stocks, n_feat)
        X_np = feat_slice[:, ticker_positions, :]

        # Permute to (n_stocks, seq_len, n_feat) and convert to tensor
        X = torch.tensor(X_np, dtype=torch.float32).permute(1, 0, 2)

        y = torch.tensor(
            [dataset._target[date_pos, t] for t in ticker_positions],
            dtype=torch.float32,
        )

        batches.append({
            "X":          X,
            "y":          y,
            "ticker_ids": ticker_positions,
            "date":       dataset.all_dates[date_pos],
        })

    return batches


def train_one_epoch_cs(
    model:         nn.Module,
    cs_batches:    list[dict],
    loss_fn,
    optimizer:     torch.optim.Optimizer,
    device:        torch.device,
    max_grad_norm: float = 1.0,
) -> TrainResult:
    """
    One training epoch using cross-sectional (date-grouped) batches.

    Processes dates in chronological order and maintains a rolling
    'prev_preds' dict that maps ticker_pos → last month's prediction
    tensor (detached).  This enables the turnover penalty in the loss.

    Parameters
    ──────────
    model         : nn.Module
    cs_batches    : output of build_cs_batches() — chronologically ordered
    loss_fn       : HybridRankingLoss instance
    optimizer     : e.g. AdamW
    device        : torch.device
    max_grad_norm : gradient clipping threshold

    Returns
    ───────
    TrainResult(loss=mean_date_loss, grad_norm=mean_grad_norm)
    """
    model.train()

    # prev_preds: ticker_pos → scalar float (previous month's raw prediction)
    prev_preds: dict[int, float] = {}

    total_loss  = 0.0
    total_gnorm = 0.0

    for batch in cs_batches:
        X          = batch["X"].to(device, non_blocking=True)   # (n, 24, 6)
        y          = batch["y"].to(device, non_blocking=True)   # (n,)
        ticker_ids = batch["ticker_ids"]                        # list[int]

        # ── Build aligned prev_pred tensor ────────────────────────────────
        prev_vals = [prev_preds.get(t) for t in ticker_ids]
        has_prev  = [v is not None for v in prev_vals]

        if sum(has_prev) >= loss_fn.min_common:
            # Select only stocks that have a previous-month prediction
            mask         = torch.tensor(has_prev, dtype=torch.bool)
            pred_prev_t  = torch.tensor(
                [v for v in prev_vals if v is not None],
                dtype=torch.float32,
                device=device,
            )  # (n_common,)
        else:
            mask        = None
            pred_prev_t = None

        optimizer.zero_grad(set_to_none=True)

        pred = model(X)   # (n,)

        if mask is not None:
            # Ranking loss on full cross-section; turnover penalty on common subset
            rank_loss = loss_fn.ranking_loss(pred, y)
            to_pen    = loss_fn.turnover_penalty(pred[mask], pred_prev_t)
            loss      = (1.0 - loss_fn.alpha) * rank_loss + loss_fn.alpha * to_pen
        else:
            loss, _   = loss_fn(pred, y, pred_prev=None)

        loss.backward()

        grad_norm = nn.utils.clip_grad_norm_(
            model.parameters(), max_norm=max_grad_norm
        ).item()

        optimizer.step()

        total_loss  += loss.item()
        total_gnorm += grad_norm

        # Update prev_preds with current predictions (detached, CPU float)
        pred_cpu = pred.detach().cpu()
        for j, t in enumerate(ticker_ids):
            prev_preds[t] = float(pred_cpu[j])

    n = len(cs_batches)
    return TrainResult(
        loss      = total_loss  / n,
        grad_norm = total_gnorm / n,
    )


def run_training_hybrid(
    model:          nn.Module,
    df:             "pd.DataFrame",
    train_start:    str,
    train_end:      str,
    val_start:      str,
    val_end:        str,
    sequence_length: int   = 24,
    n_epochs:       int    = 50,
    lr:             float  = 1e-3,
    weight_decay:   float  = 1e-4,
    max_grad_norm:  float  = 1.0,
    patience:       int    = 10,
    batch_size:     int    = 64,
    turnover_alpha: float  = 0.3,
    device:         torch.device | None = None,
    verbose:        bool   = True,
) -> tuple[nn.Module, TrainingHistory]:
    """
    Training loop using the hybrid ranking + turnover-penalty loss.

    Training  : cross-sectional date-grouped batches in chronological order.
    Validation: standard DataLoader with MSE criterion (for early-stopping).

    The turnover penalty is applied only during training — it teaches the
    model to produce stable rank predictions from month to month.  Validation
    uses MSE so that early-stopping is comparable to the baseline models.

    Parameters
    ──────────
    model           : nn.Module (moved to device internally)
    df              : full factors.parquet DataFrame
    train_start/end : target date boundaries for training
    val_start/end   : target date boundaries for validation
    sequence_length : lookback window (default 24)
    n_epochs        : max training epochs (default 50)
    lr              : AdamW learning rate (default 1e-3)
    weight_decay    : L2 regularisation (default 1e-4)
    max_grad_norm   : gradient clipping (default 1.0)
    patience        : early-stopping patience (default 10)
    batch_size      : val DataLoader batch size (train uses full cross-sections)
    turnover_alpha  : weight on turnover penalty in [0, 1] (default 0.3)
    device          : if None, auto-selected
    verbose         : log per-epoch summary lines

    Returns
    ───────
    (best_model, history)
    """
    from features.dataset import PanelDataset
    from training.loss    import HybridRankingLoss

    if device is None:
        device = _auto_device()

    model = model.to(device)

    # ── Build training cross-sectional batches (chronological) ───────────────
    train_ds = PanelDataset(
        df, sequence_length=sequence_length,
        start_date=train_start, end_date=train_end,
    )
    cs_batches = build_cs_batches(train_ds)
    log.info(
        "  CS batches (train): %d dates  |  avg %.0f stocks/date",
        len(cs_batches),
        np.mean([len(b["ticker_ids"]) for b in cs_batches]),
    )

    # ── Build validation DataLoader (standard, MSE-based early stopping) ──────
    _, val_loader = build_dataloaders(
        df,
        train_start=train_start, train_end=train_end,
        val_start=val_start,     val_end=val_end,
        batch_size=batch_size,   sequence_length=sequence_length,
    )

    # ── Optimiser, scheduler, loss ────────────────────────────────────────────
    loss_fn   = HybridRankingLoss(alpha=turnover_alpha)
    mse_crit  = nn.MSELoss()                    # used only for val evaluation
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=lr, weight_decay=weight_decay
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=n_epochs, eta_min=lr / 100
    )

    history    = TrainingHistory()
    best_val   = float("inf")
    best_state = None
    no_improve = 0

    if verbose:
        log.info(
            "Hybrid training on %s | model: %s | α=%.2f | epochs: %d | patience: %d",
            device, model.__class__.__name__, turnover_alpha, n_epochs, patience,
        )
        _print_header()

    for epoch in range(1, n_epochs + 1):
        t0 = time.perf_counter()

        train_res = train_one_epoch_cs(
            model, cs_batches, loss_fn, optimizer, device, max_grad_norm
        )
        val_res   = evaluate(model, val_loader, mse_crit, device)
        scheduler.step()

        elapsed = time.perf_counter() - t0

        history.train_loss.append(train_res.loss)
        history.val_loss.append(val_res.loss)
        history.val_ic.append(val_res.ic)
        history.val_icir.append(val_res.icir)
        history.grad_norms.append(train_res.grad_norm)
        history.epoch_secs.append(elapsed)

        if val_res.loss < best_val:
            best_val   = val_res.loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
            no_improve = 0
            improved   = "✓"
        else:
            no_improve += 1
            improved   = ""

        if verbose:
            _print_epoch_row(epoch, train_res, val_res, elapsed, improved)

        if no_improve >= patience:
            if verbose:
                log.info(
                    "Early stopping at epoch %d (no val improvement for %d epochs).",
                    epoch, patience,
                )
            break

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    if verbose:
        best_ep = history.best_val_loss_epoch() + 1
        log.info(
            "Hybrid training complete. Best epoch %d  (val_loss=%.6f  val_IC=%.4f)",
            best_ep,
            history.val_loss[best_ep - 1],
            history.val_ic[best_ep - 1],
        )

    return model, history


# ─────────────────────────────────────────────────────────────────────────────
# Smoke-test entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    FACTORS_FILE = Path(__file__).resolve().parent.parent / "features" / "factors.parquet"

    if not FACTORS_FILE.exists():
        log.error("factors.parquet not found.  Run features/compute_factors.py first.")
        sys.exit(1)

    log.info("Loading factors …")
    df = pd.read_parquet(FACTORS_FILE)

    # ── Build loaders ─────────────────────────────────────────────────────
    train_loader, val_loader = build_dataloaders(
        df,
        train_start = "2008-01-31",
        train_end   = "2015-12-31",
        val_start   = "2016-01-31",
        val_end     = "2018-12-31",
        batch_size  = 64,
    )

    device = _auto_device()
    log.info("Device: %s", device)

    # ── Test LinearBaseline ───────────────────────────────────────────────
    # (sys.path already set at module top — no insert needed here)
    from models.linear_baseline import LinearBaseline
    from models.lstm_baseline   import LSTMBaseline

    for ModelCls, kwargs, label in [
        (LinearBaseline, {"sequence_length": 24, "n_features": 6}, "LinearBaseline"),
        (LSTMBaseline,   {"n_features": 6, "hidden_size": 32},     "LSTMBaseline"),
    ]:
        log.info("=" * 60)
        log.info("Smoke-test: %s", label)
        log.info("=" * 60)

        model, history = run_training(
            model        = ModelCls(**kwargs),
            train_loader = train_loader,
            val_loader   = val_loader,
            n_epochs     = 5,       # short smoke-test
            lr           = 1e-3,
            patience     = 5,
            device       = device,
        )

        log.info(
            "%s | final val_loss=%.6f | final val_IC=%.4f",
            label,
            history.val_loss[-1],
            history.val_ic[-1],
        )

    log.info("✅  training/train.py smoke-test passed.")
