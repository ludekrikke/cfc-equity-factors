"""
dataset.py
──────────
PanelDataset: a PyTorch Dataset that wraps the (Date, Ticker) panel of
z-scored factor signals and produces (X, y) pairs for model training.

═══════════════════════════════════════════════════════════════════════
  WHY THIS DESIGN PREVENTS DATA LEAKAGE
═══════════════════════════════════════════════════════════════════════

The most common mistake when building sequence datasets from financial
panels is to split the DataFrame first and then build sequences from
each split.  That approach fails for two reasons:

  1.  FEATURE TRUNCATION — the validation Dataset can't reach back 24
      months into the past for its earliest target dates, because those
      months live in the train split.  The standard "fix" is to include
      a warm-up window in the val split, but then the exact boundary is
      always under-specified.

  2.  TARGET LEAKAGE — if rows at time T contain the return *from T to
      T+1* (as ours do), and you're not careful about which rows each
      split is allowed to predict, a single off-by-one error will let
      the model optimise on future targets.

The solution used here:
  ┌────────────────────────────────────────────────────────────────┐
  │  Every Dataset instance receives the FULL DataFrame.           │
  │  start_date / end_date control only which TARGET dates         │
  │  (= prediction months T) that instance is allowed to return.  │
  │  Features are always allowed to look back as far as needed.    │
  └────────────────────────────────────────────────────────────────┘

This means:
  • A val Dataset with start_date='2016-01-31' can safely use features
    from Dec 2013 – Dec 2015 for its earliest sequences.
  • The train Dataset with end_date='2015-12-31' never sees targets
    from 2016 onward — there are simply no (T, ticker) pairs beyond
    that date in its valid-index.

═══════════════════════════════════════════════════════════════════════
  DATA FLOW FOR A SINGLE SAMPLE AT (T, ticker_i)
═══════════════════════════════════════════════════════════════════════

  factors.parquet row at (T, ticker_i)
    ├─ features used: z-scored factors at T-23, T-22, …, T   → X  shape (24, 6)
    └─ target used  : factors.parquet['target'] at (T, ticker_i)

  'target' column was computed in compute_factors.py as:
      fwd_return_raw = adj_close.pct_change(1).shift(-1)   # return T→T+1
      target         = cross_sectional_zscore(fwd_return_raw)

  So target[T] IS the forward return for month T+1.
  Features end at T.  Target is T+1.  No overlap.  QED.

═══════════════════════════════════════════════════════════════════════
  TENSOR SHAPES
═══════════════════════════════════════════════════════════════════════

  X  : torch.float32  (sequence_length=24, n_features=6)
  y  : torch.float32  scalar  (the cross-sectionally z-scored fwd return)

  DataLoader will batch these to (batch_size, 24, 6) and (batch_size,).

Usage
─────
    from features.dataset import PanelDataset
    import pandas as pd

    df = pd.read_parquet("features/factors.parquet")

    train_ds = PanelDataset(df, start_date="2006-01-31", end_date="2015-12-31")
    val_ds   = PanelDataset(df, start_date="2016-01-31", end_date="2018-12-31")
    test_ds  = PanelDataset(df, start_date="2019-01-31", end_date="2024-11-30")
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

log = logging.getLogger(__name__)

# ── Feature and target column names ──────────────────────────────────────────
FEATURE_COLS: list[str] = [
    "mom_12_1_z",
    "reversal_z",
    "btm_z",
    "quality_z",
    "low_vol_z",
    "size_z",
]
TARGET_COL: str = "target"

# ── Type alias for one valid sample index ────────────────────────────────────
class _SampleIndex(NamedTuple):
    date_pos:   int   # integer position in the global date array
    ticker_pos: int   # integer position in the global ticker array


# ─────────────────────────────────────────────────────────────────────────────
class PanelDataset(Dataset):
    """
    PyTorch Dataset over a (Date, Ticker) factor panel.

    Parameters
    ──────────
    df              : Full factors.parquet DataFrame, MultiIndex (Date, Ticker).
                      Must contain FEATURE_COLS and TARGET_COL columns.
    sequence_length : Number of consecutive monthly observations that form
                      one input sequence.  Default = 24.
    start_date      : Earliest date *T* that may appear as a prediction target.
                      Features for this T will span [T-23, T] (or shorter
                      lookback length, but samples are dropped if history is
                      incomplete — see below).
    end_date        : Latest date *T* that may appear as a prediction target.

    Lookahead-bias guarantee
    ────────────────────────
    At sample index (T, i):
      X[:, :]  = z-scored factors for ticker i at months T-23, …, T
      y        = target[T, i]  = cross-sectionally z-scored return T → T+1

    Features are strictly ≤ T.  The target is strictly > T.
    The split boundary is enforced exclusively via start_date / end_date on
    the TARGET side; features may freely reach before start_date.
    """

    # Public metadata
    feature_cols:    list[str] = FEATURE_COLS
    n_features:      int       = len(FEATURE_COLS)

    def __init__(
        self,
        df: pd.DataFrame,
        sequence_length: int = 24,
        start_date: str | pd.Timestamp | None = None,
        end_date:   str | pd.Timestamp | None = None,
    ) -> None:
        super().__init__()
        self.sequence_length = sequence_length

        # ── Validate inputs ───────────────────────────────────────────────
        _validate_columns(df)

        # ── 1. Build global sorted arrays of dates and tickers ────────────
        #    These are fixed across all Dataset instances so that integer
        #    positions are globally consistent.
        self.all_dates: list[pd.Timestamp] = sorted(
            df.index.get_level_values("Date").unique()
        )
        self.all_tickers: list[str] = sorted(
            df.index.get_level_values("Ticker").unique()
        )

        n_dates   = len(self.all_dates)
        n_tickers = len(self.all_tickers)

        date_to_pos   = {d: i for i, d in enumerate(self.all_dates)}
        ticker_to_pos = {t: i for i, t in enumerate(self.all_tickers)}

        # ── 2. Pivot panel → 3-D numpy arrays ────────────────────────────
        #
        #   _feat   : float32 (n_dates, n_tickers, n_features)
        #   _target : float32 (n_dates, n_tickers)
        #
        #   Using unstack() for each column and stacking along axis-2 is
        #   O(n_dates × n_tickers) but runs once at init and is fast in
        #   numpy.  Memory ≈ 240 × 500 × 6 × 4 bytes ≈ 2.9 MB.
        #
        log.debug("Pivoting panel to 3-D numpy arrays …")

        feat_wide_list: list[np.ndarray] = []
        for col in FEATURE_COLS:
            wide = (
                df[col]
                .unstack(level="Ticker")                     # (Date × Ticker)
                .reindex(index=self.all_dates,
                         columns=self.all_tickers)           # enforce global order
                .values                                      # (n_dates, n_tickers)
                .astype(np.float32)
            )
            feat_wide_list.append(wide)

        # Shape: (n_dates, n_tickers, n_features)
        self._feat: np.ndarray = np.stack(feat_wide_list, axis=2)

        self._target: np.ndarray = (
            df[TARGET_COL]
            .unstack(level="Ticker")
            .reindex(index=self.all_dates,
                     columns=self.all_tickers)
            .values
            .astype(np.float32)
        )  # (n_dates, n_tickers)

        # ── 3. Resolve target date window ─────────────────────────────────
        start_ts = pd.Timestamp(start_date) if start_date is not None else self.all_dates[0]
        end_ts   = pd.Timestamp(end_date)   if end_date   is not None else self.all_dates[-1]

        # ── 4. Pre-compute valid (date_pos, ticker_pos) pairs ─────────────
        #
        #  A pair (T, i) is valid iff:
        #    (a) T ∈ [start_ts, end_ts]                       ← target boundary
        #    (b) date_pos(T) >= sequence_length - 1           ← enough history
        #    (c) _feat[T-L+1 : T+1, i, :] has no NaN         ← clean features
        #    (d) _target[T, i] is not NaN                     ← valid label
        #
        #  Condition (b) is cheap integer arithmetic.
        #  Condition (c) uses a single np.isnan call on a (L, 6) slice.
        #  The full scan is O(n_target_dates × n_tickers × L × F) but runs
        #  once at init.  For L=24, F=6, 180 dates, 500 tickers:
        #    180 × 500 × 24 × 6 = 12.96 M float ops — sub-second.
        #
        valid: list[_SampleIndex] = []

        for date_pos, date in enumerate(self.all_dates):
            # Condition (a): date must be within the target window
            if date < start_ts or date > end_ts:
                continue

            # Condition (b): enough past history exists
            seq_start = date_pos - sequence_length + 1
            if seq_start < 0:
                continue

            # Slice the feature block for ALL tickers at once — vectorised
            # Shape: (sequence_length, n_tickers, n_features)
            feat_block = self._feat[seq_start : date_pos + 1, :, :]

            for ticker_pos in range(n_tickers):
                # Condition (c): no NaN in this ticker's feature sequence
                seq = feat_block[:, ticker_pos, :]   # (L, n_features)
                if np.isnan(seq).any():
                    continue

                # Condition (d): target is not NaN
                if np.isnan(self._target[date_pos, ticker_pos]):
                    continue

                valid.append(_SampleIndex(date_pos, ticker_pos))

        self._valid: list[_SampleIndex] = valid

        log.info(
            "PanelDataset | target window: %s → %s | "
            "seq_len: %d | valid samples: %s",
            start_ts.date(), end_ts.date(),
            sequence_length, f"{len(valid):,}",
        )

    # ── Dataset protocol ─────────────────────────────────────────────────────

    def __len__(self) -> int:
        return len(self._valid)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Returns
        ───────
        X : float32 tensor  (sequence_length, n_features)
            Z-scored factor values for the 24 months ending at T (inclusive).
            Dimension 1 order: mom_12_1_z, reversal_z, btm_z,
                                quality_z,  low_vol_z,  size_z
        y : float32 scalar tensor
            Cross-sectionally z-scored forward return for month T+1.
        """
        date_pos, ticker_pos = self._valid[idx]

        seq_start = date_pos - self.sequence_length + 1
        X = self._feat[seq_start : date_pos + 1, ticker_pos, :]   # (L, F)
        y = self._target[date_pos, ticker_pos]                     # scalar

        return (
            torch.from_numpy(X.copy()),              # (sequence_length, n_features)
            torch.tensor(y, dtype=torch.float32),    # scalar
        )

    # ── Convenience helpers ───────────────────────────────────────────────────

    def get_dates_for_sample(self, idx: int) -> dict[str, list[pd.Timestamp]]:
        """
        Return a human-readable dict showing exactly which dates contribute
        to sample *idx*.  Use this to audit the boundary between splits.

        Returns
        ───────
        {
          'feature_dates': [T-23, T-22, …, T],   # 24 month-end dates
          'target_date':   T,                      # prediction date
          'target_label':  'return from T → T+1', # descriptive string
          'ticker':        str,
        }
        """
        date_pos, ticker_pos = self._valid[idx]
        seq_start = date_pos - self.sequence_length + 1

        feature_dates = self.all_dates[seq_start : date_pos + 1]
        target_date   = self.all_dates[date_pos]
        ticker        = self.all_tickers[ticker_pos]

        # The month AFTER target_date is where the return is realised
        # (T+1 in the calendar — the target value is already stored at T)
        date_idx_plus1 = date_pos + 1
        realised_date = (
            self.all_dates[date_idx_plus1]
            if date_idx_plus1 < len(self.all_dates)
            else "end-of-data"
        )

        return {
            "feature_dates" : feature_dates,
            "target_date"   : target_date,
            "target_label"  : f"return from {target_date.date()} → {realised_date}",
            "ticker"        : ticker,
        }

    @property
    def n_valid_target_months(self) -> int:
        """Number of distinct target months (T) in this split."""
        return len({d for d, _ in self._valid})

    @property
    def n_valid_tickers(self) -> int:
        """Number of distinct tickers in this split."""
        return len({t for _, t in self._valid})


# ─────────────────────────────────────────────────────────────────────────────
# Internal helpers
# ─────────────────────────────────────────────────────────────────────────────

def _validate_columns(df: pd.DataFrame) -> None:
    missing = [c for c in FEATURE_COLS + [TARGET_COL] if c not in df.columns]
    if missing:
        raise ValueError(
            f"factors DataFrame is missing required columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )
    if not isinstance(df.index, pd.MultiIndex):
        raise ValueError(
            "factors DataFrame must have a MultiIndex (Date, Ticker). "
            f"Got: {type(df.index)}"
        )


# ─────────────────────────────────────────────────────────────────────────────
# Proof-of-correctness entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from pathlib import Path

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(message)s",
        datefmt="%H:%M:%S",
    )

    FACTORS_FILE = Path(__file__).resolve().parent / "factors.parquet"

    if not FACTORS_FILE.exists():
        log.error("factors.parquet not found at %s", FACTORS_FILE)
        log.error("Run:  python features/compute_factors.py  first.")
        sys.exit(1)

    # ── Load ─────────────────────────────────────────────────────────────
    log.info("Loading %s …", FACTORS_FILE)
    df = pd.read_parquet(FACTORS_FILE)
    log.info("  Full panel shape: %s", df.shape)

    # ── Build train / val splits ──────────────────────────────────────────
    # Training targets: Jan 2008 – Dec 2015
    #   (starts 2008 to allow 24-month lookback from Jan 2006 data)
    # Validation targets: Jan 2016 – Dec 2018
    # Note: both Datasets receive the FULL df — no pre-filtering.
    log.info("Building train dataset  (targets: 2008-01-31 → 2015-12-31) …")
    train_ds = PanelDataset(df, sequence_length=24,
                            start_date="2008-01-31", end_date="2015-12-31")

    log.info("Building val dataset    (targets: 2016-01-31 → 2018-12-31) …")
    val_ds = PanelDataset(df, sequence_length=24,
                          start_date="2016-01-31", end_date="2018-12-31")

    # ── Lengths ───────────────────────────────────────────────────────────
    sep = "═" * 60
    print(f"\n{sep}")
    print("  DATASET SIZES")
    print(sep)
    print(f"  Train samples : {len(train_ds):>10,}")
    print(f"  Val   samples : {len(val_ds):>10,}")
    print(f"  Train months  : {train_ds.n_valid_target_months:>10,}")
    print(f"  Val   months  : {val_ds.n_valid_target_months:>10,}")
    print(f"  Train tickers : {train_ds.n_valid_tickers:>10,}")
    print(f"  Val   tickers : {val_ds.n_valid_tickers:>10,}")

    # ── Tensor shapes ─────────────────────────────────────────────────────
    X_train, y_train = train_ds[0]
    X_val,   y_val   = val_ds[0]

    print(f"\n{sep}")
    print("  TENSOR SHAPES")
    print(sep)
    print(f"  train_ds[0] X : {tuple(X_train.shape)}   dtype={X_train.dtype}")
    print(f"  train_ds[0] y : {tuple(y_train.shape)}   dtype={y_train.dtype}   value={y_train.item():.4f}")
    print(f"  val_ds[0]   X : {tuple(X_val.shape)}     dtype={X_val.dtype}")
    print(f"  val_ds[0]   y : {tuple(y_val.shape)}     dtype={y_val.dtype}   value={y_val.item():.4f}")

    # ── Lookahead-bias proof ──────────────────────────────────────────────
    #
    #  For every split, we show:
    #    • The 24 calendar dates whose factors form the feature tensor X
    #    • The date T at which the prediction is made
    #    • The date T+1 at which the return is realised (= what y measures)
    #
    #  Proof criterion:
    #    max(feature_dates) == T  AND  T < realised_date
    #
    for label, ds in [("TRAIN", train_ds), ("VAL  ", val_ds)]:
        info      = ds.get_dates_for_sample(0)
        feat_d    = info["feature_dates"]
        tgt_d     = info["target_date"]
        tgt_label = info["target_label"]
        ticker    = info["ticker"]

        feat_max  = max(feat_d)
        feat_min  = min(feat_d)

        print(f"\n{sep}")
        print(f"  LOOKAHEAD-BIAS PROOF — {label} split  (sample index 0)")
        print(sep)
        print(f"  Ticker          : {ticker}")
        print(f"  Feature window  : {feat_min.date()}  →  {feat_max.date()}")
        print(f"  Feature months  : {len(feat_d)}")
        print(f"  Prediction at T : {tgt_d.date()}")
        print(f"  Target measures : {tgt_label}")
        print()

        # Assertions — will raise AssertionError if any leakage is found
        assert len(feat_d) == ds.sequence_length, (
            f"Expected {ds.sequence_length} feature dates, got {len(feat_d)}"
        )
        assert feat_max == tgt_d, (
            f"Feature max date {feat_max.date()} != prediction date "
            f"{tgt_d.date()} — features do not end at T!"
        )
        realised_str = info["target_label"].split("→")[1].strip()
        if realised_str != "end-of-data":
            assert feat_max < pd.Timestamp(realised_str), (
                "Target realisation date is not strictly after feature end date!"
            )

        print(f"  ✅ PASS  max(feature_dates) == T == {feat_max.date()}")
        print(f"  ✅ PASS  target realised at T+1 (strictly after features)")
        print(f"  ✅ PASS  sequence length == {ds.sequence_length}")

    # ── Boundary check: no target-date overlap between splits ─────────────
    train_target_dates = {
        ds.all_dates[d] for d, _ in train_ds._valid
    }
    val_target_dates = {
        ds.all_dates[d] for d, _ in val_ds._valid
    }
    overlap = train_target_dates & val_target_dates

    print(f"\n{sep}")
    print("  SPLIT BOUNDARY CHECK")
    print(sep)
    print(f"  Train target dates : {min(train_target_dates).date()}  →  {max(train_target_dates).date()}")
    print(f"  Val   target dates : {min(val_target_dates).date()}  →  {max(val_target_dates).date()}")
    print(f"  Overlapping dates  : {len(overlap)}")

    assert len(overlap) == 0, (
        f"DATA LEAKAGE: {len(overlap)} dates appear in both train and val "
        f"target sets!\n{sorted(overlap)}"
    )
    print(f"  ✅ PASS  Zero target-date overlap between train and val splits")
    print()

    # ── Feature-date cross-boundary check ─────────────────────────────────
    # Demonstrate that val features legitimately reach BEFORE val start_date
    # (this is not leakage — it is historical context, not future targets)
    val_info_0 = val_ds.get_dates_for_sample(0)
    val_start_ts = pd.Timestamp("2016-01-31")
    pre_boundary_feat = [
        d for d in val_info_0["feature_dates"] if d < val_start_ts
    ]
    print(f"{sep}")
    print("  CROSS-BOUNDARY FEATURE ACCESS (expected & safe)")
    print(sep)
    print(
        f"  Val sample 0 feature dates that precede val start_date "
        f"({val_start_ts.date()}):"
    )
    for d in pre_boundary_feat:
        print(f"    {d.date()}  ← historical context, NOT a future target")
    print(
        f"\n  ✅ SAFE  These {len(pre_boundary_feat)} dates are used only as "
        f"INPUT features, never as targets, in this Dataset instance."
    )
    print(sep + "\n")
