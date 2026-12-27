"""
market_cap.py
─────────────
Split-consistent historical market cap.

The problem this solves
───────────────────────
Yahoo prices are restated for every split that has happened up to the day
they are downloaded.  Yahoo share counts are not: each one is the count as
reported at the time.  Multiplying the two understates the market cap of any
company that split later, by the full split ratio.  Nvidia came out at
$1.4bn for December 2016 (it was about $57bn), and Netflix, Booking and
O'Reilly are wrong for the whole sample because they split after it ended.

Companies split after their price has risen, so the error is not noise.  It
tells a model which stocks are going to do well.

Dividend adjustment has the same effect on a smaller scale: a dividend-
adjusted price is lowered by dividends that had not been paid yet.  Market
cap therefore uses the split-adjusted close, never adj_close.

    market_cap[t] = close[t] × shares_in_todays_units[t]
"""

from __future__ import annotations

from fractions import Fraction

import numpy as np
import pandas as pd

# Yahoo's share counts can switch to the new basis months before or after the
# split date.  Within this window we look at the counts themselves to find
# the switch; outside it we trust the split date.
MAX_MISDATING = pd.Timedelta(days=400)
_REFERENCE_OBS = 5

# Tickers that belonged to a different company before this date.  Yahoo's
# prices follow the current company, but its older share counts are those of
# the previous owner of the ticker, so they are dropped.
TICKER_TAKEN_OVER = {
    "COHR": "2023-07-15",   # old Coherent       → II-VI
    "COR":  "2023-09-01",   # CoreSite Realty    → AmerisourceBergen
    "CTRA": "2021-10-05",   # another issuer     → Cabot Oil & Gas
    "DOC":  "2024-03-20",   # Physicians Realty  → Healthpeak
    "GEN":  "2022-11-09",   # Genesis Healthcare → NortonLifeLock
}


def drop_previous_owner(shares: pd.Series) -> pd.Series:
    """Remove counts from before the ticker moved to its current company."""
    return shares.loc[TICKER_TAKEN_OVER.get(shares.name, "1900-01-01"):]


def is_share_split(ratio: float) -> bool:
    """
    True for real splits (4:1, 3:2, 1:8), False for spin-offs.

    Yahoo records a spin-off as a "split" with a ratio like 1.281, because
    the price is restated.  The share count does not change in that case.
    """
    f = Fraction(max(ratio, 1 / ratio)).limit_denominator(4)
    return abs(float(f) / max(ratio, 1 / ratio) - 1) < 1e-4


def shares_in_current_units(shares: pd.Series, splits: pd.Series) -> pd.Series:
    """
    Restate reported share counts in today's units, using share splits only.

    Parameters
    ──────────
    shares : reported share counts, indexed by date
    splits : split ratios (new shares per old share), indexed by date.
             Must include every split up to the day prices were downloaded.
    """
    shares = shares[~shares.index.duplicated(keep="last")].sort_index()
    log_shares = np.log(shares.to_numpy(dtype=float))

    # Latest split first, so that observations after split k are already in
    # current units when split k is handled.
    for date, ratio in splits.sort_index(ascending=False).items():
        if is_share_split(ratio):
            log_shares = _restate_for_split(shares.index, log_shares, date, np.log(ratio))

    return pd.Series(np.exp(log_shares), index=shares.index)


def _restate_for_split(
    dates: pd.DatetimeIndex, log_shares: np.ndarray, split_date: pd.Timestamp, log_ratio: float
) -> np.ndarray:
    """Apply one split to the counts still quoted in pre-split units."""
    if not (dates >= split_date).any():
        return log_shares + log_ratio

    out = np.where(dates < split_date - MAX_MISDATING, log_shares + log_ratio, log_shares)
    near = (dates >= split_date - MAX_MISDATING) & (dates <= split_date + MAX_MISDATING)

    # Walk back in time.  Each count is either already restated, not restated,
    # or (Tesla, autumn 2020) restated twice: keep whichever reading agrees
    # with the counts that follow it.
    for i in np.flatnonzero(near)[::-1]:
        later = out[i + 1 : i + 1 + _REFERENCE_OBS]
        if len(later):
            readings = log_shares[i] + np.array([0, log_ratio, -log_ratio])
            out[i] = readings[np.argmin(abs(readings - np.median(later)))]
    return out


def undo_spin_offs(close: pd.Series, splits: pd.Series) -> pd.Series:
    """Yahoo lowers prices before a spin-off; market cap needs the real price."""
    for date, ratio in splits.items():
        if not is_share_split(ratio):
            close = close.where(close.index >= date, close * ratio)
    return close


def compute_market_cap(
    close:  pd.Series,
    shares: pd.Series,
    splits: pd.Series,
) -> pd.Series:
    """
    Market cap on each date in `close` (split-adjusted, NOT dividend-adjusted).

    Counts are carried forward.  Dates before the first count (Yahoo's
    history starts in late 2015) use that first count, so buybacks and
    issuance before then are not reflected.
    """
    restated = shares_in_current_units(drop_previous_owner(shares), splits)
    aligned  = (
        restated
        .reindex(restated.index.union(close.index))
        .ffill()
        .bfill()
        .reindex(close.index)
    )
    return undo_spin_offs(close, splits) * aligned
