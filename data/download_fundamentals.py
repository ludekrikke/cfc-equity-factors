"""
download_fundamentals.py
────────────────────────
Downloads quarterly Book Equity, Gross Profit, and Total Assets for
S&P 500 constituents from 2005-01-01 to 2024-12-31 via the SimFin API.

Point-in-time rule
──────────────────
Each quarterly filing is tagged with its SimFin 'Publish Date' (the date
the data was actually made public). We then shift availability forward by
an additional EXTRA_LAG_DAYS (default 0, since Publish Date already
captures the delay) and forward-fill to produce a monthly panel where
each cell contains only data that was knowable at month-end.

Output
──────
data/fundamentals_raw.parquet  – multi-index (Date [month-end], Ticker)
                                  columns: book_equity, gross_profit, total_assets

SimFin Setup (one-time)
───────────────────────
1.  Register free at  https://simfin.com  (academic tier is free)
2.  Copy your API key from the dashboard
3.  Set the environment variable:
        set SIMFIN_API_KEY=<your_key>          # Windows CMD
        $env:SIMFIN_API_KEY="<your_key>"       # Windows PowerShell
        export SIMFIN_API_KEY=<your_key>       # Linux / macOS
    OR pass it via the --api-key CLI argument (see bottom of file).

Usage
─────
    python data/download_fundamentals.py

Runtime: ~5–10 min on first run (bulk download from SimFin). Subsequent
         runs are near-instant because SimFin caches data locally.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT           = Path(__file__).resolve().parent   # …/cfc-equity-factors/data/
SIMFIN_CACHE   = ROOT / "cache" / "simfin"
OUT_FILE       = ROOT / "fundamentals_raw.parquet"

SIMFIN_CACHE.mkdir(parents=True, exist_ok=True)

# ── Parameters ────────────────────────────────────────────────────────────────
START            = "2005-01-01"
END              = "2024-12-31"
MARKET           = "us"
VARIANT          = "quarterly"   # quarterly filings
EXTRA_LAG_DAYS   = 0             # Publish Date already captures real-world delay;
                                  # increase to e.g. 30 for extra conservatism

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 0.  SimFin import guard
# ─────────────────────────────────────────────────────────────────────────────

def _import_simfin():
    try:
        import simfin as sf
        return sf
    except ImportError:
        log.error(
            "simfin is not installed. Run:  pip install simfin>=1.0.5"
        )
        sys.exit(1)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  SimFin initialisation
# ─────────────────────────────────────────────────────────────────────────────

def setup_simfin(sf, api_key: str | None = None) -> None:
    """Configure the SimFin library with API key and local cache directory."""
    key = api_key or os.environ.get("SIMFIN_API_KEY", "")
    if not key:
        log.error(
            "No SimFin API key found.\n"
            "  Set the SIMFIN_API_KEY environment variable, or pass --api-key <key>.\n"
            "  Free registration: https://simfin.com"
        )
        sys.exit(1)

    sf.set_api_key(key)
    sf.set_data_dir(str(SIMFIN_CACHE))
    log.info("SimFin configured — cache: %s", SIMFIN_CACHE)


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Download raw datasets from SimFin
# ─────────────────────────────────────────────────────────────────────────────

# Canonical column names as returned by SimFin (US GAAP dataset)
# These may include thin variants; we try multiple aliases for robustness.
_BALANCE_COLS = {
    "book_equity": [
        "Total Equity",
        "Total Equity & Minority Interest",
        "Stockholders Equity",
        "Shareholders Equity",
    ],
    "total_assets": ["Total Assets"],
}

_INCOME_COLS = {
    "gross_profit": [
        "Gross Profit",
        "Gross Income",
    ],
}

# SimFin index columns that identify each filing
_IDX_COLS = ["Ticker", "Report Date", "Publish Date"]


def _resolve_column(df: pd.DataFrame, aliases: list[str], label: str) -> pd.Series:
    """Return the first matching column from *aliases*, or a NaN Series."""
    for alias in aliases:
        if alias in df.columns:
            return df[alias]
    available = [c for c in df.columns if any(k in c for k in ["Equity", "Assets", "Profit"])]
    log.warning(
        "  Could not find '%s' column. Tried: %s. Potentially useful columns: %s",
        label, aliases, available[:10],
    )
    return pd.Series(np.nan, index=df.index, name=label)


def download_balance_sheet(sf) -> pd.DataFrame:
    """
    Pull quarterly balance sheet data.
    Returns DataFrame with columns: Ticker, Report Date, Publish Date,
                                    book_equity, total_assets.
    """
    log.info("Downloading balance sheet (quarterly, %s) …", MARKET)
    df = sf.load_balance(variant=VARIANT, market=MARKET)

    # Flatten MultiIndex if present (simfin ≥ 1.x sometimes returns one)
    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    else:
        df = df.reset_index()

    out = pd.DataFrame()
    out["Ticker"]       = df["Ticker"].astype(str).str.strip()
    out["Report Date"]  = pd.to_datetime(df["Report Date"])
    out["Publish Date"] = pd.to_datetime(df["Publish Date"])
    out["book_equity"]  = _resolve_column(df, _BALANCE_COLS["book_equity"],  "book_equity")
    out["total_assets"] = _resolve_column(df, _BALANCE_COLS["total_assets"], "total_assets")

    log.info("  Balance sheet rows: %s", f"{len(out):,}")
    return out


def download_income_statement(sf) -> pd.DataFrame:
    """
    Pull quarterly income statement data.
    Returns DataFrame with columns: Ticker, Report Date, Publish Date,
                                    gross_profit.
    """
    log.info("Downloading income statement (quarterly, %s) …", MARKET)
    df = sf.load_income(variant=VARIANT, market=MARKET)

    if isinstance(df.index, pd.MultiIndex):
        df = df.reset_index()
    else:
        df = df.reset_index()

    out = pd.DataFrame()
    out["Ticker"]       = df["Ticker"].astype(str).str.strip()
    out["Report Date"]  = pd.to_datetime(df["Report Date"])
    out["Publish Date"] = pd.to_datetime(df["Publish Date"])
    out["gross_profit"] = _resolve_column(df, _INCOME_COLS["gross_profit"], "gross_profit")

    log.info("  Income statement rows: %s", f"{len(out):,}")
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Merge & apply point-in-time logic
# ─────────────────────────────────────────────────────────────────────────────

def merge_statements(balance: pd.DataFrame, income: pd.DataFrame) -> pd.DataFrame:
    """
    Inner-join balance sheet and income statement on (Ticker, Report Date).
    Where Publish Dates differ, take the later one (more conservative).
    """
    log.info("Merging balance sheet and income statement …")
    merged = balance.merge(
        income,
        on=["Ticker", "Report Date"],
        how="outer",
        suffixes=("_bal", "_inc"),
    )

    # Publish Date: take the max across the two statements (more conservative)
    pub_bal = merged.get("Publish Date_bal", pd.Series(pd.NaT, index=merged.index))
    pub_inc = merged.get("Publish Date_inc", pd.Series(pd.NaT, index=merged.index))

    merged["Publish Date"] = pub_bal.combine(pub_inc, max)
    merged = merged.drop(
        columns=[c for c in merged.columns if c.startswith("Publish Date_")]
    )
    log.info("  Merged rows: %s", f"{len(merged):,}")
    return merged


def apply_point_in_time(df: pd.DataFrame) -> pd.DataFrame:
    """
    Replace Report Date with the effective availability date:
        availability_date = Publish Date + EXTRA_LAG_DAYS

    This is the date from which we are *allowed* to use this filing
    when making investment decisions.
    """
    log.info("Applying point-in-time availability dates (extra lag: %d days) …",
             EXTRA_LAG_DAYS)
    df = df.copy()
    df["Avail Date"] = df["Publish Date"] + pd.Timedelta(days=EXTRA_LAG_DAYS)
    df = df.dropna(subset=["Avail Date"])
    df = df.sort_values(["Ticker", "Avail Date"]).reset_index(drop=True)
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Forward-fill to monthly panel
# ─────────────────────────────────────────────────────────────────────────────

def to_monthly_panel(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each ticker, produce a monthly series from START to END where each
    month-end row carries the most recently *available* quarterly filing.

    Algorithm
    ─────────
    1. Set index to (Ticker, Avail Date).
    2. Reindex to every month-end in [START, END].
    3. Forward-fill — each month inherits the latest known filing.
    4. Rows before the first available filing remain NaN (no look-ahead).
    """
    log.info("Forward-filling quarterly data to monthly panel …")

    month_ends = pd.date_range(start=START, end=END, freq="ME")
    fund_cols  = ["book_equity", "gross_profit", "total_assets"]
    parts: list[pd.DataFrame] = []

    tickers = df["Ticker"].unique()
    log.info("  Tickers to process: %d", len(tickers))

    for i, ticker in enumerate(tickers):
        if (i + 1) % 100 == 0:
            log.info("  Progress: %d/%d", i + 1, len(tickers))

        sub = (
            df[df["Ticker"] == ticker]
            .set_index("Avail Date")[fund_cols]
            .sort_index()
        )

        # Remove duplicate dates (keep last filing per availability date)
        sub = sub[~sub.index.duplicated(keep="last")]

        # Reindex to union of availability dates and month-ends, then ffill
        full_idx = sub.index.union(month_ends)
        sub_full = sub.reindex(full_idx).ffill()

        # Keep only month-end rows
        monthly = sub_full.reindex(month_ends)
        monthly.index.name = "Date"
        monthly["Ticker"] = ticker
        parts.append(monthly)

    panel = pd.concat(parts).reset_index()
    panel = panel.set_index(["Date", "Ticker"]).sort_index()

    log.info("  Monthly panel shape: %s", panel.shape)
    return panel


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Filter to study period & clean
# ─────────────────────────────────────────────────────────────────────────────

def filter_and_clean(panel: pd.DataFrame) -> pd.DataFrame:
    """
    1. Restrict to [START, END].
    2. Convert to numeric, coerce errors to NaN.
    3. Replace 0 values in total_assets with NaN (likely data errors).
    4. Log missing-data summary.
    """
    log.info("Cleaning panel …")

    panel = panel.copy()
    panel = panel.loc[START:END]

    numeric_cols = ["book_equity", "gross_profit", "total_assets"]
    for col in numeric_cols:
        panel[col] = pd.to_numeric(panel[col], errors="coerce")

    # total_assets = 0 is almost certainly a bad record
    panel.loc[panel["total_assets"] == 0, "total_assets"] = np.nan

    return panel


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Quality checks
# ─────────────────────────────────────────────────────────────────────────────

def run_quality_checks(df: pd.DataFrame) -> None:
    log.info("── Quality checks ──────────────────────────────────────────")
    log.info("  Shape                : %s", df.shape)
    log.info("  Date range           : %s → %s",
             df.index.get_level_values("Date").min().date(),
             df.index.get_level_values("Date").max().date())
    log.info("  Unique tickers       : %d",
             df.index.get_level_values("Ticker").nunique())

    for col in ["book_equity", "gross_profit", "total_assets"]:
        pct_null = df[col].isna().mean() * 100
        log.info("  %-20s nulls: %.1f %%", col, pct_null)

    neg_equity = (df["book_equity"] < 0).sum()
    log.info("  Negative book_equity : %d  (distressed firms — keep)", neg_equity)
    log.info("────────────────────────────────────────────────────────────")


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Main
# ─────────────────────────────────────────────────────────────────────────────

def main(api_key: str | None = None) -> None:
    log.info("═══════════════════════════════════════════════════════════")
    log.info("  CfC Project — Fundamentals Downloader")
    log.info("  Period : %s  →  %s", START, END)
    log.info("═══════════════════════════════════════════════════════════")

    sf = _import_simfin()
    setup_simfin(sf, api_key=api_key)

    # Download
    balance = download_balance_sheet(sf)
    income  = download_income_statement(sf)

    # Merge + point-in-time
    merged  = merge_statements(balance, income)
    pit     = apply_point_in_time(merged)

    # Monthly panel
    panel   = to_monthly_panel(pit)
    panel   = filter_and_clean(panel)

    # Quality checks
    run_quality_checks(panel)

    # Save
    log.info("Saving to %s …", OUT_FILE)
    panel.to_parquet(OUT_FILE, engine="pyarrow", compression="snappy")
    log.info("Done. File size: %.1f MB", OUT_FILE.stat().st_size / 1e6)


# ─────────────────────────────────────────────────────────────────────────────
# CLI entry point
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Download SimFin fundamentals for the CfC equity factor project."
    )
    parser.add_argument(
        "--api-key",
        default=None,
        help=(
            "SimFin API key (overrides SIMFIN_API_KEY env var). "
            "Get a free key at https://simfin.com"
        ),
    )
    args = parser.parse_args()
    main(api_key=args.api_key)
