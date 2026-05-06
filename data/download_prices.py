"""
download_prices.py
──────────────────
Downloads monthly Adj Close, Volume, and Market Cap for every S&P 500
constituent from 2005-01-01 to 2024-12-31 via yfinance.

Market Cap is computed as:
    Adj Close  ×  shares_outstanding (historical time-series via yfinance)

Output
──────
data/prices_raw.parquet   – multi-index (Date [month-end], Ticker)
                            columns: adj_close, volume, market_cap, close

Usage
─────
    python data/download_prices.py

Runtime: ~15–25 min on first run (network-bound). Subsequent runs skip
         tickers already cached in data/cache/shares/.
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT       = Path(__file__).resolve().parent          # …/cfc-equity-factors/data/
CACHE_DIR  = ROOT / "cache" / "shares"
OUT_FILE   = ROOT / "prices_raw.parquet"

CACHE_DIR.mkdir(parents=True, exist_ok=True)

# ── Parameters ────────────────────────────────────────────────────────────────
START        = "2005-01-01"
END          = "2024-12-31"
CHUNK_SIZE   = 50      # tickers per yf.download() batch call
SLEEP_BATCH  = 2.0     # seconds between batch calls (avoid rate-limiting)
SLEEP_SHARES = 0.3     # seconds between per-ticker shares calls

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Ticker universe
# ─────────────────────────────────────────────────────────────────────────────

def get_sp500_tickers() -> list[str]:
    """
    Return a sorted list of S&P 500 ticker strings (dots → hyphens for
    yfinance compatibility, e.g. BRK.B → BRK-B).

    Resolution order
    ────────────────
    1. data/sp500_constituents.csv  — local cache (fastest, used on reruns)
    2. Wikipedia via requests       — pandas.read_html needs a real browser
                                      User-Agent; urllib alone gets a 403.
    3. Hardcoded fallback list      — in case Wikipedia changes its layout.
    """
    csv_path = ROOT / "sp500_constituents.csv"

    # ── 1. Local CSV cache ────────────────────────────────────────────────
    if csv_path.exists() and csv_path.stat().st_size > 0:
        log.info("Loading tickers from local cache: %s", csv_path)
        tickers = pd.read_csv(csv_path, header=None).squeeze().tolist()
        log.info("  → %d tickers loaded", len(tickers))
        return tickers

    # ── 2. Wikipedia (requests + proper User-Agent) ───────────────────────
    import io
    import requests as req_lib

    url = "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        )
    }

    tickers: list[str] = []
    try:
        log.info("Fetching S&P 500 constituent list from Wikipedia …")
        resp = req_lib.get(url, headers=headers, timeout=15)
        resp.raise_for_status()
        tables = pd.read_html(io.StringIO(resp.text), attrs={"id": "constituents"})
        df = tables[0]
        tickers = (
            df["Symbol"]
            .str.strip()
            .str.replace(".", "-", regex=False)
            .sort_values()
            .tolist()
        )
        log.info("  → %d tickers found", len(tickers))
    except Exception as exc:
        log.warning("Wikipedia fetch failed (%s) — using hardcoded fallback list.", exc)

    # ── 3. Hardcoded fallback (top ~30 by weight; extend as needed) ───────
    if not tickers:
        tickers = sorted([
            "AAPL", "MSFT", "NVDA", "AMZN", "META", "GOOGL", "GOOG", "BRK-B",
            "LLY", "AVGO", "JPM", "TSLA", "UNH", "V", "XOM", "MA", "PG", "JNJ",
            "COST", "HD", "MRK", "ABBV", "CVX", "BAC", "NFLX", "CRM", "KO",
            "AMD", "PEP", "WMT", "TMO", "ADBE", "MCD", "CSCO", "ACN", "ABT",
            "GE", "DHR", "TXN", "QCOM", "LIN", "PM", "INTU", "AMGN", "CAT",
            "SPGI", "UNP", "PFE", "ISRG", "NOW",
        ])
        log.warning("  Using %d-ticker fallback list.", len(tickers))

    # ── Save to CSV so future runs skip the network call ──────────────────
    pd.Series(tickers).to_csv(csv_path, index=False, header=False)
    log.info("  Tickers cached to %s", csv_path)
    return tickers


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Price download (batched)
# ─────────────────────────────────────────────────────────────────────────────

def download_price_chunks(tickers: list[str]) -> pd.DataFrame:
    """
    Download daily OHLCV data in chunks of CHUNK_SIZE.
    Returns a DataFrame with MultiIndex columns (field, ticker).
    """
    chunks: list[pd.DataFrame] = []
    n_chunks = (len(tickers) + CHUNK_SIZE - 1) // CHUNK_SIZE

    for i in range(n_chunks):
        batch = tickers[i * CHUNK_SIZE : (i + 1) * CHUNK_SIZE]
        log.info("  Downloading prices batch %d/%d  (%d tickers) …",
                 i + 1, n_chunks, len(batch))
        try:
            raw = yf.download(
                batch,
                start=START,
                end=END,
                auto_adjust=True,      # gives Adj Close in 'Close' column
                actions=False,
                progress=False,
                threads=True,
                group_by="column",     # MultiIndex: (field, ticker)
            )
            chunks.append(raw)
        except Exception as exc:
            log.warning("  Batch %d failed: %s", i + 1, exc)

        if i < n_chunks - 1:
            time.sleep(SLEEP_BATCH)

    if not chunks:
        raise RuntimeError("No price data downloaded — check internet connection.")

    return pd.concat(chunks, axis=1)


def extract_daily_prices(raw: pd.DataFrame, tickers: list[str]) -> pd.DataFrame:
    """
    From the batched download result, extract (Close, Volume) per ticker
    into a long-format DataFrame with columns [ticker, adj_close, volume].
    Note: with auto_adjust=True, yfinance puts adjusted prices into 'Close'.
    """
    records: list[pd.DataFrame] = []

    for ticker in tickers:
        try:
            # Column structure depends on number of tickers downloaded
            if isinstance(raw.columns, pd.MultiIndex):
                close  = raw["Close"][ticker].rename("adj_close")
                volume = raw["Volume"][ticker].rename("volume")
            else:
                # Single-ticker download — flat columns
                close  = raw["Close"].rename("adj_close")
                volume = raw["Volume"].rename("volume")

            df = pd.concat([close, volume], axis=1).dropna(subset=["adj_close"])
            df.index = pd.to_datetime(df.index)
            df.insert(0, "ticker", ticker)
            records.append(df)
        except KeyError:
            log.warning("  Ticker %s not found in download result — skipping.", ticker)

    if not records:
        raise RuntimeError("Could not extract any ticker data.")

    out = pd.concat(records).reset_index().rename(columns={"index": "date", "Date": "date"})
    out["date"] = pd.to_datetime(out["date"])
    return out


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Shares outstanding (historical) → Market Cap
# ─────────────────────────────────────────────────────────────────────────────

def get_shares_series(ticker: str) -> pd.Series | None:
    """
    Fetch historical shares-outstanding time series for one ticker.
    Tries get_shares_full() first; falls back to fast_info.shares (static).
    Results are cached to disk to avoid repeated API calls on reruns.
    """
    cache_path = CACHE_DIR / f"{ticker}.parquet"

    # ── Cache hit ──────────────────────────────────────────────────────────
    if cache_path.exists():
        return pd.read_parquet(cache_path).squeeze()

    shares: pd.Series | None = None

    try:
        t = yf.Ticker(ticker)

        # Preferred: proper historical series
        hist_shares = t.get_shares_full(start=START, end=END)
        if hist_shares is not None and not hist_shares.empty:
            shares = hist_shares.rename(ticker)
            shares.index = pd.to_datetime(shares.index).tz_localize(None)
    except Exception:
        pass

    # Fallback: single static value from fast_info
    if shares is None or shares.empty:
        try:
            static = yf.Ticker(ticker).fast_info.shares
            if static and static > 0:
                shares = pd.Series(
                    [static],
                    index=pd.to_datetime([END]),
                    name=ticker,
                )
                log.debug("  %s: using static share count %.0f", ticker, static)
        except Exception:
            log.warning("  %s: could not obtain shares outstanding.", ticker)
            return None

    if shares is not None and not shares.empty:
        pd.DataFrame(shares).to_parquet(cache_path)

    return shares


def build_market_cap(
    daily_long: pd.DataFrame,
    tickers: list[str],
) -> pd.DataFrame:
    """
    For each ticker, align its shares-outstanding series with price dates,
    forward-fill any gaps, and compute market_cap = adj_close × shares.
    Returns daily_long with a new 'market_cap' column.
    """
    log.info("Computing market cap (fetching shares outstanding) …")
    mc_parts: list[pd.DataFrame] = []

    for idx, ticker in enumerate(tickers):
        if (idx + 1) % 50 == 0:
            log.info("  Shares progress: %d/%d", idx + 1, len(tickers))

        sub = daily_long[daily_long["ticker"] == ticker].copy()
        if sub.empty:
            continue

        shares = get_shares_series(ticker)
        time.sleep(SLEEP_SHARES)

        if shares is None or shares.empty:
            sub["market_cap"] = np.nan
        else:
            # ── Deduplicate shares index (get_shares_full can return
            #    multiple entries for the same timestamp) ─────────────
            shares = shares[~shares.index.duplicated(keep="last")].sort_index()

            # Align shares to every price date via forward-fill
            all_dates = sub["date"].sort_values().drop_duplicates()
            combined_idx = shares.index.union(all_dates).drop_duplicates()
            shares_reindexed = (
                shares
                .reindex(combined_idx)
                .sort_index()
                .ffill()
                .bfill()
                .reindex(all_dates)
            )
            # Map back onto sub using date as key
            shares_map = shares_reindexed.values
            sub = sub.sort_values("date").reset_index(drop=True)
            sub["shares"] = shares_map
            sub["market_cap"] = sub["adj_close"] * sub["shares"]
            sub = sub.drop(columns="shares")

        mc_parts.append(sub)

    if not mc_parts:
        raise RuntimeError("No market-cap data produced.")

    return pd.concat(mc_parts, ignore_index=True)


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Resample to month-end & reshape to multi-index
# ─────────────────────────────────────────────────────────────────────────────

def resample_to_monthly(daily_long: pd.DataFrame) -> pd.DataFrame:
    """
    For each ticker, take the last trading-day observation per calendar month.
    Volume is summed across the month; price and market_cap are last-day values.
    Returns a DataFrame with MultiIndex (Date [month-end], Ticker).
    """
    log.info("Resampling to monthly frequency …")

    daily_long["date"] = pd.to_datetime(daily_long["date"])
    daily_long = daily_long.sort_values(["ticker", "date"])

    agg_rules = {
        "adj_close":  "last",
        "volume":     "sum",
        "market_cap": "last",
    }
    # Only aggregate columns that exist
    agg_rules = {k: v for k, v in agg_rules.items() if k in daily_long.columns}

    monthly = (
        daily_long
        .set_index("date")
        .groupby("ticker")
        .resample("ME")          # Month-End frequency
        .agg(agg_rules)
        .reset_index()
    )

    # Rename 'date' → 'Date', 'ticker' → 'Ticker' for consistency
    monthly = monthly.rename(columns={"date": "Date", "ticker": "Ticker"})
    monthly["Date"] = monthly["Date"] + pd.offsets.MonthEnd(0)   # ensure month-end

    monthly = monthly.set_index(["Date", "Ticker"]).sort_index()
    return monthly


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Quality checks
# ─────────────────────────────────────────────────────────────────────────────

def run_quality_checks(df: pd.DataFrame) -> None:
    log.info("── Quality checks ──────────────────────────────────────────")
    log.info("  Shape              : %s", df.shape)
    log.info("  Date range         : %s → %s",
             df.index.get_level_values("Date").min().date(),
             df.index.get_level_values("Date").max().date())
    log.info("  Unique tickers     : %d", df.index.get_level_values("Ticker").nunique())
    log.info("  adj_close nulls    : %.1f %%",
             df["adj_close"].isna().mean() * 100)
    log.info("  market_cap nulls   : %.1f %%",
             df["market_cap"].isna().mean() * 100)
    log.info("  volume nulls       : %.1f %%",
             df["volume"].isna().mean() * 100)

    neg_price = (df["adj_close"] < 0).sum()
    if neg_price:
        log.warning("  Negative adj_close entries: %d  ← investigate!", neg_price)

    log.info("────────────────────────────────────────────────────────────")


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("═══════════════════════════════════════════════════════════")
    log.info("  CfC Project — Price Downloader")
    log.info("  Period : %s  →  %s", START, END)
    log.info("═══════════════════════════════════════════════════════════")

    # 1. Universe
    tickers = get_sp500_tickers()

    # 2. Batch price download
    log.info("Downloading daily OHLCV data …")
    raw_prices = download_price_chunks(tickers)

    # 3. Flatten to long format
    log.info("Reshaping to long format …")
    daily_long = extract_daily_prices(raw_prices, tickers)
    log.info("  Daily rows (before market-cap): %s", f"{len(daily_long):,}")

    # 4. Add market cap
    daily_with_mc = build_market_cap(daily_long, tickers)

    # 5. Resample → monthly multi-index
    monthly = resample_to_monthly(daily_with_mc)

    # 6. Quality checks
    run_quality_checks(monthly)

    # 7. Save
    log.info("Saving to %s …", OUT_FILE)
    monthly.to_parquet(OUT_FILE, engine="pyarrow", compression="snappy")
    log.info("Done. File size: %.1f MB", OUT_FILE.stat().st_size / 1e6)


if __name__ == "__main__":
    main()
