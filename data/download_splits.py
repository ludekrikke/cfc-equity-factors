"""
download_splits.py
──────────────────
Rebuilds market_cap in prices_raw.parquet so that prices and share counts
use the same split basis.  See market_cap.py for why this matters.

adj_close and volume are left exactly as they are, so returns, momentum,
reversal, volatility and the target do not change.

Output
──────
data/splits.csv          – every split per ticker, 2005 to today
data/prices_raw.parquet  – market_cap corrected, `close` column added
                           (split-adjusted, not dividend-adjusted)

Usage
─────
    python data/download_splits.py
"""

from __future__ import annotations

import logging
import time
from pathlib import Path

import pandas as pd
import requests

from market_cap import compute_market_cap

ROOT        = Path(__file__).resolve().parent
SHARES_DIR  = ROOT / "cache" / "shares"
PRICES_FILE = ROOT / "prices_raw.parquet"
SPLITS_FILE = ROOT / "splits.csv"

CHART_URL = "https://query1.finance.yahoo.com/v8/finance/chart/{ticker}"
START     = pd.Timestamp("2005-01-01")
SLEEP     = 0.3
RETRIES   = 4

# Tickers Yahoo has changed since the price file was downloaded.
RENAMED = {"BK": "BNY"}
# Acquired in 2026, so Yahoo no longer serves their history.  The stored
# adj_close stands in for the close, which understates older market caps by
# the dividends paid since.  Their splits since the share counts begin
# (late 2015) are listed by hand; the only one is Bio-Techne's 4:1.
DELISTED: dict[str, dict[str, float]] = {
    "AES": {}, "AVB": {}, "CTRA": {}, "EA": {}, "EQR": {}, "KVUE": {},
    "PSKY": {}, "SATS": {}, "TECH": {"2022-11-30": 4.0}, "WBD": {},
}

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def fetch_close_and_splits(
    session: requests.Session, ticker: str
) -> tuple[pd.Series, pd.Series]:
    """
    Daily split-adjusted close and split ratios for one ticker.

    The range runs to today because the closes are restated for splits up to
    today, including those after the end of the sample.
    """
    params = {
        "period1":  int(START.timestamp()),
        "period2":  int(time.time()),
        "interval": "1d",
        "events":   "split",
    }
    for attempt in range(RETRIES):
        resp = session.get(CHART_URL.format(ticker=ticker), params=params, timeout=30)
        if resp.status_code != 429:
            break
        time.sleep(5 * 2 ** attempt)
    resp.raise_for_status()
    result = resp.json()["chart"]["result"][0]
    offset = result["meta"]["gmtoffset"]

    def _dates(stamps: list[int]) -> pd.DatetimeIndex:
        return pd.to_datetime([s + offset for s in stamps], unit="s").normalize()

    close = pd.Series(
        result["indicators"]["quote"][0]["close"],
        index=_dates(result["timestamp"]),
        dtype=float,
    ).dropna()

    events = list(result.get("events", {}).get("splits", {}).values())
    splits = pd.Series(
        [e["numerator"] / e["denominator"] for e in events],
        index=_dates([e["date"] for e in events]),
        dtype=float,
    ).sort_index()
    return close, splits


def main() -> None:
    prices  = pd.read_parquet(PRICES_FILE)
    tickers = sorted(prices.index.get_level_values("Ticker").unique())
    months  = prices.index.get_level_values("Date").unique()

    session = requests.Session()
    session.headers["User-Agent"] = "Mozilla/5.0"

    closes, caps, split_rows, failed = {}, {}, [], []
    for i, ticker in enumerate(tickers, 1):
        try:
            if ticker in DELISTED:
                daily  = prices["adj_close"].xs(ticker, level="Ticker")
                known  = DELISTED[ticker]
                splits = pd.Series(list(known.values()), dtype=float,
                                   index=pd.DatetimeIndex(list(known)))
            else:
                daily, splits = fetch_close_and_splits(
                    session, RENAMED.get(ticker, ticker))
        except (requests.RequestException, KeyError, TypeError, IndexError) as exc:
            log.warning("  %s: %s", ticker, exc)
            failed.append(ticker)
            continue
        time.sleep(SLEEP)

        monthly = daily.resample("ME").last().reindex(months)
        stored  = prices["adj_close"].xs(ticker, level="Ticker")
        if monthly.reindex(stored.index).isna().any():
            log.warning("  %s: Yahoo's history is incomplete", ticker)
            failed.append(ticker)
            continue
        shares_file = SHARES_DIR / f"{ticker}.parquet"
        closes[ticker] = monthly
        if shares_file.exists():
            shares = pd.read_parquet(shares_file).iloc[:, 0]
            caps[ticker] = compute_market_cap(monthly, shares, splits)
        split_rows += [(ticker, d.date(), r) for d, r in splits.items()]

        if i % 50 == 0:
            log.info("  %d/%d tickers", i, len(tickers))

    if failed:
        raise RuntimeError(
            f"No data for {len(failed)} tickers: {failed}. Nothing was saved, "
            "because a mix of corrected and uncorrected market caps would be "
            "worse than either."
        )

    def _long(wide: dict[str, pd.Series]) -> pd.Series:
        out = pd.DataFrame(wide).stack()
        out.index.names = ["Date", "Ticker"]
        return out.reindex(prices.index)

    prices["close"]      = _long(closes)
    prices["market_cap"] = _long(caps)
    prices.to_parquet(PRICES_FILE, engine="pyarrow", compression="snappy")
    pd.DataFrame(split_rows, columns=["ticker", "date", "ratio"]).to_csv(
        SPLITS_FILE, index=False
    )
    log.info("Saved %d splits and corrected market caps for %d tickers.",
             len(split_rows), len(caps))


if __name__ == "__main__":
    main()
