"""
compute_factors.py
──────────────────
Constructs 6 cross-sectional equity factor scores and the forward 1-month
target variable from the raw price and fundamental data files produced by
the Week-1 downloaders.

Factors (ref: project_plan.md §1 & §3)
───────
  1. mom_12_1  — 12-1 month price momentum
  2. reversal  — 1-month short-term reversal (sign-flipped)
  3. btm       — Book-to-market ratio          ← fundamental, lagged
  4. quality   — Gross profit / total assets   ← fundamental, lagged
  5. low_vol   — 12-month realised volatility  (sign-flipped)
  6. size      — Log market capitalisation

Target
──────
  target       — Forward 1-month cross-sectional z-scored return
  fwd_return_raw — same return before z-scoring (kept for diagnostics)

═══════════════════════════════════════════════════════════════════════
  LOOKAHEAD-BIAS AUDIT  (all evaluated at prediction month T)
═══════════════════════════════════════════════════════════════════════

  Factor       Data used                        Safe?
  ──────────   ──────────────────────────────   ────────────────────
  mom_12_1     adj_close[T-12 … T-1]            ✅  all historical
  reversal     adj_close[T-1 → T]               ✅  available at T
  low_vol      monthly_return[T-11 … T]         ✅  all historical
  size         market_cap[T]                    ✅  available at T
  btm          book_equity[T-3] / mktcap[T]     ✅  3-month PIT lag
  quality      gross_profit[T-3]/tot_assets[T-3]✅  3-month PIT lag
  ──────────   ──────────────────────────────   ────────────────────
  target       return[T → T+1]                  ⚠️  LABEL ONLY —
                                                    never an input

  size and btm are only safe because market_cap is built from split-
  consistent prices and share counts (data/market_cap.py).  adj_close × raw
  share count is NOT safe: it reveals which stocks will split later.

Fundamental lag detail
──────────────────────
  download_fundamentals.py already aligns data to SimFin Publish Date.
  Here we add a FURTHER EXPLICIT 3-month shift (shift(3) on the
  wide Date-indexed frame) so that at month T the model can only see
  fundamental filings that were available on or before month T-3.
  This belt-and-suspenders approach is intentional and documented.

Output
──────
  features/factors.parquet  — MultiIndex (Date [month-end], Ticker)
  columns:
    Raw factors  : mom_12_1, reversal, btm, quality, low_vol, size
    Z-scored     : mom_12_1_z, reversal_z, btm_z, quality_z,
                   low_vol_z, size_z
    Target       : fwd_return_raw, target

Usage
─────
    python features/compute_factors.py
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ── Paths ─────────────────────────────────────────────────────────────────────
ROOT         = Path(__file__).resolve().parent          # …/features/
DATA_DIR     = ROOT.parent / "data"
PRICES_FILE  = DATA_DIR / "prices_raw.parquet"
FUND_FILE    = DATA_DIR / "fundamentals_raw.parquet"
OUT_FILE     = ROOT / "factors.parquet"

# ── Parameters ────────────────────────────────────────────────────────────────
FUND_LAG_MONTHS   = 3    # explicit additional fundamental availability lag
MOM_LONG_MONTHS   = 12   # momentum lookback (inclusive)
MOM_SKIP_MONTHS   = 1    # skip most-recent month (standard 12-1 momentum)
VOL_WINDOW        = 12   # rolling std window for low-vol factor
VOL_MIN_PERIODS   = 8    # min observations in vol window before we allow NaN

# Price-based factors are fully available 2005-2024 from yfinance.
# Fundamental factors (btm, quality) depend on SimFin coverage, which on
# the free tier only reaches back to ~2019.  We therefore enforce a hard
# rule on price factors only, and impute missing fundamental z-scores with
# 0 (= cross-sectional mean, the statistically neutral assumption).
PRICE_FACTOR_COLS = ["mom_12_1", "reversal", "low_vol", "size"]
FUND_FACTOR_COLS  = ["btm", "quality"]
FACTOR_COLS       = PRICE_FACTOR_COLS + FUND_FACTOR_COLS  # all 6

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


# ─────────────────────────────────────────────────────────────────────────────
# 0.  Helpers
# ─────────────────────────────────────────────────────────────────────────────

def _wide(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """
    Extract one column from a (Date, Ticker) MultiIndex DataFrame and pivot
    to wide format: rows = Date, columns = Ticker.
    """
    return df[col].unstack(level="Ticker")


def cross_sectional_zscore(wide: pd.DataFrame) -> pd.DataFrame:
    """
    At each date (row), subtract the cross-sectional mean and divide by the
    cross-sectional std.  Leaves dates with fewer than 5 valid values as NaN.

    This z-score is computed ONLY across tickers within the same month, so
    it is free of any look-ahead bias across time.
    """
    mean = wide.mean(axis=1)
    std  = wide.std(axis=1)
    # Avoid divide-by-zero on degenerate months
    std  = std.replace(0, np.nan)
    z    = wide.sub(mean, axis=0).div(std, axis=0)
    # Nullify months with too few observations to z-score reliably
    valid_count = wide.notna().sum(axis=1)
    z.loc[valid_count < 5] = np.nan
    return z


def normalise_ticker(t: str) -> str:
    """Map SimFin tickers → yfinance-style tickers for merging.
    Both sources usually agree on standard tickers; the main edge cases are
    dot-delimited class indicators (BRK.B → BRK-B) and spaces."""
    return t.strip().replace(".", "-").replace(" ", "-").upper()


# ─────────────────────────────────────────────────────────────────────────────
# 1.  Load raw data
# ─────────────────────────────────────────────────────────────────────────────

def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Load prices_raw.parquet and fundamentals_raw.parquet.
    Returns two DataFrames with MultiIndex (Date, Ticker).
    """
    log.info("Loading prices from %s …", PRICES_FILE)
    prices = pd.read_parquet(PRICES_FILE)
    prices.index.names = ["Date", "Ticker"]
    log.info("  Prices shape  : %s", prices.shape)

    log.info("Loading fundamentals from %s …", FUND_FILE)
    fund = pd.read_parquet(FUND_FILE)
    fund.index.names = ["Date", "Ticker"]

    # Normalise SimFin ticker format to match yfinance (BRK.B → BRK-B)
    fund = fund.reset_index()
    fund["Ticker"] = fund["Ticker"].map(normalise_ticker)
    fund = fund.set_index(["Date", "Ticker"])

    log.info("  Fundamentals shape (full universe): %s", fund.shape)
    return prices, fund


# ─────────────────────────────────────────────────────────────────────────────
# 2.  Price-based factors
# ─────────────────────────────────────────────────────────────────────────────

def compute_price_factors(prices: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """
    Compute all price-derived factors in wide format (Date × Ticker).

    All factors are evaluated at month T using only data available at T.

    Returns dict of wide DataFrames keyed by factor name.
    """
    log.info("Computing price-based factors …")

    close  = _wide(prices, "adj_close")  # Date × Ticker
    mktcap = _wide(prices, "market_cap")

    # ── Monthly returns: return from T-1 to T ────────────────────────────
    monthly_ret = close.pct_change(1)

    # ── 1. Momentum (12-1) ───────────────────────────────────────────────
    # Cumulative return from T-12 to T-1.
    # We skip the most recent month to avoid contamination by short-term reversal.
    # Implementation:
    #   price[T-1] / price[T-12] - 1
    #   = shift(1) gives price one month ago
    #   = shift(12) gives price 12 months ago
    # Requires at least 12 valid price observations.
    mom_12_1 = close.shift(MOM_SKIP_MONTHS) / close.shift(MOM_LONG_MONTHS) - 1
    log.info("  mom_12_1  : %d valid obs", mom_12_1.notna().sum().sum())

    # ── 2. Short-term reversal ───────────────────────────────────────────
    # Negative of the most recent 1-month return (mean-reversion signal).
    # Using full monthly_ret[T] = close[T]/close[T-1] - 1, sign-flipped.
    reversal = -monthly_ret
    log.info("  reversal  : %d valid obs", reversal.notna().sum().sum())

    # ── 3. Low volatility ────────────────────────────────────────────────
    # Negative of 12-month rolling std of monthly returns.
    # Uses returns from T-11 through T (VOL_WINDOW observations).
    # min_periods avoids NaN propagation at the start of the series.
    low_vol = -monthly_ret.rolling(
        window=VOL_WINDOW, min_periods=VOL_MIN_PERIODS
    ).std()
    log.info("  low_vol   : %d valid obs", low_vol.notna().sum().sum())

    # ── 4. Size ──────────────────────────────────────────────────────────
    # Log of market cap at T.
    # Guard against zero/negative market caps before taking log.
    mktcap_safe = mktcap.where(mktcap > 0)
    size = np.log(mktcap_safe)
    log.info("  size      : %d valid obs", size.notna().sum().sum())

    return {
        "mom_12_1" : mom_12_1,
        "reversal" : reversal,
        "low_vol"  : low_vol,
        "size"     : size,
        "mktcap"   : mktcap,  # kept for btm denominator
    }


# ─────────────────────────────────────────────────────────────────────────────
# 3.  Fundamental factors  (with explicit 3-month PIT lag)
# ─────────────────────────────────────────────────────────────────────────────

def compute_fundamental_factors(
    fund: pd.DataFrame,
    price_tickers: list[str],
    mktcap_wide: pd.DataFrame,
) -> dict[str, pd.DataFrame]:
    """
    Compute btm and quality from lagged fundamental data.

    ══════════════════════════════════════════════════════════════════
    LOOKAHEAD-BIAS CONTROL — EXPLICIT 3-MONTH SHIFT
    ══════════════════════════════════════════════════════════════════
    The fundamentals_raw file is already aligned to Publish Date.
    Here we apply an additional shift(FUND_LAG_MONTHS) so that
    at month T we only consume filings that were available at T-3.

      fund_lagged[T] = fund_raw[T - FUND_LAG_MONTHS]

    Using .shift(3) on the wide (Date × Ticker) frame shifts every
    column forward in time by 3 rows, achieving this correctly.
    ══════════════════════════════════════════════════════════════════

    Parameters
    ──────────
    fund          : raw fundamentals MultiIndex DataFrame
    price_tickers : list of tickers present in the prices file
    mktcap_wide   : wide market-cap DataFrame (for btm denominator)
    """
    log.info("Computing fundamental factors (lag = %d months) …", FUND_LAG_MONTHS)

    # Filter to price universe only (inner join later)
    fund_universe = fund[
        fund.index.get_level_values("Ticker").isin(price_tickers)
    ]
    log.info(
        "  Fundamentals after filtering to price universe: %s",
        fund_universe.shape,
    )

    # ── Pivot each field to wide (Date × Ticker) ──────────────────────────
    book_equity  = _wide(fund_universe, "book_equity")
    gross_profit = _wide(fund_universe, "gross_profit")
    total_assets = _wide(fund_universe, "total_assets")

    # ── Align columns to price tickers and reindex to price dates ─────────
    date_index = mktcap_wide.index
    def _align(w: pd.DataFrame) -> pd.DataFrame:
        return (
            w
            .reindex(columns=price_tickers)   # match price universe
            .reindex(date_index)              # match price dates
        )

    book_equity  = _align(book_equity)
    gross_profit = _align(gross_profit)
    total_assets = _align(total_assets)

    # ═════════════════════════════════════════════════════════════════════
    # EXPLICIT 3-MONTH LAG  —  the critical lookahead-bias safeguard
    # shift(3): value at row T comes from row T-3 of the original data
    # ═════════════════════════════════════════════════════════════════════
    book_equity_lag  = book_equity.shift(FUND_LAG_MONTHS)
    gross_profit_lag = gross_profit.shift(FUND_LAG_MONTHS)
    total_assets_lag = total_assets.shift(FUND_LAG_MONTHS)

    log.info(
        "  After 3-month lag — book_equity valid obs : %d",
        book_equity_lag.notna().sum().sum(),
    )

    # ── 5. Book-to-market (btm) ───────────────────────────────────────────
    # book_equity[T-3] / market_cap[T]
    # Note: market cap is current (no lag needed — it's price × shares).
    # Guard against zero/negative market cap.
    mktcap_safe = mktcap_wide.where(mktcap_wide > 0)
    btm = book_equity_lag / mktcap_safe
    log.info("  btm       : %d valid obs", btm.notna().sum().sum())

    # ── 6. Quality (Novy-Marx gross profitability) ────────────────────────
    # gross_profit[T-3] / total_assets[T-3]
    # Guard against zero/negative total assets.
    total_assets_safe = total_assets_lag.where(total_assets_lag > 0)
    quality = gross_profit_lag / total_assets_safe
    log.info("  quality   : %d valid obs", quality.notna().sum().sum())

    return {
        "btm"     : btm,
        "quality" : quality,
    }


# ─────────────────────────────────────────────────────────────────────────────
# 4.  Target variable
# ─────────────────────────────────────────────────────────────────────────────

def compute_target(prices: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Compute the forward 1-month return and its cross-sectional z-score.

    ══════════════════════════════════════════════════════════════════
    LOOKAHEAD-BIAS NOTE
    ══════════════════════════════════════════════════════════════════
    fwd_return_raw[T] = adj_close[T+1] / adj_close[T] - 1
    This is the LABEL, not a feature. It is never used in the input
    tensor — only as the training signal for month T's prediction.
    ══════════════════════════════════════════════════════════════════

    Returns
    ───────
    fwd_return_raw : wide DataFrame, raw forward return
    target         : wide DataFrame, cross-sectionally z-scored
    """
    log.info("Computing target variable (forward 1-month return) …")

    close = _wide(prices, "adj_close")

    # Return from T to T+1: shift(-1) moves T+1 values back to row T
    monthly_ret    = close.pct_change(1)
    fwd_return_raw = monthly_ret.shift(-1)

    # Cross-sectional z-score of the forward return
    # (we predict relative performance, not absolute level)
    target = cross_sectional_zscore(fwd_return_raw)

    log.info(
        "  fwd_return_raw: %d valid obs (last month intentionally empty)",
        fwd_return_raw.notna().sum().sum(),
    )
    return fwd_return_raw, target


# ─────────────────────────────────────────────────────────────────────────────
# 5.  Assemble, z-score, and clean
# ─────────────────────────────────────────────────────────────────────────────

def assemble_factor_frame(
    price_factors: dict[str, pd.DataFrame],
    fund_factors:  dict[str, pd.DataFrame],
    fwd_return_raw: pd.DataFrame,
    target:         pd.DataFrame,
) -> pd.DataFrame:
    """
    1. Stack all wide factor frames into long (Date, Ticker) format.
    2. Apply cross-sectional z-score to each factor.
    3. Impute missing fundamental z-scores with 0 (cross-sectional mean).
    4. Drop rows where ANY price-based factor is NaN (hard requirement).
    5. Drop rows with no valid target (last month, or stocks with no
       next-month price).
    6. Add a boolean 'has_fundamentals' column for downstream transparency.

    Why impute fundamentals with 0?
    ────────────────────────────────
    SimFin's free tier carries ~5 years of history (~2019 onward).
    Dropping all pre-2020 rows would eliminate 75% of training data.
    Imputing with 0 treats a stock as "cross-sectionally average" on
    btm / quality when the filing is unavailable — a conservative,
    defensible neutral assumption used routinely in quant research.
    The 'has_fundamentals' flag lets the model learn to weight these
    rows differently if needed, and must be acknowledged in the paper.
    """
    log.info("Assembling final factor DataFrame …")

    wide_factors = {
        "mom_12_1" : price_factors["mom_12_1"],
        "reversal" : price_factors["reversal"],
        "btm"      : fund_factors["btm"],
        "quality"  : fund_factors["quality"],
        "low_vol"  : price_factors["low_vol"],
        "size"     : price_factors["size"],
    }

    # ── Z-score each factor cross-sectionally ─────────────────────────────
    log.info("Applying cross-sectional z-score to all factors …")
    wide_zscored: dict[str, pd.DataFrame] = {}
    for name, w in wide_factors.items():
        wide_zscored[f"{name}_z"] = cross_sectional_zscore(w)

    # ── Fundamental availability mask (wide: True where both btm & quality
    #    are non-NaN BEFORE imputation) ────────────────────────────────────
    has_fund_wide = (
        fund_factors["btm"].notna() & fund_factors["quality"].notna()
    )

    # ── Impute missing fundamental z-scores with 0 ────────────────────────
    for fname in FUND_FACTOR_COLS:
        wide_zscored[f"{fname}_z"] = wide_zscored[f"{fname}_z"].fillna(0.0)
        # Also fill raw factor with cross-sectional median as a
        # diagnostics-friendly imputation (doesn't affect the model)
        col_median = wide_factors[fname].median(axis=1)
        wide_factors[fname] = wide_factors[fname].apply(
            lambda col: col.fillna(col_median), axis=0
        )

    # ── Stack wide → long ─────────────────────────────────────────────────
    def _stack(w: pd.DataFrame, col_name: str) -> pd.Series:
        return w.stack(future_stack=True).rename(col_name)

    parts: list[pd.Series] = []
    for name, w in wide_factors.items():
        parts.append(_stack(w, name))
    for name, w in wide_zscored.items():
        parts.append(_stack(w, name))

    parts.append(_stack(fwd_return_raw,                  "fwd_return_raw"))
    parts.append(_stack(target,                          "target"))
    parts.append(_stack(has_fund_wide.astype(float),     "has_fundamentals"))

    df = pd.concat(parts, axis=1)
    df.index.names = ["Date", "Ticker"]
    df = df.sort_index()

    total_rows = len(df)
    log.info("  Rows before filtering : %s", f"{total_rows:,}")

    # ── Rule 1: drop rows where ANY price factor is NaN ───────────────────
    # Price factors are available 2005-2024 for all tickers with price data.
    # A NaN here means insufficient price history (e.g. < 12 months for
    # momentum) — such rows are genuinely unusable.
    price_null = df[PRICE_FACTOR_COLS].isna().any(axis=1)
    df = df[~price_null]
    log.info(
        "  After price-factor NaN filter   : %s  (dropped %s)",
        f"{len(df):,}", f"{price_null.sum():,}",
    )

    # ── Rule 2: drop rows with no target (last month has no fwd return) ───
    no_target = df["target"].isna()
    df = df[~no_target]
    log.info(
        "  After target NaN filter         : %s  (dropped %s)",
        f"{len(df):,}", f"{no_target.sum():,}",
    )

    # ── Summary ───────────────────────────────────────────────────────────
    n_with_fund = int(df["has_fundamentals"].sum())
    log.info(
        "  Rows with full fundamentals     : %s  (%.1f %%)",
        f"{n_with_fund:,}",
        100.0 * n_with_fund / len(df),
    )
    log.info(
        "  Rows with imputed fundamentals  : %s  (%.1f %%)",
        f"{len(df) - n_with_fund:,}",
        100.0 * (len(df) - n_with_fund) / len(df),
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# 6.  Quality checks
# ─────────────────────────────────────────────────────────────────────────────

def run_quality_checks(df: pd.DataFrame) -> None:
    log.info("── Quality checks ──────────────────────────────────────────")
    log.info("  Final shape          : %s", df.shape)
    log.info("  Date range           : %s → %s",
             df.index.get_level_values("Date").min().date(),
             df.index.get_level_values("Date").max().date())
    log.info("  Unique tickers       : %d",
             df.index.get_level_values("Ticker").nunique())

    pct_with_fund = df["has_fundamentals"].mean() * 100
    log.info(
        "  Rows with real fundamentals  : %.1f %%  "
        "(remainder have btm_z / quality_z imputed = 0)",
        pct_with_fund,
    )
    log.info("  ── Null rates (0.0 %% = clean / imputed) ───────────────")
    report_cols = FACTOR_COLS + [f"{f}_z" for f in FACTOR_COLS] + ["target"]
    for col in report_cols:
        pct = df[col].isna().mean() * 100
        log.info("    %-20s  %.1f %%", col, pct)

    log.info("  ── Raw factor statistics (cross-sectional mean across time) ──")
    desc = df[FACTOR_COLS].describe().T[["mean", "std", "min", "max"]]
    for row in desc.itertuples():
        log.info(
            "    %-12s  mean=%7.4f  std=%7.4f  min=%9.4f  max=%9.4f",
            row.Index, row.mean, row.std, row.min, row.max,
        )

    log.info("  ── Z-scored factor sanity (should be ~N(0,1) each month) ──")
    z_cols = [f"{f}_z" for f in FACTOR_COLS]
    for col in z_cols:
        vals = df[col].dropna()
        log.info(
            "    %-14s  mean=%6.3f  std=%6.3f",
            col, vals.mean(), vals.std(),
        )

    log.info("  ── Individual factor IC (standalone predictive power) ──")
    log.info("     (Spearman corr with target, averaged over test months)")
    _report_factor_ics(df)
    log.info("────────────────────────────────────────────────────────────")


def _report_factor_ics(df: pd.DataFrame) -> None:
    """
    Compute and log the mean IC for each raw factor vs. the target variable.
    This is a quick sanity check — each factor should have a non-zero IC
    before we start modelling.  Uses raw (un-z-scored) factors vs. target.
    """
    dates = df.index.get_level_values("Date").unique()

    for factor in FACTOR_COLS:
        ics: list[float] = []
        for date in dates:
            slice_ = df.xs(date, level="Date")[[factor, "target"]].dropna()
            if len(slice_) < 10:
                continue
            ic, _ = spearmanr(slice_[factor], slice_["target"])
            if not np.isnan(ic):
                ics.append(ic)

        if ics:
            mean_ic = np.mean(ics)
            icir    = mean_ic / np.std(ics) if np.std(ics) > 0 else np.nan
            log.info(
                "    %-12s  mean IC = %+.4f   ICIR = %+.3f   "
                "(n_months=%d)",
                factor, mean_ic, icir, len(ics),
            )
        else:
            log.info("    %-12s  no valid observations", factor)


# ─────────────────────────────────────────────────────────────────────────────
# 7.  Main
# ─────────────────────────────────────────────────────────────────────────────

def main() -> None:
    log.info("═══════════════════════════════════════════════════════════")
    log.info("  CfC Project — Factor Computation")
    log.info("  Fundamental PIT lag : %d months", FUND_LAG_MONTHS)
    log.info("  Price factors       : %s", PRICE_FACTOR_COLS)
    log.info("  Fund factors        : %s (imputed=0 when unavailable)", FUND_FACTOR_COLS)
    log.info("═══════════════════════════════════════════════════════════")

    # 1. Load
    prices, fund = load_data()

    # 2. Price universe metadata
    price_tickers = (
        prices.index
        .get_level_values("Ticker")
        .unique()
        .tolist()
    )
    log.info("Price universe: %d tickers", len(price_tickers))

    # 3. Price factors
    price_factors = compute_price_factors(prices)

    # 4. Fundamental factors (with 3-month lag)
    fund_factors = compute_fundamental_factors(
        fund,
        price_tickers,
        mktcap_wide=price_factors["mktcap"],
    )

    # 5. Target
    fwd_return_raw, target = compute_target(prices)

    # 6. Assemble + z-score + filter
    factors_df = assemble_factor_frame(
        price_factors,
        fund_factors,
        fwd_return_raw,
        target,
    )

    # 7. Quality checks (includes per-factor IC vs. target)
    run_quality_checks(factors_df)

    # 8. Save
    log.info("Saving to %s …", OUT_FILE)
    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    factors_df.to_parquet(OUT_FILE, engine="pyarrow", compression="snappy")
    log.info("Done. File size: %.1f MB", OUT_FILE.stat().st_size / 1e6)
    log.info("Columns saved: %s", list(factors_df.columns))


if __name__ == "__main__":
    main()
