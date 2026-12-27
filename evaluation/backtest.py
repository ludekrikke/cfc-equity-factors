"""
backtest.py
───────────
Long-short portfolio backtest for all walk-forward prediction files.

Strategy
────────
  At each month-end T:
    • Rank all stocks by model prediction score.
    • Go LONG  the top    TOP_PCT  (default 10%) — equal weight.
    • Go SHORT the bottom BOT_PCT  (default 10%) — equal weight.
    • Hold for one month, then rebalance.

  Raw monthly portfolio return:
    r_ls[T] = mean(fwd_return_raw[long stocks at T])
             − mean(fwd_return_raw[short stocks at T])

  Transaction cost (applied each month):
    cost[T] = turnover[T] × TC_BPS_ONEWAY / 10000
    turnover[T] = fraction of portfolio positions that changed since T−1
    (First month: turnover = 1.0, full entry cost.)

  Net return:
    r_net[T] = r_ls[T] − cost[T]

Why we need factors.parquet
────────────────────────────
  The prediction files store the z-scored target (rank-preserving but
  unit-less).  For a meaningful Sharpe ratio in percentage terms we must
  use the raw forward returns (fwd_return_raw) from factors.parquet.
  We merge on (date, ticker) so the join is exact.

Performance metrics (ref: project_plan.md §6)
──────────────────────────────────────────────
  ann_return    — mean monthly net return × 12
  ann_vol       — std of monthly net returns × √12
  sharpe        — ann_return / ann_vol
  max_drawdown  — worst peak-to-trough loss on cumulative return curve
  avg_turnover  — mean monthly turnover across all rebalance months
  avg_tc        — mean monthly transaction cost (bps)

Outputs
───────
  evaluation/plots/cumulative_returns.png
  evaluation/plots/drawdowns.png
  evaluation/plots/monthly_returns_bar.png
  Printed performance table to stdout

Usage
─────
    python evaluation/backtest.py
"""

from __future__ import annotations

import logging
import sys
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ── Project root on sys.path ──────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.predictions import MODEL_META, load_predictions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
EVAL_DIR     = _ROOT / "evaluation"
FACTORS_FILE = _ROOT / "features" / "factors.parquet"
PLOTS_DIR    = EVAL_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Strategy parameters ───────────────────────────────────────────────────────
TOP_PCT       = 0.10    # long leg  size
BOT_PCT       = 0.10    # short leg size
TC_BPS_ONEWAY = 15.0    # one-way transaction cost in basis points

# ─────────────────────────────────────────────────────────────────────────────
# Data containers
# ─────────────────────────────────────────────────────────────────────────────

@dataclass
class BacktestResult:
    model_name:    str            # metrics are averages over seeds
    monthly:       pd.DataFrame   # index=date, cols: gross_ret, tc, net_ret, turnover, n_long, n_short
    ann_return:    float
    ann_vol:       float
    sharpe:        float
    sharpe_range:  tuple[float, float]   # lowest and highest seed
    max_drawdown:  float
    avg_turnover:  float
    avg_tc_bps:    float          # average monthly cost expressed in bps
    n_months:      int


# ─────────────────────────────────────────────────────────────────────────────
# Core backtest engine
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest(
    pred_df:      pd.DataFrame,
    factors_df:   pd.DataFrame,
    top_pct:      float = TOP_PCT,
    bot_pct:      float = BOT_PCT,
    tc_bps:       float = TC_BPS_ONEWAY,
) -> pd.DataFrame:
    """
    Construct a monthly long-short return series from model predictions.

    Parameters
    ──────────
    pred_df    : predictions DataFrame with columns
                 [date, ticker, prediction, target, test_year]
    factors_df : full factors.parquet with MultiIndex (Date, Ticker),
                 must contain 'fwd_return_raw' column
    top_pct    : fraction of universe to hold long
    bot_pct    : fraction of universe to hold short
    tc_bps     : one-way transaction cost in basis points

    Returns
    ───────
    pd.DataFrame indexed by date with columns:
        gross_ret, tc, net_ret, turnover, n_long, n_short
    """
    # ── Merge raw returns onto predictions ────────────────────────────────
    raw_ret = (
        factors_df[["fwd_return_raw"]]
        .reset_index()
        .rename(columns={"Date": "date", "Ticker": "ticker"})
    )
    raw_ret["date"] = pd.to_datetime(raw_ret["date"])

    merged = pred_df.merge(raw_ret, on=["date", "ticker"], how="left")

    missing = merged["fwd_return_raw"].isna().mean()
    if missing > 0.10:
        log.warning(
            "  %.1f%% of predictions have no matching raw return. "
            "Check that factors.parquet covers the prediction period.", missing * 100
        )

    # ── Month-by-month portfolio construction ────────────────────────────
    records: list[dict] = []
    prev_longs:  set[str] = set()
    prev_shorts: set[str] = set()

    for date, grp in merged.groupby("date"):
        grp = grp.dropna(subset=["fwd_return_raw", "prediction"])
        n = len(grp)
        if n < 20:     # need at least 20 stocks for a meaningful L/S
            continue

        n_long  = max(1, int(np.floor(n * top_pct)))
        n_short = max(1, int(np.floor(n * bot_pct)))

        ranked = grp.sort_values("prediction")
        short_stocks = set(ranked.head(n_short)["ticker"])
        long_stocks  = set(ranked.tail(n_long)["ticker"])

        long_ret  = ranked[ranked["ticker"].isin(long_stocks)]["fwd_return_raw"].mean()
        short_ret = ranked[ranked["ticker"].isin(short_stocks)]["fwd_return_raw"].mean()
        gross_ret = long_ret - short_ret

        # ── Transaction cost ────────────────────────────────────────────
        if not prev_longs and not prev_shorts:
            # First month: pay full entry cost for both legs
            turnover = 1.0
        else:
            # Fraction of each leg that changed (symmetric difference / leg size)
            long_chg  = len(long_stocks.symmetric_difference(prev_longs))
            short_chg = len(short_stocks.symmetric_difference(prev_shorts))
            long_to   = long_chg  / (2 * max(n_long,  1))
            short_to  = short_chg / (2 * max(n_short, 1))
            turnover  = (long_to + short_to) / 2     # average of two legs

        tc      = turnover * tc_bps / 10_000          # bps → decimal
        net_ret = gross_ret - tc

        records.append({
            "date"      : date,
            "gross_ret" : gross_ret,
            "tc"        : tc,
            "net_ret"   : net_ret,
            "turnover"  : turnover,
            "n_long"    : n_long,
            "n_short"   : n_short,
        })

        prev_longs  = long_stocks
        prev_shorts = short_stocks

    return pd.DataFrame(records).set_index("date").sort_index()


# ─────────────────────────────────────────────────────────────────────────────
# Performance metrics
# ─────────────────────────────────────────────────────────────────────────────

def backtest_seeds(
    model_name: str,
    by_seed:    dict[int, pd.DataFrame],
    factors_df: pd.DataFrame,
) -> BacktestResult:
    """
    Backtest every seed on its own and average the metrics.

    `monthly` is the average return across seeds.  It is for plotting only:
    its own Sharpe would be flattered by diversification between seeds.
    """
    runs = [compute_metrics(model_name, run_backtest(df, factors_df))
            for df in by_seed.values()]
    sharpes = [r.sharpe for r in runs]
    averaged = {
        f: float(np.mean([getattr(r, f) for r in runs]))
        for f in ("ann_return", "ann_vol", "sharpe", "max_drawdown",
                  "avg_turnover", "avg_tc_bps")
    }
    return BacktestResult(
        model_name   = model_name,
        monthly      = sum(r.monthly for r in runs) / len(runs),
        sharpe_range = (min(sharpes), max(sharpes)),
        n_months     = runs[0].n_months,
        **averaged,
    )


def compute_metrics(model_name: str, monthly: pd.DataFrame) -> BacktestResult:
    """
    Compute annualised performance metrics from a monthly return series.

    Annualisation factor: ×12 for returns, ×√12 for volatility.
    """
    r = monthly["net_ret"].dropna()

    ann_return   = r.mean() * 12
    ann_vol      = r.std(ddof=1) * np.sqrt(12)
    sharpe       = ann_return / ann_vol if ann_vol > 0 else np.nan
    max_drawdown = _max_drawdown(r)
    avg_turnover = monthly["turnover"].mean()
    avg_tc_bps   = monthly["tc"].mean() * 10_000   # back to bps for display

    return BacktestResult(
        model_name   = model_name,
        monthly      = monthly,
        ann_return   = ann_return,
        ann_vol      = ann_vol,
        sharpe       = sharpe,
        sharpe_range = (sharpe, sharpe),
        max_drawdown = max_drawdown,
        avg_turnover = avg_turnover,
        avg_tc_bps   = avg_tc_bps,
        n_months     = len(r),
    )


def _max_drawdown(returns: pd.Series) -> float:
    """Maximum peak-to-trough loss on the cumulative return curve."""
    cum   = (1 + returns).cumprod()
    peak  = cum.cummax()
    dd    = (cum - peak) / peak
    return float(dd.min())


def cumulative_returns(monthly: pd.DataFrame) -> pd.Series:
    """Cumulative net return series (starts at 1.0)."""
    return (1 + monthly["net_ret"]).cumprod()


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor" : "white",
        "axes.facecolor"   : "white",
        "axes.grid"        : True,
        "grid.alpha"       : 0.3,
        "axes.spines.top"  : False,
        "axes.spines.right": False,
        "font.size"        : 11,
    })


def plot_cumulative_returns(
    results: dict[str, BacktestResult],
    save_path: Path,
) -> None:
    """Cumulative return curves for all models on a single axes."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 5))

    for name, res in results.items():
        meta = MODEL_META.get(name, {"label": name, "color": "grey", "ls": "-"})
        cum  = cumulative_returns(res.monthly)
        ax.plot(cum.index, cum.values,
                color=meta["color"], ls=meta["ls"], lw=2.0,
                label=f"{meta['label']}  (SR={res.sharpe:.2f})")

    ax.axhline(1.0, color="black", lw=0.8, ls=":")

    # Shade crisis periods
    ymin, ymax = ax.get_ylim()
    for start, end, label in [("2020-02-01", "2020-04-30", "COVID-19"),
                               ("2022-01-01", "2022-12-31", "Rate hikes")]:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                   alpha=0.10, color="red")
        ax.text(pd.Timestamp(start), ymax * 0.97, label,
                fontsize=8, color="red", alpha=0.7)

    ax.set_title(
        f"Cumulative Long-Short Returns (Top/Bottom {TOP_PCT:.0%})\n"
        f"After {TC_BPS_ONEWAY:.0f} bps one-way transaction cost",
        fontsize=12,
    )
    ax.set_ylabel("Cumulative return (1 = start)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", fontsize=10)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved → %s", save_path.name)


def plot_drawdowns(
    results: dict[str, BacktestResult],
    save_path: Path,
) -> None:
    """Drawdown curves (peak-to-trough) for all models."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 4))

    for name, res in results.items():
        meta = MODEL_META.get(name, {"label": name, "color": "grey", "ls": "-"})
        cum  = cumulative_returns(res.monthly)
        peak = cum.cummax()
        dd   = (cum - peak) / peak
        ax.plot(dd.index, dd.values * 100,
                color=meta["color"], ls=meta["ls"], lw=1.8,
                label=f"{meta['label']}  (max={res.max_drawdown:.1%})")
        ax.fill_between(dd.index, dd.values * 100, 0,
                        alpha=0.08, color=meta["color"])

    ax.axhline(0, color="black", lw=0.8)
    ax.set_title("Drawdown from Peak  (Long-Short Portfolio)", fontsize=12)
    ax.set_ylabel("Drawdown (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="lower left", fontsize=10)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved → %s", save_path.name)


def plot_monthly_returns_bar(
    result: BacktestResult,
    save_path: Path,
) -> None:
    """Bar chart of monthly net returns coloured green/red by sign."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 4))

    r = result.monthly["net_ret"] * 100   # → percent
    colors = ["#2ecc71" if v >= 0 else "#e74c3c" for v in r]
    ax.bar(r.index, r.values, color=colors, width=20, alpha=0.8)
    ax.axhline(0, color="black", lw=0.8)

    meta = MODEL_META.get(result.model_name, {"label": result.model_name})
    ax.set_title(
        f"{meta['label']} — Monthly Net Returns (%)\n"
        f"Ann. Return={result.ann_return:.1%}  Sharpe={result.sharpe:.2f}  "
        f"Max DD={result.max_drawdown:.1%}",
        fontsize=11,
    )
    ax.set_ylabel("Monthly return (%)")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved → %s", save_path.name)


# ─────────────────────────────────────────────────────────────────────────────
# Summary table
# ─────────────────────────────────────────────────────────────────────────────

def print_performance_table(results: dict[str, BacktestResult]) -> None:
    hdr = (f"{'Model':<18}  {'Ann.Ret':>8}  {'Ann.Vol':>8}  "
           f"{'Sharpe':>7}  {'(seed range)':>14}  {'MaxDD':>8}  "
           f"{'Turnover':>9}  {'Avg TC':>7}  {'N':>5}")
    sep = "─" * len(hdr)

    print(f"\n{sep}")
    print("  BACKTEST RESULTS — LONG-SHORT PORTFOLIO (OUT-OF-SAMPLE)")
    print(f"  Top/Bottom {TOP_PCT:.0%} | TC={TC_BPS_ONEWAY:.0f} bps one-way")
    print(sep)
    print(f"  {hdr}")
    print(f"  {sep}")

    for name, res in results.items():
        label = MODEL_META.get(name, {}).get("label", name)
        print(
            f"  {label:<18}  "
            f"{res.ann_return:>8.2%}  "
            f"{res.ann_vol:>8.2%}  "
            f"{res.sharpe:>7.3f}  "
            f"({res.sharpe_range[0]:>5.2f} – {res.sharpe_range[1]:>4.2f})  "
            f"{res.max_drawdown:>8.2%}  "
            f"{res.avg_turnover:>9.1%}  "
            f"{res.avg_tc_bps:>6.1f}bp  "
            f"{res.n_months:>5}"
        )

    print(f"  {sep}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run_backtest_analysis() -> dict[str, BacktestResult]:
    """
    Load all prediction files and factors, run backtest, generate outputs.

    Returns
    ───────
    dict mapping model_name → BacktestResult
    """
    # ── Load raw returns from factors.parquet ─────────────────────────────
    if not FACTORS_FILE.exists():
        log.error("factors.parquet not found at %s", FACTORS_FILE)
        log.error("Run python features/compute_factors.py first.")
        return {}

    log.info("Loading factors (for raw return data) …")
    factors_df = pd.read_parquet(FACTORS_FILE, columns=["fwd_return_raw"])
    log.info("  Loaded %s rows", f"{len(factors_df):,}")

    # ── Run backtest for each model ───────────────────────────────────────
    results: dict[str, BacktestResult] = {}

    for name in MODEL_META:
        by_seed = load_predictions(name)
        if by_seed is None:
            continue

        log.info("Running backtest: %s  (%d seeds) …", name, len(by_seed))
        result = backtest_seeds(name, by_seed, factors_df)
        results[name] = result

        log.info(
            "  %-8s  Ann.Ret=%.2f%%  Sharpe=%.3f  MaxDD=%.2f%%  "
            "Turnover=%.1f%%",
            name,
            result.ann_return * 100,
            result.sharpe,
            result.max_drawdown * 100,
            result.avg_turnover * 100,
        )

    if not results:
        log.error("No results — run python run_experiment.py first.")
        return {}

    # ── Print performance table ───────────────────────────────────────────
    print_performance_table(results)

    # ── Plots ─────────────────────────────────────────────────────────────
    log.info("Generating plots …")

    plot_cumulative_returns(
        results,
        PLOTS_DIR / "cumulative_returns.png",
    )
    plot_drawdowns(
        results,
        PLOTS_DIR / "drawdowns.png",
    )

    # Monthly bar chart for each model individually
    for name, res in results.items():
        plot_monthly_returns_bar(
            res,
            PLOTS_DIR / f"monthly_returns_{name}.png",
        )

    log.info("All plots saved to %s", PLOTS_DIR)
    return results


if __name__ == "__main__":
    run_backtest_analysis()
