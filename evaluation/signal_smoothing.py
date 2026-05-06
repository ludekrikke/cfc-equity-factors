"""
signal_smoothing.py
───────────────────
Post-hoc signal smoothing to reduce portfolio turnover.

Background
──────────
The CfC model trained with MSE achieves a good Sharpe ratio (1.05) but
generates relatively high monthly turnover (58.2%), adding ~105 bps of
annualised transaction cost drag at 15 bps one-way.

An attempt to reduce turnover by adding a turnover penalty directly into
the training loss failed: the penalty required switching from random
mini-batch training to chronological cross-sectional batches, which
degraded IC by 34% and paradoxically *increased* turnover (the weakened
signal was noisier, not smoother).

Standard practice in professional quant equity is to control turnover
at the *portfolio construction* stage, not the training stage.  The
simplest version is linear signal blending:

    score_t = λ × model_output_t + (1 − λ) × score_{t−1}

This one-period exponential blend is applied per-ticker in chronological
order after training is complete.  It is:
  • Free — no retraining required
  • Transparent — one interpretable hyperparameter (λ)
  • Bias-free — uses only past model outputs, no lookahead
  • Controllable — larger λ → faster, noisier;  smaller λ → smoother

λ sensitivity
─────────────
We sweep λ ∈ {1.0, 0.8, 0.7, 0.6, 0.5} and report the full IC and
backtest metrics for each, so the optimal λ can be selected.

λ = 1.0  → no smoothing (original model output)
λ = 0.7  → 70% new signal, 30% prior month   ← expected sweet spot
λ = 0.5  → equal blend; equivalent to 2-month moving average

Outputs
───────
  evaluation/predictions_cfc_smooth_{λ}.parquet  for each λ
  Printed comparison table to stdout

Usage
─────
    python evaluation/signal_smoothing.py
    python evaluation/signal_smoothing.py --source cfc --lambdas 0.7 0.6
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

# ── Project root on sys.path ──────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

EVAL_DIR     = _ROOT / "evaluation"
FACTORS_FILE = _ROOT / "features" / "factors.parquet"

# Lambdas to sweep (λ=1.0 is no smoothing, included as reference)
DEFAULT_LAMBDAS = [1.0, 0.8, 0.7, 0.6, 0.5]


# ─────────────────────────────────────────────────────────────────────────────
# Core smoothing
# ─────────────────────────────────────────────────────────────────────────────

def smooth_predictions(
    df:     pd.DataFrame,
    lam:    float,
) -> pd.DataFrame:
    """
    Apply one-period exponential blending to model predictions, per ticker.

        score_t = λ × model_t + (1 − λ) × score_{t−1}

    For the first available month of each ticker, score_0 = model_0
    (no prior month exists, so the original score is used unchanged).

    Parameters
    ──────────
    df  : DataFrame with columns [date, ticker, prediction, target, test_year]
          sorted by ticker, then date (enforced internally)
    lam : blend parameter λ in (0, 1].  λ=1.0 → no smoothing.

    Returns
    ───────
    df with 'prediction' column replaced by smoothed scores.
    """
    if not (0.0 < lam <= 1.0):
        raise ValueError(f"λ must be in (0, 1], got {lam}")

    if lam == 1.0:
        return df.copy()   # identity

    out = df.copy().sort_values(["ticker", "date"])

    # Vectorised one-period blend using groupby shift
    prev_pred = out.groupby("ticker")["prediction"].shift(1)

    # First month per ticker: no prior → keep original score
    has_prev = prev_pred.notna()
    out.loc[has_prev, "prediction"] = (
        lam * out.loc[has_prev, "prediction"]
        + (1.0 - lam) * prev_pred[has_prev]
    )
    # (Rows without a prior month are unchanged — already set)

    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


# ─────────────────────────────────────────────────────────────────────────────
# Turnover and IC helpers (inline, no dependency on backtest.py)
# ─────────────────────────────────────────────────────────────────────────────

TOP_PCT = 0.10
BOT_PCT = 0.10
TC_BPS  = 15.0   # one-way basis points


def _monthly_turnover_and_return(
    df:          pd.DataFrame,
    raw_wide:    pd.DataFrame,   # rows=date, cols=ticker, values=fwd_return_raw
) -> tuple[pd.Series, pd.Series, float]:
    """
    Compute month-by-month long-short returns and turnover.

    Parameters
    ──────────
    df        : predictions DataFrame (date, ticker, prediction, target)
    raw_wide  : pivot of fwd_return_raw — rows=date, cols=ticker
                Built once outside the λ loop for efficiency.

    Returns
    ───────
    (monthly_net_return, monthly_gross_return, avg_monthly_turnover)
    """
    dates = sorted(df["date"].unique())

    prev_long:  set[str] = set()
    prev_short: set[str] = set()

    gross_rets: list[float] = []
    net_rets:   list[float] = []
    turnovers:  list[float] = []
    ret_dates:  list        = []

    for date in dates:
        cross = df[df["date"] == date]
        n     = len(cross)
        if n < 20:
            continue

        if date not in raw_wide.index:
            continue

        n_leg  = max(1, int(np.ceil(n * TOP_PCT)))
        ranked = cross.sort_values("prediction")
        longs  = set(ranked.iloc[-n_leg:]["ticker"])
        shorts = set(ranked.iloc[:n_leg]["ticker"])

        date_ret = raw_wide.loc[date]   # Series indexed by ticker

        def _leg_ret(tickers: set[str]) -> float:
            valid = date_ret[list(tickers & set(date_ret.index))].dropna()
            return float(valid.mean()) if len(valid) > 0 else 0.0

        gross = _leg_ret(longs) - _leg_ret(shorts)

        # Turnover
        if not prev_long and not prev_short:
            turnover = 1.0
        else:
            changed  = (len(longs.symmetric_difference(prev_long))
                        + len(shorts.symmetric_difference(prev_short)))
            turnover = min(changed / (4 * n_leg), 1.0)

        net = gross - turnover * TC_BPS / 10_000

        gross_rets.append(gross)
        net_rets.append(net)
        turnovers.append(turnover)
        ret_dates.append(date)

        prev_long  = longs
        prev_short = shorts

    idx = pd.DatetimeIndex(ret_dates)
    return (
        pd.Series(net_rets,   index=idx, name="net"),
        pd.Series(gross_rets, index=idx, name="gross"),
        float(np.mean(turnovers)),
    )


def _metrics(r: pd.Series) -> dict:
    ann_ret = r.mean() * 12
    ann_vol = r.std()  * np.sqrt(12)
    sharpe  = ann_ret / ann_vol if ann_vol > 0 else np.nan
    cum     = (1 + r).cumprod()
    dd      = (cum / cum.cummax() - 1).min()
    return {"ann_ret": ann_ret, "ann_vol": ann_vol, "sharpe": sharpe, "max_dd": dd}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run_smoothing_sweep(
    source_model: str  = "cfc",
    lambdas:      list[float] = None,
) -> None:
    if lambdas is None:
        lambdas = DEFAULT_LAMBDAS

    # ── Load source predictions ───────────────────────────────────────────
    src_path = EVAL_DIR / f"predictions_{source_model}.parquet"
    if not src_path.exists():
        log.error("Source file not found: %s", src_path)
        log.error("Run: python run_experiment.py --models %s", source_model)
        sys.exit(1)

    df_src = pd.read_parquet(src_path)
    df_src["date"] = pd.to_datetime(df_src["date"])
    log.info("Loaded %s: %s rows  %s → %s",
             source_model, f"{len(df_src):,}",
             df_src["date"].min().date(), df_src["date"].max().date())

    # ── Load raw returns and pivot once (shared across all λ) ────────────
    log.info("Loading raw returns from factors.parquet …")
    factors = pd.read_parquet(FACTORS_FILE, columns=["fwd_return_raw"])
    # Unstack Ticker level → wide DataFrame: rows=date, cols=ticker
    raw_wide = factors["fwd_return_raw"].unstack(level=-1)
    raw_wide.index = pd.to_datetime(raw_wide.index)
    log.info("  Raw returns pivot: %d dates × %d tickers",
             len(raw_wide), raw_wide.shape[1])

    # ── Sweep λ ──────────────────────────────────────────────────────────
    records = []

    for lam in lambdas:
        log.info("Processing λ=%.1f …", lam)

        df_sm = smooth_predictions(df_src, lam)

        # Save parquet with clean filename (dots → 'p' to avoid filesystem issues)
        out_name = f"predictions_{source_model}_smooth_{str(lam).replace('.', 'p')}.parquet"
        out_path = EVAL_DIR / out_name
        df_sm.to_parquet(out_path, engine="pyarrow", compression="snappy")

        # IC — compute per month via groupby, suppress include_groups warning
        def _month_ic(g: pd.DataFrame) -> float:
            if len(g) < 10:
                return np.nan
            r, _ = spearmanr(g["prediction"], g["target"])
            return float(r) if not np.isnan(r) else np.nan

        ic_vals = (
            df_sm.groupby("date")[["prediction", "target"]]
            .apply(_month_ic)
            .dropna()
        )
        mean_ic = float(ic_vals.mean())
        std_ic  = float(ic_vals.std(ddof=1))
        icir    = mean_ic / std_ic if std_ic > 0 else np.nan

        # Backtest
        net_r, _, avg_to = _monthly_turnover_and_return(df_sm, raw_wide)
        m = _metrics(net_r)
        avg_tc_bps = avg_to * TC_BPS

        records.append({
            "lambda":   lam,
            "mean_ic":  mean_ic,
            "icir":     icir,
            "ann_ret":  m["ann_ret"],
            "ann_vol":  m["ann_vol"],
            "sharpe":   m["sharpe"],
            "max_dd":   m["max_dd"],
            "turnover": avg_to,
            "tc_bps":   avg_tc_bps,
        })

    # ── Print summary table ───────────────────────────────────────────────
    sep = "─" * 90
    print(f"\n{sep}")
    print(f"  SIGNAL SMOOTHING SWEEP  |  source: {source_model}  |  λ = blend weight on current signal")
    print(f"  score_t = λ × model_t + (1−λ) × score_{{t−1}}")
    print(sep)
    print(f"  {'λ':>5}  {'Mean IC':>8}  {'ICIR':>6}  "
          f"{'Ann.Ret':>8}  {'Ann.Vol':>8}  {'Sharpe':>7}  "
          f"{'MaxDD':>8}  {'Turnover':>9}  {'Avg TC':>7}")
    print(f"  {sep}")

    best_sharpe = max(r["sharpe"] for r in records)
    for r in records:
        marker = " ◄ best Sharpe" if abs(r["sharpe"] - best_sharpe) < 1e-6 else ""
        print(
            f"  {r['lambda']:>5.1f}  "
            f"{r['mean_ic']:>8.4f}  "
            f"{r['icir']:>6.3f}  "
            f"{r['ann_ret']:>7.2%}  "
            f"{r['ann_vol']:>7.2%}  "
            f"{r['sharpe']:>7.3f}  "
            f"{r['max_dd']:>7.2%}  "
            f"{r['turnover']:>8.1%}  "
            f"{r['tc_bps']:>6.1f}bp"
            f"{marker}"
        )

    print(f"  {sep}")
    print(f"  IC cost of smoothing: "
          f"λ=1.0 IC {records[0]['mean_ic']:.4f} → "
          f"λ={records[-1]['lambda']:.1f} IC {records[-1]['mean_ic']:.4f}  "
          f"(Δ = {records[-1]['mean_ic'] - records[0]['mean_ic']:+.4f})")
    print(f"  TC saving from smoothing: "
          f"λ=1.0 turnover {records[0]['turnover']:.1%} → "
          f"λ={records[-1]['lambda']:.1f} turnover {records[-1]['turnover']:.1%}  "
          f"(Δ = {records[-1]['turnover'] - records[0]['turnover']:+.1%})")
    print(f"{sep}\n")

    # ── Identify and log best λ ───────────────────────────────────────────
    best = max(records, key=lambda r: r["sharpe"])
    log.info(
        "Best λ = %.1f  |  Sharpe=%.3f  Turnover=%.1f%%  Mean_IC=%.4f",
        best["lambda"], best["sharpe"], best["turnover"] * 100, best["mean_ic"],
    )
    log.info(
        "Smoothed parquet files saved to %s  (use in backtest.py by adding to MODEL_META)",
        EVAL_DIR,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Sweep signal smoothing λ values for a given model's predictions."
    )
    parser.add_argument(
        "--source", default="cfc",
        help="Source model name (default: cfc)"
    )
    parser.add_argument(
        "--lambdas", nargs="+", type=float, default=DEFAULT_LAMBDAS,
        help=f"λ values to sweep (default: {DEFAULT_LAMBDAS})"
    )
    args = parser.parse_args()
    run_smoothing_sweep(source_model=args.source, lambdas=args.lambdas)
