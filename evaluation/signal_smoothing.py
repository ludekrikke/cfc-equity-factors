"""
signal_smoothing.py
───────────────────
Blends each month's scores with last month's to reduce turnover:

    score_t = λ × model_t + (1 − λ) × model_{t−1}

λ = 1 means no smoothing.  Only the previous month's raw model output is
used, so this is a two-month blend and not a recursive average.  With small
λ the score is mostly last month's output.

How λ is chosen
───────────────
For each test year, λ is the value with the best net Sharpe ratio on the
validation years up to the year before it.  Those predictions come from
run_experiment.py (split == "val") and end before the test year starts, so
no test data is involved.  All models use the same grid and the same rule.

Picking the λ with the best Sharpe over 2016–2024 and then reporting that
Sharpe, as an earlier version did, overstates performance.  --sweep still
prints the full table, for description only.

Usage
─────
    python evaluation/signal_smoothing.py
    python evaluation/signal_smoothing.py --models cfc --sweep
"""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# ── Project root on sys.path ──────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.backtest import FACTORS_FILE, backtest_seeds, run_backtest
from evaluation.ic_analysis import compute_ic_stats, mean_ic_over_seeds
from evaluation.predictions import MODEL_META, SIZE_ONLY, load_predictions

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

LAMBDAS = [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1]


def smooth_predictions(df: pd.DataFrame, lam: float | dict[int, float]) -> pd.DataFrame:
    """
    Blend each prediction with the same stock's previous month.

    df  : columns [date, ticker, prediction, target, test_year]
    lam : one λ in (0, 1], or {test_year: λ}

    A stock's first month has nothing to blend with and is left unchanged.
    """
    out  = df.sort_values(["ticker", "date"]).copy()
    lams = out["test_year"].map(lam) if isinstance(lam, dict) else lam
    if not np.all((np.asarray(lams) > 0) & (np.asarray(lams) <= 1)):
        raise ValueError(f"λ must be in (0, 1], got {lam}")

    previous = out.groupby("ticker")["prediction"].shift(1)
    blended  = lams * out["prediction"] + (1 - lams) * previous
    out["prediction"] = blended.fillna(out["prediction"])
    return out.sort_values(["date", "ticker"]).reset_index(drop=True)


def choose_lambdas(
    val_by_seed: dict[int, pd.DataFrame],
    factors_df:  pd.DataFrame,
) -> dict[int, float]:
    """
    {test_year: λ}, each chosen on validation months before that test year.

    Sharpe is averaged over seeds so that one run does not decide λ.
    """
    net = {
        lam: pd.concat(
            [run_backtest(smooth_predictions(df, lam), factors_df)["net_ret"]
             for df in val_by_seed.values()], axis=1)
        for lam in LAMBDAS
    }
    test_years = sorted(next(iter(val_by_seed.values()))["test_year"].unique())

    chosen = {}
    for year in test_years:
        def _past_sharpe(lam: float) -> float:
            past = net[lam].loc[: f"{year - 1}-12-31"]
            return (past.mean() / past.std()).mean()
        chosen[int(year)] = max(LAMBDAS, key=_past_sharpe)
    return chosen


def smoothed_test_predictions(
    name: str, factors_df: pd.DataFrame
) -> tuple[dict[int, pd.DataFrame], dict[int, float]]:
    """Test predictions smoothed with the λ chosen for each year, and those λ."""
    lambdas = choose_lambdas(load_predictions(name, "val"), factors_df)
    test    = load_predictions(name, "test")
    return {s: smooth_predictions(df, lambdas) for s, df in test.items()}, lambdas


def print_sweep(name: str, factors_df: pd.DataFrame) -> None:
    """Test-period result for every λ. Descriptive: do not pick λ from this."""
    test = load_predictions(name, "test")
    print(f"\n  {MODEL_META[name]['label']}: test period by λ (not used to choose λ)")
    print(f"  {'λ':>4}  {'Mean IC':>8}  {'Sharpe':>7}  {'Turnover':>8}  {'MaxDD':>7}")
    for lam in LAMBDAS:
        smoothed = {s: smooth_predictions(df, lam) for s, df in test.items()}
        ic  = compute_ic_stats(mean_ic_over_seeds(smoothed))["mean_ic"]
        res = backtest_seeds(name, smoothed, factors_df)
        print(f"  {lam:>4.1f}  {ic:>8.4f}  {res.sharpe:>7.2f}  "
              f"{res.avg_turnover:>8.1%}  {res.max_drawdown:>7.1%}")


def main(models: list[str], sweep: bool) -> None:
    factors_df = pd.read_parquet(FACTORS_FILE, columns=["fwd_return_raw"])
    for name in models:
        smoothed, lambdas = smoothed_test_predictions(name, factors_df)
        res = backtest_seeds(name, smoothed, factors_df)
        ic  = compute_ic_stats(mean_ic_over_seeds(smoothed))
        print(f"\n{MODEL_META[name]['label']}")
        print("  λ by test year: " + "  ".join(f"{y}:{l}" for y, l in lambdas.items()))
        print(f"  IC={ic['mean_ic']:.4f}  Sharpe={res.sharpe:.2f}  "
              f"Turnover={res.avg_turnover:.1%}  MaxDD={res.max_drawdown:.1%}")
        if sweep:
            print_sweep(name, factors_df)


if __name__ == "__main__":
    all_models = [m for m in MODEL_META if m != SIZE_ONLY]
    parser = argparse.ArgumentParser(description="Smooth model scores to cut turnover.")
    parser.add_argument("--models", nargs="+", choices=all_models, default=all_models)
    parser.add_argument("--sweep", action="store_true",
                        help="Also print test-period results for every λ")
    args = parser.parse_args()
    main(args.models, args.sweep)
