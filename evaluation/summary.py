"""
summary.py
──────────
Every number in the README's results section, from the saved predictions.

Covers the model comparison with and without smoothing, the size-only
benchmark, how much of each model's signal is left once size is removed, and
paired tests of CfC against LSTM and against size-only.

Output
──────
  evaluation/results.md

Usage
─────
    python evaluation/summary.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from evaluation.backtest import FACTORS_FILE, BacktestResult, backtest_seeds
from evaluation.ic_analysis import (
    compute_ic_stats, compute_monthly_ic, mean_ic_over_seeds,
)
from evaluation.predictions import MODEL_META, SIZE_ONLY, load_predictions
from evaluation.regime_analysis import REGIME_HIGH_COL, build_regime_labels, load_vix
from evaluation.signal_smoothing import smoothed_test_predictions

log = logging.getLogger(__name__)

OUT_FILE = _ROOT / "evaluation" / "results.md"


def remove_factors(df: pd.DataFrame, factors: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    """Replace each month's scores by the residual after regressing on `cols`."""
    merged = df.join(factors[cols].rename_axis(["date", "ticker"]), on=["date", "ticker"])

    def _residual(month: pd.DataFrame) -> pd.Series:
        X = np.column_stack([np.ones(len(month)), month[cols]])
        beta, *_ = np.linalg.lstsq(X, month["prediction"], rcond=None)
        return month["prediction"] - X @ beta

    residual = pd.concat([_residual(m) for _, m in merged.groupby("date")])
    return df.assign(prediction=residual)


def _paired(a: pd.Series, b: pd.Series) -> tuple[float, float]:
    diff = (a - b).dropna()
    return diff.mean(), stats.ttest_1samp(diff, 0).pvalue


def _p(value: float) -> str:
    return "<0.001" if value < 0.001 else f"{value:.3f}"


def _table(header: list[str], rows: list[list[str]]) -> str:
    lines = [header, ["---"] * len(header), *rows]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def main() -> None:
    factors = pd.read_parquet(FACTORS_FILE)
    models  = [m for m in MODEL_META if load_predictions(m) is not None]
    trained = [m for m in models if m != SIZE_ONLY]

    raw      = {m: load_predictions(m) for m in models}
    smoothed = {}
    lambdas  = {}
    for m in trained:
        smoothed[m], lambdas[m] = smoothed_test_predictions(m, factors)

    out = ["<!-- Written by evaluation/summary.py. Do not edit by hand. -->"]
    ics: dict[str, dict[str, pd.Series]]        = {}
    backtests: dict[str, dict[str, BacktestResult]] = {}

    # ── Performance ───────────────────────────────────────────────────────
    for title, preds in [("Raw", raw), ("Smoothed", smoothed)]:
        preds = {**preds, SIZE_ONLY: raw[SIZE_ONLY]}
        ics[title]       = {m: mean_ic_over_seeds(p) for m, p in preds.items()}
        backtests[title] = {m: backtest_seeds(m, p, factors) for m, p in preds.items()}
        rows = []
        for m in preds:
            ic, bt  = compute_ic_stats(ics[title][m]), backtests[title][m]
            seed_ic = [compute_monthly_ic(df).mean() for df in preds[m].values()]
            many    = len(seed_ic) > 1
            rows.append([
                MODEL_META[m]["label"],
                f"{ic['mean_ic']:.4f}",
                f"{min(seed_ic):.4f} to {max(seed_ic):.4f}" if many else "–",
                _p(ic["p_value"]),
                f"{bt.sharpe:.2f}",
                f"{bt.sharpe_range[0]:.2f} to {bt.sharpe_range[1]:.2f}" if many else "–",
                f"{bt.ann_return:.1%}", f"{bt.max_drawdown:.1%}", f"{bt.avg_turnover:.0%}",
            ])
        out += [f"\n### {title} scores\n", _table(
            ["Model", "Mean IC", "IC, seed range", "p (IC = 0)", "Sharpe",
             "Sharpe, seed range", "Return", "Max drawdown", "Turnover"], rows)]

    years = sorted(next(iter(lambdas.values())))
    out += ["\n### λ chosen for each test year\n", _table(
        ["Model", *map(str, years)],
        [[MODEL_META[m]["label"], *(str(lambdas[m][y]) for y in years)] for m in trained])]

    # ── What is left without size ─────────────────────────────────────────
    rows = []
    for title, preds in [("raw", raw), ("smoothed", smoothed)]:
        for m in trained:
            row = [f"{MODEL_META[m]['label']}, {title}"]
            for cols in (["size_z"], ["size_z", "low_vol_z"]):
                ic = compute_ic_stats(mean_ic_over_seeds(
                    {s: remove_factors(df, factors, cols) for s, df in preds[m].items()}))
                row += [f"{ic['mean_ic']:.4f}", _p(ic["p_value"])]
            bt = backtests[title.capitalize()]
            corr = bt[m].monthly["net_ret"].corr(bt[SIZE_ONLY].monthly["net_ret"])
            rows.append([*row, f"{corr:.2f}"])
    out += ["\n### IC after removing size\n", _table(
        ["Model", "IC without size", "p", "IC without size and volatility", "p",
         "Return correlation with size-only"], rows)]

    # ── Paired tests ──────────────────────────────────────────────────────
    rows = []
    for title in ("Raw", "Smoothed"):
        for other in ("lstm", "linear", SIZE_ONLY):
            d_ic, p_ic   = _paired(ics[title]["cfc"], ics[title][other])
            d_ret, p_ret = _paired(backtests[title]["cfc"].monthly["net_ret"],
                                   backtests[title][other].monthly["net_ret"])
            rows.append([f"CfC minus {MODEL_META[other]['label']}, {title.lower()}",
                         f"{d_ic:+.4f}", _p(p_ic), f"{d_ret * 12:+.1%}", _p(p_ret)])
    out += ["\n### CfC against the alternatives (paired by month)\n", _table(
        ["Comparison", "IC difference", "p", "Annual return difference", "p"], rows)]

    # ── Volatility regimes ────────────────────────────────────────────────
    high = build_regime_labels(load_vix())[REGIME_HIGH_COL].reindex(ics["Raw"]["cfc"].index)
    rows = []
    for m in models:
        ic = ics["Raw"][m]
        rows.append([MODEL_META[m]["label"], f"{ic[high].mean():.4f}", f"{ic[~high].mean():.4f}",
                     f"{stats.ttest_ind(ic[high], ic[~high], equal_var=False).pvalue:.2f}"])
    lead = ics["Raw"]["cfc"] - ics["Raw"]["lstm"]
    out += ["\n### IC by volatility regime, raw scores\n", _table(
        ["Model", f"VIX ≥ 20 ({high.sum()} months)", f"VIX < 20 ({(~high).sum()} months)",
         "p (high = low)"], rows),
        f"\nCfC's lead over LSTM is {lead[high].mean():+.4f} in high-VIX months "
        f"(p = {stats.ttest_1samp(lead[high], 0).pvalue:.2f}) and {lead[~high].mean():+.4f} in "
        f"low-VIX months (p = {stats.ttest_1samp(lead[~high], 0).pvalue:.2f}). The two leads "
        f"differ with p = {stats.ttest_ind(lead[high], lead[~high], equal_var=False).pvalue:.2f}."]

    # ── By year ───────────────────────────────────────────────────────────
    by_year = pd.DataFrame({m: backtests["Raw"][m].monthly["net_ret"] for m in models})
    by_year = by_year.groupby(by_year.index.year).sum()
    out += ["\n### Net return by year, raw scores (sum of monthly returns)\n", _table(
        ["Year", *(MODEL_META[m]["label"] for m in models)],
        [[str(y), *(f"{v:+.1%}" for v in r)] for y, r in zip(by_year.index, by_year.values)])]

    text = "\n".join(out) + "\n"
    OUT_FILE.write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
