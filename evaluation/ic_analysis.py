"""
ic_analysis.py
──────────────
Information Coefficient (IC) analysis for all walk-forward prediction files.

The IC is the Spearman rank correlation between the model's predicted scores
and the realised cross-sectional returns at each month-end.  It is the
primary evaluation metric used by professional quant equity researchers.

Metrics computed (ref: project_plan.md §6)
──────────────────────────────────────────
  mean_ic      — average monthly IC across the test period
  std_ic       — volatility of monthly IC
  icir         — IC Information Ratio = mean_ic / std_ic
                 (measures consistency; target > 0.5 for publishable result)
  t_stat       — two-sided t-test: H0 = mean IC == 0
  pct_positive — fraction of months with positive IC
  n_months     — number of months in the OOS evaluation

Outputs
───────
  evaluation/plots/ic_timeseries.png    — monthly IC over time, all models
  evaluation/plots/ic_rolling12.png     — 12-month rolling mean IC
  evaluation/plots/ic_distribution.png  — IC histogram per model
  Printed comparison table to stdout

Usage
─────
    python evaluation/ic_analysis.py
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
from scipy import stats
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

# ── Paths ─────────────────────────────────────────────────────────────────────
EVAL_DIR  = _ROOT / "evaluation"
PLOTS_DIR = EVAL_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)

# ── Model display config ──────────────────────────────────────────────────────
MODEL_META = {
    "linear":     {"label": "Linear Baseline",    "color": "#888888", "ls": "--"},
    "lstm":        {"label": "LSTM Baseline",      "color": "#2196F3", "ls": "-."},
    "cfc":         {"label": "CfC (MSE)",          "color": "#E91E63", "ls": "-"},
    "cfc_hybrid":  {"label": "CfC + Turnover Loss","color": "#FF9800", "ls": "-"},
}


# ─────────────────────────────────────────────────────────────────────────────
# Core IC computation
# ─────────────────────────────────────────────────────────────────────────────

def compute_monthly_ic(df: pd.DataFrame) -> pd.Series:
    """
    Compute Spearman IC between model predictions and targets for each month.

    At each month T, IC = Spearman_corr(predictions[T], targets[T])
    where the correlation is taken cross-sectionally across all stocks.

    Parameters
    ──────────
    df : DataFrame with columns ['date', 'prediction', 'target']

    Returns
    ───────
    pd.Series indexed by date, values = monthly IC
    """
    def _ic_for_month(group: pd.DataFrame) -> float:
        if len(group) < 10:   # need at least 10 stocks for a meaningful IC
            return np.nan
        ic, _ = spearmanr(group["prediction"], group["target"])
        return float(ic) if not np.isnan(ic) else np.nan

    return (
        df.groupby("date")
          .apply(_ic_for_month)
          .rename("ic")
          .sort_index()
          .dropna()
    )


def compute_ic_stats(ic_series: pd.Series) -> dict:
    """
    Aggregate a monthly IC series into the standard quant reporting metrics.

    Returns
    ───────
    dict with keys: mean_ic, std_ic, icir, t_stat, p_value,
                    pct_positive, n_months, min_ic, max_ic
    """
    ic = ic_series.dropna()
    n  = len(ic)

    if n < 2:
        return {k: np.nan for k in
                ["mean_ic","std_ic","icir","t_stat","p_value",
                 "pct_positive","n_months","min_ic","max_ic"]}

    mean_ic = ic.mean()
    std_ic  = ic.std(ddof=1)
    icir    = mean_ic / std_ic if std_ic > 0 else np.nan
    t_stat  = mean_ic / (std_ic / np.sqrt(n))
    p_value = 2 * stats.t.sf(abs(t_stat), df=n - 1)

    return {
        "mean_ic"     : mean_ic,
        "std_ic"      : std_ic,
        "icir"        : icir,
        "t_stat"      : t_stat,
        "p_value"     : p_value,
        "pct_positive": (ic > 0).mean(),
        "n_months"    : n,
        "min_ic"      : ic.min(),
        "max_ic"      : ic.max(),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Loading helpers
# ─────────────────────────────────────────────────────────────────────────────

def load_predictions(model_name: str) -> pd.DataFrame | None:
    path = EVAL_DIR / f"predictions_{model_name}.parquet"
    if not path.exists():
        log.warning("  %s not found — skipping.", path.name)
        return None
    df = pd.read_parquet(path)
    df["date"] = pd.to_datetime(df["date"])
    log.info("  Loaded %-8s  %s rows  %s → %s",
             model_name,
             f"{len(df):,}",
             df["date"].min().date(),
             df["date"].max().date())
    return df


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


def plot_ic_timeseries(
    ic_dict: dict[str, pd.Series],
    save_path: Path,
) -> None:
    """Monthly IC time series for all models on a single axes."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 5))

    for name, ic_series in ic_dict.items():
        meta = MODEL_META.get(name, {"label": name, "color": "grey", "ls": "-"})
        ax.plot(ic_series.index, ic_series.values,
                color=meta["color"], ls=meta["ls"],
                lw=0.8, alpha=0.6, label="_nolegend_")
        # Bold 12-month rolling mean on top
        roll = ic_series.rolling(12, min_periods=6).mean()
        ax.plot(roll.index, roll.values,
                color=meta["color"], lw=2.0, label=meta["label"])

    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.axhline(0.03, color="green", lw=0.8, ls=":", alpha=0.5,
               label="IC=0.03 (good)")
    ax.set_title("Monthly IC — Out-of-Sample Walk-Forward (2016–2024)\n"
                 "Thin lines = monthly IC, bold lines = 12-month rolling mean",
                 fontsize=12)
    ax.set_ylabel("Spearman IC")
    ax.set_xlabel("")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", fontsize=10)

    # Shade crisis periods for regime context
    crises = [
        ("2020-02-01", "2020-04-30", "COVID-19"),
        ("2022-01-01", "2022-12-31", "Rate hikes"),
    ]
    ymin, ymax = ax.get_ylim()
    for start, end, label in crises:
        ax.axvspan(pd.Timestamp(start), pd.Timestamp(end),
                   alpha=0.10, color="red")
        ax.text(pd.Timestamp(start), ymax * 0.9, label,
                fontsize=8, color="red", alpha=0.7)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved → %s", save_path.name)


def plot_rolling_icir(
    ic_dict: dict[str, pd.Series],
    save_path: Path,
    window: int = 12,
) -> None:
    """Rolling ICIR (rolling_mean / rolling_std) — shows signal stability."""
    _apply_style()
    fig, ax = plt.subplots(figsize=(14, 4))

    for name, ic_series in ic_dict.items():
        meta = MODEL_META.get(name, {"label": name, "color": "grey", "ls": "-"})
        roll_mean = ic_series.rolling(window, min_periods=6).mean()
        roll_std  = ic_series.rolling(window, min_periods=6).std()
        roll_icir = roll_mean / roll_std.replace(0, np.nan)
        ax.plot(roll_icir.index, roll_icir.values,
                color=meta["color"], ls=meta["ls"],
                lw=1.8, label=meta["label"])

    ax.axhline(0,   color="black", lw=0.8, ls=":")
    ax.axhline(0.5, color="green", lw=0.8, ls=":", alpha=0.5,
               label="ICIR=0.5 (target)")
    ax.set_title(f"Rolling {window}-Month ICIR  (IC mean / IC std)", fontsize=12)
    ax.set_ylabel("ICIR")
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.legend(loc="upper left", fontsize=10)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved → %s", save_path.name)


def plot_ic_distribution(
    ic_dict: dict[str, pd.Series],
    save_path: Path,
) -> None:
    """IC distribution histogram per model."""
    _apply_style()
    fig, axes = plt.subplots(1, len(ic_dict), figsize=(5 * len(ic_dict), 4),
                             sharey=True)
    if len(ic_dict) == 1:
        axes = [axes]

    for ax, (name, ic_series) in zip(axes, ic_dict.items()):
        meta  = MODEL_META.get(name, {"label": name, "color": "grey"})
        stats_ = compute_ic_stats(ic_series)
        ax.hist(ic_series.dropna(), bins=20,
                color=meta["color"], alpha=0.7, edgecolor="white")
        ax.axvline(stats_["mean_ic"], color="black", lw=1.5, ls="--",
                   label=f"Mean = {stats_['mean_ic']:.4f}")
        ax.axvline(0, color="grey", lw=0.8, ls=":")
        ax.set_title(f"{meta['label']}\nICIR={stats_['icir']:.3f}  "
                     f"t={stats_['t_stat']:.2f}", fontsize=11)
        ax.set_xlabel("Monthly IC")
        ax.legend(fontsize=9)

    axes[0].set_ylabel("Number of months")
    fig.suptitle("IC Distribution — Out-of-Sample (2016–2024)", fontsize=12, y=1.02)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved → %s", save_path.name)


# ─────────────────────────────────────────────────────────────────────────────
# Summary table
# ─────────────────────────────────────────────────────────────────────────────

def print_ic_table(stats_dict: dict[str, dict]) -> None:
    """Print a formatted comparison table to stdout."""
    hdr = (f"{'Model':<18}  {'Mean IC':>8}  {'Std IC':>7}  "
           f"{'ICIR':>7}  {'t-stat':>7}  {'p-val':>7}  "
           f"{'%Pos':>6}  {'N':>5}")
    sep = "─" * len(hdr)

    print(f"\n{sep}")
    print("  IC ANALYSIS — OUT-OF-SAMPLE WALK-FORWARD RESULTS")
    print(sep)
    print(f"  {hdr}")
    print(f"  {sep}")

    for name, s in stats_dict.items():
        label = MODEL_META.get(name, {}).get("label", name)
        sig   = "**" if s["p_value"] < 0.01 else ("*" if s["p_value"] < 0.05 else "  ")
        print(
            f"  {label:<18}  "
            f"{s['mean_ic']:>8.4f}  "
            f"{s['std_ic']:>7.4f}  "
            f"{s['icir']:>7.3f}  "
            f"{s['t_stat']:>7.2f}{sig} "
            f"{s['p_value']:>7.4f}  "
            f"{s['pct_positive']:>6.1%}  "
            f"{s['n_months']:>5.0f}"
        )

    print(f"  {sep}")
    print("  ** p < 0.01   * p < 0.05")
    print(f"{sep}\n")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run_ic_analysis() -> dict[str, dict]:
    """
    Load all prediction files, compute IC metrics, generate plots.

    Returns
    ───────
    dict mapping model_name → ic_stats dict
    """
    log.info("Loading prediction files …")
    ic_series_dict: dict[str, pd.Series] = {}
    stats_dict:     dict[str, dict]       = {}

    for name in MODEL_META:
        df = load_predictions(name)
        if df is None:
            continue
        ic  = compute_monthly_ic(df)
        ic_series_dict[name] = ic
        stats_dict[name]     = compute_ic_stats(ic)
        log.info("  %-8s  mean_IC=%.4f  ICIR=%.3f  t=%.2f  n=%d",
                 name,
                 stats_dict[name]["mean_ic"],
                 stats_dict[name]["icir"],
                 stats_dict[name]["t_stat"],
                 stats_dict[name]["n_months"])

    if not ic_series_dict:
        log.error("No prediction files found in %s", EVAL_DIR)
        log.error("Run python run_experiment.py first.")
        return {}

    print_ic_table(stats_dict)

    log.info("Generating plots …")
    plot_ic_timeseries(
        ic_series_dict,
        PLOTS_DIR / "ic_timeseries.png",
    )
    plot_rolling_icir(
        ic_series_dict,
        PLOTS_DIR / "ic_rolling_icir.png",
    )
    plot_ic_distribution(
        ic_series_dict,
        PLOTS_DIR / "ic_distribution.png",
    )
    log.info("All plots saved to %s", PLOTS_DIR)

    return stats_dict


if __name__ == "__main__":
    run_ic_analysis()
