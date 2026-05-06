"""
regime_analysis.py
──────────────────
Conditional performance analysis: does the CfC advantage concentrate in
high-volatility (regime-change) markets?

Methodology
───────────
  1. Download VIX month-end levels via yfinance (^VIX), 2016-2024.
  2. Classify each test month as:
       high_vol  : VIX ≥ 20  (elevated uncertainty, macro regime shifts)
       low_vol   : VIX < 20   (trending, low-dispersion markets)
  3. Load walk-forward prediction files for all three models.
  4. Join VIX regime labels onto each model's monthly IC series.
  5. Compute the following conditional metrics per (model, regime):
       mean_ic, std_ic, icir, t_stat, pct_positive, n_months
  6. For the backtest-like signal: group months by regime, compute the
     average cross-sectional IC and the volatility-adjusted ICIR.

Research hypothesis (to be validated)
──────────────────────────────────────
  CfC models the RATE OF CHANGE of factor states between monthly steps.
  This structural property should give it an advantage precisely when
  market dynamics are changing fastest — i.e., high-VIX months where
  factor momentum is accelerating or reversing.

  Expected finding:
    CfC IC (high-vol) >> LSTM IC (high-vol)    ← primary hypothesis
    CfC IC (low-vol)  ≈  LSTM IC (low-vol)     ← null hypothesis for calm periods

Outputs
───────
  evaluation/plots/regime_ic_bars.png       — conditional IC by regime
  evaluation/plots/regime_icir_bars.png     — conditional ICIR by regime
  evaluation/plots/vix_ic_scatter.png       — IC vs VIX level scatter (all months)
  evaluation/plots/vix_timeline.png         — VIX over test period with regime shading
  Printed table to stdout

Usage
─────
    python evaluation/regime_analysis.py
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
import yfinance as yf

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
CACHE_DIR = _ROOT / "data" / "cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

VIX_CACHE = CACHE_DIR / "vix_monthly.parquet"

# ── Model display config ──────────────────────────────────────────────────────
MODEL_META = {
    "linear":    {"label": "Linear",              "color": "#888888"},
    "lstm":      {"label": "LSTM",                "color": "#2196F3"},
    "cfc":       {"label": "CfC (MSE)",           "color": "#E91E63"},
    "cfc_hybrid":{"label": "CfC + Turnover Loss", "color": "#FF9800"},
}

# ── VIX threshold ─────────────────────────────────────────────────────────────
VIX_THRESHOLD   = 20.0
REGIME_HIGH_COL = "high_vol"   # bool column


# ─────────────────────────────────────────────────────────────────────────────
# VIX data
# ─────────────────────────────────────────────────────────────────────────────

def load_vix(start: str = "2015-01-01", end: str = "2025-01-01") -> pd.Series:
    """
    Download (or load from cache) monthly VIX close levels.

    Returns
    ───────
    pd.Series indexed by month-end date, values = VIX closing level.
    """
    if VIX_CACHE.exists():
        log.info("  Loading VIX from cache: %s", VIX_CACHE.name)
        vix = pd.read_parquet(VIX_CACHE)["vix"]
    else:
        log.info("  Downloading VIX from yfinance …")
        raw = yf.download("^VIX", start=start, end=end, auto_adjust=True, progress=False)
        if raw.empty:
            raise RuntimeError("VIX download returned empty DataFrame.")
        vix = raw["Close"].squeeze()
        vix.name = "vix"
        # Resample to month-end
        vix = vix.resample("ME").last()
        vix.index = vix.index.normalize()
        df_cache = vix.to_frame()
        df_cache.to_parquet(VIX_CACHE)
        log.info("  Cached VIX → %s  (%d months)", VIX_CACHE.name, len(vix))

    log.info(
        "  VIX: %s → %s  |  mean=%.1f  max=%.1f",
        vix.index.min().date(), vix.index.max().date(),
        vix.mean(), vix.max(),
    )
    return vix


def build_regime_labels(vix: pd.Series, threshold: float = VIX_THRESHOLD) -> pd.DataFrame:
    """
    Classify each month as high-vol or low-vol regime.

    Returns
    ───────
    DataFrame with columns: vix, high_vol (bool), regime (str label)
    """
    df = vix.to_frame("vix")
    df[REGIME_HIGH_COL] = df["vix"] >= threshold
    df["regime"] = np.where(df[REGIME_HIGH_COL], f"High VIX (≥{threshold:.0f})", f"Low VIX (<{threshold:.0f})")
    return df


# ─────────────────────────────────────────────────────────────────────────────
# IC helpers
# ─────────────────────────────────────────────────────────────────────────────

def compute_monthly_ic(df: pd.DataFrame) -> pd.Series:
    """Spearman IC between prediction and target, computed cross-sectionally per month."""
    def _ic(group: pd.DataFrame) -> float:
        if len(group) < 10:
            return np.nan
        ic, _ = spearmanr(group["prediction"], group["target"])
        return float(ic) if not np.isnan(ic) else np.nan

    return (
        df.groupby("date")
          .apply(_ic)
          .rename("ic")
          .sort_index()
          .dropna()
    )


def ic_stats(ic: pd.Series) -> dict:
    """Standard IC summary statistics."""
    ic = ic.dropna()
    n = len(ic)
    if n < 2:
        return {k: np.nan for k in
                ["mean_ic", "std_ic", "icir", "t_stat", "p_value", "pct_positive", "n_months"]}
    mean_ic = ic.mean()
    std_ic  = ic.std(ddof=1)
    icir    = mean_ic / std_ic if std_ic > 0 else np.nan
    t_stat  = mean_ic / (std_ic / np.sqrt(n))
    p_value = 2 * stats.t.sf(abs(t_stat), df=n - 1)
    return {
        "mean_ic":      mean_ic,
        "std_ic":       std_ic,
        "icir":         icir,
        "t_stat":       t_stat,
        "p_value":      p_value,
        "pct_positive": (ic > 0).mean(),
        "n_months":     n,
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
    log.info(
        "  Loaded %-8s  %s rows  %s → %s",
        model_name, f"{len(df):,}",
        df["date"].min().date(), df["date"].max().date(),
    )
    return df


# ─────────────────────────────────────────────────────────────────────────────
# Conditional analysis
# ─────────────────────────────────────────────────────────────────────────────

def conditional_ic_stats(
    ic_series: pd.Series,
    regime_df: pd.DataFrame,
) -> dict[str, dict]:
    """
    Split IC series by regime label and compute stats for each group.

    Returns
    ───────
    dict mapping regime_label → ic_stats dict
    """
    joined = ic_series.to_frame("ic").join(regime_df[["regime", "vix"]], how="inner")
    result: dict[str, dict] = {}
    for regime_label, group in joined.groupby("regime"):
        s = ic_stats(group["ic"])
        s["mean_vix"] = group["vix"].mean()
        result[regime_label] = s
    return result


# ─────────────────────────────────────────────────────────────────────────────
# Plotting
# ─────────────────────────────────────────────────────────────────────────────

def _apply_style() -> None:
    plt.rcParams.update({
        "figure.facecolor":  "white",
        "axes.facecolor":    "white",
        "axes.grid":         True,
        "grid.alpha":        0.3,
        "axes.spines.top":   False,
        "axes.spines.right": False,
        "font.size":         11,
    })


def plot_regime_ic_bars(
    cond_stats: dict[str, dict[str, dict]],
    save_path: Path,
    metric: str = "mean_ic",
    ylabel: str = "Mean IC",
    title: str  = "Conditional Mean IC by Market Regime",
) -> None:
    """
    Grouped bar chart: (model × regime) for a given metric.

    cond_stats: { model_name → { regime_label → stats_dict } }
    """
    _apply_style()

    models   = list(cond_stats.keys())
    # Collect regime labels in a consistent order: low-vol first
    all_regimes: list[str] = []
    for m in models:
        for r in cond_stats[m]:
            if r not in all_regimes:
                all_regimes.append(r)
    all_regimes = sorted(all_regimes)   # Low VIX first alphabetically

    n_models  = len(models)
    n_regimes = len(all_regimes)
    x = np.arange(n_regimes)
    width = 0.6 / n_models

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, model in enumerate(models):
        meta   = MODEL_META.get(model, {"label": model, "color": "grey"})
        values = [cond_stats[model].get(r, {}).get(metric, np.nan) for r in all_regimes]
        errors = [cond_stats[model].get(r, {}).get("std_ic", np.nan) /
                  np.sqrt(max(cond_stats[model].get(r, {}).get("n_months", 1), 1))
                  for r in all_regimes]
        offset = (i - n_models / 2 + 0.5) * width
        bars = ax.bar(
            x + offset, values, width,
            label=meta["label"], color=meta["color"],
            alpha=0.85, edgecolor="white",
        )
        ax.errorbar(
            x + offset, values, yerr=errors,
            fmt="none", color="black", capsize=3, lw=1.2,
        )
        # Annotate value on top of bar
        for bar, val in zip(bars, values):
            if not np.isnan(val):
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + 0.001,
                    f"{val:.3f}",
                    ha="center", va="bottom", fontsize=8.5,
                )

    ax.axhline(0, color="black", lw=0.8, ls=":")
    ax.set_xticks(x)
    ax.set_xticklabels(all_regimes, fontsize=11)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=12, pad=10)
    ax.legend(loc="upper right", fontsize=10)

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved → %s", save_path.name)


def plot_vix_ic_scatter(
    ic_dict:    dict[str, pd.Series],
    regime_df:  pd.DataFrame,
    save_path:  Path,
) -> None:
    """
    Scatter plot: monthly VIX vs monthly IC, one panel per model.
    Includes linear trend line and Pearson r.
    """
    _apply_style()
    n = len(ic_dict)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, 4.5), sharey=False)
    if n == 1:
        axes = [axes]

    for ax, (model, ic_series) in zip(axes, ic_dict.items()):
        meta   = MODEL_META.get(model, {"label": model, "color": "grey"})
        joined = ic_series.to_frame("ic").join(regime_df[["vix", REGIME_HIGH_COL]], how="inner").dropna()

        colors_pt = [meta["color"] if hv else "#AAAAAA" for hv in joined[REGIME_HIGH_COL]]
        ax.scatter(joined["vix"], joined["ic"], c=colors_pt, s=20, alpha=0.7)

        # Trend line
        m_val, b_val, r_val, p_val, _ = stats.linregress(joined["vix"], joined["ic"])
        xfit = np.linspace(joined["vix"].min(), joined["vix"].max(), 100)
        ax.plot(xfit, m_val * xfit + b_val, color=meta["color"], lw=2)

        ax.axhline(0, color="black", lw=0.8, ls=":")
        ax.axvline(VIX_THRESHOLD, color="red", lw=0.8, ls="--", alpha=0.5)
        ax.set_xlabel("VIX (month-end)")
        ax.set_ylabel("Monthly IC")
        sig = "**" if p_val < 0.01 else ("*" if p_val < 0.05 else "")
        ax.set_title(f"{meta['label']}\nr={r_val:.3f}{sig}  slope={m_val:.4f}", fontsize=11)

    # Legend for regime colours
    from matplotlib.patches import Patch
    legend_patches = [
        Patch(color="#E91E63", label=f"High VIX (≥{VIX_THRESHOLD:.0f})"),
        Patch(color="#AAAAAA", label=f"Low VIX (<{VIX_THRESHOLD:.0f})"),
    ]
    axes[-1].legend(handles=legend_patches, loc="upper right", fontsize=9)

    fig.suptitle("Monthly IC vs VIX Level — Out-of-Sample 2016–2024", fontsize=12)
    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved → %s", save_path.name)


def plot_vix_timeline(
    vix:       pd.Series,
    ic_dict:   dict[str, pd.Series],
    save_path: Path,
) -> None:
    """
    Two-panel chart:
      Top   : VIX level with high-vol shading, coloured by regime
      Bottom: monthly IC for all models (thin) + rolling 6M mean (bold)
    """
    _apply_style()
    fig, (ax_vix, ax_ic) = plt.subplots(
        2, 1, figsize=(14, 7), sharex=True,
        gridspec_kw={"height_ratios": [1, 1.5]},
    )

    # ── Top: VIX ────────────────────────────────────────────────────────────
    vix_filt = vix.loc["2016":]
    ax_vix.plot(vix_filt.index, vix_filt.values, color="#555555", lw=1.2)
    ax_vix.fill_between(
        vix_filt.index, VIX_THRESHOLD, vix_filt.values,
        where=(vix_filt.values >= VIX_THRESHOLD),
        color="#E91E63", alpha=0.20, label=f"High VIX (≥{VIX_THRESHOLD:.0f})",
    )
    ax_vix.axhline(VIX_THRESHOLD, color="red", lw=0.8, ls="--", alpha=0.6)
    ax_vix.set_ylabel("VIX")
    ax_vix.legend(loc="upper left", fontsize=9)
    ax_vix.set_title("VIX Level and Model IC — Out-of-Sample 2016–2024", fontsize=12)

    # ── Bottom: IC ──────────────────────────────────────────────────────────
    for name, ic_series in ic_dict.items():
        meta = MODEL_META.get(name, {"label": name, "color": "grey"})
        ic_filt = ic_series.loc["2016":]
        ax_ic.plot(ic_filt.index, ic_filt.values,
                   color=meta["color"], lw=0.8, alpha=0.35)
        roll = ic_filt.rolling(6, min_periods=3).mean()
        ax_ic.plot(roll.index, roll.values,
                   color=meta["color"], lw=2.0, label=meta["label"])

    # Shade high-vol periods on the IC panel
    high_vol_months = vix_filt[vix_filt >= VIX_THRESHOLD].index
    for dt in high_vol_months:
        ax_ic.axvspan(dt - pd.offsets.MonthBegin(1), dt,
                      alpha=0.07, color="#E91E63")

    ax_ic.axhline(0, color="black", lw=0.8, ls=":")
    ax_ic.set_ylabel("Spearman IC")
    ax_ic.legend(loc="upper left", fontsize=9)
    ax_ic.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))

    plt.tight_layout()
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    log.info("  Saved → %s", save_path.name)


# ─────────────────────────────────────────────────────────────────────────────
# Summary table
# ─────────────────────────────────────────────────────────────────────────────

def print_regime_table(
    cond_stats: dict[str, dict[str, dict]],
    all_regimes: list[str],
) -> None:
    """Pretty-print conditional IC stats table."""

    hdr_parts = []
    for regime in all_regimes:
        short = "High VIX" if "High" in regime else "Low VIX"
        hdr_parts.append(f"── {short} ──────────────────────────────────")

    sep = "─" * 100

    print(f"\n{sep}")
    print("  REGIME-CONDITIONAL IC ANALYSIS — OUT-OF-SAMPLE 2016–2024")
    print(f"  VIX threshold: {VIX_THRESHOLD:.0f}  |  High-vol: VIX ≥ {VIX_THRESHOLD:.0f}  |  Low-vol: VIX < {VIX_THRESHOLD:.0f}")
    print(sep)

    header = (
        f"{'Model':<18}  "
        + "  ".join(
            f"{'MeanIC':>7} {'ICIR':>6} {'t':>5} {'%+':>5} {'N':>3}"
            for _ in all_regimes
        )
    )
    regime_labels = "  ".join(
        f"{'── ' + ('High VIX' if 'High' in r else 'Low VIX') + ' ─────────────':>32}"
        for r in all_regimes
    )
    print(f"  {'':18}  {regime_labels}")
    print(f"  {header}")
    print(f"  {sep}")

    for model, regime_dict in cond_stats.items():
        label = MODEL_META.get(model, {}).get("label", model)
        row = f"  {label:<18}  "
        for regime in all_regimes:
            s = regime_dict.get(regime, {})
            if not s or np.isnan(s.get("mean_ic", np.nan)):
                row += f"{'N/A':>7} {'N/A':>6} {'N/A':>5} {'N/A':>5} {'N/A':>3}  "
                continue
            sig = "**" if s["p_value"] < 0.01 else ("* " if s["p_value"] < 0.05 else "  ")
            row += (
                f"{s['mean_ic']:>7.4f} "
                f"{s['icir']:>6.3f} "
                f"{s['t_stat']:>4.2f}{sig}"
                f"{s['pct_positive']:>5.1%} "
                f"{s['n_months']:>3.0f}  "
            )
        print(row)

    print(f"  {sep}")
    print("  ** p < 0.01   * p < 0.05   (t-test: H0 = mean IC = 0)")
    print(f"{sep}\n")

    # ── CfC advantage summary ────────────────────────────────────────────────
    if "cfc" in cond_stats and "lstm" in cond_stats:
        print("  CfC vs LSTM ADVANTAGE BY REGIME")
        print(f"  {'─' * 60}")
        for regime in all_regimes:
            cfc_ic  = cond_stats["cfc"].get(regime,  {}).get("mean_ic", np.nan)
            lstm_ic = cond_stats["lstm"].get(regime, {}).get("mean_ic", np.nan)
            if not np.isnan(cfc_ic) and not np.isnan(lstm_ic):
                diff = cfc_ic - lstm_ic
                label = "High VIX" if "High" in regime else "Low VIX "
                direction = "✓ CfC wins" if diff > 0 else "✗ LSTM wins"
                print(f"  {label}: CfC={cfc_ic:+.4f}  LSTM={lstm_ic:+.4f}  Δ={diff:+.4f}  {direction}")
        print()


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def run_regime_analysis() -> dict:
    """
    Full regime analysis pipeline.

    Returns
    ───────
    dict: { model_name → { regime_label → ic_stats_dict } }
    """
    log.info("=" * 65)
    log.info("  REGIME ANALYSIS  (VIX threshold = %.0f)", VIX_THRESHOLD)
    log.info("=" * 65)

    # ── 1. VIX ────────────────────────────────────────────────────────────
    log.info("Step 1: Loading VIX data …")
    vix        = load_vix()
    regime_df  = build_regime_labels(vix)

    n_high = regime_df.loc["2016":, REGIME_HIGH_COL].sum()
    n_low  = (~regime_df.loc["2016":][REGIME_HIGH_COL]).sum()
    log.info(
        "  Test period (2016–2024): %d months  |  High-VIX=%d  Low-VIX=%d",
        n_high + n_low, n_high, n_low,
    )

    # ── 2. Predictions ────────────────────────────────────────────────────
    log.info("Step 2: Loading prediction files …")
    ic_dict:    dict[str, pd.Series] = {}
    cond_stats: dict[str, dict]      = {}

    for name in MODEL_META:
        df = load_predictions(name)
        if df is None:
            continue
        ic          = compute_monthly_ic(df)
        ic_dict[name]    = ic
        cond_stats[name] = conditional_ic_stats(ic, regime_df)
        log.info(
            "  %-8s  n_months=%d  high_vol_months=%d  low_vol_months=%d",
            name, len(ic),
            sum(1 for r in cond_stats[name] if "High" in r
                for _ in range(int(cond_stats[name][r].get("n_months", 0)))),
            sum(1 for r in cond_stats[name] if "Low" in r
                for _ in range(int(cond_stats[name][r].get("n_months", 0)))),
        )

    if not ic_dict:
        log.error("No prediction files found in %s", EVAL_DIR)
        log.error("Run: python run_experiment.py")
        return {}

    # Determine ordered regime labels (Low VIX first)
    all_regimes: list[str] = []
    for m in cond_stats.values():
        for r in m:
            if r not in all_regimes:
                all_regimes.append(r)
    all_regimes = sorted(all_regimes)

    # ── 3. Print table ────────────────────────────────────────────────────
    print_regime_table(cond_stats, all_regimes)

    # ── 4. Plots ──────────────────────────────────────────────────────────
    log.info("Step 3: Generating plots …")

    plot_regime_ic_bars(
        cond_stats,
        PLOTS_DIR / "regime_ic_bars.png",
        metric="mean_ic",
        ylabel="Mean Monthly IC",
        title=f"Conditional Mean IC by Volatility Regime  (VIX threshold={VIX_THRESHOLD:.0f})",
    )

    plot_regime_ic_bars(
        cond_stats,
        PLOTS_DIR / "regime_icir_bars.png",
        metric="icir",
        ylabel="ICIR (mean IC / std IC)",
        title=f"Conditional ICIR by Volatility Regime  (VIX threshold={VIX_THRESHOLD:.0f})",
    )

    plot_vix_ic_scatter(ic_dict, regime_df, PLOTS_DIR / "vix_ic_scatter.png")

    plot_vix_timeline(vix, ic_dict, PLOTS_DIR / "vix_ic_timeline.png")

    log.info("All plots saved to %s", PLOTS_DIR)
    log.info("=" * 65)

    return cond_stats


if __name__ == "__main__":
    run_regime_analysis()
