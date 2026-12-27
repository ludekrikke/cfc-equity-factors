"""
predictions.py
──────────────
Loads the out-of-sample predictions that every evaluation script uses.

run_experiment.py trains each model several times with different random
seeds.  Results are computed per seed and then averaged, so that one lucky
or unlucky run cannot decide the comparison.

`size_only` is a benchmark with no model in it: buy the smallest stocks,
short the largest.  It is scored on exactly the same stocks and months as
the models.  A model that does not beat it has not been shown to add
anything to a plain small-stock bet.
"""

from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

log = logging.getLogger(__name__)

EVAL_DIR     = Path(__file__).resolve().parent
FACTORS_FILE = EVAL_DIR.parent / "features" / "factors.parquet"

SIZE_ONLY = "size_only"

MODEL_META = {
    "linear":     {"label": "Linear Baseline",     "color": "#888888", "ls": "--"},
    "lstm":       {"label": "LSTM Baseline",       "color": "#2196F3", "ls": "-."},
    "cfc":        {"label": "CfC (MSE)",           "color": "#E91E63", "ls": "-"},
    "cfc_hybrid": {"label": "CfC + Turnover Loss", "color": "#FF9800", "ls": "-"},
    SIZE_ONLY:    {"label": "Size only (no model)", "color": "#2E7D32", "ls": ":"},
}


def load_predictions(name: str, split: str = "test") -> dict[int, pd.DataFrame] | None:
    """
    Predictions for one model as {seed: DataFrame}, or None if not available.

    split : "test" for the out-of-sample year of each window, "val" for the
            validation year before it.
    """
    if name == SIZE_ONLY:
        return {0: _size_only_scores(split)}

    path = EVAL_DIR / f"predictions_{name}.parquet"
    if not path.exists():
        log.warning("  %s not found — skipping.", path.name)
        return None
    df = pd.read_parquet(path)
    df = df[df["split"] == split].drop(columns="split")
    by_seed = {int(s): g.reset_index(drop=True) for s, g in df.groupby("seed")}
    log.info("  Loaded %-10s %s  %d seeds", name, split, len(by_seed))
    return by_seed


def _size_only_scores(split: str) -> pd.DataFrame:
    # Every model is scored on the same samples, so any model file will do.
    path = next(p for m in MODEL_META
                if (p := EVAL_DIR / f"predictions_{m}.parquet").exists())
    df   = pd.read_parquet(path)
    df   = df[(df["split"] == split) & (df["seed"] == df["seed"].min())]
    df   = df.drop(columns=["split", "prediction"])
    size = pd.read_parquet(FACTORS_FILE, columns=["size_z"])["size_z"]
    size = (-size).rename("prediction").rename_axis(["date", "ticker"])
    return df.join(size, on=["date", "ticker"]).reset_index(drop=True)
