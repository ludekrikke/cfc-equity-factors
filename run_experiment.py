"""
run_experiment.py
─────────────────
Master script: runs the full walk-forward evaluation for all three models
and saves one parquet file of out-of-sample predictions per model.

Models
──────
  1. LinearBaseline   — flat linear projection (lower-bound benchmark)
  2. LSTMBaseline     — standard recurrent baseline
  3. CfCModel         — proposed continuous-time architecture

Output files
────────────
  evaluation/predictions_linear.parquet
  evaluation/predictions_lstm.parquet
  evaluation/predictions_cfc.parquet

  Each file has columns: date, ticker, prediction, target, test_year

Runtime estimate (CUDA)
───────────────────────
  LinearBaseline : ~10–20 min   (fast convergence, 9 windows)
  LSTMBaseline   : ~20–40 min
  CfCModel       : ~60–120 min  (ODE dynamics are slower per batch)

Usage
─────
    python run_experiment.py                          # all three models
    python run_experiment.py --models linear          # single model
    python run_experiment.py --models linear lstm     # two models
    python run_experiment.py --skip-existing          # skip if parquet exists
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

# ── Project root on sys.path ──────────────────────────────────────────────────
_ROOT = Path(__file__).resolve().parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import pandas as pd
import torch

from models.linear_baseline import LinearBaseline
from models.lstm_baseline   import LSTMBaseline
from models.cfc_model       import CfCModel
from training.walk_forward  import run_walk_forward
from training.train         import _auto_device

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level   = logging.INFO,
    format  = "%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt = "%H:%M:%S",
)
log = logging.getLogger(__name__)

# ── Paths ─────────────────────────────────────────────────────────────────────
FACTORS_FILE = _ROOT / "features" / "factors.parquet"
EVAL_DIR     = _ROOT / "evaluation"
EVAL_DIR.mkdir(exist_ok=True)

# ── Model registry ────────────────────────────────────────────────────────────
# Each entry: (short_name, model_class, model_kwargs, loss_type)
MODEL_REGISTRY: list[tuple[str, type, dict, str]] = [
    (
        "linear",
        LinearBaseline,
        {"sequence_length": 24, "n_features": 6, "dropout": 0.1},
        "mse",
    ),
    (
        "lstm",
        LSTMBaseline,
        {"n_features": 6, "hidden_size": 32, "num_layers": 1, "dropout": 0.1},
        "mse",
    ),
    (
        "cfc",
        CfCModel,
        {"n_features": 6, "units": 64, "output_size": 1},
        "mse",
    ),
    (
        "cfc_hybrid",
        CfCModel,
        {"n_features": 6, "units": 64, "output_size": 1},
        "hybrid",    # ← ranking loss + turnover penalty
    ),
]

# ── Walk-forward hyperparameters ─────────────────────────────────────────────
WF_CONFIG = dict(
    start_test_year = 2016,
    end_test_year   = 2024,
    sequence_length = 24,
    n_epochs        = 50,
    batch_size      = 64,
    lr              = 1e-3,
    weight_decay    = 1e-4,
    patience        = 10,
    max_grad_norm   = 1.0,
    verbose         = True,
)

# ── Hybrid-loss specific hyperparameters ─────────────────────────────────────
HYBRID_CONFIG = dict(
    turnover_alpha = 0.3,    # 70% ranking loss + 30% turnover penalty
)


# ─────────────────────────────────────────────────────────────────────────────

def run(models_to_run: list[str], skip_existing: bool, turnover_alpha: float = 0.3) -> None:
    device = _auto_device()
    log.info("Device : %s", device)

    log.info("Loading factors from %s …", FACTORS_FILE)
    df = pd.read_parquet(FACTORS_FILE)
    log.info(
        "  Panel: %s rows · %d tickers · %s → %s",
        f"{len(df):,}",
        df.index.get_level_values("Ticker").nunique(),
        df.index.get_level_values("Date").min().date(),
        df.index.get_level_values("Date").max().date(),
    )

    total_t0 = time.perf_counter()

    for short_name, model_class, model_kwargs, loss_type in MODEL_REGISTRY:
        if short_name not in models_to_run:
            log.info("Skipping %s (not requested)", short_name)
            continue

        out_path = EVAL_DIR / f"predictions_{short_name}.parquet"

        if skip_existing and out_path.exists():
            log.info("Skipping %s — %s already exists.", short_name, out_path.name)
            continue

        log.info("=" * 65)
        log.info("  Running walk-forward: %s  (loss=%s)", model_class.__name__, loss_type)
        log.info("  Output → %s", out_path)
        log.info("=" * 65)

        model_t0 = time.perf_counter()

        results = run_walk_forward(
            model_class    = model_class,
            df             = df,
            model_kwargs   = model_kwargs,
            device         = device,
            loss_type      = loss_type,
            turnover_alpha = turnover_alpha if loss_type == "hybrid" else 0.0,
            **WF_CONFIG,
        )

        results.to_parquet(out_path, engine="pyarrow", compression="snappy")
        elapsed = time.perf_counter() - model_t0

        log.info(
            "  Saved %s rows → %s  (%.0f s, %.1f MB)",
            f"{len(results):,}",
            out_path.name,
            elapsed,
            out_path.stat().st_size / 1e6,
        )

    log.info("=" * 65)
    log.info("  All done. Total wall time: %.0f s", time.perf_counter() - total_t0)
    log.info("  Prediction files in: %s", EVAL_DIR)

    # ── Quick summary table ───────────────────────────────────────────────
    from scipy.stats import spearmanr
    import numpy as np

    print(f"\n{'Model':<15}  {'Rows':>8}  {'OOS IC':>8}  {'File'}")
    print("─" * 55)
    for short_name, _, _, _ in MODEL_REGISTRY:
        path = EVAL_DIR / f"predictions_{short_name}.parquet"
        if not path.exists():
            continue
        df_res = pd.read_parquet(path)
        ic, _  = spearmanr(df_res["prediction"], df_res["target"])
        print(
            f"{short_name:<15}  {len(df_res):>8,}  {ic:>8.4f}  {path.name}"
        )
    print()


# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run walk-forward evaluation for CfC equity factor models."
    )
    parser.add_argument(
        "--models",
        nargs  = "+",
        choices= ["linear", "lstm", "cfc", "cfc_hybrid"],
        default= ["linear", "lstm", "cfc", "cfc_hybrid"],
        help   = "Which models to run (default: all four)",
    )
    parser.add_argument(
        "--skip-existing",
        action = "store_true",
        help   = "Skip a model if its prediction parquet already exists",
    )
    parser.add_argument(
        "--turnover-alpha",
        type    = float,
        default = 0.3,
        metavar = "α",
        help    = "Weight on turnover penalty for cfc_hybrid (default: 0.3)",
    )
    args = parser.parse_args()
    run(
        models_to_run  = args.models,
        skip_existing  = args.skip_existing,
        turnover_alpha = args.turnover_alpha,
    )
