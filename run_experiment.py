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

  Each file has columns: date, ticker, prediction, target, test_year, seed,
  split.  split is "test" or "val"; see training/walk_forward.py.

  Finished seeds are kept in evaluation/runs/ so that an interrupted run can
  be continued with --skip-existing.

Runtime per seed (one CPU core, 2.3 GHz Xeon)
─────────────────────────────────────────────
  LinearBaseline : ~2 min
  LSTMBaseline   : ~6 min
  CfCModel       : 15–45 min

Usage
─────
    python run_experiment.py                          # all three models
    python run_experiment.py --models linear          # single model
    python run_experiment.py --models linear lstm     # two models
    python run_experiment.py --seeds 0 1 2            # choose the seeds
    python run_experiment.py --workers 4              # seeds in parallel (CPU)
    python run_experiment.py --skip-existing          # keep finished seeds
"""

from __future__ import annotations

import argparse
import logging
import multiprocessing as mp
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
RUNS_DIR     = EVAL_DIR / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)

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

def _run_one(job: tuple[str, int, float, int]) -> None:
    """Walk-forward for one model and one seed, saved to evaluation/runs/."""
    short_name, seed, turnover_alpha, threads = job
    if threads:
        torch.set_num_threads(threads)

    _, model_class, model_kwargs, loss_type = next(
        m for m in MODEL_REGISTRY if m[0] == short_name
    )
    t0 = time.perf_counter()
    results = run_walk_forward(
        model_class    = model_class,
        df             = pd.read_parquet(FACTORS_FILE),
        model_kwargs   = model_kwargs,
        device         = _auto_device(),
        loss_type      = loss_type,
        turnover_alpha = turnover_alpha if loss_type == "hybrid" else 0.0,
        seed           = seed,
        **WF_CONFIG,
    )
    results.to_parquet(_run_path(short_name, seed), engine="pyarrow", compression="snappy")
    log.info("Finished %s seed %d in %.0f s", short_name, seed, time.perf_counter() - t0)


def _run_path(short_name: str, seed: int) -> Path:
    return RUNS_DIR / f"{short_name}_seed{seed}.parquet"


def run(
    models_to_run:  list[str],
    skip_existing:  bool,
    seeds:          list[int],
    workers:        int   = 1,
    turnover_alpha: float = 0.3,
) -> None:
    log.info("Device : %s  |  seeds: %s  |  workers: %d", _auto_device(), seeds, workers)

    # With several workers, one thread each: they would otherwise compete.
    threads = 1 if workers > 1 else 0
    jobs = [
        (name, seed, turnover_alpha, threads)
        for name in models_to_run
        for seed in seeds
        if not (skip_existing and _run_path(name, seed).exists())
    ]
    log.info("%d runs to do", len(jobs))

    t0 = time.perf_counter()
    if workers > 1:
        with mp.get_context("spawn").Pool(workers) as pool:
            for _ in pool.imap_unordered(_run_one, jobs):
                pass
    else:
        for job in jobs:
            _run_one(job)

    for name in models_to_run:
        out_path = EVAL_DIR / f"predictions_{name}.parquet"
        combined = pd.concat(
            [pd.read_parquet(_run_path(name, s)) for s in seeds], ignore_index=True
        )
        combined.to_parquet(out_path, engine="pyarrow", compression="snappy")
        log.info("Saved %s rows → %s", f"{len(combined):,}", out_path.name)

    log.info("All done in %.0f s. Next: python evaluation/summary.py",
             time.perf_counter() - t0)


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
        help   = "Keep seeds already finished in evaluation/runs/",
    )
    parser.add_argument(
        "--turnover-alpha",
        type    = float,
        default = 0.3,
        metavar = "α",
        help    = "Weight on turnover penalty for cfc_hybrid (default: 0.3)",
    )
    parser.add_argument(
        "--seeds",
        nargs   = "+",
        type    = int,
        default = [0, 1, 2, 3, 4],
        help    = "Random seeds; each model is trained once per seed (default: 0-4)",
    )
    parser.add_argument(
        "--workers",
        type    = int,
        default = 1,
        help    = "Number of seeds to train in parallel (default: 1)",
    )
    args = parser.parse_args()
    run(
        models_to_run  = args.models,
        skip_existing  = args.skip_existing,
        seeds          = args.seeds,
        workers        = args.workers,
        turnover_alpha = args.turnover_alpha,
    )
