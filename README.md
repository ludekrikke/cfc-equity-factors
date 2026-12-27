# CfC for Cross-Sectional Equity Factor Signal Generation

> **Research hypothesis (tested here, not established):** Closed-form Continuous-time Networks (CfC) — which model the continuous-time evolution of hidden state rather than treating monthly observations as discrete steps — can generate superior cross-sectional equity return signals compared to standard recurrent baselines, because the *rate of change* of factor signals carries predictive information that discrete-time models structurally cannot capture.

---

## Key Results (Out-of-Sample, 2016–2024)

**No model here shows an edge over simply buying the smallest stocks and shorting the largest.** That benchmark, which uses no model, has a Sharpe of 1.45. CfC reaches 0.94 and LSTM 0.95. The benchmark is itself inflated by survivorship bias, so its 1.45 is not an achievable return either.

| Model | Mean IC | IC, seed range | p (IC = 0) | Sharpe | Sharpe, seed range | Return | Max drawdown | Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linear Baseline | 0.0129 | 0.0050 to 0.0250 | 0.205 | 0.36 | 0.09 to 0.56 | 5.3% | -18.7% | 46% |
| LSTM Baseline | 0.0274 | 0.0226 to 0.0299 | 0.041 | 0.95 | 0.83 to 1.11 | 16.4% | -18.3% | 28% |
| CfC (MSE) | 0.0249 | 0.0228 to 0.0279 | 0.022 | 0.94 | 0.70 to 1.02 | 14.2% | -16.8% | 59% |
| CfC + Turnover Loss | 0.0250 | 0.0103 to 0.0372 | 0.010 | 0.78 | 0.25 to 1.05 | 11.3% | -17.3% | 59% |
| Size only (no model) | 0.0382 | – | <0.001 | 1.45 | – | 18.3% | -12.7% | 6% |

*Long-short portfolio: top/bottom 10% by predicted score, equal-weighted, 15 bps one-way cost, 107 test months. Model rows are averages over five random seeds. IC is the monthly rank correlation between scores and next-month returns.*

1. **CfC does not beat LSTM.** The IC difference is −0.0025 (p = 0.74) and the return difference −2.2% a year (p = 0.41). The seed ranges overlap.
2. **The models are mostly a small-stock bet.** With size removed from the scores, no model's IC is significantly different from zero. CfC's returns have a correlation of 0.87 with the size-only benchmark.
3. **Smoothing helps CfC only slightly.** With the setting chosen without test data, its Sharpe goes from 0.94 to 0.97.
4. **There is no evidence that CfC does better in volatile markets.** Its IC lead over LSTM in high-VIX months is +0.0005 (p = 0.98).

CfC does beat the linear model on returns (p = 0.004), but nothing here shows that this goes beyond the size effect.

### What changed from the first version

The first version reported a Sharpe of 1.47 for smoothed CfC and an advantage in volatile markets. Neither survives these corrections:

- **Market caps** mixed split-adjusted prices with unadjusted share counts, which leaked future winners into `size` and `btm`. Fixing this lowers the size-only Sharpe from 1.84 to 1.45.
- **The smoothing setting** had been picked on the test period.
- **One unseeded run per model** has been replaced by five seeds. A single run can land far from the average: Sharpe ranges from 0.70 to 1.02 for CfC.
- **The size-only benchmark** was missing.

All tables below are produced by `python evaluation/summary.py`, which writes [`evaluation/results.md`](evaluation/results.md).

---

## 1. Motivation

Standard factor-based equity models assign a score to each stock at each month-end and rank stocks by that score. The score itself is just a level — it does not encode whether momentum is accelerating or decelerating, whether quality is deteriorating, or whether the size premium is compressing. A stock with +1.5σ momentum three months ago that has drifted to +0.5σ today is fundamentally different from one that has been stable at +0.5σ — yet a cross-sectional model evaluated at a single point in time cannot distinguish them.

Recurrent models (LSTM, GRU) partially address this by processing sequences of monthly observations. However, they operate in discrete steps and implicitly assume that the system evolves in jumps at each month-end. Financial factor dynamics are continuous: volatility does not reset on the last trading day of each month. 

**Closed-form Continuous-time Networks** (CfC; Hasani et al., 2022) solve this by modelling the neural ODE that governs how hidden state evolves between observations. The key property: CfC learns *how fast* the hidden state is changing, not just what it is. For equity factor signals this translates directly to the ability to detect whether momentum is building or fading — a distinction with economically meaningful predictive content.

This project tests that hypothesis on a realistic cross-sectional equity setup, against two baseline models and a benchmark with no model in it.

---

## 2. Data

### Universe
Current S&P 500 constituents (~494 stocks after delisting filters), downloaded via `yfinance`.

**Survivorship bias note:** Using current constituents introduces an upward bias in results, as only companies that survived 2005–2024 are included. It matters most for the size factor, because a stock that was small in 2016 and is in today's index is known to have grown. See Section 7: this has not been fixed.

### Time Period
- **Full data range:** January 2005 – November 2024 (monthly)
- **Training data:** January 2006 – rolling (expanding window)
- **Out-of-sample test:** January 2016 – November 2024 (107 months)

### Sources

| Data | Source | Notes |
|---|---|---|
| Price, volume | `yfinance` | Monthly adjusted close |
| Market cap | `yfinance` | Split-adjusted close × share count in the same split units (see below) |
| Book equity, gross profit, total assets | SimFin (free tier) | Quarterly fundamentals, ~2019 onward |
| S&P 500 constituent list | Wikipedia (scraped) | Current constituents; cached to `data/sp500_constituents.csv` |

### Market Cap and Stock Splits
Yahoo restates old prices for every later split, but not old share counts. Multiplying the two, as an earlier version did, understates the market cap of every company that split later: Nvidia came out at $1.4bn for December 2016 instead of $57bn. Since companies tend to split after their price has risen, this told the models which stocks would do well. Splits after the sample ends had the same effect (Netflix was 10× too small in every month, Booking 25×).

`data/market_cap.py` now puts prices and share counts in the same units. It also stops using dividend-adjusted prices for market cap, handles spin-offs, and drops share counts that belonged to a different company that previously used the ticker (COHR, COR, CTRA, DOC, GEN). Returns and the price-based factors are unaffected; `size` and `btm` changed.

### Point-in-Time Discipline
Fundamental data is subject to a **two-layer availability control** to prevent lookahead bias:

1. SimFin `Publish Date` — the date on which the filing was actually made public
2. An additional explicit **3-month lag** applied in `features/compute_factors.py`

At prediction month T, the model may only consume fundamental filings published on or before month T−3. A Q3 filing released in October cannot be used to trade in October.

---

## 3. Factors

Six factors were selected to match the core Fama-French + quality + low-vol factor set used by professional quant equity managers.

| Factor | Raw computation | Economic rationale | Lag |
|---|---|---|---|
| **12-1 Momentum** (`mom_12_1`) | Cumulative return T−12 to T−1 | Persistence of intermediate-horizon price trends (Jegadeesh & Titman, 1993) | None (price-based) |
| **Short-term Reversal** (`reversal`) | −1 × return in month T | Mean-reversion at 1-month horizon; avoids bid-ask bounce contaminating momentum | None (price-based) |
| **Book-to-Market** (`btm`) | Book equity / market cap | Value premium; cheap stocks outperform expensive ones (Fama & French, 1992) | 3 months (PIT) |
| **Quality** (`quality`) | Gross profit / total assets | Novy-Marx (2013) gross profitability; profitable firms earn higher returns | 3 months (PIT) |
| **Low Volatility** (`low_vol`) | −1 × 12-month realised vol | Low-volatility anomaly; lower-risk stocks earn higher risk-adjusted returns | None (price-based) |
| **Size** (`size`) | log(market cap) | Size premium; smaller firms outperform within universe | None (needs split-consistent market cap) |

All factors are **cross-sectionally z-scored** at each month-end before being fed to the model:

```
score[T, i] = (raw[T, i] − mean(raw[T, :])) / std(raw[T, :])
```

After normalisation, each factor has mean 0 and standard deviation 1 across the universe at every time step. The model predicts *relative* performance within the cross-section, not absolute return levels.

**Fundamental data coverage:** SimFin's free tier provides data from approximately 2019 onward. For 2006–2018, the `btm` and `quality` z-scores are imputed with 0 (the cross-sectional mean) and flagged via a `has_fundamentals` column. The four price-based factors are fully available for the entire 2006–2024 period.

---

## 4. Architecture

### Input Structure

At each prediction month T, for each stock i:
- Features: z-scored factor scores at months T−23, T−22, …, T → shape **(24, 6)**
- Target: cross-sectionally z-scored return from T to T+1 → scalar

The model is trained as a **shared-weight panel model**: the same weights are applied to every stock's sequence. This imposes the correct inductive bias — the model learns a universal mapping from factor dynamics to expected relative return, rather than stock-specific rules.

### CfC with AutoNCP Wiring

```
Input (batch, 24, 6)
       │
       ▼
┌─────────────────────────────────────────────────┐
│  AutoNCP wiring  (units = 64, output = 1)       │
│                                                 │
│  Sensory  →  Inter  →  Command  →  Motor        │
│   6 neu.      38 neu.    25 neu.     1 neu.     │
│                                                 │
│  CfC cell: dh/dt = f(h, x, t)                  │
│  Closed-form ODE solution at each time step     │
└─────────────────────────────────────────────────┘
       │
       ▼
  Scalar prediction (batch,)
  Predicted relative return for month T+1
```

The **AutoNCP** wiring (Lechner et al., 2020) constructs a biologically-inspired sparse inter-neuron connectivity graph. The sparsity functions as a structural regulariser, reducing overfitting on the ~500-stock cross-sectional universe without requiring explicit dropout on the recurrent weights.

**Total parameters:** 16,621 — intentionally modest to remain competitive under limited data.

### Baselines

| Model | Architecture | Parameters | Role |
|---|---|---|---|
| `LinearBaseline` | Flatten(24×6) → Linear(144→1) | 145 | Lower bound; no temporal structure |
| `LSTMBaseline` | LSTM(6→32) + Linear(32→1) | ~5,000 | Standard recurrent baseline |
| `CfCModel` | AutoNCP CfC (units=64) | 16,621 | Proposed model |
| Size only | Buy the smallest stocks, short the largest | 0 | Benchmark with no model |

---

## 5. Methodology

### Walk-Forward Expanding Window

No data from a test year is used for training, early stopping, or choosing the smoothing setting for that year. The architecture and training settings were fixed before this rerun, but they were first chosen in a version of this project that had already looked at 2016–2024.

```
Test year T:
┌──────────────────────────────┬────────────────┬────────────────┐
│  TRAIN                       │  VALIDATION    │  TEST          │
│  2006-01 ──────── (T−2)-12   │  (T−1)-01      │  T-01          │
│  Expanding each year         │  to (T−1)-12   │  to T-12       │
└──────────────────────────────┴────────────────┴────────────────┘
```

For each of the 9 test years (2016–2024):
1. A **fresh model** is instantiated with random weights — no weight transfer between windows
2. Trained on all data up to T−2, validated on year T−1, early-stopped on validation loss
3. Predictions collected on year T — never seen during training or validation

### Random Seeds

Each model is trained five times, with a different seed for initial weights, shuffling and dropout. Metrics are computed per seed and averaged, and the tables show the lowest and highest seed. p-values use the 107 months as observations, not the seeds.

### Signal Smoothing

`score_t = λ × model_t + (1−λ) × model_{t−1}`: a blend of this month's and last month's raw model output, meant to reduce turnover. For each test year, λ is the value with the best net Sharpe on the validation years before it, from the same grid (0.1 to 1.0) for every model. An earlier version picked λ by its Sharpe on the test period itself.

### Lookahead Bias Controls

The `PanelDataset` class enforces the split boundary exclusively on **target dates**, not on feature dates. This means a model predicting for January 2016 can safely use features from February 2014 – January 2016 without any data leakage — those are historical inputs, not future targets. A full mathematical proof is in `features/dataset.py`.

```
Val sample (T = 2016-01-31):
  Features:  2014-02-28 → 2016-01-31  ✅  historical context
  Target:    return from 2016-01-31 → 2016-02-29  ✅  strictly future
```

The zero overlap between train and validation target dates is verified by assertion at dataset construction time.

---

## 6. Results

Results without smoothing are in the table at the top.

### With smoothing

| Model | Mean IC | IC, seed range | p (IC = 0) | Sharpe | Sharpe, seed range | Return | Max drawdown | Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linear Baseline | 0.0119 | 0.0039 to 0.0203 | 0.260 | 0.33 | 0.00 to 0.59 | 4.9% | -19.2% | 45% |
| LSTM Baseline | 0.0230 | 0.0190 to 0.0251 | 0.083 | 0.88 | 0.74 to 1.00 | 15.3% | -18.6% | 22% |
| CfC (MSE) | 0.0274 | 0.0225 to 0.0305 | 0.014 | 0.97 | 0.81 to 1.05 | 14.9% | -17.0% | 49% |
| CfC + Turnover Loss | 0.0273 | 0.0145 to 0.0373 | 0.005 | 0.99 | 0.56 to 1.16 | 14.0% | -16.0% | 46% |
| Size only (no model) | 0.0382 | – | <0.001 | 1.45 | – | 18.3% | -12.7% | 6% |

λ chosen for each test year, using earlier years only:

| Model | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linear Baseline | 1.0 | 0.1 | 1.0 | 1.0 | 1.0 | 1.0 | 0.7 | 1.0 | 1.0 |
| LSTM Baseline | 0.7 | 0.2 | 0.2 | 0.8 | 0.9 | 0.5 | 0.5 | 0.5 | 0.4 |
| CfC (MSE) | 1.0 | 0.7 | 0.7 | 0.7 | 0.9 | 0.7 | 0.8 | 0.8 | 0.8 |
| CfC + Turnover Loss | 0.8 | 0.8 | 0.7 | 0.7 | 0.7 | 0.6 | 0.6 | 0.6 | 0.6 |

The chosen λ jumps between 0.1 and 1.0 for the linear model, which shows how little the validation data says about it. On the test period, CfC would have done best at λ of 0.4 to 0.5, with a Sharpe of 1.14. That number is not a fair estimate, because it needs the test data to find it.

### What is left without size

Each month's scores are regressed on size (and volatility), and the IC is computed on what remains.

| Model | IC without size | p | IC without size and volatility | p | Return correlation with size-only |
| --- | --- | --- | --- | --- | --- |
| Linear Baseline, raw | -0.0028 | 0.772 | -0.0082 | 0.301 | 0.74 |
| LSTM Baseline, raw | 0.0084 | 0.481 | -0.0052 | 0.565 | 0.84 |
| CfC (MSE), raw | 0.0070 | 0.434 | -0.0009 | 0.896 | 0.87 |
| CfC + Turnover Loss, raw | 0.0146 | 0.112 | 0.0082 | 0.171 | 0.84 |
| Linear Baseline, smoothed | -0.0046 | 0.652 | -0.0100 | 0.233 | 0.74 |
| LSTM Baseline, smoothed | 0.0027 | 0.817 | -0.0112 | 0.218 | 0.83 |
| CfC (MSE), smoothed | 0.0087 | 0.344 | 0.0004 | 0.944 | 0.88 |
| CfC + Turnover Loss, smoothed | 0.0163 | 0.069 | 0.0091 | 0.102 | 0.87 |

The CfC trained with a turnover penalty keeps the most (0.016 smoothed, p = 0.07). With eight variants tested, one result at that level would not be surprising by chance.

### CfC against the alternatives

| Comparison | IC difference | p | Annual return difference | p |
| --- | --- | --- | --- | --- |
| CfC minus LSTM Baseline, raw | -0.0025 | 0.739 | -2.2% | 0.411 |
| CfC minus Linear Baseline, raw | +0.0120 | 0.142 | +8.9% | 0.004 |
| CfC minus Size only (no model), raw | -0.0132 | 0.033 | -4.0% | 0.088 |
| CfC minus LSTM Baseline, smoothed | +0.0045 | 0.542 | -0.4% | 0.873 |
| CfC minus Linear Baseline, smoothed | +0.0156 | 0.059 | +10.1% | 0.001 |
| CfC minus Size only (no model), smoothed | -0.0107 | 0.067 | -3.4% | 0.134 |

### Volatility regimes

The hypothesis predicts that CfC's advantage over LSTM should appear when markets are volatile.

| Model | VIX ≥ 20 (33 months) | VIX < 20 (74 months) | p (high = low) |
| --- | --- | --- | --- |
| Linear Baseline | 0.0286 | 0.0059 | 0.30 |
| LSTM Baseline | 0.0505 | 0.0172 | 0.29 |
| CfC (MSE) | 0.0510 | 0.0133 | 0.14 |
| CfC + Turnover Loss | 0.0488 | 0.0145 | 0.15 |
| Size only (no model) | 0.0575 | 0.0295 | 0.22 |

CfC's lead over LSTM is +0.0005 in high-VIX months (p = 0.98) and -0.0038 in low-VIX months (p = 0.66). The two leads differ with p = 0.80.

ICs are higher in high-VIX months for every model and for size-only, but none of those differences is significant.

![Regime IC Bars](evaluation/plots/regime_ic_bars.png)

![VIX IC Timeline](evaluation/plots/vix_ic_timeline.png)

![VIX IC Scatter](evaluation/plots/vix_ic_scatter.png)

### Returns

| Year | Linear Baseline | LSTM Baseline | CfC (MSE) | CfC + Turnover Loss | Size only (no model) |
| --- | --- | --- | --- | --- | --- |
| 2016 | +6.1% | +29.4% | +20.5% | +7.0% | +26.2% |
| 2017 | -1.8% | +3.3% | +7.5% | +5.0% | +9.4% |
| 2018 | +5.6% | +22.3% | +15.3% | +9.4% | +18.1% |
| 2019 | +12.7% | +10.0% | +15.3% | +7.2% | +14.5% |
| 2020 | +13.6% | +30.3% | +23.3% | +20.1% | +29.8% |
| 2021 | +6.3% | +11.9% | +10.5% | +9.6% | +13.7% |
| 2022 | +3.3% | +18.4% | +23.2% | +30.5% | +29.7% |
| 2023 | +5.2% | +12.5% | +13.4% | +15.6% | +11.7% |
| 2024 | -3.4% | +8.4% | -1.9% | -3.5% | +9.8% |

![Cumulative Returns](evaluation/plots/cumulative_returns.png)

![Drawdowns](evaluation/plots/drawdowns.png)

*Model curves are the average return across seeds.*

### IC Time Series

![IC Time Series](evaluation/plots/ic_timeseries.png)

![IC Distribution](evaluation/plots/ic_distribution.png)

---

## 7. Limitations

These limitations are stated explicitly because intellectual honesty about methodology is itself a signal of research maturity.

**1. Survivorship bias — not fixed, and probably large**
The universe is today's S&P 500. Companies that were delisted, acquired or dropped from the index are missing, and every company in the data is known to have ended up large. A stock that was small in 2016 and is in this list is one that grew. This directly favours buying small and shorting large, which is what the benchmark does and most of what the models do. An earlier version of this README put the bias at 2–4% a year. That is not supported by anything measured here: the size bet alone earns 18% a year in this data, far above usual estimates of the size premium, so the bias could account for most of the reported returns. Fixing it needs historical index membership and prices for delisted stocks, for example from CRSP. **Until then, none of the returns here should be read as achievable.**

**2. This is primarily a price-factor model**
SimFin's free tier covers fundamental data from approximately 2019 onward. For 2006–2018, the `btm` and `quality` z-scores are imputed with 0 (cross-sectional neutral), meaning 83.8% of training samples carry no fundamental information. In practice, the model has been trained almost entirely on the four price-based factors (momentum, reversal, low-volatility, size) and learns fundamental integration only from the most recent five years of data. The architecture comparison — CfC vs LSTM vs Linear — is therefore primarily a comparison of how well each model extracts signal from *price dynamics*.

**3. Transaction cost model**
The 15 bps one-way cost is a reasonable approximation for large-cap liquid equities. Three costs are not modelled: (a) **market impact**, which scales with trade size and would be material at institutional scale for a strategy with 50–60% monthly turnover across ~50-name legs; (b) **bid-ask spread variation** across different volatility regimes; (c) **short-borrowing costs**, which for S&P 500 constituents are typically 10–50 bps annualised for non-crowded names but can be orders of magnitude higher for highly shorted stocks. Omitting these costs makes the reported returns optimistic. A production cost model would reduce net returns by an estimated additional 100–200 bps annually.

**4. No portfolio optimisation**
The long-short portfolio uses naïve equal weighting within each decile leg. A mean-variance optimiser with factor-risk constraints (the standard at systematic equity funds including Robeco) would reduce factor and sector concentrations, lower realised volatility, and likely improve risk-adjusted returns. The current setup does not neutralise sector, market-beta, or size exposures within each leg.

**5. Monthly granularity**
All signals and rebalancing are at monthly frequency. Intramonth dynamics — particularly relevant for the short-term reversal factor — are invisible to the model.

**6. Single architecture configuration**
The CfC is evaluated at units=64, sequence_length=24. A systematic hyperparameter search (units ∈ {32, 64, 128}, lookback ∈ {12, 24, 36}) would provide more robust conclusions.

---

**7. Remaining gaps in the market cap data**
Yahoo's share counts start in late 2015. Earlier months use the first available count, so buybacks and share issues before then are missing. Counts for companies with several share classes (for example Alphabet and Blackstone) jump between definitions. For ten companies that Yahoo no longer covers, market cap uses the dividend-adjusted price, which understates it somewhat.

---

## 8. What I Would Do Next

1. **Point-in-time constituent database** — By far the most important step. Use historical S&P 500 membership with prices for delisted companies (CRSP, or Compustat via WRDS). Without it, no result here can be trusted as a return estimate.

2. **Make the models size-neutral** — Remove size from the target or the portfolio, so that a model can only score by finding something other than the size effect.

3. **Full fundamental data coverage** — Extend `btm` and `quality` back to 2006, since 83.8% of training samples have no fundamental data.

4. **LTC baseline and hyperparameter sensitivity** — Only worth doing once a model has been shown to beat the size-only benchmark.

---

## 9. Repository Structure

```
cfc-equity-factors/
│
├── README.md
├── requirements.txt
├── run_experiment.py          # Master script: runs all walk-forward evaluations
│
├── data/
│   ├── download_prices.py     # yfinance downloader → prices_raw.parquet
│   ├── download_splits.py     # Split history; rebuilds market_cap in prices_raw.parquet
│   ├── market_cap.py          # Split-consistent market cap
│   ├── splits.csv
│   ├── download_fundamentals.py # SimFin downloader → fundamentals_raw.parquet
│   └── sp500_constituents.csv
│
├── features/
│   ├── compute_factors.py     # 6 factors, PIT lag, cross-sectional z-score
│   ├── normalise.py
│   └── dataset.py             # PanelDataset: leak-proof (Date, Ticker) → (X, y)
│
├── models/
│   ├── cfc_model.py           # CfCModel: AutoNCP wiring, 16,621 params
│   ├── lstm_baseline.py       # LSTMBaseline: ~5,000 params
│   ├── tft_baseline.py
│   └── linear_baseline.py     # LinearBaseline: 145 params
│
├── training/
│   ├── train.py               # train_one_epoch, evaluate, run_training
│   ├── walk_forward.py        # Expanding-window walk-forward loop
│   ├── loss.py
│   └── config.yaml
│
├── evaluation/
│   ├── summary.py             # All results tables → results.md
│   ├── predictions.py         # Loads predictions per seed; size-only benchmark
│   ├── ic_analysis.py         # IC, ICIR, t-stat, IC time series plots
│   ├── backtest.py            # Long-short portfolio, Sharpe, drawdown
│   ├── regime_analysis.py     # IC by VIX regime
│   ├── signal_smoothing.py    # Smoothing, with λ chosen on earlier years
│   └── plots/                 # All generated figures
│
└── tests/                     # python -m pytest tests
```

---

## 10. Reproducing the Results

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download prices, splits and share counts (~20 min, requires internet)
python data/download_prices.py

# 3. Download fundamental data (requires free SimFin API key)
python data/download_fundamentals.py --api-key YOUR_KEY

# 4. Compute factors
python features/compute_factors.py

# 5. Train every model with five seeds (~1.5 hours on 4 CPU cores)
python run_experiment.py --workers 4

# 6. Results tables, then figures
python evaluation/summary.py
python evaluation/ic_analysis.py
python evaluation/backtest.py
python evaluation/regime_analysis.py
```

---

## References

- Hasani, R., Lechner, M., Amini, A., Rus, D., & Grosse-Wentrup, M. (2022). *Closed-form continuous-time neural networks.* Nature Machine Intelligence.
- Lechner, M., Hasani, R., Amini, A., Henzinger, T. A., Rus, D., & Grosse-Wentrup, M. (2020). *Neural circuit policies enabling auditable autonomy.* Nature Machine Intelligence.
- Fama, E. F., & French, K. R. (1992). *The cross-section of expected stock returns.* Journal of Finance.
- Jegadeesh, N., & Titman, S. (1993). *Returns to buying winners and selling losers.* Journal of Finance.
- Novy-Marx, R. (2013). *The other side of value: The gross profitability premium.* Journal of Financial Economics.

---

*Built as part of a Master's research project to demonstrate quantitative equity research methodology and novel deep learning architectures. The CfC architecture was originally encountered in a robotics/control context; this project investigates its application to financial time series.*
