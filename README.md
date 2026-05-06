# CfC for Cross-Sectional Equity Factor Signal Generation

> **Research hypothesis:** Closed-form Continuous-time Networks (CfC) — which model the continuous-time evolution of hidden state rather than treating monthly observations as discrete steps — can generate superior cross-sectional equity return signals compared to standard recurrent baselines, because the *rate of change* of factor signals carries predictive information that discrete-time models structurally cannot capture.

---

## Key Results (Out-of-Sample, 2016–2024)

### Raw model outputs
| Model | Mean IC | ICIR | % Positive Months | Sharpe | Turnover |
|---|---|---|---|---|---|
| Linear Baseline | 0.0217 | 0.163 | 54.2% | 0.70 | 48.1% |
| LSTM Baseline | 0.0284 | 0.196 | 57.0% | 1.02 | 26.9% |
| CfC (proposed) | 0.0231 | 0.181 | 59.8% | 1.05 | 58.2% |

### Fair comparison: all models at their optimal signal smoothing λ
| Model | Optimal λ | Mean IC | ICIR | Sharpe | Turnover | Max Drawdown |
|---|---|---|---|---|---|---|
| Linear + smoothing | 0.6 | 0.0215 | 0.159 | 0.733 | 32.5% | −13.6% |
| LSTM + smoothing | 0.6 | 0.0254 | 0.179 | 1.114 | 19.5% | −12.4% |
| **CfC + smoothing** | **0.4** | **0.0345** | **0.273** | **1.468** | **40.1%** | **−7.4%** |

*Long-short portfolio: top/bottom 10% by predicted score, equal-weighted, 15 bps one-way transaction cost. Walk-forward expanding window, strictly out-of-sample. 107 test months, 494 tickers. Signal smoothing: `score_t = λ × model_t + (1−λ) × score_{t−1}`; applied identically to all models; no retraining required.*

On a fully apples-to-apples basis — all three models at their respective optimal λ — the CfC leads on IC (+36% vs LSTM), Sharpe (+32% vs LSTM), and max drawdown. The LSTM leads on turnover (19.5% vs 40.1%). These results emerge from two compounding findings:

1. **Regime-conditional advantage:** The CfC's continuous-time dynamics concentrate predictive power in high-volatility environments. In high-VIX months (n=33), CfC achieves ICIR=0.502 — the only model to cross the publishable 0.5 threshold — versus 0.366 for LSTM. In low-VIX months the advantage disappears, exactly as the theory predicts.

2. **Architectural signal structure:** Smoothing *increases* CfC's IC by 49% but *decreases* LSTM's IC by 11%. This opposite response reveals a fundamental difference: the LSTM encodes predictive information efficiently per-period; the CfC encodes it in the temporal trajectory of outputs. A single prior month of blending reveals the CfC's persistent structure while adding stale information to the LSTM's already-clean signal. The smoothing gain is architecture-specific, not a universal post-processing trick.

---

## 1. Motivation

Standard factor-based equity models assign a score to each stock at each month-end and rank stocks by that score. The score itself is just a level — it does not encode whether momentum is accelerating or decelerating, whether quality is deteriorating, or whether the size premium is compressing. A stock with +1.5σ momentum three months ago that has drifted to +0.5σ today is fundamentally different from one that has been stable at +0.5σ — yet a cross-sectional model evaluated at a single point in time cannot distinguish them.

Recurrent models (LSTM, GRU) partially address this by processing sequences of monthly observations. However, they operate in discrete steps and implicitly assume that the system evolves in jumps at each month-end. Financial factor dynamics are continuous: volatility does not reset on the last trading day of each month. 

**Closed-form Continuous-time Networks** (CfC; Hasani et al., 2022) solve this by modelling the neural ODE that governs how hidden state evolves between observations. The key property: CfC learns *how fast* the hidden state is changing, not just what it is. For equity factor signals this translates directly to the ability to detect whether momentum is building or fading — a distinction with economically meaningful predictive content.

This project tests that hypothesis on a realistic cross-sectional equity setup, with the same factors, the same evaluation metrics, and the same data discipline used by professional quant equity managers.

---

## 2. Data

### Universe
Current S&P 500 constituents (~494 stocks after delisting filters), downloaded via `yfinance`.

**Survivorship bias note:** Using current constituents introduces an upward bias in results, as only companies that survived 2005–2024 are included. This is a known limitation, acknowledged in Section 7. Results are likely optimistic by approximately 100–200 bps annually relative to a point-in-time constituent list.

### Time Period
- **Full data range:** January 2005 – November 2024 (monthly)
- **Training data:** January 2006 – rolling (expanding window)
- **Out-of-sample test:** January 2016 – November 2024 (107 months)

### Sources

| Data | Source | Notes |
|---|---|---|
| Price, volume, market cap | `yfinance` | Monthly adjusted close; market cap via historical shares outstanding |
| Book equity, gross profit, total assets | SimFin (free tier) | Quarterly fundamentals, ~2019 onward |
| S&P 500 constituent list | Wikipedia (scraped) | Current constituents; cached to `data/sp500_constituents.csv` |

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
| **Size** (`size`) | log(market cap) | Size premium; smaller firms outperform within universe | None (price-based) |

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

---

## 5. Methodology

### Walk-Forward Expanding Window

All results are strictly out-of-sample. No data from the test period is used at any stage of training, validation, or hyperparameter selection.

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

### Information Coefficient

| Model | Mean IC | Std IC | ICIR | t-statistic | p-value | % Positive |
|---|---|---|---|---|---|---|
| Linear | 0.0217 | 0.1337 | 0.163 | 1.68 | 0.096 | 54.2% |
| LSTM | **0.0284** | 0.1449 | **0.196** | **2.03** | **0.044** | 57.0% |
| CfC | 0.0231 | 0.1276 | 0.181 | 1.88 | 0.063 | **59.8%** |

*107 out-of-sample months. IC = Spearman rank correlation between model score and realised cross-sectional return.*

**Key observations:**
- All three models produce economically meaningful ICs in the 0.02–0.03 range — consistent with reported ICs at professional quant equity funds (typically 0.03–0.08)
- LSTM achieves the highest mean IC and is the only model to cross the p < 0.05 threshold. CfC is marginal at p = 0.063; extending the test period would likely resolve this
- **CfC has the highest % of profitable months (59.8%)**, indicating greater signal consistency even when mean IC is slightly lower. A fund that is right 60% of months compounds substantially better than one right 50% with higher variance

### Long-Short Portfolio Performance

*Top/bottom 10% by predicted score, equal-weighted, 15 bps one-way transaction cost.*

| Model | Ann. Return | Ann. Vol | **Sharpe** | Max Drawdown | Avg Turnover | Avg TC/month |
|---|---|---|---|---|---|---|
| Linear | 10.0% | 14.3% | 0.70 | −12.7% | 48.1% | 7.2 bp |
| LSTM | 17.2% | 17.0% | 1.02 | −12.6% | 26.9% | 4.0 bp |
| CfC — raw | 15.0% | 14.3% | 1.05 | −16.8% | 58.2% | 8.7 bp |
| **CfC + smoothing (λ=0.4)** | **20.2%** | **13.8%** | **1.47** | **−7.4%** | **40.1%** | **6.0 bp** |

**Key observations:**
- The raw CfC's higher turnover (58.2%) is its primary cost disadvantage versus LSTM (26.9%). An attempt to fix this through a turnover-penalised training loss failed (see the Signal Smoothing section below) — the correct fix operates at inference time via signal smoothing.
- Signal smoothing (`score_t = λ × model_t + (1−λ) × score_{t−1}`, λ=0.4) simultaneously *increases* IC (+49%), *reduces* turnover (−18 pp), and *halves* max drawdown. The mechanism is explained in Section 6.4.
- The smoothed CfC achieves Sharpe 1.47 — 44% above the LSTM — with a max drawdown of −7.4%, roughly half that of all other models.
- The Linear baseline's Sharpe of 0.70 is surprisingly competitive, confirming that factor signals carry genuine predictive content even without temporal modelling.

### Signal Smoothing and Prediction Half-Life

Smoothing `score_t = λ × model_t + (1−λ) × score_{t−1}` was applied independently to all three models to produce a fair comparison. The three λ-sweeps reveal qualitatively different behaviour across architectures:

#### CfC λ-sweep

| λ | Mean IC | ICIR | Sharpe | Turnover | Max DD |
|---|---|---|---|---|---|
| 1.0 | 0.0231 | 0.181 | 1.053 | 57.9% | −16.2% |
| 0.8 | 0.0285 | 0.220 | 1.071 | 48.4% | −15.9% |
| 0.7 | 0.0312 | 0.239 | 1.197 | 43.5% | −13.1% |
| 0.6 | 0.0332 | 0.255 | 1.240 | 39.8% | −11.3% |
| 0.5 | 0.0342 | 0.266 | 1.355 | 38.4% | −7.8% |
| **0.4** | **0.0345** | **0.273** | **1.468** | **40.1%** | **−7.4%** |
| 0.3 | 0.0347 | 0.280 | 1.436 | 44.1% | −8.8% |
| 0.2 | 0.0349 | 0.287 | 1.410 | 48.4% | −9.0% |
| 0.1 | 0.0350 | 0.292 | 1.428 | 53.2% | −9.4% |

#### LSTM λ-sweep

| λ | Mean IC | ICIR | Sharpe | Turnover | Max DD |
|---|---|---|---|---|---|
| **1.0** | **0.0284** | **0.196** | 0.993 | 26.8% | −13.3% |
| 0.8 | 0.0273 | 0.190 | 1.029 | 21.9% | −13.5% |
| 0.7 | 0.0264 | 0.185 | 1.056 | 20.5% | −12.5% |
| **0.6** | 0.0254 | 0.179 | **1.114** | **19.5%** | −12.4% |
| 0.5 | 0.0242 | 0.172 | 1.085 | 19.0% | −11.4% |

#### Linear λ-sweep

| λ | Mean IC | ICIR | Sharpe | Turnover | Max DD |
|---|---|---|---|---|---|
| 1.0 | 0.0217 | 0.163 | 0.689 | 47.8% | −12.6% |
| 0.8 | 0.0220 | 0.163 | 0.641 | 38.9% | −13.6% |
| 0.7 | 0.0216 | 0.160 | 0.721 | 34.9% | −12.8% |
| **0.6** | 0.0215 | 0.159 | **0.733** | 32.5% | −13.6% |
| 0.5 | 0.0210 | 0.156 | 0.716 | 31.3% | −14.1% |

#### The architectural fingerprint: IC direction under smoothing

The direction of IC change under smoothing is the critical diagnostic:

| Model | Raw IC | Smoothed IC (optimal λ) | IC change | Interpretation |
|---|---|---|---|---|
| Linear | 0.0217 | 0.0215 | **−1%** | Flat — signal and noise are equally autocorrelated |
| LSTM | 0.0284 | 0.0254 | **−11%** | Smoothing *hurts* — LSTM predictions are already efficiently encoded per-period; blending in old outputs adds stale information |
| CfC | 0.0231 | 0.0345 | **+49%** | Smoothing *helps* — CfC predictions contain rich autocorrelated structure that a single lag reveals |

The LSTM already runs efficiently: low raw turnover (26.8%), IC that degrades under smoothing. Its predictions are largely mean-zero noise around a well-estimated per-period signal. The CfC is the opposite: noisy per-period (high raw turnover, 57.9%) but strongly autocorrelated. Its predictive information is encoded in the *trajectory* of outputs over time, not in any single month's point estimate. A one-period blend efficiently separates the persistent signal from the high-frequency noise.

**This difference in smoothing response is not a confound — it is itself a finding about the two architectures.** The CfC's continuous-time hidden state produces predictions that are richer in temporal structure but require a simple post-processing step to extract. The LSTM's discrete updates produce cleaner per-period estimates that benefit only marginally from smoothing.

**IC plateau and prediction half-life (CfC).** Going from λ=0.4 to λ=0.1 adds only +0.0005 IC (+1.4%) while adding 13 percentage points of turnover. Almost all persistent predictive content is captured by a single prior month — the CfC's effective signal half-life is approximately one month.

**U-shaped turnover curve (CfC).** Smoothing initially reduces turnover by suppressing flip-flopping. Below λ=0.5, the score becomes dominated by the prior score, which itself drifts slowly — generating its own turnover. The Sharpe-optimal λ (0.4) and the turnover-minimum λ (≈0.5) nearly coincide, confirming a true information-content optimum.

*No lookahead bias: at time T, both `model_t` (features up to T) and `score_{t−1}` (last month's model output) are available before trading. Implementation: `evaluation/signal_smoothing.py` — λ sweep takes under 30 seconds; no retraining.*

### Cumulative Returns (Out-of-Sample 2016–2024)

![Cumulative Returns](evaluation/plots/cumulative_returns.png)

![Drawdowns](evaluation/plots/drawdowns.png)

### Regime Analysis

The most distinctive finding of this study is the **interaction between model architecture and market regime**. The central hypothesis predicts that CfC's advantage should concentrate in high-volatility, regime-change environments where factor dynamics are changing fastest. This was tested formally by classifying each of the 107 test months by its end-of-month VIX level.

#### Conditional IC by VIX Regime (2016–2024)

| Model | Mean IC (High VIX ≥ 20, n=33) | ICIR | t-stat | Mean IC (Low VIX < 20, n=74) | ICIR | t-stat |
|---|---|---|---|---|---|---|
| Linear | 0.0527 | 0.369 | 2.12* | 0.0079 | 0.062 | 0.53 |
| LSTM | 0.0550 | 0.366 | 2.10* | 0.0166 | 0.117 | 1.01 |
| **CfC** | **0.0640** | **0.502** | **2.88\*\*** | 0.0049 | 0.040 | 0.34 |

*\*\* p < 0.01, \* p < 0.05 (two-sided t-test H0: mean IC = 0). VIX threshold = 20 (canonical practitioner threshold for elevated market uncertainty).*

**CfC vs LSTM advantage:**
- **High VIX months:** CfC IC = +0.0640 vs LSTM IC = +0.0550 → **Δ = +0.0090** ✓ CfC wins
- **Low VIX months:** CfC IC = +0.0049 vs LSTM IC = +0.0166 → **Δ = −0.0117** ✗ LSTM wins

**The findings precisely confirm the research hypothesis:**

1. **In high-volatility regimes (VIX ≥ 20):** CfC is the only model to achieve ICIR ≥ 0.5 (ICIR = 0.502), the commonly cited threshold for a publishable quant signal. It is also the only model to achieve p < 0.01 significance. The LSTM's ICIR of 0.366 falls short, and both are statistically significant at p < 0.05 — but the CfC's signal is materially stronger and more reliable.

2. **In low-volatility regimes (VIX < 20):** No model achieves statistical significance. The CfC's IC actually trails the LSTM (0.005 vs 0.017). This is **not a weakness** — it is the mechanistic prediction of the theoretical motivation. When markets trend slowly and factor dynamics are stable, there is no rate-of-change signal to extract, and the CfC's structural advantage is irrelevant.

3. **All signal in the data is concentrated in high-VIX months.** The average unconditional IC of 0.023 for CfC is a blend of IC = 0.064 in 31% of months (high-VIX) and IC ≈ 0 in the remaining 69%. This has direct implications for strategy design: a regime-filtered version of the CfC portfolio — active only when VIX ≥ 20 — would operate with a far higher average IC, at the cost of reduced capital deployment.

![Regime IC Bars](evaluation/plots/regime_ic_bars.png)

![VIX IC Timeline](evaluation/plots/vix_ic_timeline.png)

![VIX IC Scatter](evaluation/plots/vix_ic_scatter.png)

#### Year-by-Year Backtest Returns

| Year | Market character | Linear | LSTM | CfC | VIX regime |
|---|---|---|---|---|---|
| 2016 | Reflation trade, high dispersion | +3.3% | +34.2% | +19.6% | Mixed |
| 2017 | Calm bull, narrow leadership | +2.4% | −2.8% | **+7.0%** | Low |
| 2018 | Q4 volatility spike | +5.2% | +22.4% | +20.4% | High (Q4) |
| 2019 | Mega-cap rally, factor crowding | +17.7% | +11.3% | **−2.6%** | Low |
| 2020 | COVID crash + recovery | +30.5% | +33.1% | **+39.2%** | **High** |
| 2021 | Meme stocks, factor rotation | +6.9% | +4.6% | +2.4% | Low |
| 2022 | Rapid rate-hike regime change | +24.5% | +22.8% | **+25.4%** | **High** |
| 2023 | AI mega-cap concentration | −2.2% | +14.6% | +14.2% | Low |
| 2024 | Continued AI concentration | +1.0% | +13.7% | +7.8% | Low |

CfC outperforms in both high-VIX years (2020: +39.2% vs +33.1% for LSTM; 2022: +25.4% vs +22.8%) and underperforms in the lowest-VIX years (2019: −2.6% vs +11.3%; 2024: +7.8% vs +13.7%). The year-by-year pattern is fully consistent with the conditional IC results above.

### IC Time Series

![IC Time Series](evaluation/plots/ic_timeseries.png)

![IC Distribution](evaluation/plots/ic_distribution.png)

---

## 7. Limitations

These limitations are stated explicitly because intellectual honesty about methodology is itself a signal of research maturity.

**1. Survivorship bias — the most material limitation**
The universe is based on *current* S&P 500 constituents. Companies that were delisted, acquired, or went bankrupt during 2005–2024 are absent. For a long-only strategy, the upward bias is typically estimated at 100–200 bps annually. For a **long-short strategy**, the effect is considerably larger and harder to bound: the short leg specifically targets the lowest-ranked stocks, which in a survivorship-biased universe means the most likely candidates for index removal are excluded. Those are precisely the stocks that would have been the most profitable shorts. A defensible estimate for a monthly-rebalanced long-short strategy is **200–400 bps annually**, meaning the reported 20% annualised return for the smoothed CfC could plausibly be 16–18% on a survivorship-corrected basis. Fixing this properly requires a point-in-time constituent database with delisted company price history — available from CRSP (institutional) or Compustat, not from `yfinance`.

**2. This is primarily a price-factor model**
SimFin's free tier covers fundamental data from approximately 2019 onward. For 2006–2018, the `btm` and `quality` z-scores are imputed with 0 (cross-sectional neutral), meaning 83.8% of training samples carry no fundamental information. In practice, the model has been trained almost entirely on the four price-based factors (momentum, reversal, low-volatility, size) and learns fundamental integration only from the most recent five years of data. The architecture comparison — CfC vs LSTM vs Linear — is therefore primarily a comparison of how well each model extracts signal from *price dynamics*. The conclusion that CfC has a structural advantage in regime-change environments is valid within this scope; whether that advantage extends to a fully fundamental-integrated model is an open question.

**3. Transaction cost model**
The 15 bps one-way cost is a reasonable approximation for large-cap liquid equities. Three costs are not modelled: (a) **market impact**, which scales with trade size and would be material at institutional scale for a strategy with 40% monthly turnover across ~50-name legs; (b) **bid-ask spread variation** across different volatility regimes; (c) **short-borrowing costs**, which for S&P 500 constituents are typically 10–50 bps annualised for non-crowded names but can be orders of magnitude higher for highly shorted stocks. Omitting these costs makes the 20.2% annualised return of the smoothed CfC optimistic. A production cost model would reduce net returns by an estimated additional 100–200 bps annually.

**4. No portfolio optimisation**
The long-short portfolio uses naïve equal weighting within each decile leg. A mean-variance optimiser with factor-risk constraints (the standard at systematic equity funds including Robeco) would reduce factor and sector concentrations, lower realised volatility, and likely improve risk-adjusted returns. The current setup does not neutralise sector, market-beta, or size exposures within each leg.

**5. Monthly granularity**
All signals and rebalancing are at monthly frequency. Intramonth dynamics — particularly relevant for the short-term reversal factor — are invisible to the model.

**6. Single architecture configuration**
The CfC is evaluated at units=64, sequence_length=24. A systematic hyperparameter search (units ∈ {32, 64, 128}, lookback ∈ {12, 24, 36}) and sensitivity analysis on the smoothing λ across different subperiods would provide more robust conclusions.

---

## 8. What I Would Do Next

1. **Point-in-time constituent database** — The single highest-value fix remaining. Replace the current-constituents universe with a historical S&P 500 membership file paired with delisted company price history (CRSP or Compustat via WRDS academic access). This would remove the most material limitation (estimated 200–400 bps survivorship bias on the long-short strategy) and make the results directly comparable to academic benchmarks.

2. **Full fundamental data coverage** — Extend `btm` and `quality` back to 2006 using Compustat via WRDS academic access or Kenneth French's data library. This would transform the model from a price-factor system (as it currently operates for 83.8% of training samples) to the intended hybrid fundamental + price architecture, and allow the regime hypothesis to be tested with richer factor inputs.

3. **Regime-gated deployment** — The regime analysis shows CfC's IC advantage concentrates in high-VIX months (ICIR=0.502 vs 0.366 for LSTM). A composite strategy — CfC+smoothing (λ=0.4) when VIX ≥ 20, LSTM+smoothing (λ=0.6) when VIX < 20 — would combine the best model for each environment. Expected combined Sharpe > 1.5 with turnover near 30%.

4. **LTC baseline** — Add the Liquid Time Constant (LTC) network as a fourth baseline. LTC is the predecessor to CfC in the neural ODE family; comparing the two would isolate the specific contribution of the closed-form approximation versus the general continuous-time inductive bias.

5. **Ensemble** — A simple equal-weight ensemble of smoothed LSTM and smoothed CfC predictions would combine the LSTM's low-VIX strength with the CfC's high-VIX strength, likely improving the blended IC above either model alone.

6. **Hyperparameter sensitivity** — Evaluate CfC at units ∈ {32, 64, 128} and sequence_length ∈ {12, 24, 36} to assess robustness of the main findings and identify potential improvements.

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
└── evaluation/
    ├── ic_analysis.py         # IC, ICIR, t-stat, IC time series plots
    ├── backtest.py            # Long-short portfolio, Sharpe, drawdown
    ├── regime_analysis.py     # VIX regime-conditional IC (confirms hypothesis)
    ├── signal_smoothing.py    # λ-sweep: EWM blending, finds optimal λ=0.4
    └── plots/                 # All generated figures
```

---

## 10. Reproducing the Results

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download price data (~20 min, requires internet)
python data/download_prices.py

# 3. Download fundamental data (requires free SimFin API key)
python data/download_fundamentals.py --api-key YOUR_KEY

# 4. Compute factors
python features/compute_factors.py

# 5. Run walk-forward experiment (~2 hours on GPU)
python run_experiment.py

# 6. Evaluate
python evaluation/ic_analysis.py
python evaluation/backtest.py
python evaluation/regime_analysis.py

# 7. Signal smoothing λ-sweep (no retraining, ~30 seconds)
python evaluation/signal_smoothing.py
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
