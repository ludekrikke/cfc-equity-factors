<!-- Written by evaluation/summary.py. Do not edit by hand. -->

### Raw scores

| Model | Mean IC | IC, seed range | p (IC = 0) | Sharpe | Sharpe, seed range | Return | Max drawdown | Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linear Baseline | 0.0129 | 0.0050 to 0.0250 | 0.205 | 0.36 | 0.09 to 0.56 | 5.3% | -18.7% | 46% |
| LSTM Baseline | 0.0274 | 0.0226 to 0.0299 | 0.041 | 0.95 | 0.83 to 1.11 | 16.4% | -18.3% | 28% |
| CfC (MSE) | 0.0249 | 0.0228 to 0.0279 | 0.022 | 0.94 | 0.70 to 1.02 | 14.2% | -16.8% | 59% |
| CfC + Turnover Loss | 0.0250 | 0.0103 to 0.0372 | 0.010 | 0.78 | 0.25 to 1.05 | 11.3% | -17.3% | 59% |
| Size only (no model) | 0.0382 | – | <0.001 | 1.45 | – | 18.3% | -12.7% | 6% |

### Smoothed scores

| Model | Mean IC | IC, seed range | p (IC = 0) | Sharpe | Sharpe, seed range | Return | Max drawdown | Turnover |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linear Baseline | 0.0119 | 0.0039 to 0.0203 | 0.260 | 0.33 | 0.00 to 0.59 | 4.9% | -19.2% | 45% |
| LSTM Baseline | 0.0230 | 0.0190 to 0.0251 | 0.083 | 0.88 | 0.74 to 1.00 | 15.3% | -18.6% | 22% |
| CfC (MSE) | 0.0274 | 0.0225 to 0.0305 | 0.014 | 0.97 | 0.81 to 1.05 | 14.9% | -17.0% | 49% |
| CfC + Turnover Loss | 0.0273 | 0.0145 to 0.0373 | 0.005 | 0.99 | 0.56 to 1.16 | 14.0% | -16.0% | 46% |
| Size only (no model) | 0.0382 | – | <0.001 | 1.45 | – | 18.3% | -12.7% | 6% |

### λ chosen for each test year

| Model | 2016 | 2017 | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Linear Baseline | 1.0 | 0.1 | 1.0 | 1.0 | 1.0 | 1.0 | 0.7 | 1.0 | 1.0 |
| LSTM Baseline | 0.7 | 0.2 | 0.2 | 0.8 | 0.9 | 0.5 | 0.5 | 0.5 | 0.4 |
| CfC (MSE) | 1.0 | 0.7 | 0.7 | 0.7 | 0.9 | 0.7 | 0.8 | 0.8 | 0.8 |
| CfC + Turnover Loss | 0.8 | 0.8 | 0.7 | 0.7 | 0.7 | 0.6 | 0.6 | 0.6 | 0.6 |

### IC after removing size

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

### CfC against the alternatives (paired by month)

| Comparison | IC difference | p | Annual return difference | p |
| --- | --- | --- | --- | --- |
| CfC minus LSTM Baseline, raw | -0.0025 | 0.739 | -2.2% | 0.411 |
| CfC minus Linear Baseline, raw | +0.0120 | 0.142 | +8.9% | 0.004 |
| CfC minus Size only (no model), raw | -0.0132 | 0.033 | -4.0% | 0.088 |
| CfC minus LSTM Baseline, smoothed | +0.0045 | 0.542 | -0.4% | 0.873 |
| CfC minus Linear Baseline, smoothed | +0.0156 | 0.059 | +10.1% | 0.001 |
| CfC minus Size only (no model), smoothed | -0.0107 | 0.067 | -3.4% | 0.134 |

### IC by volatility regime, raw scores

| Model | VIX ≥ 20 (33 months) | VIX < 20 (74 months) | p (high = low) |
| --- | --- | --- | --- |
| Linear Baseline | 0.0286 | 0.0059 | 0.30 |
| LSTM Baseline | 0.0505 | 0.0172 | 0.29 |
| CfC (MSE) | 0.0510 | 0.0133 | 0.14 |
| CfC + Turnover Loss | 0.0488 | 0.0145 | 0.15 |
| Size only (no model) | 0.0575 | 0.0295 | 0.22 |

CfC's lead over LSTM is +0.0005 in high-VIX months (p = 0.98) and -0.0038 in low-VIX months (p = 0.66). The two leads differ with p = 0.80.

### Net return by year, raw scores (sum of monthly returns)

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
