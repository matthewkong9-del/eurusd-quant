# EXP-006 — Daily time-series momentum, 7 FX pairs (pre-registered H-n/H-o/H-p)

- Date: 2026-12-20
- Commit: 233cf36
- UTC day boundary: 17:00 (fixed, identical for all pairs).
- V1 = 126-day lookback, V2 = 252-day; sigma60 scaling, 0.10/√252 vol
  target, 1/7 per-pair scale, 3x leverage cap; weekly rebalance at the
  next daily bar's open; real bid/ask, slippage 0.2 pips/side baseline.
- Carry/swap NOT modelled (limitation). Evaluation 2015-01-01..2023-12-31.
- Implementation note (recorded honestly): the first placebo implementation
  flipped signals per DAY, which churned the book daily (turnover 1.36 vs
  0.059) and made costs dominate; fixed to one coin flip per pair per run
  (the pre-registered "flipped signals") and re-run. Real-strategy results
  were unchanged by the fix.
## V1 (lookback 126 days) — baseline costs

| metric | value |
|---|---|
| annualised return | -0.0372 |
| annualised vol | 0.0594 |
| Sharpe | -0.6088 |
| Sharpe 99% CI (block 20, 5000) | [-1.3025, +0.1021] |
| max drawdown | 0.3562 |
| worst month | -0.0470 |
| turnover (daily mean) | 0.0586 |
| avg cost per year (return terms) | +0.0148 |
| Sharpe 2015-2019 | -0.8170 |
| Sharpe 2020-2023 | -0.4166 |

| year | return |
|---|---|
| 2015 | -0.0162 |
| 2016 | -0.0212 |
| 2017 | -0.0697 |
| 2018 | -0.0752 |
| 2019 | -0.0814 |
| 2020 | -0.0242 |
| 2021 | -0.0335 |
| 2022 | +0.0266 |
| 2023 | -0.1115 |

- positive years 2015-2023: 1/9

| pair | annualised contribution |
|---|---|
| EURUSD | +0.0050 |
| GBPUSD | +0.0002 |
| USDJPY | -0.0017 |
| AUDUSD | -0.0057 |
| USDCAD | -0.0082 |
| USDCHF | -0.0073 |
| NZDUSD | -0.0037 |

| slippage pips/side | Sharpe | annualised return |
|---|---|---|
| 0.0 | -0.5989 | -0.0367 |
| 0.5 | -0.6236 | -0.0381 |
| 1.0 | -0.6483 | -0.0395 |

### placebo (flipped signals, 200 seeded runs)

- placebo Sharpe: mean -0.3720, sd 0.3417, min -1.1353, max +0.3670, 95th pct +0.1692
- real Sharpe -0.6088 vs 95th pct: below

## V2 (lookback 252 days) — baseline costs

| metric | value |
|---|---|
| annualised return | -0.0251 |
| annualised vol | 0.0580 |
| Sharpe | -0.4094 |
| Sharpe 99% CI (block 20, 5000) | [-1.2030, +0.4040] |
| max drawdown | 0.3019 |
| worst month | -0.0548 |
| turnover (daily mean) | 0.0422 |
| avg cost per year (return terms) | +0.0103 |
| Sharpe 2015-2019 | -0.7216 |
| Sharpe 2020-2023 | -0.1107 |

| year | return |
|---|---|
| 2015 | -0.0143 |
| 2016 | -0.0656 |
| 2017 | -0.0925 |
| 2018 | -0.0087 |
| 2019 | -0.0481 |
| 2020 | -0.0136 |
| 2021 | -0.0498 |
| 2022 | +0.1007 |
| 2023 | -0.0748 |

- positive years 2015-2023: 1/9

| pair | annualised contribution |
|---|---|
| EURUSD | -0.0007 |
| GBPUSD | +0.0020 |
| USDJPY | -0.0042 |
| AUDUSD | -0.0010 |
| USDCAD | -0.0074 |
| USDCHF | -0.0014 |
| NZDUSD | -0.0009 |

| slippage pips/side | Sharpe | annualised return |
|---|---|---|
| 0.0 | -0.4023 | -0.0247 |
| 0.5 | -0.4201 | -0.0257 |
| 1.0 | -0.4378 | -0.0267 |

### placebo (flipped signals, 200 seeded runs)

- placebo Sharpe: mean -0.2491, sd 0.2330, min -0.7855, max +0.1475, 95th pct +0.1254
- real Sharpe -0.4094 vs 95th pct: below

