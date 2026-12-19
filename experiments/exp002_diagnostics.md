# EXP-002 — Diagnostics for the FLAGGED EXP-001 AUC (pre-registered H-a..H-d)

- Date: 2026-12-20
- Commit: dcfc673
- Seed: 42
- Booster: xgboost
- Rows kept: train 171815, validation 49122
- Hyperparameters: identical to EXP-001 (no tuning).
## Step 3a — Placebo: models trained on SHUFFLED labels (5 seeds), scored on TRUE validation labels

| Model | mean AUC | min | max |
|---|---|---|---|
| logistic | 0.4966 | 0.4925 | 0.5028 |
| xgboost | 0.4972 | 0.4902 | 0.5065 |
| control_logistic | 0.4958 | 0.4873 | 0.4996 |
| control_booster | 0.4982 | 0.4965 | 0.5001 |

## Step 3b — Placebo: real models vs validation labels circularly shifted (5 offsets >= 2000 bars)

| Model | mean AUC | min | max |
|---|---|---|---|
| logistic | 0.5014 | 0.4968 | 0.5071 |
| xgboost | 0.5022 | 0.4978 | 0.5054 |
| control_logistic | 0.5013 | 0.4970 | 0.5068 |
| control_booster | 0.4999 | 0.4906 | 0.5084 |

## Step 4a — target_ret_4 by UTC hour, train vs validation

| hour | train up% | val up% | train pips | val pips |
|---|---|---|---|---|
| 0 | 0.504 | 0.491 | +0.045 | +0.011 |
| 1 | 0.538 | 0.523 | +0.594 | +0.251 |
| 2 | 0.542 | 0.533 | +0.384 | +0.378 |
| 3 | 0.463 | 0.467 | -0.233 | -0.580 |
| 4 | 0.502 | 0.500 | -0.000 | +0.115 |
| 5 | 0.504 | 0.492 | +0.057 | -0.259 |
| 6 | 0.496 | 0.508 | -0.238 | +0.409 |
| 7 | 0.516 | 0.525 | +0.013 | +0.552 |
| 8 | 0.481 | 0.506 | -0.576 | -0.165 |
| 9 | 0.475 | 0.494 | -0.507 | -0.267 |
| 10 | 0.488 | 0.442 | -0.426 | -1.321 |
| 11 | 0.493 | 0.464 | -0.121 | -0.809 |
| 12 | 0.495 | 0.502 | +0.030 | -0.139 |
| 13 | 0.507 | 0.499 | +0.022 | +0.630 |
| 14 | 0.501 | 0.496 | -0.157 | +0.553 |
| 15 | 0.494 | 0.477 | -0.052 | -0.452 |
| 16 | 0.509 | 0.491 | +0.299 | -0.157 |
| 17 | 0.503 | 0.493 | +0.235 | +0.180 |
| 18 | 0.502 | 0.499 | +0.239 | +0.447 |
| 19 | 0.487 | 0.467 | +0.011 | -0.144 |
| 20 | 0.480 | 0.477 | -0.454 | -0.284 |
| 21 | 0.582 | 0.603 | +0.556 | +0.684 |
| 22 | 0.553 | 0.544 | +0.285 | +0.459 |
| 23 | 0.494 | 0.485 | +0.022 | -0.236 |

- correlation train vs validation, hourly up-fraction: 0.862; hourly mean pips: 0.537

## Step 4a — day of week

| dow | train up% | val up% | train pips | val pips |
|---|---|---|---|---|
| 0 | 0.511 | 0.510 | +0.135 | +0.147 |
| 1 | 0.502 | 0.493 | -0.055 | -0.132 |
| 2 | 0.503 | 0.507 | +0.042 | +0.370 |
| 3 | 0.500 | 0.493 | -0.058 | -0.197 |
| 4 | 0.502 | 0.491 | -0.095 | -0.201 |

- correlation train vs validation, dow up-fraction: -0.368; dow mean pips: -0.133

## Step 4b — Validation AUC per calendar quarter

| quarter | n | logistic | xgboost | control_logistic | control_booster |
|---|---|---|---|---|---|
| 2022Q1 | 6068 | 0.5252 | 0.5433 | 0.5248 | 0.4942 |
| 2022Q2 | 6144 | 0.5427 | 0.5557 | 0.5280 | 0.5348 |
| 2022Q3 | 6236 | 0.5291 | 0.5170 | 0.5091 | 0.5244 |
| 2022Q4 | 6169 | 0.5334 | 0.5555 | 0.5221 | 0.5204 |
| 2023Q1 | 6148 | 0.5282 | 0.5258 | 0.5278 | 0.5297 |
| 2023Q2 | 6129 | 0.5285 | 0.5433 | 0.5226 | 0.5277 |
| 2023Q3 | 6138 | 0.5542 | 0.5535 | 0.5303 | 0.5196 |
| 2023Q4 | 6090 | 0.5246 | 0.5396 | 0.5169 | 0.5283 |

## Step 4c — Pure hour-of-day lookup (train up-fraction per hour)

- validation AUC: 0.5256

## Step 4d — Time-only vs spread-only features (logistic + booster)

| subset | model | validation AUC |
|---|---|---|
| time-only | logistic | 0.5170 |
| time-only | booster | 0.5184 |
| spread-only | logistic | 0.5193 |
| spread-only | booster | 0.5203 |

## Step 5 — Paired block bootstrap, non-overlapping (hourly) validation

(1000 resamples per block length; SAME resampled blocks for both models in each pair)

### block length 25

| pair | mean AUC diff | 95% CI |
|---|---|---|
| xgboost minus control_booster | +0.0097 | [-0.0015, +0.0212] |
| logistic minus control_logistic | +0.0075 | [-0.0024, +0.0179] |

### block length 100

| pair | mean AUC diff | 95% CI |
|---|---|---|
| xgboost minus control_booster | +0.0094 | [-0.0024, +0.0215] |
| logistic minus control_logistic | +0.0072 | [-0.0032, +0.0179] |

| model | AUC 95% CI |
|---|---|
| logistic | [0.5170, 0.5385] |
| xgboost | [0.5264, 0.5480] |
| control_logistic | [0.5102, 0.5304] |
| control_booster | [0.5180, 0.5385] |

### block length 250

| pair | mean AUC diff | 95% CI |
|---|---|---|
| xgboost minus control_booster | +0.0098 | [-0.0039, +0.0239] |
| logistic minus control_logistic | +0.0073 | [-0.0029, +0.0176] |

| model | AUC 95% CI |
|---|---|
| logistic | [0.5181, 0.5381] |
| xgboost | [0.5278, 0.5484] |
| control_logistic | [0.5121, 0.5293] |
| control_booster | [0.5186, 0.5369] |


## Step 6 — Yearly walk-forward, evaluation years 2016-2023
(expanding training from 2015; same 75-min purge rule; fixed EXP-001 hyperparameters; 2024 excluded to preserve calibration)

| year | n_eval | logistic | xgboost | control_logistic | control_booster |
|---|---|---|---|---|---|
| 2016 | 24601 | 0.5364 | 0.5256 | 0.5121 | 0.5014 |
| 2017 | 24526 | 0.5345 | 0.5299 | 0.5175 | 0.5127 |
| 2018 | 24539 | 0.5270 | 0.5348 | 0.5191 | 0.5063 |
| 2019 | 24458 | 0.5442 | 0.5381 | 0.5279 | 0.5247 |
| 2020 | 24619 | 0.5348 | 0.5441 | 0.5189 | 0.5224 |
| 2021 | 24555 | 0.5261 | 0.5359 | 0.5104 | 0.5177 |
| 2022 | 24617 | 0.5318 | 0.5417 | 0.5214 | 0.5199 |
| 2023 | 24505 | 0.5324 | 0.5371 | 0.5254 | 0.5250 |

- logistic: years with AUC > 0.5: 8/8
- xgboost: years with AUC > 0.5: 8/8
- control_logistic: years with AUC > 0.5: 8/8
- control_booster: years with AUC > 0.5: 8/8
- logistic beats control_logistic in 8/8 years; xgboost beats control_booster in 8/8 years

## Step 7 — Cost sanity check (NOT a backtest)

- target_ret_4 is close-to-close and therefore optimistic compared with next-bar-open execution.
- mean cost = signal-bar spread_pips + 0.2 pips (0.1 slippage per side).

| top-% by confidence | trades | hit rate | mean aligned ret4 (pips) | mean cost (pips) |
|---|---|---|---|---|
| 10% | 1229 | 0.608 | +0.815 | 1.407 |
| 20% | 2458 | 0.576 | +0.729 | 1.063 |
| 50% | 6144 | 0.539 | +0.422 | 0.816 |
