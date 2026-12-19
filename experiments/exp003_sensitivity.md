# EXP-003 — Sensitivity analyses (pre-registered H-e..H-h)

- Date: 2026-12-20
- Commit: 106cfb0
- Seed: 42
- Booster: xgboost
- Joined gold+silver rows (2015-2023): 224432; kept: train 171569, validation 49067
- Hyperparameters identical to EXP-001/002 (no tuning).
- Total model variants fitted (EXP-003): 122 (part A 36 + part B1 36 + part B2 36 + part C 14).

## Step 2 — Decomposition by UTC hour (train+validation, kept rows)

| hour | median spread | bid ret4 pips | mid ret4 pips | dspread4 pips | bid up% | mid up% |
|---|---|---|---|---|---|---|
| 0 | 0.40 | +0.038 | +0.038 | +0.001 | 0.501 | 0.501 |
| 1 | 0.40 | +0.519 | +0.509 | -0.023 | 0.535 | 0.535 |
| 2 | 0.30 | +0.384 | +0.384 | +0.002 | 0.540 | 0.540 |
| 3 | 0.30 | -0.311 | -0.311 | -0.001 | 0.463 | 0.464 |
| 4 | 0.30 | +0.025 | +0.026 | +0.001 | 0.501 | 0.502 |
| 5 | 0.30 | -0.013 | -0.020 | -0.015 | 0.501 | 0.502 |
| 6 | 0.30 | -0.094 | -0.097 | -0.006 | 0.499 | 0.499 |
| 7 | 0.30 | +0.133 | +0.132 | -0.003 | 0.518 | 0.518 |
| 8 | 0.30 | -0.485 | -0.491 | -0.014 | 0.486 | 0.486 |
| 9 | 0.30 | -0.454 | -0.458 | -0.008 | 0.479 | 0.479 |
| 10 | 0.30 | -0.626 | -0.626 | -0.000 | 0.478 | 0.478 |
| 11 | 0.30 | -0.275 | -0.242 | +0.072 | 0.486 | 0.488 |
| 12 | 0.30 | -0.008 | -0.011 | -0.007 | 0.496 | 0.497 |
| 13 | 0.30 | +0.158 | +0.130 | -0.061 | 0.505 | 0.504 |
| 14 | 0.30 | +0.001 | -0.005 | -0.014 | 0.500 | 0.500 |
| 15 | 0.30 | -0.141 | -0.136 | +0.010 | 0.491 | 0.491 |
| 16 | 0.30 | +0.198 | +0.208 | +0.023 | 0.505 | 0.506 |
| 17 | 0.30 | +0.223 | +0.226 | +0.006 | 0.501 | 0.502 |
| 18 | 0.30 | +0.285 | +0.289 | +0.008 | 0.501 | 0.502 |
| 19 | 0.30 | -0.023 | +0.146 | +0.375 | 0.483 | 0.499 |
| 20 | 0.40 | -0.417 | -0.125 | +0.650 | 0.480 | 0.510 |
| 21 | 1.00 | +0.586 | +0.335 | -0.556 | 0.587 | 0.557 |
| 22 | 0.60 | +0.324 | +0.132 | -0.427 | 0.550 | 0.536 |
| 23 | 0.40 | -0.035 | -0.070 | -0.078 | 0.492 | 0.491 |

Hours 20-23 explicitly: rows 20-23 above.

| scope | corr(bid, mid) | R2 bid~mid | R2 bid~mid+dspread4 | share of bid variance from spread-change |
|---|---|---|---|---|
| all hours | 0.9997 | 0.9994 | 1.0000 | 0.0006 |
| hours 21-23 | 0.9972 | 0.9944 | 1.0000 | 0.0056 |

## Step 3 — MID target (same models/features/hyperparameters)

| model | full-validation AUC | hourly AUC | 95% CI (blk 25) | 95% CI (blk 100) |
|---|---|---|---|---|
| logistic | 0.5231 | 0.5205 | [0.5095, 0.5309] | [0.5102, 0.5309] |
| xgboost | 0.5304 | 0.5275 | [0.5171, 0.5381] | [0.5170, 0.5372] |
| control_logistic | 0.5083 | 0.5111 | [0.5006, 0.5216] | [0.5001, 0.5217] |
| control_booster | 0.5121 | 0.5143 | [0.5038, 0.5249] | [0.5043, 0.5240] |

| pair (hourly, blk 25) | mean diff | 95% CI |
|---|---|---|
| xgboost-control_booster | +0.0132 | [+0.0007, +0.0253] |
| logistic-control_logistic | +0.0094 | [-0.0020, +0.0201] |

| pair (hourly, blk 100) | mean diff | 95% CI |
|---|---|---|
| xgboost-control_booster | +0.0128 | [+0.0007, +0.0253] |
| logistic-control_logistic | +0.0090 | [-0.0021, +0.0199] |

### walk-forward (2016-2023) — MID target

| year | n_eval | logistic | xgboost | control_logistic | control_booster |
|---|---|---|---|---|---|
| 2016 | 24572 | 0.5362 | 0.5265 | 0.5121 | 0.4988 |
| 2017 | 24492 | 0.5323 | 0.5313 | 0.5098 | 0.5111 |
| 2018 | 24506 | 0.5218 | 0.5301 | 0.5088 | 0.5037 |
| 2019 | 24401 | 0.5363 | 0.5293 | 0.5167 | 0.5150 |
| 2020 | 24584 | 0.5317 | 0.5404 | 0.5137 | 0.5193 |
| 2021 | 24520 | 0.5181 | 0.5298 | 0.4962 | 0.5053 |
| 2022 | 24585 | 0.5227 | 0.5318 | 0.5037 | 0.5082 |
| 2023 | 24482 | 0.5223 | 0.5288 | 0.5141 | 0.5131 |

- logistic: years with AUC > 0.5: 8/8
- xgboost: years with AUC > 0.5: 8/8
- control_logistic: years with AUC > 0.5: 7/8
- control_booster: years with AUC > 0.5: 7/8
- logistic beats control_logistic in 8/8 years; xgboost beats control_booster in 8/8 years

## Step 4 — Rollover exclusion (hours 21-23 UTC dropped) — BID target

Rows dropped: train 171569→150562, validation 49067→43085 (21,019 and 5,982 rows).

| model | full AUC | hourly AUC | 95% CI (blk 25) | 95% CI (blk 100) |
|---|---|---|---|---|
| logistic | 0.5232 | 0.5167 | [0.5064, 0.5278] | [0.5059, 0.5270] |
| xgboost | 0.5273 | 0.5215 | [0.5110, 0.5322] | [0.5099, 0.5316] |
| control_logistic | 0.5120 | 0.5104 | [0.4990, 0.5228] | [0.4992, 0.5209] |
| control_booster | 0.5106 | 0.5152 | [0.5044, 0.5263] | [0.5048, 0.5265] |

| pair (hourly, blk 25) | mean diff | 95% CI |
|---|---|---|
| xgboost-control_booster | +0.0062 | [-0.0070, +0.0180] |
| logistic-control_logistic | +0.0063 | [-0.0078, +0.0187] |

### walk-forward (2016-2023) — BID target, 21-23 excluded

| year | n_eval | logistic | xgboost | control_logistic | control_booster |
|---|---|---|---|---|---|
| 2016 | 21553 | 0.5318 | 0.5195 | 0.5115 | 0.5031 |
| 2017 | 21491 | 0.5273 | 0.5305 | 0.5096 | 0.5119 |
| 2018 | 21501 | 0.5198 | 0.5281 | 0.5100 | 0.5015 |
| 2019 | 21419 | 0.5308 | 0.5252 | 0.5077 | 0.5107 |
| 2020 | 21581 | 0.5257 | 0.5324 | 0.5080 | 0.5152 |
| 2021 | 21534 | 0.5163 | 0.5222 | 0.4984 | 0.5071 |
| 2022 | 21585 | 0.5247 | 0.5299 | 0.5142 | 0.5108 |
| 2023 | 21500 | 0.5205 | 0.5257 | 0.5100 | 0.5100 |

- logistic: years with AUC > 0.5: 8/8
- xgboost: years with AUC > 0.5: 8/8
- control_logistic: years with AUC > 0.5: 7/8
- control_booster: years with AUC > 0.5: 8/8
- logistic beats control_logistic in 8/8 years; xgboost beats control_booster in 8/8 years

## Step 4 — Rollover exclusion (hours 21-23 UTC dropped) — MID target

| model | full AUC | hourly AUC | 95% CI (blk 25) | 95% CI (blk 100) |
|---|---|---|---|---|
| logistic | 0.5204 | 0.5162 | [0.5054, 0.5272] | [0.5053, 0.5269] |
| xgboost | 0.5226 | 0.5201 | [0.5094, 0.5310] | [0.5077, 0.5303] |
| control_logistic | 0.5048 | 0.5074 | [0.4958, 0.5194] | [0.4945, 0.5196] |
| control_booster | 0.5078 | 0.5124 | [0.5015, 0.5229] | [0.5021, 0.5223] |

| pair (hourly, blk 25) | mean diff | 95% CI |
|---|---|---|
| xgboost-control_booster | +0.0077 | [-0.0046, +0.0209] |
| logistic-control_logistic | +0.0087 | [-0.0052, +0.0206] |

### walk-forward (2016-2023) — MID target, 21-23 excluded

| year | n_eval | logistic | xgboost | control_logistic | control_booster |
|---|---|---|---|---|---|
| 2016 | 21553 | 0.5321 | 0.5243 | 0.5119 | 0.5020 |
| 2017 | 21491 | 0.5274 | 0.5316 | 0.5085 | 0.5123 |
| 2018 | 21501 | 0.5189 | 0.5257 | 0.5089 | 0.5016 |
| 2019 | 21419 | 0.5289 | 0.5200 | 0.5038 | 0.5090 |
| 2020 | 21581 | 0.5257 | 0.5279 | 0.5082 | 0.5144 |
| 2021 | 21534 | 0.5143 | 0.5208 | 0.4944 | 0.5048 |
| 2022 | 21585 | 0.5202 | 0.5255 | 0.5024 | 0.5075 |
| 2023 | 21500 | 0.5197 | 0.5260 | 0.5072 | 0.5054 |

- logistic: years with AUC > 0.5: 8/8
- xgboost: years with AUC > 0.5: 8/8
- control_logistic: years with AUC > 0.5: 7/8
- control_booster: years with AUC > 0.5: 8/8
- logistic beats control_logistic in 8/8 years; xgboost beats control_booster in 8/8 years

## Step 5 — Spread ablation (full models without spread_pips/spread_ma96)

hourly AUC with 95% CI; 'full' = all features, 'nospread' = 46 features,
'control' = TIME_FEATS (unchanged), 'control_timeonly' = TIME_ONLY

### BID target

| model | hourly AUC | 95% CI (blk 25) | 95% CI (blk 100) |
|---|---|---|---|
| full_logistic | 0.5279 | [0.5176, 0.5376] | [0.5175, 0.5383] |
| nospread_logistic | 0.5248 | [0.5143, 0.5344] | [0.5147, 0.5353] |
| full_xgboost | 0.5353 | [0.5248, 0.5449] | [0.5241, 0.5459] |
| nospread_xgboost | 0.5296 | [0.5194, 0.5398] | [0.5189, 0.5400] |
| control_logistic | 0.5201 | [0.5105, 0.5299] | [0.5104, 0.5296] |
| control_timeonly_logistic | 0.5200 | [0.5098, 0.5304] | [0.5100, 0.5300] |

- hourly AUC delta (nospread minus full): logistic -0.0030, xgboost -0.0056

### MID target

| model | hourly AUC | 95% CI (blk 25) | 95% CI (blk 100) |
|---|---|---|---|
| full_logistic | 0.5205 | [0.5095, 0.5309] | [0.5102, 0.5309] |
| nospread_logistic | 0.5209 | [0.5100, 0.5309] | [0.5107, 0.5309] |
| full_xgboost | 0.5275 | [0.5171, 0.5381] | [0.5170, 0.5372] |
| nospread_xgboost | 0.5273 | [0.5179, 0.5378] | [0.5165, 0.5368] |
| control_logistic | 0.5111 | [0.5006, 0.5216] | [0.5001, 0.5217] |
| control_timeonly_logistic | 0.5118 | [0.5010, 0.5224] | [0.5008, 0.5219] |

- hourly AUC delta (nospread minus full): logistic +0.0004, xgboost -0.0003

## Step 6 — Tradable check (pre-specified rule, validation only)

- xgboost on train (bid target); threshold = 80th percentile of |p-0.5|
  on TRAIN predictions (fixed before validation).
- Signals on hourly bars; long: buy ask at open(t+1), sell bid at close(t+4);
  short: sell bid at open(t+1), buy ask at close(t+4). No new signal while
  a position is open (hourly spacing).
- Net pips subtract slippage: baseline 0.1/side = 0.2 total; sweep 0, 0.3, 0.5 per side.

### all hours

- trades: 2871 (threshold 0.0649); hit rate: 0.559
- mean net pips (0.1/side): -0.550  95% CI [-1.006, -0.142]
- sweep mean net pips: slippage 0: -0.350 | 0.3/side: -0.950 | 0.5/side: -1.350
- share of trades at hours 21-23: 0.276; mean spread at entry: 0.82 pips

### hours 21-23 excluded

- trades: 2421 (threshold 0.0617); hit rate: 0.534
- mean net pips (0.1/side): -0.314  95% CI [-0.859, +0.170]
- sweep mean net pips: slippage 0: -0.114 | 0.3/side: -0.714 | 0.5/side: -1.114
- share of trades at hours 21-23: 0.000; mean spread at entry: 0.44 pips
