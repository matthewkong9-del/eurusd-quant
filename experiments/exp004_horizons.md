# EXP-004 — Longer horizons (pre-registered H-i, H-j)

- Date: 2026-12-20
- Commit: 3d0d8fd
- Seed: 42
- Booster: xgboost
- Joined gold+silver rows (2015-2023): 224432
- Hyperparameters identical to EXP-001 (no tuning).
- Multiple-comparison rule: 99% CIs required to claim an edge.
- Model variants fitted (EXP-004): 76 (part3 8 + part4_16 32 + part4_96 32 + part5 4).
- Running total across EXP-001..EXP-004: 271 (EXP-001 9 evaluated incl. priors, EXP-002 64, EXP-003 122, EXP-004 76).
## Step 2 — Labels and diagnostics

### h=16 (4h)
- rows labelled (kept): train 167932 (up% 0.503), validation 48010 (up% 0.503)
- non-overlapping validation samples: 2998
### h=96 (24h)
- rows labelled (kept): train 138460 (up% 0.494), validation 39779 (up% 0.504)
- non-overlapping validation samples: 415  (UNDERPOWERED: < 600)
## Step 3 — h=16: non-overlapping validation AUC (block length 25, 1000 resamples)

| model | AUC | 95% CI | 99% CI |
|---|---|---|---|
| logistic | 0.5292 | [0.5092, 0.5498] | [0.5029, 0.5543] |
| xgboost | 0.5199 | [0.4974, 0.5423] | [0.4920, 0.5484] |
| control_logistic | 0.5233 | [0.5026, 0.5465] | [0.4955, 0.5509] |
| control_booster | 0.5163 | [0.4947, 0.5369] | [0.4873, 0.5456] |

| pair | mean diff | 99% CI |
|---|---|---|
| xgboost-control_booster | +0.0037 | [-0.0275, +0.0318] |
| logistic-control_logistic | +0.0058 | [-0.0175, +0.0304] |

## Step 3 — h=96: non-overlapping validation AUC (block length 10, 1000 resamples)

| model | AUC | 95% CI | 99% CI |
|---|---|---|---|
| logistic | 0.5089 | [0.4574, 0.5628] | [0.4355, 0.5824] |
| xgboost | 0.4738 | [0.4135, 0.5325] | [0.3977, 0.5542] |
| control_logistic | 0.4671 | [0.4184, 0.5141] | [0.4095, 0.5250] |
| control_booster | 0.5086 | [0.4401, 0.5768] | [0.4162, 0.5897] |

| pair | mean diff | 99% CI |
|---|---|---|
| xgboost-control_booster | -0.0347 | [-0.1430, +0.0720] |
| logistic-control_logistic | +0.0418 | [-0.0671, +0.1512] |

## Step 4 — h=16: yearly walk-forward 2016-2023 (pooled OOS)

| year | n_eval | logistic | xgboost | control_logistic | control_booster |
|---|---|---|---|---|---|
| 2016 | 24066 | 0.5302 | 0.5410 | 0.5213 | 0.5145 |
| 2017 | 23980 | 0.5211 | 0.5159 | 0.5185 | 0.5131 |
| 2018 | 23970 | 0.5086 | 0.5215 | 0.5184 | 0.4936 |
| 2019 | 23911 | 0.5263 | 0.5197 | 0.5137 | 0.5232 |
| 2020 | 24061 | 0.5220 | 0.5483 | 0.5308 | 0.5193 |
| 2021 | 24007 | 0.5025 | 0.5180 | 0.4945 | 0.4821 |
| 2022 | 24058 | 0.5271 | 0.5254 | 0.5158 | 0.5045 |
| 2023 | 23952 | 0.5343 | 0.5324 | 0.5352 | 0.5094 |

- pooled non-overlapping samples: 11989

| model | pooled AUC | 95% CI | 99% CI |
|---|---|---|---|
| logistic | 0.5164 | [0.5062, 0.5266] | [0.5033, 0.5296] |
| xgboost | 0.5207 | [0.5100, 0.5317] | [0.5062, 0.5362] |
| control_logistic | 0.5133 | [0.5026, 0.5249] | [0.4985, 0.5284] |
| control_booster | 0.5084 | [0.4977, 0.5178] | [0.4957, 0.5211] |

- logistic: years with AUC > 0.5: 8/8
- xgboost: years with AUC > 0.5: 8/8
- control_logistic: years with AUC > 0.5: 7/8
- control_booster: years with AUC > 0.5: 6/8
- xgboost-control_booster: mean diff +0.0123, 99% CI [-0.0023, +0.0284]
- logistic-control_logistic: mean diff +0.0031, 99% CI [-0.0097, +0.0156]

## Step 4 — h=96: yearly walk-forward 2016-2023 (pooled OOS)

| year | n_eval | logistic | xgboost | control_logistic | control_booster |
|---|---|---|---|---|---|
| 2016 | 19854 | 0.5172 | 0.5222 | 0.5248 | 0.5254 |
| 2017 | 19855 | 0.5446 | 0.5180 | 0.5217 | 0.5139 |
| 2018 | 19706 | 0.5047 | 0.5102 | 0.5037 | 0.4827 |
| 2019 | 19641 | 0.4922 | 0.4874 | 0.4855 | 0.5089 |
| 2020 | 19850 | 0.4757 | 0.4889 | 0.4877 | 0.5292 |
| 2021 | 19841 | 0.5211 | 0.5041 | 0.4918 | 0.4914 |
| 2022 | 19946 | 0.4898 | 0.4761 | 0.4777 | 0.5134 |
| 2023 | 19833 | 0.4774 | 0.5166 | 0.4925 | 0.5055 |

- pooled non-overlapping samples: 1652

| model | pooled AUC | 95% CI | 99% CI |
|---|---|---|---|
| logistic | 0.5119 | [0.4850, 0.5363] | [0.4758, 0.5471] |
| xgboost | 0.5032 | [0.4781, 0.5268] | [0.4724, 0.5336] |
| control_logistic | 0.4839 | [0.4566, 0.5115] | [0.4459, 0.5167] |
| control_booster | 0.5041 | [0.4801, 0.5301] | [0.4713, 0.5384] |

- logistic: years with AUC > 0.5: 4/8
- xgboost: years with AUC > 0.5: 5/8
- control_logistic: years with AUC > 0.5: 3/8
- control_booster: years with AUC > 0.5: 6/8
- xgboost-control_booster: mean diff -0.0009, 99% CI [-0.0449, +0.0403]
- logistic-control_logistic: mean diff +0.0280, 99% CI [-0.0202, +0.0714]

## Step 5 — Tradable check (pre-specified rule, validation only)

- threshold = 80th percentile of |p-0.5| on TRAIN predictions.
- enter at OPEN of t+1, exit at CLOSE of t+h, real bid/ask;
  long: buy ask, sell bid; short: sell bid, buy ask.
- no new signal while a position is open (every h-th bar).

### h=16 (4h)

**xgboost** — trades 730 (thr 0.0848); hit 0.547
- mean net pips (0.1/side): +0.218  95% CI [-1.333, +1.778]
- mean gross pips: +0.418; mean spread at entry: 0.42 pips
- sweep mean net: 0: +0.418 | 0.3/side: -0.182 | 0.5/side: -0.582
**logistic** — trades 607 (thr 0.0378); hit 0.522
- mean net pips (0.1/side): +0.149  95% CI [-1.467, +1.625]
- mean gross pips: +0.349; mean spread at entry: 0.41 pips
- sweep mean net: 0: +0.349 | 0.3/side: -0.251 | 0.5/side: -0.651

### h=96 (24h)

**xgboost** — trades 122 (thr 0.1367); hit 0.467
- mean net pips (0.1/side): -4.350  95% CI [-12.218, +2.560]
- mean gross pips: -4.150; mean spread at entry: 0.45 pips
- sweep mean net: 0: -4.150 | 0.3/side: -4.750 | 0.5/side: -5.150
**logistic** — trades 113 (thr 0.0434); hit 0.451
- mean net pips (0.1/side): -2.422  95% CI [-10.233, +6.503]
- mean gross pips: -2.222; mean spread at entry: 0.41 pips
- sweep mean net: 0: -2.222 | 0.3/side: -2.822 | 0.5/side: -3.222

