# EXP-001 — Baseline models on validation (pre-registered)

- Date: 2026-12-20
- Commit: 850034d
- Seed: 42
- Booster: xgboost
- Split: DECISIONS.md Section 3 (timestamp-based, 75-min purge)
- Hypothesis (pre-registered, UNCHANGED): validation AUC of about
  0.50-0.51 (chance level), and no net-of-cost edge.

## Row counts per period (after purge)

| Period | Rows | Purged at next boundary |
|---|---|---|
| train | 174573 | 0 |
| validation | 49859 | 0 |
| calibration | 24998 | 0 |
| test | 48979 | — |

## Rows dropped (NaN/inf policy: drop, never fill)

| Period | Rows | NaN features | NaN labels | inf | Kept |
|---|---|---|---|---|---|
| train | 174573 | 122 | 2731 | 0 | 171815 |
| validation | 49859 | 41 | 698 | 0 | 49122 |

## Direction (target_dir) — validation

| Model | ROC-AUC | Balanced acc | Log loss | Brier |
|---|---|---|---|---|
| priors | 0.5000 | 0.5000 | 0.6932 | 0.2500 |
| logistic | 0.5325 | 0.5210 | 0.6907 | 0.2488 |
| xgboost | 0.5407 | 0.5282 | 0.6906 | 0.2487 |
| control_logistic | 0.5227 | 0.5138 | 0.6911 | 0.2490 |
| control_booster | 0.5241 | 0.5146 | 0.6940 | 0.2504 |

## Five-class (target_class) — validation

| Model | Log loss | Balanced acc |
|---|---|---|
| priors | 1.5407 | 0.2000 |
| logistic | 1.4562 | 0.2595 |
| xgboost | 1.4394 | 0.2761 |
| control_logistic | 1.4715 | 0.2510 |

## Non-overlapping (hourly) direction AUC — block bootstrap (1000 resamples, block length 25)

| Model | AUC | 95% CI |
|---|---|---|
| logistic | 0.5278 | [0.5175, 0.5384] |
| xgboost | 0.5375 | [0.5274, 0.5476] |
| control_logistic | 0.5206 | [0.5104, 0.5309] |
| control_booster | 0.5279 | [0.5177, 0.5370] |

## Notes
- priors: unconditional class frequencies fitted on TRAIN only.
- control models use only time + spread features (hour/dow/session/spread).
- calibration and test periods were never used by the models (assert-guarded).
