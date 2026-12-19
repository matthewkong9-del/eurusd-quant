# EXP-005 QLIKE correction (recorded as a deviation)

- Date: 2026-12-20
- Commit: 450820f
- EXP-005 used L = mean(h/s2 - ln(h/s2) - 1) (forecast over realised).
- Corrected Patton (2011) form: L = mean(s2/h - ln(s2/h) - 1)
  (realised over forecast), src/evaluation/metrics.py.

## Corrected QLIKE, validation (non-overlapping, n = 12356), block 25, 1000 resamples

| model | QLIKE unsmeared | 95% CI | QLIKE smeared | 95% CI |
|---|---|---|---|---|
| B1 | 1.4767 | [1.3219, 1.6649] | 0.7237 | [0.6666, 0.7905] |
| B2 | 0.9663 | [0.9128, 1.0257] | 0.9161 | [0.8727, 0.9631] |
| B3 | 0.8264 | [0.7633, 0.8920] | 0.5858 | [0.5538, 0.6227] |
| M1 | 0.9381 | [0.8640, 1.0178] | 0.6228 | [0.5851, 0.6646] |
| M2 | 0.7107 | [0.6543, 0.7761] | 0.5519 | [0.5191, 0.5929] |

| paired diff | unsmeared mean | 95% CI | smeared mean | 95% CI |
|---|---|---|---|---|
| B3-B1 | -0.6523 | [-0.7952, -0.5272] | -0.1383 | [-0.1811, -0.0980] |
| M1-B3 | +0.1119 | [+0.0694, +0.1531] | +0.0370 | [+0.0157, +0.0590] |
| M2-B3 | -0.1155 | [-0.1543, -0.0816] | -0.0336 | [-0.0531, -0.0164] |
| M2-B1 | -0.7678 | [-0.9174, -0.6280] | -0.1720 | [-0.2240, -0.1247] |

## Reference (unchanged): RMSE on ln RV and R2 vs B1

| model | RMSE | R2 vs B1 |
|---|---|---|
| B1 | 1.2070 | +0.0000 |
| B2 | 1.4736 | -0.4907 |
| B3 | 1.0533 | +0.2385 |
| M1 | 1.0751 | +0.2066 |
| M2 | 1.0150 | +0.2928 |

## Walk-forward 2016-2023 mean corrected QLIKE

| model | unsmeared mean | smeared mean |
|---|---|---|
| B1 | 0.9843 | 0.8609 |
| B2 | 0.9075 | 0.8660 |
| B3 | 0.7404 | 0.6022 |
| M1 | 0.7877 | 0.6430 |
| M2 | 0.6766 | 0.5567 |

- unsmeared: M1 beats B3 in 2/8, M2 in 8/8 years
- smeared:  M1 beats B3 in 0/8, M2 in 8/8 years

