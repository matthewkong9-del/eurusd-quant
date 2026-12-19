# EXP-005 metric audit (SENSITIVITY NOTE — pre-registered results unchanged)

- Date: 2026-12-20
- Commit: d1e94a7

## A1 — formulas as used in EXP-005

```python
def qlike_loss(rv, fcast):
    r = fcast / rv
    return float(np.mean(r - np.log(r) - 1.0))
```
- Conversion ln RV -> RV scale: `RV_hat = exp(yhat)` (no bias correction
  was applied in EXP-005).
- QLIKE is Patton's QLIKE with realised variance in the denominator:
  L = h/σ^2 - ln(h/σ^2) - 1, where σ^2 = exp(y) true RV4 and h = exp(yhat).
- Smearing (this audit): RV_hat = exp(yhat) * s, s = mean(exp(train
  residuals)), estimated on TRAIN rows only.

## A3 — B2 scale audit (validation)

- median(B2 forecast, RV scale) / median(true RV4): 1.6717
  (B2 already forecast the 4-bar scale: `np.log(4 * ewma_var)`).
- same ratio for a one-bar version: 0.4179
- QLIKE B2 (4-bar, EXP-005): 3.9211; one-bar version: 1.1567

## A2 — smeared QLIKE, validation (non-overlapping samples)

| model | smearing s | QLIKE | 95% CI |
|---|---|---|---|
| B0 | 2.9938 | 4.7520 | [4.3541, 5.1514] |
| B1 | 2.3358 | 1.9939 | [1.8221, 2.1637] |
| B2 | 1.3259 | 4.8394 | [4.4720, 5.2344] |
| B3 | 1.8199 | 1.7301 | [1.6062, 1.8737] |
| M1 | 1.8867 | 1.7518 | [1.6329, 1.8841] |
| M2 | 1.6566 | 1.5671 | [1.4528, 1.6883] |

| paired QLIKE diff (smeared) | mean | 95% CI |
|---|---|---|
| B3-B1 | -0.2635 | [-0.3844, -0.1401] |
| M1-B3 | +0.0216 | [-0.0466, +0.0865] |
| M2-B3 | -0.1625 | [-0.2223, -0.1038] |
| M2-B1 | -0.4260 | [-0.5706, -0.2811] |

## A2 — walk-forward 2016-2023 mean smeared QLIKE (per-window smearing)

- B0: mean 10.6110  (years: 11.591 12.222 8.614 20.198 7.523 13.247 3.942 7.551)
- B1: mean 4.8632  (years: 5.385 5.817 3.842 9.987 3.535 5.724 1.562 3.054)
- B2: mean 4.6802  (years: 4.535 4.684 4.405 4.981 3.696 4.247 5.550 5.343)
- B3: mean 2.2282  (years: 2.572 2.463 2.059 3.031 1.754 2.045 1.842 2.059)
- M1: mean 2.5795  (years: 3.093 2.852 2.198 4.221 1.996 2.435 1.819 2.022)
- M2: mean 1.7259  (years: 1.917 1.678 1.514 2.672 1.358 1.523 1.614 1.531)

