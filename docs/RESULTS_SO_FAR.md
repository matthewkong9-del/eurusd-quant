# Results so far — EUR/USD M15 (v1.0-null-result)

A plain-English summary of experiments EXP-001 to EXP-004.

## The question

Can we predict whether EUR/USD moves up or down over the next hour, 4 hours
or 24 hours — well enough to make money after trading costs? All experiments
use 2015–2023 data for training and validation. The 2024 calibration year and
2025–2026 final test data have NEVER been touched.

## The 1-hour horizon (EXP-001 to EXP-003)

- Four model types: a no-skill baseline, logistic regression, XGBoost, and a
  "control" that sees only time-of-day and spread.
- Models scored AUC 0.52–0.54 (0.50 = coin flip), above our pre-registered
  expectation band, so we flagged and investigated.
- **Not leakage**: shuffled-label and shifted-label placebos score 0.50;
  automated no-look-ahead tests pass; the signal survives all audits.
- **What the signal is**: mostly time-of-day — hours 21–22 UTC (New York
  close) have a small, stable upward tilt. A model using only hour-of-day
  scores AUC 0.526. The full model's extra edge over the time-only control
  is not statistically significant. The same small edge appears every year
  2016–2023.
- Mid-price targets shrink but do not remove it; removing the 21–23 UTC hours
  removes ~40% of it; removing spread features barely matters.
- **Costs kill it**: a realistic pre-specified trading rule (next bar's open,
  real bid/ask, 0.1 pip slippage per side) loses −0.55 pips per trade on
  average (95% CI upper bound −0.14).
- Verdict: **no edge** at 1 hour.

## The 4-hour and 24-hour horizons (EXP-004)

- h=16 (4h): validation AUCs 0.52–0.53, roughly the same as 1 hour; pooled
  walk-forward AUCs 0.51–0.52; the increment over the control is not
  significant; the tradable check nets +0.22/+0.15 pips per trade but the
  95% CIs span zero.
- h=96 (24h): validation AUCs 0.47–0.51 with only 415 independent samples
  (underpowered); the better-powered pooled walk-forward (1,652 samples)
  shows 0.48–0.51 — no signal; the tradable check loses −4.35/−2.42 pips
  per trade.
- Verdict: **no edge** at 4 or 24 hours.

## Volatility forecasting (EXP-005)

- Question: can we forecast how big the NEXT hour's move will be
  (y = ln RV4), even if we cannot forecast its direction?
- The seasonal baseline (time-of-day + weekday) already captures a lot;
  models using recent realised volatility (and all features) improve RMSE on
  ln RV by a further +0.18 to +0.30 in R² terms — volatility IS forecastable.
- On the pre-registered QLIKE metric (no bias correction), no model beat the
  seasonal baseline on validation, so the pre-registered success criterion
  was NOT met.
- Audit + metric correction (recorded as a deviation): the original QLIKE
  used the reversed ratio; with the standard Patton (2011) orientation (and
  a train-only smearing correction), XGBoost beats both baselines with
  paired 95% CIs excluding zero and wins 8/8 walk-forward years — the
  corrected metric WOULD have met the success criterion. The pre-registered
  verdict is kept unchanged.
- Caveat: predictable volatility is NOT a trading edge — the direction is
  still unknown and costs are paid on every trade.

## Trend-following across FX majors (EXP-006)

- 7 major pairs, daily bars (17:00 UTC), 126/252-day momentum, 10% vol
  target, weekly rebalancing, real bid/ask costs.
- Both variants LOSE money: Sharpe −0.61 and −0.41; positive in 1 of 9
  years; max drawdown 36%/30%; 99% CI includes zero; every cost sweep
  negative; real Sharpe inside the placebo distribution. **No proven edge.**

## What was learned (all experiments)

Direction prediction and simple trend-following did not survive costs;
volatility IS forecastable to a modest degree; no strategy meets the
pre-registered criteria; calibration (2024) and test (2025+) remain
untouched.

## Conclusion

There is a real but tiny, time-of-day-driven pattern in EUR/USD returns. It
is far too weak to survive trading costs at any horizon we tested. The
pre-registered verdict for 1h, 4h and 24h is: **NO EDGE**. Volatility is
forecastable to a modest degree, but that does not translate into a
trading edge.

## Limitations

- Bid/ask data come from ONE provider (Dukascopy).
- Features are price-derived only (no news, macro or sentiment data).
- One instrument (EUR/USD) and one timeframe (M15).
- Validation period is 2022–2023 only (plus walk-forward 2016–2023).
- Hyperparameters were fixed from the start (no tuning).
- 271 model variants were tried across EXP-001..EXP-004 — a multiple-testing
  caveat: the few significant-looking numbers must be read in that light.

## What was NOT tested

- 2024 (calibration) and 2025–2026 (final test) data — untouched on purpose;
  future projects (Kronos zero-shot, extra data) each need their own
  pre-registration.
