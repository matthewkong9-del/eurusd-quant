# Results so far — EUR/USD M15, 1-hour horizon (v0.2-exp003)

A plain-English summary of experiments EXP-001 to EXP-003.

## What this project is

We asked: can we predict whether EUR/USD moves up or down over the next hour
(4 bars of 15 minutes), well enough to make money after trading costs?
Everything below uses 2015–2023 data for training and validation. The 2024
calibration year and the 2025–2026 final test data have NEVER been touched.

## What we tested (EXP-001: baselines)

- Four model types: a no-skill baseline (class frequencies), logistic
  regression, XGBoost, and a "control" model that sees only time-of-day and
  spread features.
- Result: direction AUC about 0.52–0.54 (0.50 = a coin flip). That is above
  our pre-registered expectation band (0.50–0.51), so we flagged it and
  investigated instead of celebrating.

## Was it leakage? (EXP-002: diagnostics)

- Placebo tests: models trained on shuffled labels score 0.50; real models
  scored against shifted labels score 0.50. Automated no-look-ahead tests
  pass, including on a slice crossing 2022-01-01. So the signal is real, not
  a data bug.
- Most of the signal comes from the time of day: hours 21–22 UTC (around the
  New York close) have a small, stable upward tilt. A model using ONLY
  hour-of-day scores AUC 0.526.
- The full model's extra edge over the time-only control is not
  statistically significant (paired bootstrap CIs include zero).
- The same small edge appears every year from 2016 to 2023 (AUC 0.52–0.54
  each year).
- Even before costs, the average correct-direction trade earns less than the
  round-trip spread.

## Is it tradable? (EXP-003: sensitivity analyses)

- Using mid-prices (the average of bid and ask) instead of bid prices
  shrinks but does not remove the edge — so it is not just a spread
  artefact.
- Removing the 21–23 UTC hours shrinks the edge by about 40%.
- Removing the spread features from the model barely matters.
- A realistic, pre-specified trading rule (enter at the next bar's open,
  pay the real bid/ask spread, exit after 4 bars, 0.1 pip slippage per
  side) LOSES money: −0.55 pips per trade on average, 95% CI [−1.01,
  −0.14].

## What this means

There is a real but tiny, time-of-day-driven pattern in EUR/USD 15-minute
returns. It is far too weak to survive trading costs. The pre-registered
conclusion for the 1-hour horizon is: NO EDGE.

## What was NOT tested

- 2024 (calibration) and 2025–2026 (final test) data — untouched on
  purpose: no candidate model exists to run on them.
- Longer horizons (4-hour and 24-hour) — starting now as EXP-004.
- Other instruments, news/sentiment data, and advanced models (Kronos) —
  deferred by the master spec until baselines are understood.
