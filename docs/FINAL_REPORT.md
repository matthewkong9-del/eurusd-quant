# Final Report — Is EUR/USD M15 predictable? (v1.0-null-result)

## The question

Does historical EUR/USD 15-minute price data contain a predictive edge that
survives realistic trading costs, at horizons of 1, 4 or 24 hours?

## The data

- Dukascopy historical bid+ask OHLC, EUR/USD, M15, 2015-01 to 2026-12
  (~298,000 bars).
- Bronze (raw CSVs) -> silver (validated parquet) -> gold (53-column feature
  file: 48 features, 4 label columns, no raw prices).
- Bid/ask spread stats: median 0.3 pips, mean 0.43, p99 3.2.

## The method

- **Layers**: raw data preserved untouched; validation checks (OHLC
  relationships, duplicates, gaps); features + labels built with a pure
  function, gap-aware (weekend/missing bars handled explicitly).
- **Leakage controls**: labels valid only when the window spans exactly the
  intended time; automated tests prove features built on truncated data are
  identical up to the cutoff; a deliberately leaky feature fails the test
  suite; timestamp-based splits with purge; calibration (2024) and final test
  (2025+) data never loaded.
- **Pre-registration**: every experiment's hypotheses, metrics and rules were
  written in DECISIONS.md BEFORE results were seen; hypotheses were never
  edited afterwards.
- **Evaluation**: validation period 2022-2023 only; non-overlapping samples;
  block-bootstrap confidence intervals; yearly walk-forward 2016-2023;
  realistic cost model (enter at next bar's open, pay the spread, slippage
  0.1 pips per side).

## Results

| Exp | Question | Key numbers | Outcome |
|---|---|---|---|
| EXP-001 | 1h baselines (priors, logistic, XGBoost, time-only control) | direction AUC 0.52-0.54 (priors 0.50); above the 0.50-0.51 band -> FLAGGED | investigated |
| EXP-002 | Is it leakage? What is the signal? | placebos at 0.50 (no leakage); hour-of-day lookup alone AUC 0.526; edge concentrated 21-22 UTC; full-model increment over control not significant; gross return below costs | real but tiny time-of-day effect |
| EXP-003 | Sensitivity: mid-prices, rollover hours, spread features, real backtest | mid target shrinks but keeps the edge; excluding 21-23 UTC removes ~40%; spread ablation -0.003/-0.006; next-bar-open backtest **-0.55 pips/trade** (CI upper bound -0.14) | 1h: NO EDGE |
| EXP-004 | 4h and 24h horizons | 4h AUC ~0.52-0.53, net +0.22/+0.15 pips (CIs span 0); 24h no signal (415 independent samples, underpowered), pooled walk-forward 0.48-0.51, net -4.35/-2.42 | 4h/24h: NO EDGE |
| EXP-005 | Can we forecast next-hour VOLATILITY (ln RV4)? | models beat the seasonal baseline by R² +0.18..+0.30 on ln RV; pre-registered QLIKE criterion NOT met; metric correction (recorded as a deviation): with the standard Patton QLIKE orientation XGBoost beats both baselines (paired 95% CIs exclude 0, unsmeared and smeared) and beats the HAR baseline in 8/8 walk-forward years — the corrected metric would have met the criterion | volatility forecastable, but NOT a trading edge |
| EXP-006 | Daily time-series momentum on 7 FX majors | Sharpe −0.61 (126d) and −0.41 (252d); 99% CIs include zero; positive in 1/9 years; max drawdown 36%/30%; negative at every slippage level; real Sharpe inside the placebo distribution | NO PROVEN EDGE |

## Conclusion

A small, stable, time-of-day-driven pattern exists in EUR/USD M15 returns
(concentrated around the 21-22 UTC New York close), but it is far too weak to
survive transaction costs at any horizon tested. The pre-registered verdict
is: **NO EDGE** for 1-hour, 4-hour and 24-hour horizons. Volatility is
forecastable to a modest degree (EXP-005), but knowing the size of the next
move without its direction is not a trading edge.

## Limitations

- Bid/ask from a single provider (Dukascopy); no cross-venue confirmation.
- Price-only features: no news, macroeconomic or sentiment data.
- One instrument (EUR/USD) and one timeframe (M15).
- Validation period 2022-2023 only (plus walk-forward 2016-2023).
- Hyperparameters were fixed from the start (no tuning).
- 271 model variants were tried across EXP-001..EXP-004; with that much
  multiple testing, isolated significant results must be discounted.
- The 24-hour horizon was underpowered on the validation split (415
  independent samples); the pooled walk-forward (1,652 samples) is the
  more reliable test there.

## What was learned

- How to run a leak-proof, pre-registered research pipeline end to end
  (ingestion, validation, features, splits, tests, baselines, diagnostics,
  sensitivity analyses, cost-aware evaluation).
- How to distinguish a genuine-but-tiny effect (time-of-day drift) from
  leakage, and how to let costs make the final call.
- A well-run null result is still a result: the question "is there a free
  lunch in EUR/USD M15?" now has a defensible answer: no, at least not with
  price-only features and these horizons.
- Across all experiments: direction prediction and simple trend-following
  did not survive costs; volatility IS forecastable to a modest degree; no
  strategy meets the pre-registered criteria; calibration (2024) and test
  (2025+) remain untouched.

## What I would do next (separate future projects, each with its own pre-registration)

1. **Volatility forecasting**: volatility is more forecastable than direction
   and would validate the pipeline's ability to learn; it was pre-registered
   as a side task but not yet run.
2. **Kronos zero-shot**: evaluate the Kronos time-series foundation model
   zero-shot on the same gold dataset, following the master spec's rules
   (sample paths, derive distributions, calibrate separately).
3. **Extra data**: add news/macro/sentiment data or additional instruments —
   a new question, requiring a new pre-registration and its own leakage and
   cost analysis.

*Calibration (2024) and final test (2025+) data remain untouched, preserved
for any future candidate that passes the pre-registered criteria.*
