# EXP-006 — data report (6 new pairs, silver layer)

Downloaded 2015-01..2026-12 M15 BID+ASK from Dukascopy via the generalised
`src/ingestion/download_dukascopy.py --instrument <code>` (1,728 new month
files, zero failures; idempotent, logged to data/metadata/ingestion_log.csv).
Merged with `src/validation/merge_raw.py --pair <tag>` and validated with
`src/validation/validate_ohlc.py --in <file>`.

| pair | silver rows | missing weekday candles | spread median | spread mean | spread p99 | duplicates | OHLC violations |
|---|---|---|---|---|---|---|---|
| EURUSD (existing) | 298,409* | 2.64% | 0.30 | 0.43 | 3.20 | 0 | 0 |
| GBPUSD | 298,391 | 2.65% | 0.90 | 1.20 | 7.70 | 0 | 0 |
| USDJPY | 298,416 | 2.64% | 40.0 | 62.9 | 540 | 0 | 0 |
| AUDUSD | 298,393 | 2.65% | 1.00 | 1.16 | 4.90 | 0 | 0 |
| USDCAD | 298,393 | 2.64% | 1.20 | 1.41 | 7.00 | 0 | 0 |
| USDCHF | 298,347 | 2.66% | 1.00 | 1.43 | 9.80 | 0 | 0 |
| NZDUSD | 298,320 | 2.67% | 1.10 | 1.36 | 7.10 | 0 | 0 |

Spread is in 1e-4 price units ((ask-bid)*1e4); for USDJPY one pip is 0.01, so
its spread in pips is the table value / 100 (median 0.4, mean 0.63, p99 5.4).

*EURUSD silver row count; the gold feature file has 298,409 rows.

Notes:
- All pairs: sorted ascending, unique timestamps, zero non-positive prices,
  zero negative spreads, zero BID/ASK-only rows.
- No pair failed validation, so no pair was excluded.
- Research code never reads 2024+ (filter + assert in
  `src/backtest/trend_daily.py::load_silver`).
- Daily bars use a fixed 17:00 UTC boundary (identical for all pairs);
  aggregation tests: no future bars in a daily bar, consistent boundary,
  NaN handling on full-day holes (tests/test_backtest_trend.py).
