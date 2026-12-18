# EUR/USD Quantitative Price Prediction System

Research project investigating whether historical EUR/USD M15 candlestick data contains statistically useful predictive information about future price movements.

## Scope
- Instrument: EUR/USD only
- Timeframe: M15
- Lookback window: 128 candles
- Prediction horizon: 4 candles (1 hour)
- Data source: Dukascopy historical data

## Structure
- `src/` — source code (ingestion, validation, features, labels, models, evaluation)
- `configs/` — configuration files
- `data/` — local data storage (not tracked by Git)
- `tests/` — pytest test suite
- `notebooks/` — exploratory analysis
- `scripts/` — executable pipeline scripts

## Status
Milestone 1: Historical data ingestion complete (Dukascopy EUR/USD M15, BID+ASK, 2015-2026). Milestone 2: Validation complete. Next: Milestone 3 — Feature engineering Next: Milestone 2 — Data validation and cleaning. labels.
