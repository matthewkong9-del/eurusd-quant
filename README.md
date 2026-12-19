# EUR/USD Quantitative Price Prediction System

Research project: does historical EUR/USD 15-minute (M15) data contain a
predictive edge usable after trading costs? Verdict so far: **NO EDGE** at the
1-hour, 4-hour and 24-hour horizons (see `docs/FINAL_REPORT.md` and
`docs/RESULTS_SO_FAR.md`).

## Scope
- Instrument: EUR/USD only · Timeframe: M15 · Lookback: 128 candles
- Horizons tested: 4 bars (1h), 16 bars (4h), 96 bars (24h)
- Data: Dukascopy historical bid+ask, 2015–2026

## Status
- Milestones 1–3 done: ingestion, validation, features/labels.
- Experiments EXP-001…EXP-004 done (pre-registered in `DECISIONS.md`): all
  horizons report "no edge". Tag: `v1.0-null-result`.
- EXP-005 done: next-hour volatility (ln RV4) is forecastable (R² +0.18 to
  +0.30 over the seasonal baseline) but the pre-registered QLIKE criterion
  was not met; a metric audit is recorded as a sensitivity note, and a QLIKE
  orientation bug was fixed in `src/evaluation/metrics.py` (recorded as a
  deviation — the pre-registered verdict is unchanged). Tags:
  `v1.1-volatility`, `v1.1.1-qlike-fix`.
- EXP-006 done: daily time-series momentum on 7 FX majors (6 new pairs
  ingested and validated) — "no proven edge" (Sharpe −0.61/−0.41, positive
  in 1/9 years, real Sharpe inside the placebo distribution). Tag:
  `v1.2-trend-null`.
- **Calibration (2024) and final test (2025+) data remain untouched.**

## Reproducing

```bash
# 1. Environment
python3.13 -m venv .venv && source .venv/bin/activate
pip install .            # dependencies from pyproject.toml
#   (XGBoost on macOS may also need: brew install libomp)

# 2. Data (large, gitignored — not in the repo)
python src/ingestion/download_dukascopy.py     # -> data/raw/
python src/validation/merge_raw.py             # -> data/clean/eurusd_m15.parquet

# 3. Features
python src/features/build_features.py          # -> data/features/eurusd_m15_gold.parquet

# 4. Tests
python -m pytest tests/ -v
#   Tests that need the data auto-SKIP when the files are absent.
```

## Project rules (non-negotiable)
- Calibration (2024) and test (2025+) data must never be loaded into models.
- No `fillna(0)`; rows with NaN features/labels are dropped.
- Every experiment is pre-registered in `DECISIONS.md` before it runs.
- No random splitting of time-series data; timestamp-based splits with purge.

## Structure
- `src/` — ingestion, validation, features, datasets, models, experiment scripts
- `data/` — local data (gitignored) · `experiments/` — result reports
- `tests/` — pytest suite (leakage, splits) · `docs/` — specs and reports
