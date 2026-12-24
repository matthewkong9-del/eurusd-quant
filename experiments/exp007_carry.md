# EXP-007 — Monthly FX carry (rate-differential) strategy (pre-registered H-q/H-r/H-s/H-t)

- Pre-registered in DECISIONS.md on 2026-12-25 (before any spot download or backtest).
- Universe: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, NZDUSD.
- Daily bars from M15, fixed 17:00 UTC day boundary (same as EXP-006).
- Research data: always < 2024-01-01 UTC (asserted in the loader).

## Part A — data verification (before pre-registration)

### Policy rates (BIS central bank policy rates dataset)

BIS statistics service was unavailable on 2026-12-24/25 (static file 404, SDMX
API 503/"Application is not available"), so the official BIS file
`bis.org/statistics/cbpol/cbpol.xlsx` was retrieved from the Internet Archive
snapshot of 2024-07-10. Raw file saved unchanged under `data/raw/rates/`
(sha256 `56566d7c…`), download provenance in
`data/raw/rates/rates_download_log.csv` (committed). Monthly, end of period,
percent per year.

| currency | source | series name | first month | last month | missing months (2004-01..2023-12) |
|---|---|---|---|---|---|
| US | BIS (archive) | Central bank policy rates - United States | 2004-01 | 2023-12 | 0 |
| XM (euro) | BIS (archive) | Central bank policy rates - Euro area | 2004-01 | 2023-12 | 0 |
| GB | BIS (archive) | Central bank policy rates - United Kingdom | 2004-01 | 2023-12 | 0 |
| JP | BIS (archive) | Central bank policy rates - Japan | 2006-03 | 2023-12 | 26 (2004-01..2006-02, before series start) |
| AU | BIS (archive) | Central bank policy rates - Australia | 2004-01 | 2023-11 | 1 (2023-12) |
| CA | BIS (archive) | Central bank policy rates - Canada | 2004-01 | 2023-12 | 0 |
| CH | BIS (archive) | Central bank policy rates - Switzerland | 2004-01 | 2023-12 | 0 |
| NZ | BIS (archive) | Central bank policy rates - New Zealand | 2004-01 | 2023-12 | 0 |

Sanity checks (month-end values, all match known history): US 2007-07 = 5.25,
US 2021-12 = 0.125 (target-range midpoint); XM 2007-07 = 4.00 (main
refinancing rate), 2021-12 = 0.00; GB 2007-12 = 5.50, 2021-12 = 0.25; JP
2007-12 = 0.50, 2021-12 = −0.10; AU 2007-12 = 6.75, 2021-12 = 0.10; CA
2007-12 = 4.25, 2021-12 = 0.25; CH 2007-12 = 2.75, 2021-12 = −0.75; NZ
2007-12 = 8.25, 2021-12 = 0.75.

Data notes: JP series starts 2006-03 (26 leading months missing — handled by
the pre-registered start-date rule, not a gap inside the used window). AU
2023-12 is missing in the snapshot; the last used observation is 2023-11
(December 2023 rebalance), which is present — no impact. The BIS data DOES
contain negative rates for CH (−0.75) and JP (−0.10); the euro-area series is
the main-refinancing rate and does not go negative.

### Dukascopy M15 availability 2004-2005 (bi5 datafeed)

The EXP-006 chart API (freeserv.dukascopy.com) only serves M15 back to
~2007–2012 depending on pair (and its depth drifts), so availability was
probed on the official bi5 datafeed (1-minute BID files, LZMA-decoded,
checked for real volume — weekend files are flat zero-volume padding). The
datafeed rate-limits aggressively; each row below is a verified single
attempt.

| pair | 2004-01 has data | 2005-12 has data |
|---|---|---|
| EURUSD | yes (bi5) | yes (bi5) |
| GBPUSD | yes (bi5) | yes (bi5) |
| USDJPY | not probed | yes (bi5) |
| AUDUSD | not probed | yes (bi5) |
| USDCAD | unverified (503/timeouts, not 404) | unverified (503/timeouts, not 404) |
| USDCHF | not probed | yes (bi5) |
| NZDUSD | not probed | yes (bi5; also 2006-03 = data) |

USDCAD note: every attempt failed with server errors (503/timeout), never
"file not found" — a rate-limit artifact, not evidence of missing history.
The Part C download is the authoritative availability check for USDCAD and
stops per the STOP conditions if it cannot be downloaded from the start.

### Pre-registered start date

Later of 2005-01-01 and the first month in which all 7 pairs and all 8 rates
are available. Rates bind at 2006-03 (JP series start). Six of seven pairs
are bi5-verified available by 2005-12 (USDCAD pending the Part C download).
Start date: **2006-03-01**.

## Part C status (2026-12-25): PAUSED — Dukascopy rate limiting

The spot-data download could not start: the Dukascopy bi5 datafeed returns
HTTP 503 for every request from this IP (rate-limited after the Part A
availability probes), and the chart API only serves M15 back to ~2007-2012
per pair, so the 2006-2012 gaps (~14,000 daily bi5 files) are required.

Plan when resuming:
1. Wait for the throttle to cool down (hours), then retry with
   `python src/ingestion/download_pre2012.py` (idempotent — completed
   months are skipped; resumable; logs to data/metadata/ingestion_log.csv).
2. When every pair covers [2006-03, 2014-12]: run merge_raw per pair and
   the validation report (rows, missing weekday share, spread by year,
   duplicates, OHLC violations) per the pre-registration.
3. Then run the Part D backtest (src/backtest/carry_monthly.py + runner)
   and fill in the results and verdicts below.

Nothing has been downloaded for 2024+ (asserted); the pre-registration in
DECISIONS.md is unchanged and remains the binding design.
