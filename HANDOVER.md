# PROJECT HANDOVER (read docs/MASTER_SPEC.md too)

Project: EUR/USD quantitative price prediction research system. This is research,
not a promise of profitability. The most likely outcome is no net-of-cost edge at a
1-hour horizon, and a well-run null result counts as success. Budget 3-4 months.

## Working rules (from the master spec; follow them)
- The user is a beginner in Python, quant research and ML. Explain in plain terms.
- One step at a time. Before any edit, say which files change, why, and what
  behaviour changes. After the edit, show the diff. Wait for confirmation.
- Never claim anything is verified unless you ran it and showed real output.
- Diagnose actual errors; do not guess fixes.
- No unnecessary tools, services or spending. Free/open-source first.
- Do not touch data/raw or data/clean. Never commit secrets or large datasets.
- Do not run src/models/run_baselines.py until the review steps below are done.
- Work on branch gap-fixes. Commit each approved change separately with a clear
  message. Do not merge to main without the user's approval.

## Environment
- MacBook Air 2020 (Intel i3, 8GB RAM), macOS, Homebrew Python 3.13, venv at .venv.
- Repo: github.com/matthewkong9-del/eurusd-quant (private). HTTPS with a Personal
  Access Token. Last main commit: fc51189.
- Installed: pandas, scikit-learn 1.10, XGBoost 3.4.1, joblib. XGBoost needs libomp
  (brew install libomp, slow compile on Intel). Fallback: sklearn
  HistGradientBoostingClassifier.

## Done (committed)
- M1 Ingestion: src/ingestion/download_dukascopy.py (idempotent, logged to
  data/metadata/ingestion_log.csv). 288 monthly CSVs, BID+ASK, 2015 to Dec 2026.
- M2 Validation: src/validation/merge_raw.py, validate_ohlc.py. Silver layer
  data/clean/eurusd_m15.parquet (raw bid/ask OHLC lives here). All checks passed.
  Spread median 0.3 pips, mean 0.43, p99 3.2. 2.64% missing weekday candles.
- M3 Features/labels: src/features/build_features.py. Gold layer
  data/features/eurusd_m15_gold.parquet: 298,409 rows, 52 columns (timestamp, 47
  features, target_ret_4, target_z, target_class, target_dir). The gold file has
  NO raw price columns.
- Label: sigma = trailing 96-row rolling std of 1-bar bid-close log returns;
  Z = ln(C[t+4]/C[t]) / (sigma*sqrt(4)); classes cut at -1/-0.25/0.25/1.
  Class mix 11.6/23.9/29.0/24.3/11.2%; direction about 50/50.
- WIP committed (NOT run, NOT reviewed): src/datasets/split.py, src/models/run_baselines.py.

## Methodology review: Step 1 RESOLVED (edits approved, NOT yet applied)
Diagnostics (run by the user on real data):
- 2,583 rows (0.87%) have a 4-bar label not spanning exactly 60 minutes. Their
  |ret4| p95 is 32.5 pips vs 19.8 normal.
- 61,186 rows (about 20%) have a 96-row sigma window containing a gap. In those
  windows sigma is higher: median +2%, mean +4.5%, p95 +10%. Tail classes are
  under-represented by about 1.5 points and neutral over-represented by about 1.6.
- Gap-aware sigma removes about a third to a half of that distortion.

Approved edits to src/features/build_features.py (one at a time):
A. target_ret_4, target_z, target_class, target_dir = NaN unless
   timestamp[t+4] == timestamp[t] + 60 min.
B. Sigma: set 1-bar returns to NaN where time since previous candle is not exactly
   15 min; sigma = rolling(96, min_periods=80).std() of that. Apply the same to
   rv_16 and rv_32 (min_periods about 80% of the window) so rv_96 and sigma agree.
C. Add feature bars_since_gap (bars since last non-15-min gap, capped at 96).
D. Leave multi-bar features (ret_k, mom_16, roc_96_pct, dist_high/low_96, EMAs)
   unchanged, but document in DECISIONS.md that they can span gaps.
After applying: regenerate the gold file, show before/after row counts, class
proportions, and the number of label-gap rows (must be zero).

## Remaining steps
2. tests/test_no_leakage.py (pytest): features built on full data vs data truncated
   at several timestamps t must be identical for rows up to t.
3. DECISIONS.md, written BEFORE any results: target definition and gap rule,
   train/validation/calibration/final-test date boundaries (consider the zero-rate
   era vs post-2022), timestamp-based purge, cost assumptions (spread from bid/ask),
   research log section. Backtests must enter at the ask, exit at the bid, and
   execute on the NEXT bar's open.
4. Make split.py timestamp-based using the DECISIONS.md dates. Show a check that no
   training label looks into the validation period.
5. Baselines on VALIDATION ONLY; final test untouched. Report log loss and Brier vs
   unconditional priors, ROC-AUC, balanced accuracy. Expect near chance (AUC about
   0.50-0.51). If anything looks good, suspect leakage first. Overlapping 4-bar
   labels mean the effective sample size is about N/4.

## Notes
- Independent reviewer: Claude (chat). The user will paste diffs for review.
- Chat assistants cannot see the repo; do not rely on summaries of past work from
  other assistants. Verify against the actual files.
