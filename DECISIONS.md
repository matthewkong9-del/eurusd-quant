# DECISIONS.md — Research decisions (pre-registered)

**Status:** DRAFT — written BEFORE any model results have been produced.
**Date:** 2026-12-20
**Rule:** hypotheses, metrics and settings are written here BEFORE the results
they describe are seen. Any change to this file after results exist must be
logged in the Research Log (Section 7) with a reason.

The gold dataset used by everything below:
`data/features/eurusd_m15_gold.parquet` — 298,409 rows, 53 columns, built with
edits A/B/C applied (commits 4cd52b8, f460826, 9d6bc5c). No raw price columns.

---

## 1. Target definition

- **Return:** `target_ret_4` = R(t,4) = ln(C[t+4] / C[t]) — the log return on
  bid closes from bar t to 4 bars later (a 1-hour horizon on M15 bars).
- **Gap rule (edit A):** the label is NaN unless
  `timestamp[t+4] − timestamp[t] == 60 min` exactly. A label may never span a
  missing bar. Effect: 2,583 rows (0.87%) made NaN; the last 4 rows of the
  file are NaN because the future does not exist.
- **Sigma (edit B):** the standard deviation of 1-bar log returns over the
  trailing 96 rows, computed with `min_periods=80`, where the return of any
  bar whose previous candle is not exactly 15 minutes earlier is set to NaN
  (so gap bars are excluded from volatility windows). The first 81 rows have
  NaN sigma. `sigma` is exactly column `rv_96` — there is no separate
  calculation.
- **Z-score:** `target_z` = R4 / (sigma · √4).
- **Classes** (as implemented in `build_features.py` via
  `pd.cut(z, [-inf, -1, -0.25, 0.25, 1, inf], right=False)`):
  | class | name | Z range |
  |---|---|---|
  | 0 | strong bearish | Z < −1 |
  | 1 | weak bearish | −1 ≤ Z < −0.25 |
  | 2 | neutral | −0.25 ≤ Z < 0.25 |
  | 3 | weak bullish | 0.25 ≤ Z < 1 |
  | 4 | strong bullish | Z ≥ 1 |
  *(Note: the code is authoritative. At exactly Z = +0.25 the code assigns
  class 3 (weak bullish) while MASTER_SPEC §4's wording would make it
  neutral; at exactly Z = +1 the code assigns class 4 (strong bullish) while
  the spec wording would make it weak bullish. At Z = −1 and Z = −0.25 code
  and spec agree. Exact boundary hits are vanishingly rare and do not affect
  conclusions.)*
- **Direction:** `target_dir` = 1 if R4 > 0, 0 if R4 < 0, NaN if R4 == 0.
- **Class mix after edits A/B/C:** 11.6 / 23.9 / 28.9 / 24.3 / 11.3 %;
  direction is about 50/50.

## 2. Known gap behaviour of features (edit D, documented here)

Deliberate design choice: **multi-bar, row-based features may span gaps.**

- `ret_2…ret_96`, `mom_16`, `roc_96_pct`, `dist_high_96`, `dist_low_96`,
  `pos_in_range_96`, `c_minus_ema*`, `ema*_slope`, `ema_cross_16_96`,
  `spread_ma96` are computed by counting rows, not elapsed time. When a gap
  (weekend, holiday, missing bar) sits inside the window, the feature mixes
  prices that are further apart in real time.
- This is deliberate: these features describe information genuinely available
  at time t (e.g. "the close 96 rows ago was X" is true at time t even if 96
  rows ago was three calendar days back).
- The model is given the means to know about gaps: `bars_since_gap` (0–96,
  capped; 0 = this bar follows a gap, 96 = no gap within the last 96 bars).
- Volatility features (`rv_16/32/96`, `atr_rel`, `range_rel_rv96`,
  `vol_ratio_16_96`) and the label are NOT allowed to span gaps — see
  Section 1 and edit B.
- Single-bar features (candle structure, time-of-day, spread) are unaffected
  by gaps by construction.

## 3. Split boundaries and purge rules

Four chronological, non-overlapping periods, assigned by timestamp (UTC),
never by row count:

```
train:      start of data  → 2021-12-31 23:45
validation: 2022-01-01 00:00 → 2023-12-31 23:45
calibration: 2024-01-01 00:00 → 2024-12-31 23:45
test:       2025-01-01 00:00 → end of data
```

- Regime note: train covers the zero/negative-rate era (2015–2021);
  validation, calibration and test all sit in the post-2022 hiking era, so
  the final test's regime is represented in the earlier post-2022 periods.
- **Purge rule (timestamp-based):** at every boundary, drop any row whose
  label end (t + 60 min) is at or after the next period's start, plus one
  extra bar (15 min) of safety margin. Purged rows are excluded entirely —
  they are not reassigned to either side of the boundary. The no-leakage
  test from Step 2 remains the guard.
- **Step 4 must report how many rows each purge removes** (one number per
  boundary).
- **Usage rules (non-negotiable):**
  - Train: fit models.
  - Validation: model selection and hyperparameter choice ONLY.
  - Calibration: probability calibration ONLY — never for model selection.
  - Final test: touched exactly ONCE, at the very end of the project, after
    all decisions are frozen.

## 4. Cost assumptions (fixed before any backtest)

- **Spread:** taken from the per-bar bid/ask data, not a constant. Reference
  stats: median 0.3 pips, mean 0.43, p99 3.2 pips.
- **Price source:** bid/ask OHLC comes from the SILVER layer
  (`data/clean/eurusd_m15.parquet`), joined by timestamp — the gold file has
  no raw price columns.
- **Execution:** a signal computed from bar t is executed at the OPEN of
  bar t+1 (the next bar). The position is held 4 bars, matching the label.
- **Long position:** enter at the ASK (open of t+1), exit at the BID
  (close of t+4).
- **Short position:** enter at the BID (open of t+1), exit at the ASK
  (close of t+4).
- **Slippage:** 0.1 pips per side (baseline).
- **Commission:** 0 (spread-only retail account assumption).
- **Cost sweep (pre-registered):** every backtest is ALSO run at slippage
  0, 0.3 and 0.5 pips per side. The 0.1-pip baseline decides; the sweep
  shows how sensitive the conclusion is to cost assumptions.
- No backtest may run before every number in this section is fixed.

## 5. Missing-data policy

- Rows with NaN in any feature OR any label column are **dropped**.
- **No `fillna(0)` and no other imputation.** (This replaces the current
  `fillna(0)` in `run_baselines.py`; Step 4 implements the change.)
- Every drop must be reported: total rows dropped and a short reason
  (e.g. "first 81 rows: sigma not yet defined", "2,583 gap labels",
  "N rows: zero-range candle features").

## 6. Planned experiments (pre-registered, in this order)

a. **Pipeline test on synthetic data:** feed the pipeline simulated random
   noise and a noise+planted-signal dataset; the planted signal must be
   recovered and the noise must score at chance level.
b. **Control model:** a model using ONLY time and spread features
   (hour/dow/session/spread). Later models must beat this control to be
   interesting.
c. **Volatility forecasting side task:** predict next-period volatility
   (a measurable, likely-forecastable target) to sanity-check the pipeline's
   ability to learn anything at all.
d. **Honest scoring:** evaluate on NON-OVERLAPPING label samples (every 4th
   bar), with block-bootstrap confidence intervals to account for the
   ~N/4 effective sample size of overlapping labels.
e. **Yearly walk-forward:** retrain per year, evaluate the following year,
   using ONLY the train, validation and calibration periods (2015–2024).
   The final test period (2025+) is NEVER used in walk-forward.
f. **Cost-aware target:** investigate whether net-of-cost returns (spread
   included) change the picture.

**Explicitly deferred** until baselines are understood: longer horizons,
Kronos, and any extra data sources.

## 7. Research log, success criteria and pre-registration

- **Pre-registration rule:** every experiment's hypothesis and success
  metrics are written in the log BEFORE its results are seen. Results that
  arrive first are reported as-is; the hypothesis is never edited to match.
- **Initial hypothesis (EXP-001, the baselines):** validation AUC of about
  0.50–0.51 (chance level), and no net-of-cost edge. A result far above
  chance is treated as leakage until proven otherwise.
- **Success criteria (pre-registered):** an edge is claimed ONLY if ALL
  three hold:
  1. validation AUC on non-overlapping samples has a block-bootstrap 95%
     confidence interval that excludes 0.50;
  2. the model beats the time-only control model (Section 6b);
  3. the strategy shows positive expectancy net of costs (Section 4).
  If any of the three fails, the project reports **"no edge"**.
  4. If all three criteria hold on validation and walk-forward, ONE frozen
     model and configuration is run once on the final test, and the same
     three criteria must hold there. Otherwise: no edge.
- **Experiment counter:** experiments are numbered EXP-001, EXP-002, … —
  never renumbered or deleted; superseded experiments get a status note.
- **Note (EXP-003):** Mid-price targets and rollover exclusion are
  SENSITIVITY ANALYSES (EXP-003), not replacements for the primary bid-close
  target.
- **Conclusion for the 1-hour horizon (M15, EUR/USD):** the success criteria
  are NOT met — criterion 3 fails in EXP-002 and EXP-003 (mean net pips per
  trade −0.55 at baseline costs, upper CI bound −0.14); the project's
  pre-registered report for this horizon is **"no edge"**. Calibration (2024)
  and final test (2025+) remain untouched because no candidate model exists.
  The spread-normalisation hypothesis (H-e to H-g) was not supported.
- **Conclusion for horizons 4h and 24h (EXP-004):** no horizon meets all
  success criteria at the 99% level — h=16 logistic's AUC CI excludes 0.50
  but the paired increment over the control and the net expectancy are not
  significant; h=96 is underpowered (415 independent validation samples) and
  shows no signal. Report: **"no edge"**. Running total of model variants
  across EXP-001..EXP-004: 271; multiple-testing caveat: with that many
  variants tried, any single significant-looking result must be discounted
  accordingly.

| Date | ID | Hypothesis (written BEFORE running) | What was run | Result | Follow-up |
|---|---|---|---|---|---|
| 2026-12-20 | EXP-001 | validation AUC of about 0.50–0.51 (chance level), and no net-of-cost edge. A result far above chance is treated as leakage until proven otherwise. | Baselines (priors, logistic, xgboost, control_logistic, control_booster; direction + 5-class) trained on train, scored on validation; non-overlapping (hourly) AUC with block bootstrap | STATUS: FLAGGED — direction AUC xgboost 0.5407 / logistic 0.5325 (priors 0.50); hourly xgboost 0.5375 CI [0.5274, 0.5476]; 5-class log loss 1.4394 vs priors 1.5407. AUC above the pre-registered band; under investigation in EXP-002. 9 model variants evaluated (5 direction, 4 five-class) for the multiple-testing count. | EXP-002 |
| 2026-12-20 | EXP-002 | (pre-registered BEFORE running) H-a: models trained on shuffled labels score validation AUC 0.50 ± 0.01. H-b: the leakage audit finds no look-ahead, including at later dates. H-c: the time-only control's edge is concentrated in a few hours or years and is unstable; the full model's increment over the control is not significantly above zero in a paired bootstrap. H-d: gross direction-aligned return per trade is below round-trip costs. | Placebo tests (permuted labels, shifted labels); leakage audit (grep + second leakage slice across 2022-01-01); control anatomy; paired bootstrap; yearly walk-forward 2016–2023; cost sanity check. | Placebos: shuffled-label AUC 0.4902–0.5065, shifted-label AUC 0.4906–0.5084. Audit clean: only label shifts use shift(-); second leakage slice across 2022-01-01 passes; pytest 9/9. Hour-of-day lookup alone AUC 0.5256; hourly up-fraction stable train-vs-val (r=0.862), DOW not (r=-0.368). Paired bootstrap: full-model minus control CI includes 0 at block lengths 25/100/250. Walk-forward 2016-2023: all models all years AUC 0.526–0.544. Cost sanity: mean aligned ret4 +0.42/+0.73/+0.82 pips vs mean cost 0.82/1.06/1.41 pips at top 50/20/10% confidence. Verdicts: H-a supported, H-b supported, H-c partially supported (increment over control not significant, but the control's hourly profile is stable (r=0.86) and models beat the control in 8/8 walk-forward years), H-d supported. | EXP-003 (per DECISIONS success criteria) |
| 2026-12-20 | EXP-003 | (pre-registered BEFORE running) Context: the edge sits at 21-22 UTC (NY close/rollover) and spread-only features carry AUC ~0.52, suggesting the bid-price target picks up spread normalisation rather than a mid-price move. H-e: with a MID-price direction target, validation AUC (non-overlapping) for all models has a block-bootstrap CI that includes 0.50, and controls are ≤ 0.51. H-f: excluding hours 21, 22, 23 UTC from train and validation reduces the bid-target AUC of the control models to ≤ 0.51 and removes at least half of the full models' edge above 0.50. H-g: removing spread_pips and spread_ma96 from the features lowers bid-target AUC by at least 0.01 for the full models. H-h: a next-bar-open, bid/ask backtest on validation has mean net pips per trade ≤ 0 at baseline costs (0.1 pip slippage per side). | Decomposition by hour (spread, bid/mid returns, spread change); mid-target models + 8-year walk-forward (2016-2023); rollover exclusion (21-23 UTC); spread ablation; pre-specified tradable check (xgboost, 80th-pct train threshold, next-bar-open bid/ask execution, slippage sweep). | H-e NOT supported: mid-target hourly AUCs still exclude 0.50 (logistic 0.5205, xgboost 0.5275) and controls 0.5111/0.5143 sit above 0.51. H-f NOT supported: excluding 21-23 UTC gives bid-target controls 0.5104/0.5152 (not ≤ 0.51) and removes ~40% of the full models' edge above 0.50, less than half. H-g NOT supported: spread ablation lowers bid-target hourly AUC by only 0.0030 (logistic) and 0.0056 (xgboost), below 0.01. H-h SUPPORTED: next-bar-open backtest mean net −0.550 pips per trade, CI [−1.006, −0.142] (all hours) and −0.314 CI [−0.859, +0.170] (21-23 excluded). Decomposition: bid/mid return correlation 0.9997; spread-change explains 0.06% of bid-return variance overall, 0.56% in hours 21-23; hour 21 bid up% 58.7 vs mid 55.7. 122 model variants fitted (EXP-003 total). | — |
| 2026-12-20 | EXP-004 | (pre-registered BEFORE running) H-i: for horizons of 16 bars (4 hours) and 96 bars (24 hours), AUC of every model is at or below its 1-hour AUC, and the 24-hour CI includes 0.50. H-j: net pips per trade after baseline costs (0.1 pip slippage per side) is ≤ 0 at both horizons for the fixed rule below. Multiple-comparison rule: because two new horizons are added, any claim of an edge in EXP-004 requires the block-bootstrap 99% CI (not 95%) to exclude 0.50, plus the three existing success criteria. The horizon list is fixed: no other horizons may be added after seeing results. | Bid-close direction labels at h=16 and h=96 (exact time rule); four models (same hyperparameters/features); non-overlapping AUC with 95%+99% block CIs; paired increments (99%); yearly walk-forward 2016-2023 with pooled OOS AUC (99% CI); tradable check (80th-pct train threshold, next-bar-open bid/ask, slippage sweep). | H-i PARTIALLY supported: at h=16 logistic (0.5292) and control_logistic (0.5233) sit marginally above their 1-hour AUCs (0.5278/0.5206) while xgboost (0.5199) and control_booster (0.5163) are below; at h=96 all four models are below their 1-hour AUCs (0.5089/0.4738/0.4671/0.5086) and every 24-hour CI includes 0.50. H-j PARTIALLY supported: h=96 mean net pips ≤ 0 (−4.350 xgboost, −2.422 logistic), but h=16 point estimates are positive (+0.218/+0.149) with 95% CIs that include 0. One-line conclusion: no horizon meets all success criteria at the 99% level — the best case (h=16 logistic, 99% CI [0.5029, 0.5543]) fails criterion 2 (increment over control 99% CI [−0.0175, +0.0304] includes 0) and criterion 3 (net expectancy not significantly positive). h=96 validation is underpowered (415 non-overlapping samples); pooled walk-forward (1,652 samples) is the better-powered test. 76 model variants fitted (EXP-004); running total EXP-001..EXP-004 = 271. | — |
| 2026-12-20 | EXP-005 | (pre-registered BEFORE running) Target: y(t) = ln(sum_{k=1..4} r(t+k)^2) with r(t+k) the 1-bar bid-close log return of bar t+k; NaN unless all four returns span exactly 15-minute steps. Primary metrics on validation (2022-2023), non-overlapping samples (every 4th bar), moving-block bootstrap CIs (block 25, 1000 resamples): RMSE on ln RV, QLIKE on RV, out-of-sample R² vs the seasonal baseline. H-k: the seasonal baseline (train mean of y by UTC hour and weekday) explains most of the predictable variation; a model using the trailing realised volatility features (rv_16, rv_32, rv_96) beats the seasonal baseline. H-l: the best full-feature model improves on the seasonal+trailing-vol linear baseline (HAR-style) by a small margin; the paired 95% bootstrap CI of the QLIKE difference may include zero. H-m: predicted volatility is informative about the size of the next 1-hour move relative to costs: in the top predicted-volatility quintile, mean |target_ret_4| in pips exceeds mean cost (spread_pips + 0.2) by more than in the bottom quintile. This is descriptive, not a trading strategy. Success criterion for the forecasting claim: the best model beats BOTH the seasonal baseline and the HAR-style baseline on QLIKE with a paired 95% CI excluding zero, and is better in at least 6 of 8 walk-forward years. | Baselines B0-B3 (train-mean constant, seasonal hour×dow lookup, EWMA lambda=0.94 closed form, HAR-style OLS on ln(rv^2) + seasonal) and models M1 ridge alpha=1.0 all features, M2 XGBoost EXP-001 hyperparameters; validation metrics with paired bootstrap; yearly walk-forward 2016-2023; predicted-volatility quintile usefulness check (descriptive). | H-k PARTIALLY supported: rv/full models add substantial predictive power over the seasonal baseline on RMSE (R² vs B1: B3 +0.222, M1 +0.179, M2 +0.296, so seasonal does NOT explain most of the predictable variation), but B3 does not beat B1 on validation QLIKE (paired diff +0.0153, CI [−0.0283, +0.0622] includes 0). H-l SUPPORTED: M1−B3 = −0.0113 CI [−0.0464, +0.0197] and M2−B3 = −0.0057 CI [−0.0340, +0.0222] — small margins, CIs include zero. H-m SUPPORTED: predicted-volatility quintile ratios are monotone (bottom 3.24, top 20.98; mean |ret4| 3.0 vs 13.9 pips). Success criterion NOT met: no model beats the seasonal baseline on validation QLIKE (M1 0.8343, M2 0.8399 vs B1 0.8299), so the paired-CI condition fails; in walk-forward M2 beats B3 in 6/8 years but M1 only 2/8. 30 model variants fitted (EXP-005); running total EXP-001..EXP-005 = 301. | — |

**Audit note (EXP-005, 2026-12-20 — sensitivity note; the pre-registered verdict above is UNCHANGED):** QLIKE as used was L = h/σ² − ln(h/σ²) − 1 with RV_hat = exp(yhat) and NO bias correction (experiments/exp005_audit.md). With a train-only smearing correction (s = mean(exp(train residuals))), validation non-overlapping QLIKE becomes B1 1.9939, B3 1.7301, M1 1.7518, M2 1.5671; paired 95% CIs: B3−B1 −0.2635 [−0.3844, −0.1401], M1−B3 +0.0216 [−0.0466, +0.0865], M2−B3 −0.1625 [−0.2223, −0.1038], M2−B1 −0.4260 [−0.5706, −0.2811]. B2 already forecast the 4-bar scale (median forecast/true RV4 ratio 1.67; one-bar version 0.42) — its poor QLIKE is not a scale bug. Walk-forward smeared mean QLIKE: B1 4.86, B3 2.23, M1 2.58, M2 1.73 (M2 beats B3 8/8 years). Would the corrected QLIKE have changed the success-criterion verdict? YES — smeared M2 beats BOTH B1 and B3 with paired 95% CIs excluding zero and beats B3 in 8/8 walk-forward years. The pre-registered result stands as recorded; this is a sensitivity analysis, not a re-run. Zero new model fits (27 re-fits of the same pre-registered configurations).

**Correction note (EXP-005, 2026-12-20 — recorded as a deviation, not hidden):** the QLIKE in EXP-005 used L = mean(h/σ² − ln(h/σ²) − 1) (forecast over realised); the standard Patton (2011) form is L = mean(σ²/h − ln(σ²/h) − 1) (realised over forecast). Fixed in src/evaluation/metrics.py with unit tests (tests/test_metrics.py); recomputed in experiments/exp005b_qlike.md. Corrected validation QLIKE (non-overlapping, block 25, 1000 resamples): unsmeared B1 1.4767, B2 0.9663, B3 0.8264, M1 0.9381, M2 0.7107; smeared B1 0.7237, B2 0.9161, B3 0.5858, M1 0.6228, M2 0.5519. Paired 95% CIs (smeared): B3−B1 −0.1383 [−0.1811, −0.0980]; M1−B3 +0.0370 [+0.0157, +0.0590]; M2−B3 −0.0336 [−0.0531, −0.0164]; M2−B1 −0.1720 [−0.2240, −0.1247]. Walk-forward smeared mean: M2 0.5567 vs B3 0.6022 (M2 beats B3 8/8 years). Success criterion with the corrected metric: unsmeared MET and smeared MET (M2 beats both baselines with 95% CIs excluding zero and beats B3 in 8/8 walk-forward years). Original pre-registered verdict is kept unchanged; the corrected result is reported as a deviation. Re-fits used: 27 here + 27 in the audit; running variant total = 301 + 27 + 27 = 355.

| 2026-12-20 | EXP-006 | (pre-registered BEFORE downloading or loading anything) Design: pairs EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, NZDUSD. Daily bars from M15 bars with a FIXED UTC day boundary at 17:00 UTC (documented, identical for all pairs): daily bar = M15 bars in [d-1 17:00, d 17:00), open = first M15 open, close = last M15 close. Signal for pair i on day d, using information up to the close of day d-1: s = sign of the sum of daily log returns over the trailing 126 days (V1) or 252 days (V2); no other variants. Position size = s × (0.10/√252)/sigma60 with sigma60 = std of daily log returns over the trailing 60 days; leverage capped at 3x notional per pair; portfolio = equal weights across the 7 pairs with each pair's volatility target scaled by 1/7. Rebalance weekly (first trading day of the week), executed at the OPEN of the next daily bar using real bid/ask from the silver layer (long: buy ask, sell bid; short: sell bid, buy ask) plus 0.2 pips slippage per side; cost sweep: slippage 0, 0.5, 1.0 pips per side. Carry/swap is NOT modelled (stated limitation). Evaluation period 2015-01-01 to 2023-12-31. H-n: net Sharpe of V1 and V2 is positive but its 99% block-bootstrap CI (block 20 days, 5000 resamples) includes zero (data too short to prove an edge). H-o: the strategy is positive in fewer than 6 of the 9 calendar years. H-p: maximum drawdown exceeds 10% of capital at 10% volatility targeting. Success criteria (ALL required): net Sharpe 99% CI excludes zero at baseline costs; positive net return in at least 6 of 9 years; net Sharpe still positive at slippage 1.0 pip; plus a placebo: randomly flipped signals (seeded, 200 runs) give a Sharpe distribution centred near zero and the real Sharpe lies above its 95th percentile. If criteria are not met, the verdict is "no proven edge". | 6 new pairs downloaded (1,728 month files, zero failures) and validated (0 duplicates, 0 OHLC violations — no pair excluded); daily bars on a fixed 17:00 UTC boundary (aggregation unit-tested); backtest V1/V2 with weekly rebalance at next daily open, real bid/ask, slippage sweep, 200-seed placebo, 99% block bootstrap (block 20, 5000). | H-n NOT supported: net Sharpe is NEGATIVE for both variants (V1 −0.609, V2 −0.409), not positive; 99% CIs [−1.303, +0.102] and [−1.203, +0.404] include zero. H-o SUPPORTED: positive in 1/9 calendar years (2022 only) for both variants. H-p SUPPORTED: max drawdown 35.6% (V1) and 30.2% (V2) at 10% volatility targeting. Success criteria NOT met → verdict "no proven edge": Sharpe 99% CI includes zero; 1/9 positive years; Sharpe negative at all slippage levels (0.0/0.5/1.0); placebo (200 seeded per-pair signal flips) distribution mean −0.37 (V1), real Sharpe below its 95th percentile (+0.17). Implementation note recorded honestly: first placebo flipped per-day (churn bug, cost-dominated); fixed to per-pair flips and re-run — real-strategy numbers unchanged. Carry/swap not modelled. Variants: 2 strategy variants (V1, V2) + 200 placebo runs; running total 355 + 2 = 357. | — |
| 2026-12-25 | EXP-007 | (pre-registered BEFORE downloading spot data or running anything) Design: universe EURUSD, GBPUSD, USDJPY, AUDUSD, USDCAD, USDCHF, NZDUSD. Daily bars from M15 bars with the same fixed 17:00 UTC day boundary as EXP-006. Rates: official monthly central-bank policy rates from the BIS central bank policy rates dataset (preferred source; the BIS statistics service was down on 2026-12-24/25, so the official BIS file was retrieved from the Internet Archive snapshot 2024-07-10 — raw saved unchanged under data/raw/rates/ with download log, method logged, not hidden). Part A verification (2004-01..2023-12): AU/CA/CH/GB/NZ/US/XM complete, 0 missing months in-window; JP series starts 2006-03; AU missing only 2023-12, outside the last used observation (2023-11). Sanity checks pass (e.g. US 2007-07=5.25, US 2021-12=0.125). Dukascopy availability: the EXP-006 chart API does not reliably serve M15 before ~2007-2012 (per pair, depth drifts), so the official bi5 datafeed was probed — 6 of 7 pairs bi5-verified with real volume by 2005-12 (EURUSD/GBPUSD also 2004-01; NZDUSD also 2006-03); USDCAD probe attempts only ever returned server errors (503/timeout, never file-not-found) — the Part C download is the authoritative availability check for USDCAD and the experiment stops per the STOP conditions if it cannot be downloaded from the start. Pre-registered start date = later of 2005-01-01 and the first month in which all 7 pairs and all 8 rates are available = 2006-03-01. Signal: on the first trading day of each month, rank the 7 non-USD currencies by their policy rate from the PREVIOUS month-end observation (known one month ahead of use, no look-ahead). Long the 2 highest-rate currencies and short the 2 lowest-rate currencies against USD (for XXXUSD pairs: long currency = long the pair; for USDXXX pairs: long currency = short the pair). The 3 middle currencies get zero weight. Ties broken alphabetically by currency code. Sizing: weights proportional to 1/sigma60 (trailing 60-day daily-return std per pair), then the whole portfolio is scaled so the trailing 60-day estimated portfolio volatility is 10% (sample covariance of the 7 daily-return series over the trailing 60 days at the pre-scaling weights), with a cap of 3x notional per pair and a note on realised vs target volatility. Execution: at the OPEN of the next daily bar using real bid/ask from the silver layer (long: buy ask, sell bid; short: sell bid, buy ask) plus 0.2 pips slippage per side; monthly rebalancing only. Returns = spot P&L + daily interest accrual on each position's notional: (rate of the long currency minus rate of the short currency)/365 per calendar day held (the USD leg uses the USD rate) minus a swap markup of 0.5% per year of absolute notional; interest is attributed to trading days by the number of calendar days between consecutive daily opens. Sweep: markup 0, 0.5, 1.0 and slippage 0.2, 0.5, 1.0 pips. Evaluation: pre-registered start date to 2023-12-31, with sub-periods start..2014-12-31 (fresh data never used in EXP-001..EXP-006) and 2015-01-01..2023-12-31. H-q: net Sharpe is positive, but the 99% block-bootstrap CI (block 20 days, 5000 resamples) includes zero. H-r: most of the strategy's gross return is the interest accrual, not spot movement; spot P&L is near zero or negative. H-s: maximum drawdown exceeds 15% of capital and occurs around a risk-off episode (2008 or 2020). H-t: Sharpe in 2015-2023 is lower than in the earlier sub-period. Success criteria (ALL required): net Sharpe 99% CI excludes zero at the baseline (markup 0.5%); positive net return in at least 60% of calendar years; net Sharpe still positive at markup 1.0%; real Sharpe above the 95th percentile of the placebo (1,000 seeded permutations of the currency-to-rate assignment each month, same costs). If not all met: "no proven edge". Known limitations: policy rates are not market rates; negative deposit rates in EUR/JPY/CHF are not captured (data check: the BIS file DOES contain negative rates for CH (−0.75) and JP (−0.10); the euro-area series is the main-refinancing rate, which does not go negative); real swap rates differ by broker; weekly/daily rolls of swap on Wednesday (triple swap) are ignored. | — (results recorded in Part D; this row's Hypothesis cell is final and will not be edited) | — | — |

**Design notes (EXP-006):** (1) Realised portfolio volatility was about 5.9% versus the 10% target because the volatility target was divided by 7 across pairs; this does not change Sharpe ratios, and the drawdown percentages are relative to that lower risk level. (2) Carry/swap is not modelled (limitation). (3) The placebo was first implemented with per-day flips (a churn bug); it was fixed to per-pair signal flips and the real-strategy numbers were unchanged. (4) The placebo Sharpe centres near −0.37 because costs apply to random signals too; the real Sharpe (−0.61) lies within about one standard deviation of the placebo mean, so the strategy is not distinguishable from random signals either. Running variant total (EXP-001..EXP-006): 357.

---

*This document was drafted before any model was run.*
