"""EXP-003 sensitivity analyses (pre-registered H-e..H-h).

Calibration (2024) and test (2025+) rows are never loaded (pyarrow row
filters keep only < 2024). The gold file is only read, never modified; the
MID label is built here from the silver layer (mid = (bid+ask)/2, same
60-minute gap rule, sigma-free direction). Fixed EXP-001 hyperparameters.
Parts: A = steps 2+3, B1/B2 = step 4 (bid/mid), C = steps 5+6.
"""
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from datasets.split import timestamp_split

GOLD = "data/features/eurusd_m15_gold.parquet"
SILVER = "data/clean/eurusd_m15.parquet"
OUT = "experiments/exp003_sensitivity.md"
SEED = 42
BOOT_N = 1000
CALIB_START = pd.Timestamp("2024-01-01", tz="UTC")
TRAIN_END = pd.Timestamp("2022-01-01", tz="UTC")
PURGE = pd.Timedelta(minutes=75)

EXCLUDE = {"timestamp", "target_ret_4", "target_z", "target_class", "target_dir"}
TIME_FEATS = ["hour", "dow", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
              "sess_asia", "sess_london", "sess_ny", "spread_pips", "spread_ma96"]
TIME_ONLY = [c for c in TIME_FEATS if c not in ("spread_pips", "spread_ma96")]
SPREAD_FEATS = ["spread_pips", "spread_ma96"]

NFIT = 0
_DRAWS = {}

try:
    import xgboost as xgb
    BOOSTER = "xgboost"
except (ImportError, OSError):
    xgb = None
    BOOSTER = "histgradientboosting (fallback)"


def lr():
    return Pipeline([("scaler", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000, alpha=10.0, random_state=SEED))])


def gb():
    if xgb is not None:
        return xgb.XGBClassifier(n_estimators=300, max_depth=5, learning_rate=0.05,
                                 subsample=0.8, colsample_bytree=0.8,
                                 objective="binary:logistic", eval_metric="logloss",
                                 n_jobs=2, tree_method="hist", random_state=SEED, verbosity=0)
    return HistGradientBoostingClassifier(max_iter=300, max_depth=5, learning_rate=0.05,
                                          max_features=0.8, random_state=SEED)


def fit(m, X, y):
    global NFIT
    NFIT += 1
    return m.fit(X, y)


FEATS = None  # set in load()


def load():
    """Join gold features with silver prices + mid labels, 2015-2023 only."""
    global FEATS
    gold_ts = pd.read_parquet(GOLD, columns=["timestamp"])
    parts, _ = timestamp_split(gold_ts)
    guard_ts = pd.concat([parts["calibration"]["timestamp"], parts["test"]["timestamp"]])
    del parts, gold_ts

    gold = pd.read_parquet(GOLD, filters=[("timestamp", "<", CALIB_START)])
    FEATS = [c for c in gold.columns if c not in EXCLUDE]
    sil = pd.read_parquet(SILVER,
                          columns=["timestamp", "bid_open", "bid_close",
                                   "ask_open", "ask_close"],
                          filters=[("timestamp", "<", CALIB_START)])
    s = sil.sort_values("timestamp").reset_index(drop=True)
    spread = (s["ask_close"] - s["bid_close"]) * 1e4
    s["ask_open_next"] = s["ask_open"].shift(-1)
    s["bid_open_next"] = s["bid_open"].shift(-1)
    s["ask_close_4"] = s["ask_close"].shift(-4)
    s["bid_close_4"] = s["bid_close"].shift(-4)
    s["dspread4"] = spread.shift(-4) - spread
    s["spread_entry_next"] = (s["ask_open"].shift(-1) - s["bid_open"].shift(-1)) * 1e4
    mid = (s["bid_close"] + s["ask_close"]) / 2
    t = s["timestamp"]
    mid4 = np.log(mid.shift(-4) / mid)
    ok4 = (t.shift(-4) - t) == pd.Timedelta(minutes=60)
    s["mid_dir"] = np.where(mid4 > 0, 1.0, np.where(mid4 < 0, 0.0, np.nan))
    s["mid_dir"] = s["mid_dir"].where(ok4)
    s["mid_ret4_pips"] = (np.exp(mid4) - 1) * 1e4

    df = gold.merge(s, on="timestamp", how="inner").reset_index(drop=True)
    df["bid_dir"] = df["target_dir"]
    df["bid_ret4_pips"] = (np.exp(df["target_ret_4"]) - 1) * 1e4
    used = df["timestamp"]
    assert not used.isin(guard_ts).any(), "calib/test timestamps in used data"
    assert (used < CALIB_START).all()
    del gold, sil, s, guard_ts
    return df


def keep_rows(d, drop_hours=None):
    d = d if not drop_hours else d[~d["timestamp"].dt.hour.isin(drop_hours)]
    X = d[FEATS]
    lab = d[["bid_dir", "mid_dir"]]
    keep = ~(X.isna().any(axis=1) | lab.isna().any(axis=1)
             | np.isinf(X).any(axis=1) | np.isinf(lab).any(axis=1))
    return d[keep].reset_index(drop=True), len(d) - int(keep.sum())


def split_train_val(df):
    ts = df["timestamp"]
    tr = df[(ts < TRAIN_END) & (ts + PURGE < TRAIN_END)].reset_index(drop=True)
    va = df[(ts >= TRAIN_END) & (ts + PURGE < CALIB_START)].reset_index(drop=True)
    return tr, va


def fit4(tr, va, ycol, Xcols=None):
    Xc = Xcols if Xcols is not None else FEATS
    Xtr, Xva = tr[Xc], va[Xc]
    y = tr[ycol].astype(int)
    ms = {
        "logistic": fit(lr(), Xtr, y),
        "xgboost": fit(gb(), Xtr, y),
        "control_logistic": fit(lr(), tr[TIME_FEATS], y),
        "control_booster": fit(gb(), tr[TIME_FEATS], y),
    }
    return {
        "logistic": ms["logistic"].predict_proba(Xva)[:, 1],
        "xgboost": ms["xgboost"].predict_proba(Xva)[:, 1],
        "control_logistic": ms["control_logistic"].predict_proba(va[TIME_FEATS])[:, 1],
        "control_booster": ms["control_booster"].predict_proba(va[TIME_FEATS])[:, 1],
    }


def get_draws(n, blk):
    if blk not in _DRAWS:
        rng = np.random.default_rng(SEED + blk)
        n_blk = int(np.ceil(n / blk))
        blocks = [np.arange(i * blk, min((i + 1) * blk, n)) for i in range(n_blk)]
        _DRAWS[blk] = [np.concatenate([blocks[j] for j in rng.integers(0, n_blk, size=n_blk)])
                       for _ in range(BOOT_N)]
    return _DRAWS[blk]


def boot_all(y, scores, blk, pairs):
    y = np.asarray(y)
    scores = {k: np.asarray(v) for k, v in scores.items()}
    draws = get_draws(len(y), blk)
    out = {}
    for k, s in scores.items():
        aucs = np.array([roc_auc_score(y[d], s[d]) for d in draws])
        out[k] = (aucs.mean(), np.percentile(aucs, [2.5, 97.5]))
    for a, b in pairs:
        diffs = np.array([roc_auc_score(y[d], scores[a][d])
                          - roc_auc_score(y[d], scores[b][d]) for d in draws])
        out[f"{a}-{b}"] = (diffs.mean(), np.percentile(diffs, [2.5, 97.5]))
    return out


def walk_forward(df, ycol, Xcols, lines, label):
    purge = PURGE
    lines += [f"### walk-forward (2016-2023) — {label}", "",
              "| year | n_eval | logistic | xgboost | control_logistic | control_booster |",
              "|---|---|---|---|---|---|"]
    yr = {k: [] for k in ["logistic", "xgboost", "control_logistic", "control_booster"]}
    beat = {"logistic": 0, "xgboost": 0}
    for year in range(2016, 2024):
        ystart = pd.Timestamp(f"{year}-01-01", tz="UTC")
        yend = pd.Timestamp(f"{year}-12-31 23:45", tz="UTC")
        tr = df[(df["timestamp"] < ystart) & (df["timestamp"] + purge < ystart)].reset_index(drop=True)
        va = df[(df["timestamp"] >= ystart) & (df["timestamp"] <= yend)].reset_index(drop=True)
        assert (va["timestamp"] < CALIB_START).all()
        Xc = Xcols if Xcols is not None else FEATS
        y = tr[ycol].astype(int)
        ms = {"logistic": fit(lr(), tr[Xc], y), "xgboost": fit(gb(), tr[Xc], y),
              "control_logistic": fit(lr(), tr[TIME_FEATS], y),
              "control_booster": fit(gb(), tr[TIME_FEATS], y)}
        aucs = {"logistic": roc_auc_score(va[ycol].astype(int), ms["logistic"].predict_proba(va[Xc])[:, 1]),
                "xgboost": roc_auc_score(va[ycol].astype(int), ms["xgboost"].predict_proba(va[Xc])[:, 1]),
                "control_logistic": roc_auc_score(va[ycol].astype(int), ms["control_logistic"].predict_proba(va[TIME_FEATS])[:, 1]),
                "control_booster": roc_auc_score(va[ycol].astype(int), ms["control_booster"].predict_proba(va[TIME_FEATS])[:, 1])}
        lines.append(f"| {year} | {len(va)} | {aucs['logistic']:.4f} | {aucs['xgboost']:.4f} "
                     f"| {aucs['control_logistic']:.4f} | {aucs['control_booster']:.4f} |")
        for k in yr:
            yr[k].append(aucs[k])
        beat["logistic"] += aucs["logistic"] > aucs["control_logistic"]
        beat["xgboost"] += aucs["xgboost"] > aucs["control_booster"]
    lines.append("")
    for k in ["logistic", "xgboost", "control_logistic", "control_booster"]:
        lines.append(f"- {k}: years with AUC > 0.5: {sum(a > 0.5 for a in yr[k])}/8")
    lines.append(f"- logistic beats control_logistic in {beat['logistic']}/8 years; "
                 f"xgboost beats control_booster in {beat['xgboost']}/8 years")


def step2(tr, va, lines):
    d = pd.concat([tr, va])
    lines += ["## Step 2 — Decomposition by UTC hour (train+validation, kept rows)", "",
              "| hour | median spread | bid ret4 pips | mid ret4 pips | dspread4 pips | bid up% | mid up% |",
              "|---|---|---|---|---|---|---|"]
    g = d.groupby("hour").agg(spread=("spread_pips", "median"),
                              bid=("bid_ret4_pips", "mean"),
                              mid=("mid_ret4_pips", "mean"),
                              dsp=("dspread4", "mean"),
                              bid_up=("bid_dir", "mean"),
                              mid_up=("mid_dir", "mean"))
    for h in range(24):
        lines.append(f"| {h} | {g['spread'].get(h, np.nan):.2f} | {g['bid'].get(h, np.nan):+.3f} "
                     f"| {g['mid'].get(h, np.nan):+.3f} | {g['dsp'].get(h, np.nan):+.3f} "
                     f"| {g['bid_up'].get(h, np.nan):.3f} | {g['mid_up'].get(h, np.nan):.3f} |")
    lines += ["", "Hours 20-23 explicitly: above rows 20-23.", ""]
    bid = d["bid_ret4_pips"].to_numpy()
    mid = d["mid_ret4_pips"].to_numpy()
    dsp = d["dspread4"].to_numpy()

    def r2(y, cols):
        X = np.column_stack([np.ones(len(y))] + cols)
        coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        resid = y - X @ coef
        return 1 - (resid @ resid) / ((y - y.mean()) @ (y - y.mean()))

    corr_all = np.corrcoef(bid, mid)[0, 1]
    r2_mid = r2(bid, [mid])
    r2_mid_dsp = r2(bid, [mid, dsp])
    m2123 = d["hour"].isin([21, 22, 23]).to_numpy()
    corr_2123 = np.corrcoef(bid[m2123], mid[m2123])[0, 1]
    r2_mid_2123 = r2(bid[m2123], [mid[m2123]])
    r2_mid_dsp_2123 = r2(bid[m2123], [mid[m2123], dsp[m2123]])
    lines += ["| scope | corr(bid, mid) | R2 bid~mid | R2 bid~mid+dspread4 | share of bid variance "
              "from spread-change |", "|---|---|---|---|---|",
              f"| all hours | {corr_all:.4f} | {r2_mid:.4f} | {r2_mid_dsp:.4f} | {r2_mid_dsp - r2_mid:.4f} |",
              f"| hours 21-23 | {corr_2123:.4f} | {r2_mid_2123:.4f} | {r2_mid_dsp_2123:.4f} | {r2_mid_dsp_2123 - r2_mid_2123:.4f} |"]


def step3(df, lines):
    tr, va = split_train_val(df)
    tr_k, _ = keep_rows(tr)
    va_k, _ = keep_rows(va)
    print(f"  step3 rows kept: train={len(tr_k)} val={len(va_k)}")
    scores = fit4(tr_k, va_k, "mid_dir")
    y = va_k["mid_dir"].astype(int)
    lines += ["## Step 3 — MID target (same models/features/hyperparameters)", "",
              "| model | full-validation AUC | hourly AUC | 95% CI (blk 25) | 95% CI (blk 100) |",
              "|---|---|---|---|---|"]
    hourly = (va_k["timestamp"].dt.minute == 0).to_numpy()
    yh = y[hourly]
    sh = {k: v[hourly] for k, v in scores.items()}
    res = {blk: boot_all(yh, sh, blk, [("xgboost", "control_booster"), ("logistic", "control_logistic")])
           for blk in (25, 100)}
    for k in ["logistic", "xgboost", "control_logistic", "control_booster"]:
        full = roc_auc_score(y, scores[k])
        m25, ci25 = res[25][k]
        m100, ci100 = res[100][k]
        lines.append(f"| {k} | {full:.4f} | {m25:.4f} | [{ci25[0]:.4f}, {ci25[1]:.4f}] "
                     f"| [{ci100[0]:.4f}, {ci100[1]:.4f}] |")
    lines += ["", "| pair (hourly, blk 25) | mean diff | 95% CI |", "|---|---|---|"]
    for p in ["xgboost-control_booster", "logistic-control_logistic"]:
        m, ci = res[25][p]
        lines.append(f"| {p} | {m:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    lines += ["", "| pair (hourly, blk 100) | mean diff | 95% CI |", "|---|---|---|"]
    for p in ["xgboost-control_booster", "logistic-control_logistic"]:
        m, ci = res[100][p]
        lines.append(f"| {p} | {m:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    lines.append("")
    dfk = pd.concat([tr_k, va_k])
    walk_forward(dfk, "mid_dir", FEATS, lines, "MID target")
    print(f"  step3 done, NFIT={NFIT}")


def step4(df, ycol):
    lines = [f"## Step 4 — Rollover exclusion (hours 21-23 UTC dropped) — {ycol.upper()} target", ""]
    d, _ = keep_rows(df)
    d = d[~d["timestamp"].dt.hour.isin([21, 22, 23])].reset_index(drop=True)
    ts = d["timestamp"]
    tr = d[(ts < TRAIN_END) & (ts + PURGE < TRAIN_END)].reset_index(drop=True)
    va = d[(ts >= TRAIN_END) & (ts + PURGE < CALIB_START)].reset_index(drop=True)
    print(f"  step4 ({ycol}): train={len(tr)} val={len(va)} (vs full kept)")
    scores = fit4(tr, va, ycol)
    y = va[ycol].astype(int)
    hourly = (va["timestamp"].dt.minute == 0).to_numpy()
    yh = y[hourly]
    sh = {k: v[hourly] for k, v in scores.items()}
    res = {blk: boot_all(yh, sh, blk, [("xgboost", "control_booster"), ("logistic", "control_logistic")])
           for blk in (25, 100)}
    lines += ["| model | full AUC | hourly AUC | 95% CI (blk 25) | 95% CI (blk 100) |",
              "|---|---|---|---|---|"]
    for k in ["logistic", "xgboost", "control_logistic", "control_booster"]:
        m25, ci25 = res[25][k]
        m100, ci100 = res[100][k]
        lines.append(f"| {k} | {roc_auc_score(y, scores[k]):.4f} | {m25:.4f} "
                     f"| [{ci25[0]:.4f}, {ci25[1]:.4f}] | [{ci100[0]:.4f}, {ci100[1]:.4f}] |")
    lines += ["", "| pair (hourly, blk 25) | mean diff | 95% CI |", "|---|---|---|"]
    for p in ["xgboost-control_booster", "logistic-control_logistic"]:
        m, ci = res[25][p]
        lines.append(f"| {p} | {m:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    lines.append("")
    walk_forward(d, ycol, FEATS, lines, f"{ycol.upper()} target, 21-23 excluded")
    print(f"  step4 {ycol} done, NFIT={NFIT}")
    return lines


def step5(df, lines):
    lines += ["## Step 5 — Spread ablation (full models without spread_pips/spread_ma96)", "",
              "hourly AUC with 95% CI; 'full' = all features, 'nospread' = 46 features,",
              "'control' = TIME_FEATS (unchanged), 'control_timeonly' = TIME_ONLY", ""]
    no_spread = [c for c in FEATS if c not in SPREAD_FEATS]
    for ycol, label in [("bid_dir", "BID target"), ("mid_dir", "MID target")]:
        tr, va = split_train_val(df)
        tr_k, _ = keep_rows(tr)
        va_k, _ = keep_rows(va)
        y = va_k[ycol].astype(int)
        hourly = (va_k["timestamp"].dt.minute == 0).to_numpy()
        configs = {}
        for name, Xc in [("full", FEATS), ("nospread", no_spread)]:
            ms = {"logistic": fit(lr(), tr_k[Xc], tr_k[ycol].astype(int)),
                  "xgboost": fit(gb(), tr_k[Xc], tr_k[ycol].astype(int))}
            configs[f"{name}_logistic"] = ms["logistic"].predict_proba(va_k[Xc])[:, 1]
            configs[f"{name}_xgboost"] = ms["xgboost"].predict_proba(va_k[Xc])[:, 1]
        ms = fit(lr(), tr_k[TIME_FEATS], tr_k[ycol].astype(int))
        configs["control_logistic"] = ms.predict_proba(va_k[TIME_FEATS])[:, 1]
        ms = fit(lr(), tr_k[TIME_ONLY], tr_k[ycol].astype(int))
        configs["control_timeonly_logistic"] = ms.predict_proba(va_k[TIME_ONLY])[:, 1]
        yh = y[hourly]
        sh = {k: v[hourly] for k, v in configs.items()}
        res = {blk: boot_all(yh, sh, blk, []) for blk in (25, 100)}
        lines += [f"### {label}", "",
                  "| model | hourly AUC | 95% CI (blk 25) | 95% CI (blk 100) |",
                  "|---|---|---|---|"]
        for k in ["full_logistic", "nospread_logistic", "full_xgboost", "nospread_xgboost",
                  "control_logistic", "control_timeonly_logistic"]:
            m25, ci25 = res[25][k]
            m100, ci100 = res[100][k]
            lines.append(f"| {k} | {m25:.4f} | [{ci25[0]:.4f}, {ci25[1]:.4f}] "
                         f"| [{ci100[0]:.4f}, {ci100[1]:.4f}] |")
        d_lr = res[25]["nospread_logistic"][0] - res[25]["full_logistic"][0]
        d_gb = res[25]["nospread_xgboost"][0] - res[25]["full_xgboost"][0]
        lines += ["", f"- hourly AUC delta (nospread minus full): logistic {d_lr:+.4f}, "
                  f"xgboost {d_gb:+.4f}"]
        lines.append("")
    print(f"  step5 done, NFIT={NFIT}")


def step6(df, lines):
    lines += ["## Step 6 — Tradable check (pre-specified rule, validation only)", "",
              "- xgboost on train (bid target); threshold = 80th percentile of |p-0.5|",
              "  on TRAIN predictions (fixed before validation).",
              "- Signals on hourly bars; long: buy ask at open(t+1), sell bid at close(t+4);",
              "  short: sell bid at open(t+1), buy ask at close(t+4). No new signal while",
              "  a position is open (hourly spacing).",
              "- Net pips subtract slippage: baseline 0.1/side = 0.2 total; sweep 0, 0.3, 0.5 per side.", ""]
    for tag, drop_hours in [("all hours", None), ("hours 21-23 excluded", [21, 22, 23])]:
        d, _ = keep_rows(df, drop_hours=drop_hours)
        ts = d["timestamp"]
        tr = d[(ts < TRAIN_END) & (ts + PURGE < TRAIN_END)].reset_index(drop=True)
        va = d[(ts >= TRAIN_END) & (ts + PURGE < CALIB_START)].reset_index(drop=True)
        m = fit(gb(), tr[FEATS], tr["bid_dir"].astype(int))
        p_tr = m.predict_proba(tr[FEATS])[:, 1]
        thr = np.quantile(np.abs(p_tr - 0.5), 0.8)
        p = m.predict_proba(va[FEATS])[:, 1]
        sig = va[(va["timestamp"].dt.minute == 0) & (np.abs(p - 0.5) >= thr)].copy()
        sig["p"] = p[(va["timestamp"].dt.minute == 0) & (np.abs(p - 0.5) >= thr)]
        sig["side"] = np.sign(sig["p"] - 0.5).astype(int)
        sig["gross"] = np.where(sig["side"] > 0,
                                (sig["bid_close_4"] - sig["ask_open_next"]) * 1e4,
                                (sig["bid_open_next"] - sig["ask_close_4"]) * 1e4)
        ok = sig[["bid_close_4", "ask_open_next", "bid_open_next", "ask_close_4"]].notna().all(axis=1)
        sig = sig[ok].reset_index(drop=True)
        hit = float(((sig["side"] > 0) == (sig["bid_dir"].astype(int) == 1)).mean())
        share_2123 = float(sig["timestamp"].dt.hour.isin([21, 22, 23]).mean())
        spread_entry = float(sig["spread_entry_next"].mean())
        gross = sig["gross"].to_numpy()
        rng = np.random.default_rng(SEED + 7)
        n_blk = int(np.ceil(len(gross) / 25))
        blocks = [np.arange(i * 25, min((i + 1) * 25, len(gross))) for i in range(n_blk)]
        draws = [np.concatenate([blocks[j] for j in rng.integers(0, n_blk, size=n_blk)])
                 for _ in range(BOOT_N)]
        base = gross - 0.2
        boot = np.array([base[d].mean() for d in draws])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        lines += [f"### {tag}", "",
                  f"- trades: {len(sig)} (threshold {thr:.4f}); hit rate: {hit:.3f}",
                  f"- mean net pips (0.1/side): {base.mean():+.3f}  "
                  f"95% CI [{lo:+.3f}, {hi:+.3f}]",
                  f"- sweep mean net pips: slippage 0: {(gross.mean()):+.3f} | "
                  f"0.3/side: {(gross - 0.6).mean():+.3f} | 0.5/side: {(gross - 1.0).mean():+.3f}",
                  f"- share of trades at hours 21-23: {share_2123:.3f}; "
                  f"mean spread at entry: {spread_entry:.2f} pips", ""]
        print(f"  step6 {tag}: trades={len(sig)} thr={thr:.4f} hit={hit:.3f} "
              f"net={base.mean():+.3f} CI=[{lo:+.3f},{hi:+.3f}] share2123={share_2123:.3f}")
    print(f"  step6 done, NFIT={NFIT}")


def main():
    t0 = time.time()
    part = sys.argv[1] if len(sys.argv) > 1 else "A"
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    df = load()
    print(f"joined rows (2015-2023): {len(df)}  booster={BOOSTER}")

    if part == "A":
        tr, va = split_train_val(df)
        tr_k, _ = keep_rows(tr)
        va_k, _ = keep_rows(va)
        lines = [
            "# EXP-003 — Sensitivity analyses (pre-registered H-e..H-h)",
            "",
            f"- Date: 2026-12-20",
            f"- Commit: {commit}",
            f"- Seed: {SEED}",
            f"- Booster: {BOOSTER}",
            f"- Joined gold+silver rows (2015-2023): {len(df)}; kept: "
            f"train {len(tr_k)}, validation {len(va_k)}",
            "- Hyperparameters identical to EXP-001/002 (no tuning).",
        ]
        step2(tr_k, va_k, lines)
        step3(df, lines)
        with open(OUT, "w") as f:
            f.write("\n".join(lines) + "\n")
    elif part in ("B1", "B2"):
        ycol = "bid_dir" if part == "B1" else "mid_dir"
        lines = step4(df, ycol)
        with open(OUT, "a") as f:
            f.write("\n".join(lines) + "\n")
    elif part == "C":
        lines = []
        step5(df, lines)
        step6(df, lines)
        with open(OUT, "a") as f:
            f.write("\n".join(lines) + "\n")
    print(f"part {part} done, NFIT={NFIT} (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
