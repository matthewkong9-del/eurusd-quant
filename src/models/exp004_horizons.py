"""EXP-004 longer horizons, h = 16 bars (4h) and h = 96 bars (24h).

Pre-registered H-i, H-j. Calibration (2024) and test (2025+) rows are never
loaded (pyarrow filters). Labels built here from the silver layer: bid close
at t and t+h, exact time rule (NaN unless ts[t+h] - ts[t] == h*15 min). The
gold file is only read. Fixed EXP-001 hyperparameters. Parts:
part3 = steps 2+3, part4_16 / part4_96 = step 4, part5 = step 5.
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
OUT = "experiments/exp004_horizons.md"
SEED = 42
BOOT_N = 1000
CALIB_START = pd.Timestamp("2024-01-01", tz="UTC")
TRAIN_END = pd.Timestamp("2022-01-01", tz="UTC")
EPOCH = pd.Timestamp("2015-01-01", tz="UTC")
HORIZONS = [16, 96]
BLK = {16: 25, 96: 10}

EXCLUDE = {"timestamp", "target_ret_4", "target_z", "target_class", "target_dir"}
TIME_FEATS = ["hour", "dow", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
              "sess_asia", "sess_london", "sess_ny", "spread_pips", "spread_ma96"]

NFIT = 0
_DRAWS = {}
FEATS = None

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


def load():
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
    s["ask_open_next"] = s["ask_open"].shift(-1)
    s["bid_open_next"] = s["bid_open"].shift(-1)
    s["spread_entry_next"] = (s["ask_open"].shift(-1) - s["bid_open"].shift(-1)) * 1e4
    t = s["timestamp"]
    bc = s["bid_close"]
    for h in HORIZONS:
        ret_h = np.log(bc.shift(-h) / bc)
        ok_h = (t.shift(-h) - t) == pd.Timedelta(minutes=15 * h)
        lab = np.where(ret_h > 0, 1.0, np.where(ret_h < 0, 0.0, np.nan))
        s[f"lab{h}"] = lab
        s[f"lab{h}"] = s[f"lab{h}"].where(ok_h)
        s[f"bid_close_{h}"] = bc.shift(-h)
        s[f"ask_close_{h}"] = s["ask_close"].shift(-h)

    df = gold.merge(s, on="timestamp", how="inner").reset_index(drop=True)
    used = df["timestamp"]
    assert not used.isin(guard_ts).any(), "calib/test timestamps in used data"
    assert (used < CALIB_START).all()
    del gold, sil, s, guard_ts
    return df


def keep_rows(d, h):
    X = d[FEATS]
    lab = d[f"lab{h}"]
    keep = ~(X.isna().any(axis=1) | lab.isna()
             | np.isinf(X).any(axis=1) | np.isinf(lab))
    return d[keep].reset_index(drop=True)


def split_train_val(df, h):
    ts = df["timestamp"]
    horizon = pd.Timedelta(minutes=15 * (h + 1))
    tr = df[(ts < TRAIN_END) & (ts + horizon < TRAIN_END)].reset_index(drop=True)
    va = df[(ts >= TRAIN_END) & (ts + horizon < CALIB_START)].reset_index(drop=True)
    return tr, va


def nonoverlap(ts, h):
    return ((ts - EPOCH) % pd.Timedelta(minutes=15 * h)) == pd.Timedelta(0)


def get_draws(n, blk):
    key = (n, blk)
    if key not in _DRAWS:
        rng = np.random.default_rng(SEED + blk)
        n_blk = int(np.ceil(n / blk))
        blocks = [np.arange(i * blk, min((i + 1) * blk, n)) for i in range(n_blk)]
        _DRAWS[key] = [np.concatenate([blocks[j] for j in rng.integers(0, n_blk, size=n_blk)])
                       for _ in range(BOOT_N)]
    return _DRAWS[key]


def boot_all(y, scores, blk, pairs):
    """Per-model CIs at 95% and 99%, and paired diffs at 99%."""
    y = np.asarray(y)
    scores = {k: np.asarray(v) for k, v in scores.items()}
    draws = get_draws(len(y), blk)
    out = {}
    for k, s in scores.items():
        aucs = np.array([roc_auc_score(y[d], s[d]) for d in draws])
        out[k] = (aucs.mean(),
                  np.percentile(aucs, [2.5, 97.5]),
                  np.percentile(aucs, [0.5, 99.5]))
    for a, b in pairs:
        diffs = np.array([roc_auc_score(y[d], scores[a][d])
                          - roc_auc_score(y[d], scores[b][d]) for d in draws])
        out[f"{a}-{b}"] = (diffs.mean(), np.percentile(diffs, [0.5, 99.5]))
    return out


def fit4(tr, va, h, Xcols=None):
    Xc = Xcols if Xcols is not None else FEATS
    Xtr, Xva = tr[Xc], va[Xc]
    y = tr[f"lab{h}"].astype(int)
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


def walk_forward_h(df, h):
    """Expanding walk-forward 2016-2023; returns pooled (ts, y, scores)."""
    horizon = pd.Timedelta(minutes=15 * (h + 1))
    ts_all, y_all, sc_all = [], [], {k: [] for k in
                                     ["logistic", "xgboost", "control_logistic", "control_booster"]}
    per_year = []
    for year in range(2016, 2024):
        ystart = pd.Timestamp(f"{year}-01-01", tz="UTC")
        yend = pd.Timestamp(f"{year}-12-31 23:45", tz="UTC")
        tr = df[(df["timestamp"] < ystart) & (df["timestamp"] + horizon < ystart)].reset_index(drop=True)
        va = df[(df["timestamp"] >= ystart) & (df["timestamp"] <= yend)].reset_index(drop=True)
        assert (va["timestamp"] < CALIB_START).all()
        tr = keep_rows(tr, h)
        va = keep_rows(va, h)
        y = tr[f"lab{h}"].astype(int)
        ms = {"logistic": fit(lr(), tr[FEATS], y), "xgboost": fit(gb(), tr[FEATS], y),
              "control_logistic": fit(lr(), tr[TIME_FEATS], y),
              "control_booster": fit(gb(), tr[TIME_FEATS], y)}
        aucs = {}
        for k, m in ms.items():
            Xb = va[FEATS] if k in ("logistic", "xgboost") else va[TIME_FEATS]
            s = m.predict_proba(Xb)[:, 1]
            sc_all[k].append(s)
            aucs[k] = roc_auc_score(va[f"lab{h}"].astype(int), s)
        ts_all.append(va["timestamp"])
        y_all.append(va[f"lab{h}"].astype(int))
        per_year.append((year, len(va), aucs))
    return (pd.concat(ts_all).reset_index(drop=True),
            pd.concat(y_all).reset_index(drop=True),
            {k: np.concatenate(v) for k, v in sc_all.items()},
            per_year)


def step23(df, lines):
    lines += ["## Step 2 — Labels and diagnostics", ""]
    for h in HORIZONS:
        tr, va = split_train_val(df, h)
        tr_k = keep_rows(tr, h)
        va_k = keep_rows(va, h)
        nlab_tr = len(tr_k)
        nlab_va = len(va_k)
        up_tr = tr_k[f"lab{h}"].mean()
        up_va = va_k[f"lab{h}"].mean()
        nno = int(nonoverlap(va_k["timestamp"], h).sum())
        lines += [f"### h={h} ({h * 15 // 60}h)",
                  f"- rows labelled (kept): train {nlab_tr} (up% {up_tr:.3f}), "
                  f"validation {nlab_va} (up% {up_va:.3f})",
                  f"- non-overlapping validation samples: {nno}"
                  + ("  (UNDERPOWERED: < 600)" if nno < 600 else "")]
        print(f"  h={h}: labelled train={nlab_tr} val={nlab_va} up%={up_tr:.3f}/{up_va:.3f} "
              f"nonoverlap_val={nno}")

    for h in HORIZONS:
        tr, va = split_train_val(df, h)
        tr_k, va_k = keep_rows(tr, h), keep_rows(va, h)
        scores = fit4(tr_k, va_k, h)
        y = va_k[f"lab{h}"].astype(int)
        mask = nonoverlap(va_k["timestamp"], h).to_numpy()
        yh = y[mask]
        sh = {k: v[mask] for k, v in scores.items()}
        blk = BLK[h]
        res = boot_all(yh, sh, blk, [("xgboost", "control_booster"),
                                     ("logistic", "control_logistic")])
        lines += [f"## Step 3 — h={h}: non-overlapping validation AUC "
                  f"(block length {blk}, {BOOT_N} resamples)", "",
                  "| model | AUC | 95% CI | 99% CI |", "|---|---|---|---|"]
        for k in ["logistic", "xgboost", "control_logistic", "control_booster"]:
            m, ci95, ci99 = res[k]
            lines.append(f"| {k} | {m:.4f} | [{ci95[0]:.4f}, {ci95[1]:.4f}] "
                         f"| [{ci99[0]:.4f}, {ci99[1]:.4f}] |")
        lines += ["", "| pair | mean diff | 99% CI |", "|---|---|---|"]
        for p in ["xgboost-control_booster", "logistic-control_logistic"]:
            m, ci99 = res[p]
            lines.append(f"| {p} | {m:+.4f} | [{ci99[0]:+.4f}, {ci99[1]:+.4f}] |")
        lines.append("")
        print(f"  h={h} step3 AUCs: " + " ".join(
            f"{k}={res[k][0]:.4f}" for k in ["logistic", "xgboost", "control_logistic", "control_booster"]))


def step4(df, h, lines):
    ts_p, y_p, sc_p, per_year = walk_forward_h(df, h)
    mask = nonoverlap(ts_p, h).to_numpy()
    yh = y_p[mask]
    sh = {k: v[mask] for k, v in sc_p.items()}
    blk = BLK[h]
    res = boot_all(yh, sh, blk, [("xgboost", "control_booster"),
                                 ("logistic", "control_logistic")])
    lines += [f"## Step 4 — h={h}: yearly walk-forward 2016-2023 (pooled OOS)", "",
              "| year | n_eval | logistic | xgboost | control_logistic | control_booster |",
              "|---|---|---|---|---|---|"]
    for year, n, aucs in per_year:
        lines.append(f"| {year} | {n} | {aucs['logistic']:.4f} | {aucs['xgboost']:.4f} "
                     f"| {aucs['control_logistic']:.4f} | {aucs['control_booster']:.4f} |")
    lines += ["", f"- pooled non-overlapping samples: {int(mask.sum())}", "",
              "| model | pooled AUC | 95% CI | 99% CI |", "|---|---|---|---|"]
    for k in ["logistic", "xgboost", "control_logistic", "control_booster"]:
        m, ci95, ci99 = res[k]
        lines.append(f"| {k} | {m:.4f} | [{ci95[0]:.4f}, {ci95[1]:.4f}] "
                     f"| [{ci99[0]:.4f}, {ci99[1]:.4f}] |")
    yrs = {k: sum(1 for _, _, a in per_year if a[k] > 0.5) for k in
           ["logistic", "xgboost", "control_logistic", "control_booster"]}
    lines.append("")
    for k, v in yrs.items():
        lines.append(f"- {k}: years with AUC > 0.5: {v}/8")
    for p in ["xgboost-control_booster", "logistic-control_logistic"]:
        m, ci99 = res[p]
        lines.append(f"- {p}: mean diff {m:+.4f}, 99% CI [{ci99[0]:+.4f}, {ci99[1]:+.4f}]")
    lines.append("")
    print(f"  h={h} step4 pooled: " + " ".join(
        f"{k}={res[k][0]:.4f}" for k in ["logistic", "xgboost", "control_logistic", "control_booster"]))


def step5(df, lines):
    lines += ["## Step 5 — Tradable check (pre-specified rule, validation only)", "",
              "- threshold = 80th percentile of |p-0.5| on TRAIN predictions.",
              "- enter at OPEN of t+1, exit at CLOSE of t+h, real bid/ask;",
              "  long: buy ask, sell bid; short: sell bid, buy ask.",
              "- no new signal while a position is open (every h-th bar).", ""]
    for h in HORIZONS:
        tr, va = split_train_val(df, h)
        tr_k, va_k = keep_rows(tr, h), keep_rows(va, h)
        mask = nonoverlap(va_k["timestamp"], h).to_numpy()
        lines += [f"### h={h} ({h * 15 // 60}h)", ""]
        for name, mk in [("xgboost", gb), ("logistic", lr)]:
            m = fit(mk(), tr_k[FEATS], tr_k[f"lab{h}"].astype(int))
            p_tr = m.predict_proba(tr_k[FEATS])[:, 1]
            thr = np.quantile(np.abs(p_tr - 0.5), 0.8)
            p = m.predict_proba(va_k[FEATS])[:, 1]
            sel = mask & (np.abs(p - 0.5) >= thr)
            sig = va_k[sel].copy()
            sig["p"] = p[sel]
            side = np.sign(sig["p"] - 0.5)
            gross = np.where(side > 0,
                             (sig[f"bid_close_{h}"] - sig["ask_open_next"]) * 1e4,
                             (sig["bid_open_next"] - sig[f"ask_close_{h}"]) * 1e4)
            ok = sig[[f"bid_close_{h}", "ask_open_next", "bid_open_next",
                      f"ask_close_{h}"]].notna().all(axis=1).to_numpy()
            sig = sig[ok].reset_index(drop=True)
            gross = gross[ok]
            side = side[ok]
            hit = float(((side > 0) == (sig[f"lab{h}"].astype(int) == 1).to_numpy()).mean())
            base = gross - 0.2
            rng = np.random.default_rng(SEED + h)
            n_blk = int(np.ceil(len(base) / 25))
            blocks = [np.arange(i * 25, min((i + 1) * 25, len(base))) for i in range(n_blk)]
            draws = [np.concatenate([blocks[j] for j in rng.integers(0, n_blk, size=n_blk)])
                     for _ in range(BOOT_N)]
            boot = np.array([base[d].mean() for d in draws])
            lo, hi = np.percentile(boot, [2.5, 97.5])
            lines += [f"**{name}** — trades {len(sig)} (thr {thr:.4f}); hit {hit:.3f}",
                      f"- mean net pips (0.1/side): {base.mean():+.3f}  "
                      f"95% CI [{lo:+.3f}, {hi:+.3f}]",
                      f"- mean gross pips: {gross.mean():+.3f}; mean spread at entry: "
                      f"{sig['spread_entry_next'].mean():.2f} pips",
                      f"- sweep mean net: 0: {gross.mean():+.3f} | 0.3/side: "
                      f"{(gross - 0.6).mean():+.3f} | 0.5/side: {(gross - 1.0).mean():+.3f}"]
            print(f"  h={h} {name}: trades={len(sig)} thr={thr:.4f} hit={hit:.3f} "
                  f"net={base.mean():+.3f} CI=[{lo:+.3f},{hi:+.3f}]")
        lines.append("")


def main():
    t0 = time.time()
    part = sys.argv[1] if len(sys.argv) > 1 else "part3"
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    df = load()
    print(f"joined rows: {len(df)}  booster={BOOSTER}")

    if part == "part3":
        lines = [
            "# EXP-004 — Longer horizons (pre-registered H-i, H-j)",
            "",
            f"- Date: 2026-12-20",
            f"- Commit: {commit}",
            f"- Seed: {SEED}",
            f"- Booster: {BOOSTER}",
            f"- Joined gold+silver rows (2015-2023): {len(df)}",
            "- Hyperparameters identical to EXP-001 (no tuning).",
            "- Multiple-comparison rule: 99% CIs required to claim an edge.",
        ]
        step23(df, lines)
        with open(OUT, "w") as f:
            f.write("\n".join(lines) + "\n")
    elif part in ("part4_16", "part4_96"):
        h = 16 if part == "part4_16" else 96
        lines = []
        step4(df, h, lines)
        with open(OUT, "a") as f:
            f.write("\n".join(lines) + "\n")
    elif part == "part5":
        lines = []
        step5(df, lines)
        with open(OUT, "a") as f:
            f.write("\n".join(lines) + "\n")
    print(f"{part} done, NFIT={NFIT} (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
