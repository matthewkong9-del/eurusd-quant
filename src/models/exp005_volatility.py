"""EXP-005 volatility forecasting (pre-registered H-k, H-l, H-m).

Target y = ln(RV4) from src/labels/vol_target.py. Calibration (2024) and test
(2025+) rows are never loaded (pyarrow filters). Fixed hyperparameters; no
tuning. Parts: part23 = steps 2+3, part4 = walk-forward, part5 = usefulness.
"""
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from datasets.split import timestamp_split
from labels.vol_target import vol_target

GOLD = "data/features/eurusd_m15_gold.parquet"
SILVER = "data/clean/eurusd_m15.parquet"
OUT = "experiments/exp005_volatility.md"
SEED = 42
BOOT_N = 1000
BLK = 25
CALIB_START = pd.Timestamp("2024-01-01", tz="UTC")
TRAIN_END = pd.Timestamp("2022-01-01", tz="UTC")
EPOCH = pd.Timestamp("2015-01-01", tz="UTC")

EXCLUDE = {"timestamp", "target_ret_4", "target_z", "target_class", "target_dir"}
NFIT = 0
_DRAWS = {}
FEATS = None

try:
    import xgboost as xgb
    BOOSTER = "xgboost"
except (ImportError, OSError):
    xgb = None
    BOOSTER = "histgradientboosting (fallback)"


def fit(m, X, y):
    global NFIT
    NFIT += 1
    return m.fit(X, y)


def m1():
    return Pipeline([("scaler", StandardScaler()), ("ridge", Ridge(alpha=1.0))])


def m2():
    if xgb is not None:
        return xgb.XGBRegressor(n_estimators=300, max_depth=5, learning_rate=0.05,
                                subsample=0.8, colsample_bytree=0.8,
                                objective="reg:squarederror", n_jobs=2,
                                tree_method="hist", random_state=SEED, verbosity=0)
    return HistGradientBoostingRegressor(max_iter=300, max_depth=5,
                                         learning_rate=0.05, max_features=0.8,
                                         random_state=SEED)


def qlike_loss(rv, fcast):
    r = fcast / rv
    return float(np.mean(r - np.log(r) - 1.0))


def rmse_lnrv(y, yhat):
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def r2_vs(y, yhat, yhat_base):
    ss = float(((np.asarray(y) - np.asarray(yhat)) ** 2).sum())
    sb = float(((np.asarray(y) - np.asarray(yhat_base)) ** 2).sum())
    return 1 - ss / sb


def load():
    global FEATS
    gold_ts = pd.read_parquet(GOLD, columns=["timestamp"])
    parts, _ = timestamp_split(gold_ts)
    guard_ts = pd.concat([parts["calibration"]["timestamp"], parts["test"]["timestamp"]])
    del parts, gold_ts

    gold = pd.read_parquet(GOLD, filters=[("timestamp", "<", CALIB_START)])
    FEATS = [c for c in gold.columns if c not in EXCLUDE]
    sil = pd.read_parquet(SILVER, columns=["timestamp", "bid_close"],
                          filters=[("timestamp", "<", CALIB_START)])
    s = sil.sort_values("timestamp").reset_index(drop=True)
    r1 = np.log(s["bid_close"]).diff()
    s["ewma_var"] = (r1 ** 2).ewm(alpha=0.06, adjust=False).mean()  # lambda 0.94
    s["y"] = vol_target(s)

    df = gold.merge(s.drop(columns=["bid_close"]), on="timestamp", how="inner").reset_index(drop=True)
    used = df["timestamp"]
    assert not used.isin(guard_ts).any(), "calib/test timestamps in used data"
    assert (used < CALIB_START).all()
    del gold, sil, s, guard_ts
    return df


def keep_rows(d):
    X = d[FEATS]
    y = d["y"]
    keep = ~(X.isna().any(axis=1) | y.isna() | np.isinf(X).any(axis=1) | np.isinf(y))
    return d[keep].reset_index(drop=True)


def split_train_val(df):
    ts = df["timestamp"]
    purge = pd.Timedelta(minutes=75)
    tr = df[(ts < TRAIN_END) & (ts + purge < TRAIN_END)].reset_index(drop=True)
    va = df[(ts >= TRAIN_END) & (ts + purge < CALIB_START)].reset_index(drop=True)
    return tr, va


def seasonal_table(tr):
    tab = tr.groupby(["hour", "dow"])["y"].mean()
    fallback = float(tr["y"].mean())
    return tab, fallback


def seasonal_pred(df, tab, fallback):
    keys = pd.MultiIndex.from_frame(df[["hour", "dow"]])
    out = pd.Series(tab.reindex(keys).to_numpy(), index=df.index)
    return out.fillna(fallback)


def har_feats(d, tab, fallback):
    sea = seasonal_pred(d, tab, fallback).to_numpy()
    return np.column_stack([2 * np.log(d["rv_16"].to_numpy()),
                            2 * np.log(d["rv_32"].to_numpy()),
                            2 * np.log(d["rv_96"].to_numpy()),
                            sea])


def baselines(tr, va):
    """B0..B2 predictions on va; returns dict of arrays."""
    out = {"B0": np.full(len(va), tr["y"].mean())}
    tab, fallback = seasonal_table(tr)
    out["B1"] = seasonal_pred(va, tab, fallback).to_numpy()
    out["B2"] = np.log(4 * va["ewma_var"].to_numpy())
    return out, tab, fallback


def get_draws(n):
    global _DRAWS
    if n not in _DRAWS:
        rng = np.random.default_rng(SEED + BLK)
        n_blk = int(np.ceil(n / BLK))
        blocks = [np.arange(i * BLK, min((i + 1) * BLK, n)) for i in range(n_blk)]
        _DRAWS[n] = [np.concatenate([blocks[j] for j in rng.integers(0, n_blk, size=n_blk)])
                     for _ in range(BOOT_N)]
    return _DRAWS[n]


def boot_metrics(y, yhats, pairs):
    y = np.asarray(y)
    rv = np.exp(y)
    f = {k: np.exp(np.asarray(v)) for k, v in yhats.items()}
    draws = get_draws(len(y))
    out = {}
    for k, v in yhats.items():
        vv = np.asarray(v)
        rm_d = np.array([np.sqrt(np.mean((y[d] - vv[d]) ** 2)) for d in draws])
        ql_d = np.array([np.mean(f[k][d] / rv[d] - np.log(f[k][d] / rv[d]) - 1) for d in draws])
        out[k] = (rmse_lnrv(y, vv), qlike_loss(rv, f[k]),
                  np.percentile(rm_d, [2.5, 97.5]), np.percentile(ql_d, [2.5, 97.5]))
    for a, b in pairs:
        qa = np.array([np.mean(f[a][d] / rv[d] - np.log(f[a][d] / rv[d]) - 1) for d in draws])
        qb = np.array([np.mean(f[b][d] / rv[d] - np.log(f[b][d] / rv[d]) - 1) for d in draws])
        diff = qa - qb
        out[f"{a}-{b}"] = (diff.mean(), np.percentile(diff, [2.5, 97.5]))
    return out


def part23(df, lines):
    tr, va = split_train_val(df)
    tr_k, va_k = keep_rows(tr), keep_rows(va)
    print(f"rows kept: train={len(tr_k)} val={len(va_k)}")
    base, tab, fallback = baselines(tr_k, va_k)

    # B3: HAR-style OLS on ln(rv^2) + seasonal
    Xtr3 = har_feats(tr_k, tab, fallback)
    Xva3 = har_feats(va_k, tab, fallback)
    b3 = fit(LinearRegression(), Xtr3, tr_k["y"])
    preds = dict(base)
    preds["B3"] = b3.predict(Xva3)

    # M1 ridge, M2 xgboost on all features
    m1f = fit(m1(), tr_k[FEATS], tr_k["y"])
    preds["M1"] = m1f.predict(va_k[FEATS])
    m2f = fit(m2(), tr_k[FEATS], tr_k["y"])
    preds["M2"] = m2f.predict(va_k[FEATS])

    # non-overlapping (every 4th bar)
    mask = (((va_k["timestamp"] - EPOCH) % pd.Timedelta(minutes=60)) == pd.Timedelta(0)).to_numpy()
    y_no = va_k["y"].to_numpy()[mask]
    p_no = {k: np.asarray(v)[mask] for k, v in preds.items()}
    res = boot_metrics(y_no, p_no, [("B3", "B1"), ("M1", "B3"), ("M2", "B3")])

    lines += ["## Step 3 — Validation metrics (non-overlapping, every 4th bar)",
              "", f"bootstrap: {BOOT_N} resamples, block {BLK}; rows kept train "
              f"{len(tr_k)} / validation {len(va_k)}; non-overlapping n = {int(mask.sum())}", "",
              "| model | RMSE (ln RV) | RMSE 95% CI | QLIKE | QLIKE 95% CI | R2 vs B1 |",
              "|---|---|---|---|---|---|"]
    order = ["B0", "B1", "B2", "B3", "M1", "M2"]
    for k in order:
        rm, ql, cirm, ciql = res[k]
        r2 = r2_vs(va_k["y"], preds[k], preds["B1"])
        lines.append(f"| {k} | {rm:.4f} | [{cirm[0]:.4f}, {cirm[1]:.4f}] | {ql:.4f} "
                     f"| [{ciql[0]:.4f}, {ciql[1]:.4f}] | {r2:+.4f} |")
    lines += ["", "| paired QLIKE diff | mean | 95% CI |", "|---|---|---|"]
    for p in ["B3-B1", "M1-B3", "M2-B3"]:
        m, ci = res[p]
        lines.append(f"| {p} | {m:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    lines.append("")
    for k in order:
        print(f"  {k}: RMSE={res[k][0]:.4f} QLIKE={res[k][1]:.4f}")
    for p in ["B3-B1", "M1-B3", "M2-B3"]:
        print(f"  {p}: {res[p][0]:+.4f} CI=[{res[p][1][0]:+.4f},{res[p][1][1]:+.4f}]")
    return preds, va_k, m2f


def part4(df, lines):
    purge = pd.Timedelta(minutes=75)
    lines += ["## Step 4 — Yearly walk-forward 2016-2023 (QLIKE per year)", "",
              "| year | n_eval | B0 | B1 | B2 | B3 | M1 | M2 |",
              "|---|---|---|---|---|---|---|---|"]
    wf = {k: [] for k in ["B0", "B1", "B2", "B3", "M1", "M2"]}
    beat = {"M1": 0, "M2": 0}
    for year in range(2016, 2024):
        ystart = pd.Timestamp(f"{year}-01-01", tz="UTC")
        yend = pd.Timestamp(f"{year}-12-31 23:45", tz="UTC")
        tr = df[(df["timestamp"] < ystart) & (df["timestamp"] + purge < ystart)].reset_index(drop=True)
        va = df[(df["timestamp"] >= ystart) & (df["timestamp"] <= yend)].reset_index(drop=True)
        tr, va = keep_rows(tr), keep_rows(va)
        base, tab, fallback = baselines(tr, va)
        Xtr3, Xva3 = har_feats(tr, tab, fallback), har_feats(va, tab, fallback)
        b3 = fit(LinearRegression(), Xtr3, tr["y"])
        m1f = fit(m1(), tr[FEATS], tr["y"])
        m2f = fit(m2(), tr[FEATS], tr["y"])
        preds = dict(base)
        preds["B3"] = b3.predict(Xva3)
        preds["M1"] = m1f.predict(va[FEATS])
        preds["M2"] = m2f.predict(va[FEATS])
        rv = np.exp(va["y"].to_numpy())
        qls = {}
        for k, p in preds.items():
            f = np.exp(np.asarray(p))
            qls[k] = qlike_loss(rv, f)
            wf[k].append(qls[k])
        beat["M1"] += qls["M1"] < qls["B3"]
        beat["M2"] += qls["M2"] < qls["B3"]
        lines.append(f"| {year} | {len(va)} | {qls['B0']:.4f} | {qls['B1']:.4f} | {qls['B2']:.4f} "
                     f"| {qls['B3']:.4f} | {qls['M1']:.4f} | {qls['M2']:.4f} |")
        print(f"  {year}: " + " ".join(f"{k}={qls[k]:.4f}" for k in wf))
    lines += ["", f"- M1 beats B3 in {beat['M1']}/8 years; M2 beats B3 in {beat['M2']}/8 years"]
    lines += [f"- mean QLIKE: " + " ".join(f"{k}={np.mean(v):.4f}" for k, v in wf.items())]


def part5(df, lines):
    tr, va = split_train_val(df)
    tr_k, va_k = keep_rows(tr), keep_rows(va)
    base, tab, fallback = baselines(tr_k, va_k)
    b3 = fit(LinearRegression(), har_feats(tr_k, tab, fallback), tr_k["y"])
    m1f = fit(m1(), tr_k[FEATS], tr_k["y"])
    m2f = fit(m2(), tr_k[FEATS], tr_k["y"])
    cands = {"B3": b3.predict(har_feats(va_k, tab, fallback)),
             "M1": m1f.predict(va_k[FEATS]), "M2": m2f.predict(va_k[FEATS])}
    rv = np.exp(va_k["y"].to_numpy())
    qls = {k: qlike_loss(rv, np.exp(np.asarray(p))) for k, p in cands.items()}
    best = min(qls, key=qls.get)
    print(f"best model by validation QLIKE: {best} ({qls[best]:.4f})")

    vpred = np.exp(cands[best])
    va = va_k.copy()
    va["vpred"] = vpred
    va["q5"] = pd.qcut(va["vpred"], 5, labels=False)
    va["absret_pips"] = (np.exp(va["target_ret_4"]) - 1).abs() * 1e4
    va["cost"] = va["spread_pips"] + 0.2
    va["ret_gt_cost"] = (va["absret_pips"] > va["cost"]).astype(float)

    lines += [f"## Step 5 — Usefulness check (descriptive, NOT a trading result)",
              f"", f"- best model by validation QLIKE: {best}", "",
              "| predicted-vol quintile | mean |ret4| pips | mean cost | ratio | share ret>cost |",
              "|---|---|---|---|---|"]
    g = va.groupby("q5").agg(ret=("absret_pips", "mean"), cost=("cost", "mean"),
                             share=("ret_gt_cost", "mean"))
    for q in range(5):
        row = g.loc[q]
        lines.append(f"| {q + 1} | {row['ret']:.3f} | {row['cost']:.3f} "
                     f"| {row['ret'] / row['cost']:.3f} | {row['share']:.3f} |")
    lines += ["", "| hour (UTC) | mean |ret4| pips | mean cost | ratio | share ret>cost |",
              "|---|---|---|---|---|"]
    h = va.groupby("hour").agg(ret=("absret_pips", "mean"), cost=("cost", "mean"),
                               share=("ret_gt_cost", "mean"))
    for hr in range(24):
        row = h.loc[hr]
        lines.append(f"| {hr} | {row['ret']:.3f} | {row['cost']:.3f} "
                     f"| {row['ret'] / row['cost']:.3f} | {row['share']:.3f} |")
    lines += ["", "- This is descriptive only: no trading rule is proposed."]
    print("  quintiles: " + " ".join(f"q{q+1} ret/cost={g.loc[q]['ret'] / g.loc[q]['cost']:.3f}"
                                     for q in range(5)))


def main():
    t0 = time.time()
    part = sys.argv[1] if len(sys.argv) > 1 else "part23"
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    df = load()
    print(f"joined rows: {len(df)}  booster={BOOSTER}")

    if part == "part23":
        lines = [
            "# EXP-005 — Volatility forecasting (pre-registered H-k, H-l, H-m)",
            "",
            f"- Date: 2026-12-20",
            f"- Commit: {commit}",
            f"- Seed: {SEED}",
            f"- Booster: {BOOSTER}",
            f"- Target: y = ln(RV4) from src/labels/vol_target.py (exact-time rule).",
            "- Hyperparameters fixed (M1 ridge alpha=1.0; M2 = EXP-001 settings); no tuning.",
        ]
        part23(df, lines)
        with open(OUT, "w") as f:
            f.write("\n".join(lines) + "\n")
    elif part == "part4":
        lines = []
        part4(df, lines)
        with open(OUT, "a") as f:
            f.write("\n".join(lines) + "\n")
    elif part == "part5":
        lines = []
        part5(df, lines)
        with open(OUT, "a") as f:
            f.write("\n".join(lines) + "\n")
    print(f"{part} done, NFIT={NFIT} (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
