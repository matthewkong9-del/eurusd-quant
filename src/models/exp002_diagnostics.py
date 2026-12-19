"""EXP-002 diagnostics (pre-registered H-a..H-d).

Calibration (2024) and test (2025+) labels are NEVER loaded — only their
timestamps, for the split and the guards. Fixed EXP-001 hyperparameters;
no tuning. Part A: steps 3-5. Part B: steps 6-7.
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
OUT = "experiments/exp002_diagnostics.md"
SEED = 42
BOOT_N = 1000
CALIB_START = pd.Timestamp("2024-01-01", tz="UTC")

EXCLUDE = {"timestamp", "target_ret_4", "target_z", "target_class", "target_dir"}
LABELS = ["target_ret_4", "target_z", "target_class", "target_dir"]
TIME_FEATS = ["hour", "dow", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
              "sess_asia", "sess_london", "sess_ny", "spread_pips", "spread_ma96"]
TIME_ONLY = [c for c in TIME_FEATS if c not in ("spread_pips", "spread_ma96")]
SPREAD_FEATS = ["spread_pips", "spread_ma96"]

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


def load_train_val():
    """Train + validation gold rows only; calibration/test labels never loaded."""
    gold_ts = pd.read_parquet(GOLD, columns=["timestamp"])
    parts, _ = timestamp_split(gold_ts)
    guard_ts = pd.concat([parts["calibration"]["timestamp"], parts["test"]["timestamp"]])
    del parts

    gold = pd.read_parquet(GOLD)
    ts = gold["timestamp"]
    purge = pd.Timedelta(minutes=75)
    m_tr = ((ts < pd.Timestamp("2022-01-01", tz="UTC"))
            & (ts + purge < pd.Timestamp("2022-01-01", tz="UTC")))
    m_va = ((ts >= pd.Timestamp("2022-01-01", tz="UTC"))
            & (ts + purge < CALIB_START))
    train, val = gold[m_tr].reset_index(drop=True), gold[m_va].reset_index(drop=True)
    used = pd.concat([train["timestamp"], val["timestamp"]])
    assert not used.isin(guard_ts).any(), "calib/test timestamps in used data"
    del gold, guard_ts
    return train, val


def keep_rows(df):
    feats = [c for c in df.columns if c not in EXCLUDE]
    X, y = df[feats], df[LABELS]
    keep = ~(X.isna().any(axis=1) | y.isna().any(axis=1)
             | np.isinf(X).any(axis=1) | np.isinf(y).any(axis=1))
    return df[keep].reset_index(drop=True)


def prep(train, val):
    tr, va = keep_rows(train), keep_rows(val)
    feats = [c for c in train.columns if c not in EXCLUDE]
    return dict(
        tr=tr, va=va, feats=feats,
        Xtr=tr[feats], ytr_dir=tr["target_dir"].astype(int),
        Xva=va[feats], yva_dir=va["target_dir"].astype(int),
        tva=va["timestamp"],
        Xtr_t=tr[TIME_FEATS], Xva_t=va[TIME_FEATS],
        ret4_pips=((np.exp(va["target_ret_4"]) - 1) * 1e4),
        tr_ret4_pips=((np.exp(tr["target_ret_4"]) - 1) * 1e4),
        spread=va["spread_pips"],
    )


def fit_real(P):
    return {
        "logistic": lr().fit(P["Xtr"], P["ytr_dir"]),
        "xgboost": gb().fit(P["Xtr"], P["ytr_dir"]),
        "control_logistic": lr().fit(P["Xtr_t"], P["ytr_dir"]),
        "control_booster": gb().fit(P["Xtr_t"], P["ytr_dir"]),
    }


def score(models, P):
    return {
        "logistic": models["logistic"].predict_proba(P["Xva"])[:, 1],
        "xgboost": models["xgboost"].predict_proba(P["Xva"])[:, 1],
        "control_logistic": models["control_logistic"].predict_proba(P["Xva_t"])[:, 1],
        "control_booster": models["control_booster"].predict_proba(P["Xva_t"])[:, 1],
    }


def step3a(P, lines):
    lines += ["## Step 3a — Placebo: models trained on SHUFFLED labels (5 seeds), "
              "scored on TRUE validation labels", "",
              "| Model | mean AUC | min | max |", "|---|---|---|---|"]
    aucs = {k: [] for k in ["logistic", "xgboost", "control_logistic", "control_booster"]}
    for s in range(5):
        rng = np.random.default_rng(100 + s)
        yp = pd.Series(rng.permutation(P["ytr_dir"].to_numpy()))
        for name, mk, Xa, Xb in [("logistic", lr, P["Xtr"], P["Xva"]),
                                 ("xgboost", gb, P["Xtr"], P["Xva"]),
                                 ("control_logistic", lr, P["Xtr_t"], P["Xva_t"]),
                                 ("control_booster", gb, P["Xtr_t"], P["Xva_t"])]:
            m = mk().fit(Xa, yp)
            aucs[name].append(roc_auc_score(P["yva_dir"], m.predict_proba(Xb)[:, 1]))
        print("  3a seed %d: " % s + " ".join(f"{k}={aucs[k][-1]:.4f}" for k in aucs))
    for k, v in aucs.items():
        lines.append(f"| {k} | {np.mean(v):.4f} | {min(v):.4f} | {max(v):.4f} |")


def step3b(models, P, lines):
    lines += ["", "## Step 3b — Placebo: real models vs validation labels circularly "
              "shifted (5 offsets >= 2000 bars)", "",
              "| Model | mean AUC | min | max |", "|---|---|---|---|"]
    rng = np.random.default_rng(202)
    n = len(P["yva_dir"])
    offs = sorted((2000 + rng.integers(0, max(n - 2000, 1), size=5)).tolist())
    scores = score(models, P)
    aucs = {}
    for k, s in scores.items():
        a = [roc_auc_score(np.roll(P["yva_dir"].to_numpy(), off), s) for off in offs]
        aucs[k] = a
        print(f"  3b {k}: mean={np.mean(a):.4f} min={min(a):.4f} max={max(a):.4f} offsets={offs}")
    for k, v in aucs.items():
        lines.append(f"| {k} | {np.mean(v):.4f} | {min(v):.4f} | {max(v):.4f} |")


def step4(P, models, lines):
    lines += ["", "## Step 4a — target_ret_4 by UTC hour, train vs validation", "",
              "| hour | train up% | val up% | train pips | val pips |", "|---|---|---|---|---|"]
    trh = P["tr"].assign(tr_ret4_pips=P["tr_ret4_pips"]).groupby("hour").agg(up=("target_dir", "mean"), pips=("tr_ret4_pips", "mean"))
    vah = P["va"].assign(ret4_pips=P["ret4_pips"]).groupby("hour").agg(up=("target_dir", "mean"), pips=("ret4_pips", "mean"))
    for h in range(24):
        lines.append(f"| {h} | {trh['up'].get(h, np.nan):.3f} | {vah['up'].get(h, np.nan):.3f} "
                     f"| {trh['pips'].get(h, np.nan):+.3f} | {vah['pips'].get(h, np.nan):+.3f} |")
    cu = np.corrcoef(trh["up"], vah["up"])[0, 1]
    cp = np.corrcoef(trh["pips"], vah["pips"])[0, 1]
    lines += ["", f"- correlation train vs validation, hourly up-fraction: {cu:.3f}; "
              f"hourly mean pips: {cp:.3f}"]
    lines += ["", "## Step 4a — day of week", "",
              "| dow | train up% | val up% | train pips | val pips |", "|---|---|---|---|---|"]
    trd = P["tr"].assign(tr_ret4_pips=P["tr_ret4_pips"]).groupby("dow").agg(up=("target_dir", "mean"), pips=("tr_ret4_pips", "mean"))
    vad = P["va"].assign(ret4_pips=P["ret4_pips"]).groupby("dow").agg(up=("target_dir", "mean"), pips=("ret4_pips", "mean"))
    for d in range(5):
        lines.append(f"| {d} | {trd['up'].get(d, np.nan):.3f} | {vad['up'].get(d, np.nan):.3f} "
                     f"| {trd['pips'].get(d, np.nan):+.3f} | {vad['pips'].get(d, np.nan):+.3f} |")
    lines += ["", f"- correlation train vs validation, dow up-fraction: "
              f"{np.corrcoef(trd['up'], vad['up'])[0, 1]:.3f}; dow mean pips: "
              f"{np.corrcoef(trd['pips'], vad['pips'])[0, 1]:.3f}"]

    scores = score(models, P)
    lines += ["", "## Step 4b — Validation AUC per calendar quarter", "",
              "| quarter | n | logistic | xgboost | control_logistic | control_booster |",
              "|---|---|---|---|---|---|"]
    for q, m in P["va"].groupby(P["tva"].dt.to_period("Q")):
        row = f"| {q} | {len(m)} |"
        idx = m.index
        for k in ["logistic", "xgboost", "control_logistic", "control_booster"]:
            row += f" {roc_auc_score(P['yva_dir'][idx], scores[k][idx]):.4f} |"
        lines.append(row)

    lines += ["", "## Step 4c — Pure hour-of-day lookup (train up-fraction per hour)", "",
              f"- validation AUC: {roc_auc_score(P['yva_dir'], P['va']['hour'].map(P['tr'].groupby('hour')['target_dir'].mean()).fillna(0.5)):.4f}"]

    lines += ["", "## Step 4d — Time-only vs spread-only features (logistic + booster)", "",
              "| subset | model | validation AUC |", "|---|---|---|"]
    for sub, Xa, Xb in [("time-only", P["tr"][TIME_ONLY], P["va"][TIME_ONLY]),
                        ("spread-only", P["tr"][SPREAD_FEATS], P["va"][SPREAD_FEATS])]:
        for name, mk in [("logistic", lr), ("booster", gb)]:
            mm = mk().fit(Xa, P["ytr_dir"])
            lines.append(f"| {sub} | {name} | {roc_auc_score(P['yva_dir'], mm.predict_proba(Xb)[:, 1]):.4f} |")


def step5(P, models, lines):
    lines += ["", "## Step 5 — Paired block bootstrap, non-overlapping (hourly) validation",
              "", f"({BOOT_N} resamples per block length; SAME resampled blocks for both "
              "models in each pair)", ""]
    hourly = (P["tva"].dt.minute == 0).to_numpy()
    y = P["yva_dir"][hourly].to_numpy()
    scores = {k: v[hourly] for k, v in score(models, P).items()}
    pairs = [("xgboost", "control_booster"), ("logistic", "control_logistic")]
    for blk in [25, 100, 250]:
        rng = np.random.default_rng(SEED + blk)
        n_blk = int(np.ceil(len(y) / blk))
        blocks = [np.arange(i * blk, min((i + 1) * blk, len(y))) for i in range(n_blk)]
        draws = [np.concatenate([blocks[j] for j in rng.integers(0, n_blk, size=n_blk)])
                 for _ in range(BOOT_N)]
        lines += [f"### block length {blk}", "", "| pair | mean AUC diff | 95% CI |",
                  "|---|---|---|"]
        single = {}
        for a, b in pairs:
            diffs = np.array([roc_auc_score(y[d], scores[a][d])
                              - roc_auc_score(y[d], scores[b][d]) for d in draws])
            lo, hi = np.percentile(diffs, [2.5, 97.5])
            lines.append(f"| {a} minus {b} | {diffs.mean():+.4f} | [{lo:+.4f}, {hi:+.4f}] |")
            print(f"  5 blk{blk} {a}-{b}: mean={diffs.mean():+.4f} CI=[{lo:+.4f}, {hi:+.4f}]")
            if blk in (100, 250):
                for k in (a, b):
                    au = np.array([roc_auc_score(y[d], scores[k][d]) for d in draws])
                    single[k] = np.percentile(au, [2.5, 97.5])
        if blk in (100, 250):
            lines += ["", "| model | AUC 95% CI |", "|---|---|"]
            for k in ["logistic", "xgboost", "control_logistic", "control_booster"]:
                lo, hi = single[k]
                lines.append(f"| {k} | [{lo:.4f}, {hi:.4f}] |")
        lines.append("")


def step6(lines):
    gold_ts = pd.read_parquet(GOLD, columns=["timestamp"])
    parts, _ = timestamp_split(gold_ts)
    guard_ts = pd.concat([parts["calibration"]["timestamp"], parts["test"]["timestamp"]])
    del parts
    gold = pd.read_parquet(GOLD)
    df = gold[gold["timestamp"] < CALIB_START].reset_index(drop=True)
    assert not df["timestamp"].isin(guard_ts).any(), "calib/test timestamps in walk-forward data"
    del gold, guard_ts
    df = keep_rows(df)
    assert (df["timestamp"] < CALIB_START).all(), "2024+ data in walk-forward"
    feats = [c for c in df.columns if c not in EXCLUDE]
    purge = pd.Timedelta(minutes=75)

    lines += ["", "## Step 6 — Yearly walk-forward, evaluation years 2016-2023",
              "(expanding training from 2015; same 75-min purge rule; fixed EXP-001 "
              "hyperparameters; 2024 excluded to preserve calibration)", "",
              "| year | n_eval | logistic | xgboost | control_logistic | control_booster |",
              "|---|---|---|---|---|---|"]
    yr_auc = {k: [] for k in ["logistic", "xgboost", "control_logistic", "control_booster"]}
    beat = {"logistic": 0, "xgboost": 0}
    for year in range(2016, 2024):
        ystart = pd.Timestamp(f"{year}-01-01", tz="UTC")
        yend = pd.Timestamp(f"{year}-12-31 23:45", tz="UTC")
        tr = df[(df["timestamp"] < ystart) & (df["timestamp"] + purge < ystart)].reset_index(drop=True)
        va = df[(df["timestamp"] >= ystart) & (df["timestamp"] <= yend)].reset_index(drop=True)
        assert (va["timestamp"] < CALIB_START).all()
        Xa, ya = tr[feats], tr["target_dir"].astype(int)
        Xb, yb = va[feats], va["target_dir"].astype(int)
        ms = {"logistic": lr().fit(Xa, ya), "xgboost": gb().fit(Xa, ya),
              "control_logistic": lr().fit(Xa[TIME_FEATS], ya),
              "control_booster": gb().fit(Xa[TIME_FEATS], ya)}
        aucs = {"logistic": roc_auc_score(yb, ms["logistic"].predict_proba(Xb)[:, 1]),
                "xgboost": roc_auc_score(yb, ms["xgboost"].predict_proba(Xb)[:, 1]),
                "control_logistic": roc_auc_score(yb, ms["control_logistic"].predict_proba(Xb[TIME_FEATS])[:, 1]),
                "control_booster": roc_auc_score(yb, ms["control_booster"].predict_proba(Xb[TIME_FEATS])[:, 1])}
        lines.append(f"| {year} | {len(va)} | {aucs['logistic']:.4f} | {aucs['xgboost']:.4f} "
                     f"| {aucs['control_logistic']:.4f} | {aucs['control_booster']:.4f} |")
        for k in yr_auc:
            yr_auc[k].append(aucs[k])
        beat["logistic"] += aucs["logistic"] > aucs["control_logistic"]
        beat["xgboost"] += aucs["xgboost"] > aucs["control_booster"]
        print("  6 %d: " % year + " ".join(f"{k}={aucs[k]:.4f}" for k in aucs))
    lines.append("")
    for k in ["logistic", "xgboost", "control_logistic", "control_booster"]:
        lines.append(f"- {k}: years with AUC > 0.5: {sum(a > 0.5 for a in yr_auc[k])}/8")
    lines.append(f"- logistic beats control_logistic in {beat['logistic']}/8 years; "
                 f"xgboost beats control_booster in {beat['xgboost']}/8 years")


def step7(P, models, lines):
    lines += ["", "## Step 7 — Cost sanity check (NOT a backtest)", "",
              "- target_ret_4 is close-to-close and therefore optimistic compared "
              "with next-bar-open execution.",
              "- mean cost = signal-bar spread_pips + 0.2 pips (0.1 slippage per side).", "",
              "| top-% by confidence | trades | hit rate | mean aligned ret4 (pips) | mean cost (pips) |",
              "|---|---|---|---|---|"]
    hourly = (P["tva"].dt.minute == 0).to_numpy()
    s = score(models, P)["xgboost"][hourly]
    y = P["yva_dir"][hourly].to_numpy()
    ret = P["ret4_pips"][hourly].to_numpy()
    spd = P["spread"][hourly].to_numpy()
    conf = np.abs(s - 0.5)
    for q in [0.9, 0.8, 0.5]:
        m = conf >= np.quantile(conf, q)
        pred_up = s[m] > 0.5
        hit = float((y[m] == pred_up).mean())
        aligned = float(np.where(pred_up, ret[m], -ret[m]).mean())
        cost = float(spd[m].mean()) + 0.2
        lines.append(f"| {int(round((1 - q) * 100))}% | {int(m.sum())} | {hit:.3f} "
                     f"| {aligned:+.3f} | {cost:.3f} |")


def main():
    t0 = time.time()
    part = sys.argv[1] if len(sys.argv) > 1 else "A"
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    train, val = load_train_val()
    P = prep(train, val)
    print(f"rows kept: train={len(P['tr'])}, validation={len(P['va'])}  booster={BOOSTER}")

    if part == "A":
        lines = [
            "# EXP-002 — Diagnostics for the FLAGGED EXP-001 AUC (pre-registered H-a..H-d)",
            "",
            f"- Date: 2026-12-20",
            f"- Commit: {commit}",
            f"- Seed: {SEED}",
            f"- Booster: {BOOSTER}",
            f"- Rows kept: train {len(P['tr'])}, validation {len(P['va'])}",
            "- Hyperparameters: identical to EXP-001 (no tuning).",
        ]
        step3a(P, lines)
        models = fit_real(P)
        step3b(models, P, lines)
        step4(P, models, lines)
        step5(P, models, lines)
        with open(OUT, "w") as f:
            f.write("\n".join(lines) + "\n")
    else:
        models = fit_real(P)
        lines = []
        step6(lines)
        step7(P, models, lines)
        with open(OUT, "a") as f:
            f.write("\n".join(lines) + "\n")
    print(f"Saved -> {OUT}  (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
