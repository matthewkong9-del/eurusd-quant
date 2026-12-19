"""EXP-001 baselines: unconditional priors, logistic, XGBoost (fallback HGB).

Uses TRAIN and VALIDATION only (DECISIONS.md Section 3). Calibration and test
data is never used by the models; an assert guards this. Rows with NaN/inf in
any feature or label are DROPPED, never filled. Fixed seed. Writes
experiments/exp001_baselines.md.
"""
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (balanced_accuracy_score, brier_score_loss,
                             log_loss, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, "src")
from datasets.split import timestamp_split

GOLD = "data/features/eurusd_m15_gold.parquet"
OUT = "experiments/exp001_baselines.md"
SEED = 42
BOOT_N = 1000
BOOT_BLOCK = 25

EXCLUDE = {"timestamp", "target_ret_4", "target_z", "target_class", "target_dir"}
LABELS = ["target_ret_4", "target_z", "target_class", "target_dir"]
TIME_FEATS = ["hour", "dow", "hour_sin", "hour_cos", "dow_sin", "dow_cos",
              "sess_asia", "sess_london", "sess_ny", "spread_pips", "spread_ma96"]

try:
    import xgboost as xgb
    BOOSTER = "xgboost"
except (ImportError, OSError) as e:
    print(f"XGBoost unavailable ({type(e).__name__}: {e}) -> "
          "falling back to HistGradientBoostingClassifier")
    xgb = None
    BOOSTER = "histgradientboosting (fallback)"


def make_booster(objective, num_class=None):
    """XGBoost if importable, else HistGradientBoostingClassifier."""
    if xgb is not None:
        kwargs = dict(n_estimators=300, max_depth=5, learning_rate=0.05,
                      subsample=0.8, colsample_bytree=0.8, n_jobs=2,
                      tree_method="hist", random_state=SEED, verbosity=0)
        if num_class is None:
            return xgb.XGBClassifier(objective="binary:logistic",
                                     eval_metric="logloss", **kwargs)
        return xgb.XGBClassifier(objective="multi:softprob", num_class=num_class,
                                 eval_metric="mlogloss", **kwargs)
    kwargs = dict(max_iter=300, max_depth=5, learning_rate=0.05,
                  max_features=0.8, random_state=SEED)
    return HistGradientBoostingClassifier(**kwargs)


def drop_bad(df, name):
    """Drop rows with NaN/inf in any feature or label; report reasons."""
    feats = [c for c in df.columns if c not in EXCLUDE]
    X, y = df[feats], df[LABELS]
    n_nan_feat = int(X.isna().any(axis=1).sum())
    n_nan_lab = int(y.isna().any(axis=1).sum())
    n_inf = int((np.isinf(X).any(axis=1) | np.isinf(y).any(axis=1)).sum())
    keep = ~(X.isna().any(axis=1) | y.isna().any(axis=1)
             | np.isinf(X).any(axis=1) | np.isinf(y).any(axis=1))
    print(f"[{name}] rows={len(df)}  dropped: nan_features={n_nan_feat} "
          f"nan_labels={n_nan_lab} inf={n_inf}  kept={int(keep.sum())}")
    inf_cols = [c for c in X.columns if np.isinf(X[c]).any()]
    inf_labs = [c for c in LABELS if np.isinf(y[c]).any()]
    if inf_cols:
        print(f"[{name}] inf in feature columns: {inf_cols}")
    if inf_labs:
        print(f"[{name}] inf in label columns: {inf_labs}")
    return (X[keep].reset_index(drop=True),
            y[keep].reset_index(drop=True),
            df.loc[keep, "timestamp"].reset_index(drop=True),
            (n_nan_feat, n_nan_lab, n_inf))


def dir_metrics(y_true, scores):
    s = np.asarray(scores)
    pred = (s > 0.5).astype(int)
    return {
        "auc": roc_auc_score(y_true, s),
        "bacc": balanced_accuracy_score(y_true, pred),
        "logloss": log_loss(y_true, np.column_stack([1 - s, s])),
        "brier": brier_score_loss(y_true, s),
    }


def five_metrics(y_true, proba):
    return {
        "logloss": log_loss(y_true, proba, labels=[0, 1, 2, 3, 4]),
        "bacc": balanced_accuracy_score(y_true, np.argmax(proba, axis=1)),
    }


def block_boot_auc(y_true, scores, n=BOOT_N, block=BOOT_BLOCK, seed=SEED):
    """Moving-block bootstrap 95% CI for AUC on the given (non-overlapping) rows."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y_true)
    s = np.asarray(scores)
    n_blk = int(np.ceil(len(y) / block))
    blocks = [np.arange(i * block, min((i + 1) * block, len(y))) for i in range(n_blk)]
    out = np.empty(n)
    for i in range(n):
        idx = np.concatenate([blocks[j] for j in rng.integers(0, n_blk, size=n_blk)])
        out[i] = roc_auc_score(y[idx], s[idx]) if len(np.unique(y[idx])) > 1 else np.nan
    return np.nanpercentile(out, [2.5, 97.5])


def main():
    t0 = time.time()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()

    # Only TIMESTAMPS are read for the split; calibration/test labels are
    # never loaded.
    gold_ts = pd.read_parquet(GOLD, columns=["timestamp"])
    parts, purge_counts = timestamp_split(gold_ts)
    n_calib, n_test = len(parts["calibration"]), len(parts["test"])
    guard_ts = pd.concat([parts["calibration"]["timestamp"], parts["test"]["timestamp"]])
    del parts

    gold = pd.read_parquet(GOLD)
    ts = gold["timestamp"]
    purge = pd.Timedelta(minutes=75)
    m_train = ((ts < pd.Timestamp("2022-01-01", tz="UTC"))
               & (ts + purge < pd.Timestamp("2022-01-01", tz="UTC")))
    m_val = ((ts >= pd.Timestamp("2022-01-01", tz="UTC"))
             & (ts + purge < pd.Timestamp("2024-01-01", tz="UTC")))
    train, val = gold[m_train], gold[m_val]
    # Guard: no calibration/test timestamp may appear in the data we use.
    used_ts = pd.concat([train["timestamp"], val["timestamp"]])
    assert not used_ts.isin(guard_ts).any(), (
        "calibration or test timestamps present in train/validation data")
    del gold, guard_ts

    print("purge counts:", purge_counts)
    Xtr, ytr, _, tr_drops = drop_bad(train, "train")
    Xva, yva, tva, va_drops = drop_bad(val, "validation")

    y_dir_tr = ytr["target_dir"].astype(int)
    y_dir_va = yva["target_dir"].astype(int)
    y5_tr = ytr["target_class"].astype(int)
    y5_va = yva["target_class"].astype(int)

    # ---- unconditional priors (fit on TRAIN only) ----
    p_dir = float(y_dir_tr.mean())
    dir_prior = np.full(len(y_dir_va), p_dir)
    prior5 = np.bincount(y5_tr, minlength=5) / len(y5_tr)
    prior5_proba = np.tile(prior5, (len(y5_va), 1))
    m_prior_dir = {"auc": 0.5,
                   "bacc": balanced_accuracy_score(y_dir_va, (dir_prior > 0.5).astype(int)),
                   "logloss": log_loss(y_dir_va, np.column_stack([1 - dir_prior, dir_prior])),
                   "brier": brier_score_loss(y_dir_va, dir_prior)}
    m_prior5 = {"logloss": log_loss(y5_va, prior5_proba, labels=[0, 1, 2, 3, 4]),
                "bacc": balanced_accuracy_score(y5_va, np.full(len(y5_va), int(np.argmax(prior5))))}

    # ---- full-feature models ----
    lr_dir = Pipeline([("scaler", StandardScaler()),
                       ("lr", LogisticRegression(max_iter=2000, alpha=10.0, random_state=SEED))])
    lr_dir.fit(Xtr, y_dir_tr)
    lr_dir_scores = lr_dir.predict_proba(Xva)[:, 1]

    lr5 = Pipeline([("scaler", StandardScaler()),
                    ("lr", LogisticRegression(max_iter=2000, alpha=10.0,
                                              random_state=SEED))])
    lr5.fit(Xtr, y5_tr)
    lr5_proba = lr5.predict_proba(Xva)

    gb_dir = make_booster("binary:logistic")
    gb_dir.fit(Xtr, y_dir_tr)
    gb_dir_scores = gb_dir.predict_proba(Xva)[:, 1]

    gb5 = make_booster("multi:softprob", num_class=5)
    gb5.fit(Xtr, y5_tr)
    gb5_proba = gb5.predict_proba(Xva)
    print(f"booster: {BOOSTER}")

    # ---- time-only control (hour/dow/session/spread) ----
    Xtr_t, Xva_t = Xtr[TIME_FEATS], Xva[TIME_FEATS]
    ctl_dir = Pipeline([("scaler", StandardScaler()),
                        ("lr", LogisticRegression(max_iter=2000, alpha=10.0, random_state=SEED))])
    ctl_dir.fit(Xtr_t, y_dir_tr)
    ctl_dir_scores = ctl_dir.predict_proba(Xva_t)[:, 1]

    ctl5 = Pipeline([("scaler", StandardScaler()),
                     ("lr", LogisticRegression(max_iter=2000, alpha=10.0,
                                               random_state=SEED))])
    ctl5.fit(Xtr_t, y5_tr)
    ctl5_proba = ctl5.predict_proba(Xva_t)

    ctl_gb = make_booster("binary:logistic")
    ctl_gb.fit(Xtr_t, y_dir_tr)
    ctl_gb_scores = ctl_gb.predict_proba(Xva_t)[:, 1]

    # ---- non-overlapping (hourly) subset + block-bootstrap AUC CI ----
    hourly = tva.dt.minute == 0
    print(f"non-overlapping (hourly) validation rows: {int(hourly.sum())}")
    h_dir = y_dir_va[hourly]
    boot_rows = [
        ("logistic", lr_dir_scores[hourly]),
        (BOOSTER, gb_dir_scores[hourly]),
        ("control_logistic", ctl_dir_scores[hourly]),
        ("control_booster", ctl_gb_scores[hourly]),
    ]
    boot_results = {}
    for name, s in boot_rows:
        auc = roc_auc_score(h_dir, s)
        lo, hi = block_boot_auc(h_dir, s)
        boot_results[name] = (auc, lo, hi)
        print(f"hourly AUC {name}: {auc:.4f}  95% CI [{lo:.4f}, {hi:.4f}]")

    rows = {
        "priors": m_prior_dir,
        "logistic": dir_metrics(y_dir_va, lr_dir_scores),
        BOOSTER: dir_metrics(y_dir_va, gb_dir_scores),
        "control_logistic": dir_metrics(y_dir_va, ctl_dir_scores),
        "control_booster": dir_metrics(y_dir_va, ctl_gb_scores),
    }
    five = {
        "priors": m_prior5,
        "logistic": five_metrics(y5_va, lr5_proba),
        BOOSTER: five_metrics(y5_va, gb5_proba),
        "control_logistic": five_metrics(y5_va, ctl5_proba),
    }

    lines = [
        "# EXP-001 — Baseline models on validation (pre-registered)",
        "",
        f"- Date: 2026-12-20",
        f"- Commit: {commit}",
        f"- Seed: {SEED}",
        f"- Booster: {BOOSTER}",
        "- Split: DECISIONS.md Section 3 (timestamp-based, 75-min purge)",
        "- Hypothesis (pre-registered, UNCHANGED): validation AUC of about",
        "  0.50-0.51 (chance level), and no net-of-cost edge.",
        "",
        "## Row counts per period (after purge)",
        "",
        "| Period | Rows | Purged at next boundary |",
        "|---|---|---|",
        f"| train | {len(train)} | {purge_counts.get('train->validation', 0)} |",
        f"| validation | {len(val)} | {purge_counts.get('validation->calibration', 0)} |",
        f"| calibration | {n_calib} | {purge_counts.get('calibration->test', 0)} |",
        f"| test | {n_test} | — |",
        "",
        "## Rows dropped (NaN/inf policy: drop, never fill)",
        "",
        "| Period | Rows | NaN features | NaN labels | inf | Kept |",
        "|---|---|---|---|---|---|",
        f"| train | {len(train)} | {tr_drops[0]} | {tr_drops[1]} | {tr_drops[2]} | {len(Xtr)} |",
        f"| validation | {len(val)} | {va_drops[0]} | {va_drops[1]} | {va_drops[2]} | {len(Xva)} |",
        "",
        "## Direction (target_dir) — validation",
        "",
        "| Model | ROC-AUC | Balanced acc | Log loss | Brier |",
        "|---|---|---|---|---|",
    ]
    for name, m in rows.items():
        lines.append(f"| {name} | {m['auc']:.4f} | {m['bacc']:.4f} | {m['logloss']:.4f} | {m['brier']:.4f} |")
    lines += [
        "",
        "## Five-class (target_class) — validation",
        "",
        "| Model | Log loss | Balanced acc |",
        "|---|---|---|",
    ]
    for name, m in five.items():
        lines.append(f"| {name} | {m['logloss']:.4f} | {m['bacc']:.4f} |")
    lines += [
        "",
        "## Non-overlapping (hourly) direction AUC — block bootstrap "
        f"({BOOT_N} resamples, block length {BOOT_BLOCK})",
        "",
        "| Model | AUC | 95% CI |",
        "|---|---|---|",
    ]
    for name, (auc, lo, hi) in boot_results.items():
        lines.append(f"| {name} | {auc:.4f} | [{lo:.4f}, {hi:.4f}] |")
    lines += [
        "",
        "## Notes",
        "- priors: unconditional class frequencies fitted on TRAIN only.",
        "- control models use only time + spread features (hour/dow/session/spread).",
        "- calibration and test periods were never used by the models "
        "(assert-guarded).",
    ]

    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved -> {OUT}  (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
