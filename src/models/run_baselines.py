"""Stage 1+2 baselines: unconditional, persistence, logistic, XGBoost."""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss, accuracy_score, balanced_accuracy_score
import xgboost as xgb
import sys
sys.path.insert(0, "src")
from datasets.split import chronological_split

EXCLUDE = {"timestamp", "target_ret_4", "target_z", "target_class", "target_dir"}


def prep(df):
    d = df.dropna(subset=["target_class"]).copy()
    feats = [c for c in d.columns if c not in EXCLUDE]
    X = d[feats].replace([np.inf, -np.inf], np.nan).fillna(0.0)
    y = d["target_class"].astype(int)
    return X, y, feats


def evaluate(name, proba, y_true, ts):
    pred = proba.argmax(axis=1)
    ll = log_loss(y_true, proba, labels=[0, 1, 2, 3, 4])
    acc = accuracy_score(y_true, pred)
    bacc = balanced_accuracy_score(y_true, pred)
    print(f"{name:22s} logloss={ll:.4f} acc={acc:.4f} bal_acc={bacc:.4f}")
    return {"model": name, "logloss": ll, "acc": acc, "bal_acc": bacc, "ts": ts}


def main():
    gold = pd.read_parquet("data/features/eurusd_m15_gold.parquet")
    parts = chronological_split(gold)
    Xtr, ytr, feats = prep(parts["train"])
    Xva, yva, _ = prep(parts["val"])
    Xte, yte, _ = prep(parts["test"])
    print(f"train={len(Xtr)} val={len(Xva)} test={len(Xte)}")
    print(f"Test period: {parts['test'].timestamp.min()} -> {parts['test'].timestamp.max()}")

    results = []
    # Stage 1a: unconditional class frequencies (scorer fitted on TRAIN only)
    prior = np.bincount(ytr, minlength=5) / len(ytr)
    P = np.tile(prior, (len(Xte), 1))
    results.append(evaluate("unconditional", P, yte, parts["test"].timestamp.min()))

    # Stage 2: logistic regression (fit on train, scaler fit on train ONLY)
    scaler = StandardScaler().fit(Xtr)
    lr = LogisticRegression(max_iter=1000, C=0.1, multi_class="multinomial")
    lr.fit(scaler.transform(Xtr), ytr)
    results.append(evaluate("logistic", lr.predict_proba(scaler.transform(Xte)), yte,
                            parts["test"].timestamp.min()))

    # Stage 2: XGBoost
    clf = xgb.XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, objective="multi:softprob",
        num_class=5, eval_metric="mlogloss", n_jobs=2, tree_method="hist",
    )
    clf.fit(Xtr, ytr)
    results.append(evaluate("xgboost", clf.predict_proba(Xte), yte,
                            parts["test"].timestamp.min()))

    out = pd.DataFrame([{k: v for k, v in r.items()} for r in results]).drop(columns="ts")
    out.to_csv("experiments/baselines_test.csv", index=False)
    print("\nSaved -> experiments/baselines_test.csv")


if __name__ == "__main__":
    main()
