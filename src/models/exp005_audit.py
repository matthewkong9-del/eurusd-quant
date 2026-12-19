"""EXP-005 metric audit (SENSITIVITY NOTE; pre-registered results unchanged).

A1: quotes the exact formulas used. A2: smearing correction estimated on
TRAIN residuals only. A3: B2 scale audit. Parts: 'val' and 'wf'.
"""
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
import models.exp005_volatility as ex5
from models.exp005_volatility import (BLK, BOOT_N, EPOCH, SEED,
                                      fit, har_feats, keep_rows, load, m1, m2,
                                      qlike_loss, seasonal_pred, seasonal_table,
                                      split_train_val)

FEATS = None  # set from ex5.FEATS after load()

OUT = "experiments/exp005_audit.md"


def get_draws(n):
    rng = np.random.default_rng(SEED + BLK)
    n_blk = int(np.ceil(n / BLK))
    blocks = [np.arange(i * BLK, min((i + 1) * BLK, n)) for i in range(n_blk)]
    return [np.concatenate([blocks[j] for j in rng.integers(0, n_blk, size=n_blk)])
            for _ in range(BOOT_N)]


def boot_paired(y, fcasts, pairs):
    y = np.asarray(y)
    rv = np.exp(y)
    f = {k: np.asarray(v) for k, v in fcasts.items()}
    draws = get_draws(len(y))
    out = {}
    for k, v in f.items():
        ql = np.array([np.mean(v[d] / rv[d] - np.log(v[d] / rv[d]) - 1) for d in draws])
        out[k] = (qlike_loss(rv, v), np.percentile(ql, [2.5, 97.5]))
    for a, b in pairs:
        qa = np.array([np.mean(f[a][d] / rv[d] - np.log(f[a][d] / rv[d]) - 1) for d in draws])
        qb = np.array([np.mean(f[b][d] / rv[d] - np.log(f[b][d] / rv[d]) - 1) for d in draws])
        diff = qa - qb
        out[f"{a}-{b}"] = (diff.mean(), np.percentile(diff, [2.5, 97.5]))
    return out


def smear_factor(y_tr, pred_tr):
    resid = np.asarray(y_tr) - np.asarray(pred_tr)
    return float(np.mean(np.exp(resid)))


def part_val(df):
    tr, va = split_train_val(df)
    tr_k, va_k = keep_rows(tr), keep_rows(va)
    tab, fallback = seasonal_table(tr_k)

    # train predictions (in-sample) for smearing factors
    pred_tr = {}
    pred_tr["B0"] = np.full(len(tr_k), tr_k["y"].mean())
    pred_tr["B1"] = seasonal_pred(tr_k, tab, fallback).to_numpy()
    pred_tr["B2"] = np.log(4 * tr_k["ewma_var"].to_numpy())
    b3 = fit(LinearRegressionFit(), har_feats(tr_k, tab, fallback), tr_k["y"])
    pred_tr["B3"] = b3.predict(har_feats(tr_k, tab, fallback))
    m1f = fit(m1(), tr_k[FEATS], tr_k["y"])
    pred_tr["M1"] = m1f.predict(tr_k[FEATS])
    m2f = fit(m2(), tr_k[FEATS], tr_k["y"])
    pred_tr["M2"] = m2f.predict(tr_k[FEATS])

    # validation predictions (unsmeared, log scale)
    pred_va = {}
    pred_va["B0"] = np.full(len(va_k), tr_k["y"].mean())
    pred_va["B1"] = seasonal_pred(va_k, tab, fallback).to_numpy()
    pred_va["B2"] = np.log(4 * va_k["ewma_var"].to_numpy())
    pred_va["B2_onebar"] = np.log(va_k["ewma_var"].to_numpy())
    pred_va["B3"] = b3.predict(har_feats(va_k, tab, fallback))
    pred_va["M1"] = m1f.predict(va_k[FEATS])
    pred_va["M2"] = m2f.predict(va_k[FEATS])

    y_va = va_k["y"].to_numpy()
    rv_va = np.exp(y_va)

    # A3: B2 scale audit
    b2_rv = np.exp(pred_va["B2"])
    ratio_4bar = float(np.median(b2_rv) / np.median(rv_va))
    ratio_1bar = float(np.median(np.exp(pred_va["B2_onebar"])) / np.median(rv_va))
    ql_b2_1bar = qlike_loss(rv_va, np.exp(pred_va["B2_onebar"]))

    # A2: smeared RV-scale forecasts
    sm = {k: smear_factor(tr_k["y"], v) for k, v in pred_tr.items()}
    sm["B2_onebar"] = 1.0  # not smeared; reported for scale reference only
    fcasts = {k: np.exp(v) * sm[k] for k, v in pred_va.items()}

    mask = (((va_k["timestamp"] - EPOCH) % pd.Timedelta(minutes=60))
            == pd.Timedelta(0)).to_numpy()
    pairs = [("B3", "B1"), ("M1", "B3"), ("M2", "B3"), ("M2", "B1")]
    res = boot_paired(y_va[mask], {k: v[mask] for k, v in fcasts.items()}, pairs)

    lines = [
        "# EXP-005 metric audit (SENSITIVITY NOTE — pre-registered results unchanged)",
        "",
        f"- Date: 2026-12-20",
        f"- Commit: {subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()}",
        "",
        "## A1 — formulas as used in EXP-005",
        "",
        "```python",
        "def qlike_loss(rv, fcast):",
        "    r = fcast / rv",
        "    return float(np.mean(r - np.log(r) - 1.0))",
        "```",
        "- Conversion ln RV -> RV scale: `RV_hat = exp(yhat)` (no bias correction",
        "  was applied in EXP-005).",
        "- QLIKE is Patton's QLIKE with realised variance in the denominator:",
        "  L = h/σ^2 - ln(h/σ^2) - 1, where σ^2 = exp(y) true RV4 and h = exp(yhat).",
        "- Smearing (this audit): RV_hat = exp(yhat) * s, s = mean(exp(train",
        "  residuals)), estimated on TRAIN rows only.",
        "",
        "## A3 — B2 scale audit (validation)",
        "",
        f"- median(B2 forecast, RV scale) / median(true RV4): {ratio_4bar:.4f}",
        f"  (B2 already forecast the 4-bar scale: `np.log(4 * ewma_var)`).",
        f"- same ratio for a one-bar version: {ratio_1bar:.4f}",
        f"- QLIKE B2 (4-bar, EXP-005): {qlike_loss(rv_va, b2_rv):.4f}; "
        f"one-bar version: {ql_b2_1bar:.4f}",
        "",
        "## A2 — smeared QLIKE, validation (non-overlapping samples)",
        "",
        f"| model | smearing s | QLIKE | 95% CI |",
        "|---|---|---|---|",
    ]
    for k in ["B0", "B1", "B2", "B3", "M1", "M2"]:
        ql, ci = res[k]
        lines.append(f"| {k} | {sm[k]:.4f} | {ql:.4f} | [{ci[0]:.4f}, {ci[1]:.4f}] |")
    lines += ["", "| paired QLIKE diff (smeared) | mean | 95% CI |", "|---|---|---|"]
    for p in ["B3-B1", "M1-B3", "M2-B3", "M2-B1"]:
        m, ci = res[p]
        lines.append(f"| {p} | {m:+.4f} | [{ci[0]:+.4f}, {ci[1]:+.4f}] |")
    lines.append("")
    for k in ["B1", "B3", "M1", "M2"]:
        print(f"  smeared {k}: QLIKE={res[k][0]:.4f} s={sm[k]:.4f}")
    for p in ["B3-B1", "M1-B3", "M2-B3", "M2-B1"]:
        print(f"  {p}: {res[p][0]:+.4f} CI=[{res[p][1][0]:+.4f},{res[p][1][1]:+.4f}]")
    print(f"  B2 ratio 4bar={ratio_4bar:.4f} 1bar={ratio_1bar:.4f}")
    return lines, res, sm


def part_wf(df):
    purge = pd.Timedelta(minutes=75)
    wf = {k: [] for k in ["B0", "B1", "B2", "B3", "M1", "M2"]}
    for year in range(2016, 2024):
        ystart = pd.Timestamp(f"{year}-01-01", tz="UTC")
        yend = pd.Timestamp(f"{year}-12-31 23:45", tz="UTC")
        tr = df[(df["timestamp"] < ystart) & (df["timestamp"] + purge < ystart)].reset_index(drop=True)
        va = df[(df["timestamp"] >= ystart) & (df["timestamp"] <= yend)].reset_index(drop=True)
        tr, va = keep_rows(tr), keep_rows(va)
        tab, fallback = seasonal_table(tr)
        p_tr = {"B0": np.full(len(tr), tr["y"].mean()),
                "B1": seasonal_pred(tr, tab, fallback).to_numpy(),
                "B2": np.log(4 * tr["ewma_var"].to_numpy())}
        b3 = fit(LinearRegressionFit(), har_feats(tr, tab, fallback), tr["y"])
        p_tr["B3"] = b3.predict(har_feats(tr, tab, fallback))
        m1f = fit(m1(), tr[FEATS], tr["y"])
        p_tr["M1"] = m1f.predict(tr[FEATS])
        m2f = fit(m2(), tr[FEATS], tr["y"])
        p_tr["M2"] = m2f.predict(tr[FEATS])
        p_va = {"B0": np.full(len(va), tr["y"].mean()),
                "B1": seasonal_pred(va, tab, fallback).to_numpy(),
                "B2": np.log(4 * va["ewma_var"].to_numpy()),
                "B3": b3.predict(har_feats(va, tab, fallback)),
                "M1": m1f.predict(va[FEATS]), "M2": m2f.predict(va[FEATS])}
        rv = np.exp(va["y"].to_numpy())
        for k in p_va:
            s = smear_factor(tr["y"], p_tr[k])
            f = np.exp(np.asarray(p_va[k])) * s
            wf[k].append(qlike_loss(rv, f))
        print(f"  {year}: " + " ".join(f"{k}={wf[k][-1]:.4f}" for k in wf))
    lines = ["## A2 — walk-forward 2016-2023 mean smeared QLIKE (per-window smearing)", ""]
    for k, v in wf.items():
        lines.append(f"- {k}: mean {np.mean(v):.4f}  (years: "
                     + " ".join(f"{x:.3f}" for x in v) + ")")
    lines.append("")
    return lines


def LinearRegressionFit():
    from sklearn.linear_model import LinearRegression
    return LinearRegression()


def main():
    global FEATS
    t0 = time.time()
    part = sys.argv[1] if len(sys.argv) > 1 else "val"
    df = load()
    FEATS = ex5.FEATS
    if part == "val":
        lines, _, _ = part_val(df)
        with open(OUT, "w") as f:
            f.write("\n".join(lines) + "\n")
    else:
        lines = part_wf(df)
        with open(OUT, "a") as f:
            f.write("\n".join(lines) + "\n")
    print(f"{part} done (elapsed {time.time() - t0:.1f}s); model fits in this audit: "
          f"{ex5.NFIT} re-fits of the same pre-registered models, zero new variants")


if __name__ == "__main__":
    main()
