"""EXP-005 QLIKE bug correction (recorded as a deviation, not hidden).

EXP-005 used L = mean(h/s2 - ln(h/s2) - 1) (forecast over realised). The
standard Patton (2011) form is L = mean(s2/h - ln(s2/h) - 1) (realised over
forecast), implemented in src/evaluation/metrics.py. This script recomputes
with the corrected metric, unsmeared and with train-only smearing, using the
existing fitted configurations only (re-fits, no new models).
"""
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
import models.exp005_volatility as ex5
from evaluation.metrics import qlike
from models.exp005_volatility import (BLK, BOOT_N, EPOCH, SEED,
                                      fit, har_feats, keep_rows, load, m1, m2,
                                      seasonal_pred, seasonal_table,
                                      split_train_val)
from sklearn.linear_model import LinearRegression

OUT = "experiments/exp005b_qlike.md"
FEATS = None


def get_draws(n):
    rng = np.random.default_rng(SEED + BLK)
    n_blk = int(np.ceil(n / BLK))
    blocks = [np.arange(i * BLK, min((i + 1) * BLK, n)) for i in range(n_blk)]
    return [np.concatenate([blocks[j] for j in rng.integers(0, n_blk, size=n_blk)])
            for _ in range(BOOT_N)]


def boot_paired(rv, fcasts, pairs):
    rv = np.asarray(rv)
    f = {k: np.asarray(v) for k, v in fcasts.items()}
    draws = get_draws(len(rv))
    out = {}
    for k, v in f.items():
        ql = np.array([qlike(rv[d], v[d]) for d in draws])
        out[k] = (qlike(rv, v), np.percentile(ql, [2.5, 97.5]))
    for a, b in pairs:
        qa = np.array([qlike(rv[d], f[a][d]) for d in draws])
        qb = np.array([qlike(rv[d], f[b][d]) for d in draws])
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

    p_tr = {"B1": seasonal_pred(tr_k, tab, fallback).to_numpy(),
            "B2": np.log(4 * tr_k["ewma_var"].to_numpy())}
    b3 = fit(LinearRegression(), har_feats(tr_k, tab, fallback), tr_k["y"])
    p_tr["B3"] = b3.predict(har_feats(tr_k, tab, fallback))
    m1f = fit(m1(), tr_k[FEATS], tr_k["y"])
    p_tr["M1"] = m1f.predict(tr_k[FEATS])
    m2f = fit(m2(), tr_k[FEATS], tr_k["y"])
    p_tr["M2"] = m2f.predict(tr_k[FEATS])

    p_va = {"B1": seasonal_pred(va_k, tab, fallback).to_numpy(),
            "B2": np.log(4 * va_k["ewma_var"].to_numpy()),
            "B3": b3.predict(har_feats(va_k, tab, fallback)),
            "M1": m1f.predict(va_k[FEATS]), "M2": m2f.predict(va_k[FEATS])}
    y_va = va_k["y"].to_numpy()
    rv = np.exp(y_va)
    sm = {k: smear_factor(tr_k["y"], v) for k, v in p_tr.items()}

    mask = (((va_k["timestamp"] - EPOCH) % pd.Timedelta(minutes=60))
            == pd.Timedelta(0)).to_numpy()
    rv_no = rv[mask]
    pairs = [("B3", "B1"), ("M1", "B3"), ("M2", "B3"), ("M2", "B1")]
    uns = {k: np.exp(v)[mask] for k, v in p_va.items()}
    sme = {k: np.exp(v)[mask] * sm[k] for k, v in p_va.items()}
    res_u = boot_paired(rv_no, uns, pairs)
    res_s = boot_paired(rv_no, sme, pairs)

    lines = [
        "# EXP-005 QLIKE correction (recorded as a deviation)",
        "",
        f"- Date: 2026-12-20",
        f"- Commit: {subprocess.run(['git', 'rev-parse', '--short', 'HEAD'], capture_output=True, text=True).stdout.strip()}",
        "- EXP-005 used L = mean(h/s2 - ln(h/s2) - 1) (forecast over realised).",
        "- Corrected Patton (2011) form: L = mean(s2/h - ln(s2/h) - 1)",
        "  (realised over forecast), src/evaluation/metrics.py.",
        "",
        "## Corrected QLIKE, validation (non-overlapping, n = "
        f"{int(mask.sum())}), block {BLK}, {BOOT_N} resamples",
        "",
        "| model | QLIKE unsmeared | 95% CI | QLIKE smeared | 95% CI |",
        "|---|---|---|---|---|",
    ]
    for k in ["B1", "B2", "B3", "M1", "M2"]:
        qu, ciu = res_u[k]
        qs, cis = res_s[k]
        lines.append(f"| {k} | {qu:.4f} | [{ciu[0]:.4f}, {ciu[1]:.4f}] | {qs:.4f} "
                     f"| [{cis[0]:.4f}, {cis[1]:.4f}] |")
    lines += ["", "| paired diff | unsmeared mean | 95% CI | smeared mean | 95% CI |",
              "|---|---|---|---|---|"]
    for p in ["B3-B1", "M1-B3", "M2-B3", "M2-B1"]:
        mu, ciu = res_u[p]
        ms_, cis = res_s[p]
        lines.append(f"| {p} | {mu:+.4f} | [{ciu[0]:+.4f}, {ciu[1]:+.4f}] "
                     f"| {ms_:+.4f} | [{cis[0]:+.4f}, {cis[1]:+.4f}] |")
    lines += ["", "## Reference (unchanged): RMSE on ln RV and R2 vs B1",
              "", "| model | RMSE | R2 vs B1 |", "|---|---|---|"]
    y_no = y_va[mask]
    b1 = p_va["B1"][mask]
    for k in ["B1", "B2", "B3", "M1", "M2"]:
        p = np.asarray(p_va[k])[mask]
        rmse = float(np.sqrt(np.mean((y_no - p) ** 2)))
        ss = float(((y_no - p) ** 2).sum())
        sb = float(((y_no - b1) ** 2).sum())
        lines.append(f"| {k} | {rmse:.4f} | {1 - ss / sb:+.4f} |")
    lines.append("")
    for k in ["B1", "B2", "B3", "M1", "M2"]:
        print(f"  {k}: unsmeared {res_u[k][0]:.4f} [{res_u[k][1][0]:.4f},{res_u[k][1][1]:.4f}] "
              f"| smeared {res_s[k][0]:.4f} [{res_s[k][1][0]:.4f},{res_s[k][1][1]:.4f}]")
    for p in ["B3-B1", "M1-B3", "M2-B3", "M2-B1"]:
        print(f"  {p}: unsmeared {res_u[p][0]:+.4f} | smeared {res_s[p][0]:+.4f} "
              f"CI {res_s[p][1][0]:+.4f},{res_s[p][1][1]:+.4f}")
    return lines, res_u, res_s, sm


def part_wf(df):
    purge = pd.Timedelta(minutes=75)
    wfu = {k: [] for k in ["B1", "B2", "B3", "M1", "M2"]}
    wfs = {k: [] for k in ["B1", "B2", "B3", "M1", "M2"]}
    beat_u = {"M1": 0, "M2": 0}
    beat_s = {"M1": 0, "M2": 0}
    for year in range(2016, 2024):
        ystart = pd.Timestamp(f"{year}-01-01", tz="UTC")
        yend = pd.Timestamp(f"{year}-12-31 23:45", tz="UTC")
        tr = df[(df["timestamp"] < ystart) & (df["timestamp"] + purge < ystart)].reset_index(drop=True)
        va = df[(df["timestamp"] >= ystart) & (df["timestamp"] <= yend)].reset_index(drop=True)
        tr, va = keep_rows(tr), keep_rows(va)
        tab, fallback = seasonal_table(tr)
        p_tr = {"B1": seasonal_pred(tr, tab, fallback).to_numpy(),
                "B2": np.log(4 * tr["ewma_var"].to_numpy())}
        b3 = fit(LinearRegression(), har_feats(tr, tab, fallback), tr["y"])
        p_tr["B3"] = b3.predict(har_feats(tr, tab, fallback))
        m1f = fit(m1(), tr[FEATS], tr["y"])
        p_tr["M1"] = m1f.predict(tr[FEATS])
        m2f = fit(m2(), tr[FEATS], tr["y"])
        p_tr["M2"] = m2f.predict(tr[FEATS])
        p_va = {"B1": seasonal_pred(va, tab, fallback).to_numpy(),
                "B2": np.log(4 * va["ewma_var"].to_numpy()),
                "B3": b3.predict(har_feats(va, tab, fallback)),
                "M1": m1f.predict(va[FEATS]), "M2": m2f.predict(va[FEATS])}
        rv = np.exp(va["y"].to_numpy())
        for k in p_va:
            s = smear_factor(tr["y"], p_tr[k])
            wfu[k].append(qlike(rv, np.exp(np.asarray(p_va[k]))))
            wfs[k].append(qlike(rv, np.exp(np.asarray(p_va[k])) * s))
        beat_u["M1"] += wfu["M1"][-1] < wfu["B3"][-1]
        beat_u["M2"] += wfu["M2"][-1] < wfu["B3"][-1]
        beat_s["M1"] += wfs["M1"][-1] < wfs["B3"][-1]
        beat_s["M2"] += wfs["M2"][-1] < wfs["B3"][-1]
        print(f"  {year}: unsmeared " + " ".join(f"{k}={wfu[k][-1]:.4f}" for k in wfu)
              + f" | M1>{'B3' if wfu['M1'][-1] < wfu['B3'][-1] else '-'}")
    lines = ["## Walk-forward 2016-2023 mean corrected QLIKE", "",
             "| model | unsmeared mean | smeared mean |", "|---|---|---|"]
    for k in wfu:
        lines.append(f"| {k} | {np.mean(wfu[k]):.4f} | {np.mean(wfs[k]):.4f} |")
    lines += ["", f"- unsmeared: M1 beats B3 in {beat_u['M1']}/8, M2 in {beat_u['M2']}/8 years",
              f"- smeared:  M1 beats B3 in {beat_s['M1']}/8, M2 in {beat_s['M2']}/8 years"]
    lines.append("")
    return lines


def main():
    global FEATS
    t0 = time.time()
    part = sys.argv[1] if len(sys.argv) > 1 else "val"
    df = load()
    FEATS = ex5.FEATS
    if part == "val":
        lines, _, _, _ = part_val(df)
        with open(OUT, "w") as f:
            f.write("\n".join(lines) + "\n")
    else:
        lines = part_wf(df)
        with open(OUT, "a") as f:
            f.write("\n".join(lines) + "\n")
    print(f"{part} done (elapsed {time.time() - t0:.1f}s); re-fits: {ex5.NFIT}")


if __name__ == "__main__":
    main()
