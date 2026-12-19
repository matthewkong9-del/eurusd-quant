"""EXP-006 runner: daily momentum V1/V2, placebos, bootstrap, cost sweep.

Writes experiments/exp006_trend.md. Research data is always < 2024-01-01 UTC.
"""
import subprocess
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "src")
from backtest.trend_daily import (PAIRS, aggregate_daily, backtest, load_silver,
                                  sharpe_ci, SLIPPAGE_BASE)

OUT = "experiments/exp006_trend.md"
PLACEBO_RUNS = 200
PLACEBO_SEED_BASE = 1000
BOOT_RESAMPLES = 5000
BLOCK = 20


def load_all():
    daily = {}
    for p in PAIRS:
        m15 = load_silver(p)
        d = aggregate_daily(m15)
        assert (d["day"] < pd.Timestamp("2024-01-01", tz="UTC")).all()
        daily[p] = d
        print(f"{p}: {len(d)} daily bars  {d['day'].min().date()} .. {d['day'].max().date()}")
    return daily


def main():
    t0 = time.time()
    daily = load_all()
    commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    lines = [
        "# EXP-006 — Daily time-series momentum, 7 FX pairs (pre-registered H-n/H-o/H-p)",
        "",
        f"- Date: 2026-12-20",
        f"- Commit: {commit}",
        "- UTC day boundary: 17:00 (fixed, identical for all pairs).",
        "- V1 = 126-day lookback, V2 = 252-day; sigma60 scaling, 0.10/√252 vol",
        "  target, 1/7 per-pair scale, 3x leverage cap; weekly rebalance at the",
        "  next daily bar's open; real bid/ask, slippage 0.2 pips/side baseline.",
        "- Carry/swap NOT modelled (limitation). Evaluation 2015-01-01..2023-12-31.",
    ]
    for v in (1, 2):
        res = backtest(daily, v)
        ci_out, lo, hi = sharpe_ci(res["ret"], n_resamples=BOOT_RESAMPLES)
        sub1 = res["ret"][pd.DatetimeIndex(res["days"]) < "2020-01-01"]
        sub2 = res["ret"][pd.DatetimeIndex(res["days"]) >= "2020-01-01"]
        sh1 = np.mean(sub1) / np.std(sub1, ddof=1) * np.sqrt(252)
        sh2 = np.mean(sub2) / np.std(sub2, ddof=1) * np.sqrt(252)
        lines += [
            f"## V{v} (lookback {126 if v == 1 else 252} days) — baseline costs",
            "",
            f"| metric | value |", "|---|---|",
            f"| annualised return | {res['ann_ret']:+.4f} |",
            f"| annualised vol | {res['ann_vol']:.4f} |",
            f"| Sharpe | {res['sharpe']:+.4f} |",
            f"| Sharpe 99% CI (block {BLOCK}, {BOOT_RESAMPLES}) | [{lo:+.4f}, {hi:+.4f}] |",
            f"| max drawdown | {res['max_dd']:.4f} |",
            f"| worst month | {res['worst_month']:+.4f} |",
            f"| turnover (daily mean) | {res['turnover']:.4f} |",
            f"| avg cost per year (return terms) | {res['cost_per_year']:+.4f} |",
            f"| Sharpe 2015-2019 | {sh1:+.4f} |",
            f"| Sharpe 2020-2023 | {sh2:+.4f} |",
            "",
            "| year | return |", "|---|---|",
        ]
        for yr, r in res["yearly"].items():
            if 2015 <= yr.year <= 2023:
                lines.append(f"| {yr.year} | {r:+.4f} |")
        pos_years = sum(1 for yr, r in res["yearly"].items()
                        if 2015 <= yr.year <= 2023 and r > 0)
        lines += ["", f"- positive years 2015-2023: {pos_years}/9", "",
                  "| pair | annualised contribution |", "|---|---|"]
        for p in PAIRS:
            lines.append(f"| {p} | {res['contrib'][p]:+.4f} |")

        # cost sweep
        lines += ["", "| slippage pips/side | Sharpe | annualised return |",
                  "|---|---|---|"]
        for sl in (0.0, 0.5, 1.0):
            r2 = backtest(daily, v, slippage_pips=sl)
            lines.append(f"| {sl:.1f} | {r2['sharpe']:+.4f} | {r2['ann_ret']:+.4f} |")

        # placebo
        ph = np.array([backtest(daily, v, flip_seed=PLACEBO_SEED_BASE + i)["sharpe"]
                       for i in range(PLACEBO_RUNS)])
        p95 = float(np.percentile(ph, 95))
        lines += ["", f"### placebo (flipped signals, {PLACEBO_RUNS} seeded runs)", "",
                  f"- placebo Sharpe: mean {ph.mean():+.4f}, sd {ph.std():.4f}, "
                  f"min {ph.min():+.4f}, max {ph.max():+.4f}, 95th pct {p95:+.4f}",
                  f"- real Sharpe {res['sharpe']:+.4f} vs 95th pct: "
                  f"{'ABOVE' if res['sharpe'] > p95 else 'below'}", ""]
        print(f"V{v}: Sharpe={res['sharpe']:+.4f} CI=[{lo:+.4f},{hi:+.4f}] "
              f"ann_ret={res['ann_ret']:+.4f} maxDD={res['max_dd']:.4f} "
              f"pos_years={pos_years}/9 placebo_p95={p95:+.4f}")

    with open(OUT, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved -> {OUT} (elapsed {time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
