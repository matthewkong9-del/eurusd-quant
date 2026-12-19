"""Silver-layer validation checks for merged M15 data.

Usage: python src/validation/validate_ohlc.py --in data/clean/eurusd_m15.parquet
"""
import argparse

import numpy as np
import pandas as pd


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in", dest="in_file", default="data/clean/eurusd_m15.parquet")
    args = p.parse_args()
    df = pd.read_parquet(args.in_file)
    n = len(df)
    print(f"Rows: {n}")

    # 1. Chronological order & unique timestamps
    ts = df["timestamp"]
    print(f"Sorted ascending: {ts.is_monotonic_increasing}")
    print(f"Unique timestamps: {ts.is_unique}")

    # 2. Non-positive prices
    price_cols = [c for c in df.columns if c != "timestamp" and "volume" not in c]
    bad_pos = (df[price_cols] <= 0).sum().sum()
    print(f"Non-positive prices: {bad_pos}")

    # 3. OHLC relationship violations (per side)
    for side in ["bid", "ask"]:
        o, h, l, c = (df[f"{side}_{k}"] for k in ["open", "high", "low", "close"])
        v_high = ((h < o) | (h < c) | (h < l)).sum()
        v_low = ((l > o) | (l > c) | (l > h)).sum()
        print(f"{side}: high-violations={v_high}, low-violations={v_low}")

    # 4. Spread sanity (ask - bid, using close)
    spread = (df["ask_close"] - df["bid_close"]).dropna()
    print(f"Spread stats (pips=1e-4): min={spread.min()*1e4:.2f}, "
          f"median={spread.median()*1e4:.2f}, mean={spread.mean()*1e4:.2f}, "
          f"p99={spread.quantile(0.99)*1e4:.2f}, max={spread.max()*1e4:.2f}")
    neg_spread = (spread < 0).sum()
    print(f"Negative spreads (ask<bid): {neg_spread}")

    # 5. Expected-candle gaps (weekends excluded)
    full_idx = pd.date_range(ts.min(), ts.max(), freq="15min", tz="UTC")
    expected = full_idx[(full_idx.dayofweek < 5)]
    missing = expected.difference(ts.dropna())
    print(f"Expected weekday candles: {len(expected)}, missing: {len(missing)} "
          f"({len(missing)/len(expected)*100:.2f}%)")

    # 6. Extreme returns (potential outliers)
    r = np.log(df["bid_close"]).diff()
    big = (r.abs() > 0.01).sum()  # >1% in 15 min
    print(f"Candles with |log return| > 1%: {big}")
    print(f"Max abs 15-min return: {r.abs().max()*100:.2f}%")

    # 7. NaN summary
    print("NaN counts per column:")
    print(df.isna().sum().to_string())


if __name__ == "__main__":
    main()
