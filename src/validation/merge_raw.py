"""Merge Dukascopy monthly BID/ASK M15 CSVs into one wide Silver-frame.

Usage: python src/validation/merge_raw.py --pair eurusd   (default)
Writes data/clean/<pair>_m15.parquet.
"""
import argparse
import glob
import os
import pandas as pd

RAW_DIR = "data/raw/duke"


def load_side(tag: str, side: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(RAW_DIR, f"{tag}_m15_{side}_2*.csv")))
    if not files:
        raise FileNotFoundError(f"No files found for tag={tag} side={side}")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", default="eurusd", help="lowercase tag, e.g. gbpusd")
    args = p.parse_args()

    bid = load_side(args.pair, "bid").rename(columns=lambda c: f"bid_{c}" if c != "timestamp" else c)
    ask = load_side(args.pair, "ask").rename(columns=lambda c: f"ask_{c}" if c != "timestamp" else c)

    print(f"BID rows: {len(bid)}  range: {bid.timestamp.min()} -> {bid.timestamp.max()}")
    print(f"ASK rows: {len(ask)}  range: {ask.timestamp.min()} -> {ask.timestamp.max()}")

    dup_b = bid.timestamp.duplicated().sum()
    dup_a = ask.timestamp.duplicated().sum()
    print(f"Duplicate timestamps -> BID: {dup_b}, ASK: {dup_a}")

    merged = bid.merge(ask, on="timestamp", how="outer").sort_values("timestamp")
    merged = merged.reset_index(drop=True)
    print(f"Merged rows: {len(merged)}")
    print(f"BID-only rows (missing ask): {merged.ask_open.isna().sum()}")
    print(f"ASK-only rows (missing bid): {merged.bid_open.isna().sum()}")

    out = f"data/clean/{args.pair}_m15.parquet"
    os.makedirs(os.path.dirname(out), exist_ok=True)
    merged.to_parquet(out, index=False)
    print(f"Saved -> {out}")


if __name__ == "__main__":
    main()
