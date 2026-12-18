"""Merge Dukascopy monthly BID/ASK M15 CSVs into one wide Silver-frame."""
import glob
import os
import pandas as pd

RAW_DIR = "data/raw/duke"
OUT_FILE = "data/clean/eurusd_m15.parquet"


def load_side(side: str) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(RAW_DIR, f"eurusd_m15_{side}_2*.csv")))
    if not files:
        raise FileNotFoundError(f"No files found for side={side}")
    frames = []
    for f in files:
        df = pd.read_csv(f)
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        frames.append(df)
    out = pd.concat(frames, ignore_index=True)
    return out


def main():
    bid = load_side("bid").rename(columns=lambda c: f"bid_{c}" if c != "timestamp" else c)
    ask = load_side("ask").rename(columns=lambda c: f"ask_{c}" if c != "timestamp" else c)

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
    print(merged.head())
    print(merged.dtypes)

    os.makedirs(os.path.dirname(OUT_FILE), exist_ok=True)
    merged.to_parquet(OUT_FILE, index=False)
    print(f"Saved -> {OUT_FILE}")


if __name__ == "__main__":
    main()
