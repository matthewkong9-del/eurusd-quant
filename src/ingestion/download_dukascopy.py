"""
Bronze-layer ingestion: download EUR/USD M15 candles from Dukascopy.

Design rules (see README / project spec):
- Raw files are written once per month and never modified afterwards.
- Each run appends a provenance record to data/metadata/ingestion_log.csv
  (source, instrument, timeframe, side, date range, row count, download time).
- Idempotent: months that already exist on disk are skipped unless --force.
"""
import argparse
import os
from datetime import datetime, timezone

import pandas as pd
from dukascopy_python import OfferSide, TimeUnit, fetch_candles, to_dataframe

INSTRUMENT = "EUR-USD"
RAW_DIR = "data/raw/duke"
META_FILE = "data/metadata/ingestion_log.csv"


def month_range(start_year: int, end_year: int):
    """Yield (year, month) tuples from start through end inclusive."""
    for year in range(start_year, end_year + 1):
        first = 1 if year > start_year else None
        last = 12 if year < end_year else None
        for month in range(first or 1, (last or 12) + 1):
            yield year, month


def download_month(year: int, month: int, side: str = "BID") -> pd.DataFrame:
    start = datetime(year, month, 1)
    if month == 12:
        end = datetime(year + 1, 1, 1)
    else:
        end = datetime(year, month + 1, 1)

    candles = fetch_candles(
        instrument=INSTRUMENT,
        interval=15,
        time_unit=TimeUnit.MINUTE,
        offer_side=getattr(OfferSide, side),
        start=start,
        end=end,
    )
    df = to_dataframe(candles)
    df = df.reset_index()  # timestamp becomes a normal column
    return df.drop(columns=["time_unit", "interval"])


def log_run(year, month, rows, side):
    os.makedirs(os.path.dirname(META_FILE), exist_ok=True)
    record = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "dukascopy",
        "instrument": INSTRUMENT,
        "timeframe": "M15",
        "offer_side": side,
        "period": f"{year:04d}-{month:02d}",
        "rows": rows,
    }
    header_needed = not os.path.exists(META_FILE)
    pd.DataFrame([record]).to_csv(
        META_FILE, mode="a", header=header_needed, index=False
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--start-year", type=int, required=True)
    p.add_argument("--end-year", type=int, required=True)
    p.add_argument("--side", default="BID", choices=["BID", "ASK"])
    p.add_argument("--force", action="store_true",
                   help="Re-download months even if the file exists.")
    args = p.parse_args()

    os.makedirs(RAW_DIR, exist_ok=True)
    total = 0
    for year, month in month_range(args.start_year, args.end_year):
        out = os.path.join(RAW_DIR, f"eurusd_m15_{side_file_tag(args.side)}_{year:04d}-{month:02d}.csv")
        if os.path.exists(out) and not args.force:
            print(f"SKIP {year}-{month:02d} (exists)")
            continue
        try:
            df = download_month(year, month, args.side)
        except Exception as e:
            print(f"FAIL {year}-{month:02d}: {e}")
            continue
        df.to_csv(out, index=False)
        log_run(year, month, len(df), args.side)
        total += len(df)
        print(f"OK   {year}-{month:02d}: {len(df)} rows -> {out}")
    print(f"Done. New rows this run: {total}")


def side_file_tag(side: str) -> str:
    return side.lower()


if __name__ == "__main__":
    main()
