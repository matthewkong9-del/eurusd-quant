"""
Bronze-layer ingestion: download M15 candles from Dukascopy.

Design rules (see README / project spec):
- Raw files are written once per month and never modified afterwards.
- Each run appends a provenance record to data/metadata/ingestion_log.csv
  (source, instrument, timeframe, side, date range, row count, download time).
- Idempotent: months that already exist on disk are skipped unless --force.
- Instruments: Dukascopy codes like EUR-USD, GBP-USD, USD-JPY, ...
  (default EUR-USD; existing EUR/USD files keep their current names).
"""
import argparse
import os
from datetime import datetime, timezone

import pandas as pd
from dukascopy_python import OfferSide, TimeUnit, fetch_candles, to_dataframe

RAW_DIR = "data/raw/duke"
META_FILE = "data/metadata/ingestion_log.csv"


def fetch_range(instrument: str, start: datetime, end: datetime, side: str) -> pd.DataFrame:
    candles = fetch_candles(
        instrument=instrument,
        interval=15,
        time_unit=TimeUnit.MINUTE,
        offer_side=getattr(OfferSide, side),
        start=start,
        end=end,
    )
    df = to_dataframe(candles).reset_index()
    return df.drop(columns=["time_unit", "interval"])


def download_year(instrument: str, year: int, side: str) -> pd.DataFrame:
    """One fetch for the whole year; falls back to month-by-month on failure."""
    try:
        df = fetch_range(instrument, datetime(year, 1, 1), datetime(year + 1, 1, 1), side)
        print(f"FETCH {instrument} {year} {side}: {len(df)} rows (year fetch)")
        return df
    except Exception as e:
        print(f"WARN {instrument} {year} {side}: year fetch failed ({e}); "
              "falling back to monthly fetches")
        frames = []
        for month in range(1, 13):
            start = datetime(year, month, 1)
            end = datetime(year + 1, 1, 1) if month == 12 else datetime(year, month + 1, 1)
            try:
                frames.append(fetch_range(instrument, start, end, side))
                print(f"FETCH {instrument} {year}-{month:02d} {side}: ok")
            except Exception as e2:
                print(f"FAIL {instrument} {year}-{month:02d} {side}: {e2}")
        if not frames:
            raise RuntimeError(f"no data for {instrument} {year} {side}")
        return pd.concat(frames, ignore_index=True)


def log_run(instrument, year, month, rows, side):
    os.makedirs(os.path.dirname(META_FILE), exist_ok=True)
    record = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": "dukascopy",
        "instrument": instrument,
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
    p.add_argument("--instrument", default="EUR-USD",
                   help="Dukascopy instrument code, e.g. GBP-USD, USD-JPY.")
    p.add_argument("--force", action="store_true",
                   help="Re-download months even if the file exists.")
    args = p.parse_args()

    tag = args.instrument.replace("-", "").lower()
    os.makedirs(RAW_DIR, exist_ok=True)
    total = 0
    for year in range(args.start_year, args.end_year + 1):
        try:
            df = download_year(args.instrument, year, args.side)
        except Exception as e:
            print(f"FAIL {args.instrument} {year} {args.side}: {e}")
            continue
        df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
        for month, mdf in df.groupby(df["timestamp"].dt.month):
            out = os.path.join(RAW_DIR, f"{tag}_m15_{args.side.lower()}_{year:04d}-{month:02d}.csv")
            if os.path.exists(out) and not args.force:
                print(f"SKIP {tag} {year}-{month:02d} {args.side} (exists)")
                continue
            mdf.to_csv(out, index=False)
            log_run(args.instrument, year, month, len(mdf), args.side)
            total += len(mdf)
            print(f"OK   {tag} {year}-{month:02d} {args.side}: {len(mdf)} rows -> {out}")
    print(f"Done. New rows this run: {total}")


if __name__ == "__main__":
    main()
