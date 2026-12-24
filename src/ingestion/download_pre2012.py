"""EXP-007 Part C: pre-2015 M15 BID/ASK download for the 7 FX pairs.

Two sources, in order of preference:
1. The EXP-006 chart API (freeserv, via dukascopy_python) with whole-year
   fetches - fast, but its M15 history depth varies by pair and day
   (~2007-2012), so coverage is VERIFIED and any missing/partial month is
   filled from source 2.
2. The official bi5 datafeed (daily 1-minute BID/ASK files, LZMA), aggregated
   4x1-min -> M15 bars on 15-minute boundaries.

File convention matches the existing raw files exactly: each
{tag}_m15_{side}_{YYYY-MM}.csv covers [prev-month last day 16:00 UTC,
month last day 16:00 UTC) - the UTC+8-local-month window the EXP-006
downloader produced - so consecutive files are contiguous with no overlap.

Idempotent: existing month files are skipped unless --force. Every written
month is appended to data/metadata/ingestion_log.csv (same schema as
EXP-006). Research window is [start, 2014-12]; nothing on or after 2024 is
ever requested (asserted).
"""
import argparse
import lzma
import os
import struct
import time
import urllib.error
import urllib.request
from datetime import datetime, timedelta, timezone

import pandas as pd
from dukascopy_python import OfferSide, TimeUnit, fetch_candles, to_dataframe

RAW_DIR = "data/raw/duke"
META_FILE = "data/metadata/ingestion_log.csv"
PAIRS = {"EURUSD": "EUR-USD", "GBPUSD": "GBP-USD", "USDJPY": "USD-JPY",
         "AUDUSD": "AUD-USD", "USDCAD": "USD-CAD", "USDCHF": "USD-CHF",
         "NZDUSD": "NZD-USD"}
START = (2006, 3)
END_YEAR = 2014  # inclusive; 2015+ files already exist and are not touched
CANDLE = struct.Struct(">iiiiif")  # offset_s, open, close, low, high, vol
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://freeserv.dukascopy.com/2.0/",
}
MIN_COVERAGE = 0.85  # fraction of expected weekday M15 bars a month must have


def month_windows(year: int, month: int):
    """File window [prev-month last day 16:00 UTC, month last day 16:00 UTC)."""
    start = datetime(year, month, 1, tzinfo=timezone.utc) - timedelta(hours=8)
    if month == 12:
        end = datetime(year + 1, 1, 1, tzinfo=timezone.utc) - timedelta(hours=8)
    else:
        end = datetime(year, month + 1, 1, tzinfo=timezone.utc) - timedelta(hours=8)
    return start, end


def expected_bars(start: datetime, end: datetime) -> int:
    """Number of 15-minute slots on weekdays inside [start, end)."""
    n = 0
    d = start.replace(hour=0, minute=0, second=0, microsecond=0)
    while d < end:
        if d.weekday() < 5:
            lo = max(start, d)
            hi = min(end, d + timedelta(days=1))
            if hi > lo:
                n += int((hi - lo).total_seconds() // 900)
        d += timedelta(days=1)
    return n


def log_run(instrument: str, year: int, month: int, rows: int, side: str, src: str):
    os.makedirs(os.path.dirname(META_FILE), exist_ok=True)
    record = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "source": src,  # dukascopy (chart api) or dukascopy-bi5
        "instrument": instrument,
        "timeframe": "M15",
        "offer_side": side,
        "period": f"{year:04d}-{month:02d}",
        "rows": rows,
    }
    header_needed = not os.path.exists(META_FILE)
    pd.DataFrame([record]).to_csv(
        META_FILE, mode="a", header=header_needed, index=False)


def fetch_chart_year(instrument: str, year: int, side: str) -> pd.DataFrame:
    """One chart-API fetch for a whole year (EXP-006 pattern)."""
    df = to_dataframe(fetch_candles(
        instrument=instrument, interval=15, time_unit=TimeUnit.MINUTE,
        offer_side=getattr(OfferSide, side),
        start=datetime(year, 1, 1), end=datetime(year + 1, 1, 1))).reset_index()
    return df.drop(columns=["time_unit", "interval"], errors="ignore")


def fetch_bi5_file(pair: str, side: str, day: datetime) -> pd.DataFrame:
    """One daily 1-min bi5 file -> M15 bars (empty df if file absent)."""
    url = (f"https://datafeed.dukascopy.com/datafeed/{pair}/{day.year}/"
           f"{day.month - 1:02d}/{day.day:02d}/{side}_candles_min_1.bi5")
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            raw = urllib.request.urlopen(req, timeout=90).read()
            break
        except urllib.error.HTTPError as e:
            if e.code == 404:
                return pd.DataFrame()
            if e.code in (429, 503) and attempt < 3:
                time.sleep(25 * (attempt + 1))
                continue
            raise
        except Exception:
            if attempt < 3:
                time.sleep(15 * (attempt + 1))
                continue
            raise
    out = lzma.decompress(raw)
    if len(out) % CANDLE.size:
        raise ValueError(f"bad bi5 length for {url}")
    ts = day.replace(hour=0, minute=0, second=0, microsecond=0)
    recs = [(ts + timedelta(seconds=r[0]), r[1], r[2], r[3], r[4], r[5])
            for r in CANDLE.iter_unpack(out)]
    if not recs:
        return pd.DataFrame()
    m15 = pd.DataFrame(recs, columns=["ts", "open", "close", "low", "high", "volume"])
    m15["bucket"] = m15["ts"].dt.floor("15min")
    agg = m15.groupby("bucket").agg(
        open=("open", "first"), high=("high", "max"),
        low=("low", "min"), close=("close", "last"),
        volume=("volume", "sum")).reset_index()
    return agg.rename(columns={"bucket": "timestamp"})[
        ["timestamp", "open", "high", "low", "close", "volume"]]


def bi5_month(tag: str, side: str, year: int, month: int) -> pd.DataFrame:
    """All daily bi5 files for one month window -> one M15 dataframe."""
    start, end = month_windows(year, month)
    frames = []
    d = start.replace(hour=0, minute=0, second=0, microsecond=0)
    while d < end:
        frames.append(fetch_bi5_file(tag, side, d))
        d += timedelta(days=1)
        time.sleep(0.35)
    if not frames:
        return pd.DataFrame()
    df = pd.concat(frames, ignore_index=True)
    df = df[(df["timestamp"] >= start) & (df["timestamp"] < end)]
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.sort_values("timestamp").reset_index(drop=True)


def month_file(tag: str, side: str, year: int, month: int) -> str:
    return os.path.join(RAW_DIR, f"{tag}_m15_{side.lower()}_{year:04d}-{month:02d}.csv")


def write_month(tag: str, side: str, year: int, month: int, df: pd.DataFrame,
                src: str, force: bool):
    out = month_file(tag, side, year, month)
    if os.path.exists(out) and not force:
        return "skip"
    start, end = month_windows(year, month)
    if df is None or df.empty or "timestamp" not in df.columns:
        return "insufficient"
    df = df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    sub = df[(df["timestamp"] >= start) & (df["timestamp"] < end)].copy()
    if len(sub) < MIN_COVERAGE * expected_bars(start, end):
        return "insufficient"
    sub.to_csv(out, index=False)
    log_run(PAIRS[tag], year, month, len(sub), side, src)
    return f"ok:{len(sub)}"


def months_from(start_y, start_m):
    out = []
    y, m = start_y, start_m
    while y <= END_YEAR:
        out.append((y, m))
        if m == 12:
            y, m = y + 1, 1
        else:
            m += 1
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pair", default=None, help="tag like EURUSD (default: all 7)")
    p.add_argument("--side", default=None, choices=["BID", "ASK"])
    p.add_argument("--start", default=f"{START[0]}-{START[1]:02d}")
    p.add_argument("--force", action="store_true")
    p.add_argument("--bi5-only", action="store_true",
                   help="skip the chart API, use bi5 for every month")
    args = p.parse_args()
    assert END_YEAR < 2024, "research data must never touch 2024+"

    sy, sm = map(int, args.start.split("-"))
    tags = [args.pair] if args.pair else list(PAIRS)
    sides = [args.side] if args.side else ["BID", "ASK"]
    months = months_from(sy, sm)

    for tag in tags:
        for side in sides:
            print(f"== {tag} {side} ({len(months)} months from {sy}-{sm:02d})", flush=True)
            by_year: dict = {}
            for (y, m) in months:
                by_year.setdefault(y, []).append(m)
            for y, ms in by_year.items():
                year_df = None
                if not args.bi5_only:
                    try:
                        year_df = fetch_chart_year(PAIRS[tag], y, side)
                        time.sleep(2.0)
                    except Exception as e:
                        print(f"  {y}: chart-api error ({type(e).__name__}), "
                              "using bi5 for all months", flush=True)
                for m in ms:
                    out = month_file(tag, side, y, m)
                    if os.path.exists(out) and not args.force:
                        print(f"  {y}-{m:02d}: skip (exists)", flush=True)
                        continue
                    got = "insufficient"
                    if year_df is not None:
                        got = write_month(tag, side, y, m, year_df, "dukascopy",
                                          args.force)
                    if got in ("insufficient",):
                        try:
                            df = bi5_month(tag, side, y, m)
                            got = write_month(tag, side, y, m, df, "dukascopy-bi5",
                                              args.force)
                        except Exception as e:
                            print(f"  {y}-{m:02d}: bi5 error ({type(e).__name__})",
                                  flush=True)
                            got = "bi5-failed"
                    print(f"  {y}-{m:02d}: {got}", flush=True)
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
