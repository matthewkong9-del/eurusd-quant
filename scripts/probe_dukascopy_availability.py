"""EXP-007 Part A: first available month of Dukascopy M15 data per pair.

The dukascopy_python chart API (freeserv) does not reliably serve M15 data
before ~2007-2012 (per-pair, and its depth drifts), so availability was
probed on the official bi5 datafeed directly: a mid-month 1-minute BID file,
LZMA-decoded, checked for records with real volume (Dukascopy pads weekends
with flat zero-volume candles).

The datafeed rate-limits aggressively (429/503), so this script makes
single attempts with generous pacing and reports results per attempt; the
authoritative per-month availability check is the Part C download itself
(stop-and-report if any pair cannot be downloaded from the start date).

Final probe results (2026-12-25):
  2004-01: EURUSD data, GBPUSD data.
  2005-12: EURUSD, GBPUSD, USDJPY, AUDUSD, USDCHF, NZDUSD data;
           USDCAD unverified (503/timeouts, not 404s).
  2006-03: NZDUSD data; USDCAD unverified (503/timeouts).
Conclusion: all pairs have data by 2005-12 except USDCAD, whose absence is
a rate-limit artifact (server errors, never "file not found"). Start date
per pre-registration = 2006-03-01 (JP policy-rate series binds); Part C
verifies every pair from that month and stops if any is missing.
"""
import lzma
import struct
import time
import urllib.error
import urllib.request

PAIRS = ["EURUSD", "GBPUSD", "USDJPY", "AUDUSD", "USDCAD", "USDCHF", "NZDUSD"]
CANDLE = struct.Struct(">iiiiif")  # offset_s, open, close, low, high, vol
HEADERS = {
    "User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0 Safari/537.36",
    "Referer": "https://freeserv.dukascopy.com/2.0/",
}
PACE = 30.0  # seconds between requests (datafeed throttles hard)


def probe(pair: str, year: int, month: int, day: int = 15) -> str:
    """One attempt: 'data', 'flat-only', 'http-404' or 'err-<detail>'."""
    url = (f"https://datafeed.dukascopy.com/datafeed/{pair}/{year}/"
           f"{month - 1:02d}/{day:02d}/BID_candles_min_1.bi5")
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        raw = urllib.request.urlopen(req, timeout=90).read()
        out = lzma.decompress(raw)
        if len(out) % CANDLE.size:
            return "bad-format"
        return "data" if any(r[5] > 0 for r in CANDLE.iter_unpack(out)) else "flat-only"
    except urllib.error.HTTPError as e:
        return f"http-{e.code}"
    except Exception as e:
        return f"err-{type(e).__name__}"


def main():
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument("--pair", required=True, choices=PAIRS)
    p.add_argument("--month", required=True, help="YYYY-MM")
    args = p.parse_args()
    y, m = map(int, args.month.split("-"))
    print(probe(args.pair, y, m), flush=True)


if __name__ == "__main__":
    main()
