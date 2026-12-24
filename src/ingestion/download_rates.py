"""EXP-007 Part A: official monthly central-bank policy rates (BIS dataset).

Preferred source per pre-registration: the BIS central bank policy rates
dataset (https://www.bis.org/statistics/cbpol/cbpol.xlsx, monthly, end of
period). As of 2026-12 the BIS statistics service returns 404/503 for the
static file and its SDMX API ("Application is not available"), so this
script falls back to the Internet Archive snapshot of the same BIS file
(web.archive.org, snapshot 2024-07-10), which covers 2004-01..2023-12 in
full. The retrieval method is logged.

Rules:
- The raw file is saved byte-for-byte unchanged under data/raw/rates/.
- Each run appends one record to data/raw/rates/rates_download_log.csv
  (source URL, bytes, sha256, rows written).
- The parsed tidy CSV (data/raw/rates/bis_policy_rates_monthly.csv) contains
  ONLY months 2004-01..2023-12 (asserted) - nothing from 2024 onward is
  ever loaded by research code.
"""
import argparse
import csv
import hashlib
import io
import os
import re
import urllib.request
import zipfile
from datetime import datetime, timedelta, timezone

LIVE_URL = "https://www.bis.org/statistics/cbpol/cbpol.xlsx"
ARCHIVE_URL = ("https://web.archive.org/web/20240710084156id_/"
               "https://www.bis.org/statistics/cbpol/cbpol.xlsx")
RAW_OUT = "data/raw/rates/cbpol.xlsx"
TIDY_OUT = "data/raw/rates/bis_policy_rates_monthly.csv"
LOG_FILE = "data/raw/rates/rates_download_log.csv"

SERIES = {  # BIS column -> currency
    "C": "AU", "F": "CA", "G": "CH", "P": "GB",
    "Y": "JP", "AG": "NZ", "AS": "US", "AT": "XM",
}
SERIES_NAMES = {
    "AU": "Central bank policy rates - Australia",
    "CA": "Central bank policy rates - Canada",
    "CH": "Central bank policy rates - Switzerland",
    "GB": "Central bank policy rates - United Kingdom",
    "JP": "Central bank policy rates - Japan",
    "NZ": "Central bank policy rates - New Zealand",
    "US": "Central bank policy rates - United States",
    "XM": "Central bank policy rates - Euro area",
}
MONTHS = [(2004, 1), (2023, 12)]  # inclusive range kept in the tidy file


def fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def download() -> tuple[bytes, str]:
    for url in (LIVE_URL, ARCHIVE_URL):
        try:
            data = fetch(url)
            if data[:2] == b"PK" and len(data) > 50000:  # a real xlsx
                return data, url
            print(f"WARN {url}: not a valid xlsx ({len(data)} bytes), trying next")
        except Exception as e:
            print(f"WARN {url}: {e}, trying next")
    raise RuntimeError("BIS policy rates could not be downloaded (live + archive)")


def excel_serial_to_date(v: str) -> datetime:
    serial = float(v)
    return datetime(1899, 12, 30) + timedelta(days=serial)


def parse_monthly_sheet(raw: bytes) -> dict:
    """Parse the 'Monthly Series' sheet -> {datetime: {ccy: rate|None}}."""
    z = zipfile.ZipFile(io.BytesIO(raw))
    wb = z.read("xl/workbook.xml").decode()
    sheets = re.findall(r'<sheet name="([^"]+)"', wb)
    sheet_file = "xl/worksheets/sheet%d.xml" % (sheets.index("Monthly Series") + 1)
    shared = re.findall(r"<t[^>]*>([^<]*)</t>", z.read("xl/sharedStrings.xml").decode())
    xml = z.read(sheet_file).decode()
    rows = re.findall(r"<row[^>]*>(.*?)</row>", xml, re.S)
    out = {}
    for r in rows:
        cells = {}
        for m in re.finditer(r'<c r="([A-Z]+)(\d+)"[^>]*>(?:<v>([^<]*)</v>)?', r):
            col, _rownum, v = m.groups()
            if v is not None:
                cells[col] = shared[int(v)] if 't="s"' in m.group(0) else v
        period = cells.get("A")
        if not period or period == "Period":
            continue
        try:
            date = excel_serial_to_date(period)
        except ValueError:
            continue
        row = {}
        for col, ccy in SERIES.items():
            v = cells.get(col, "")
            if v == "":
                row[ccy] = None
            else:
                try:
                    row[ccy] = float(v)
                except ValueError:
                    row[ccy] = None  # header/metadata row: treat as absent
        if all(r is None for r in row.values()):
            continue  # skip rows with no numeric data for our 8 series
        out[(date.year, date.month)] = row
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--force", action="store_true",
                   help="Re-download even if the raw file exists.")
    args = p.parse_args()

    os.makedirs(os.path.dirname(RAW_OUT), exist_ok=True)
    if os.path.exists(RAW_OUT) and not args.force:
        raw = open(RAW_OUT, "rb").read()
        source_url = "existing file on disk (not re-downloaded)"
    else:
        raw, source_url = download()
        with open(RAW_OUT, "wb") as f:
            f.write(raw)

    sha = hashlib.sha256(raw).hexdigest()
    monthly = parse_monthly_sheet(raw)

    start, end = datetime(*MONTHS[0], 1), datetime(*MONTHS[1], 28)
    months = []
    d = start
    while d <= end:
        months.append(d)
        if d.month == 12:
            d = d.replace(year=d.year + 1, month=1)
        else:
            d = d.replace(month=d.month + 1)
    assert months[0] == datetime(2004, 1, 1) and months[-1] == datetime(2023, 12, 1)

    with open(TIDY_OUT, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["month"] + list(SERIES.values()))
        for m in months:
            row = monthly.get((m.year, m.month), {})
            w.writerow([m.strftime("%Y-%m")] + [row.get(c) for c in SERIES.values()])

    log_rec = {
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": "BIS central bank policy rates",
        "source_url": source_url,
        "local_file": RAW_OUT,
        "bytes": len(raw),
        "sha256": sha,
        "months_written": len(months),
        "note": ("retrieved from Internet Archive because the BIS statistics "
                 "service is unavailable" if source_url == ARCHIVE_URL else ""),
    }
    header_needed = not os.path.exists(LOG_FILE)
    with open(LOG_FILE, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(log_rec))
        if header_needed:
            w.writeheader()
        w.writerow(log_rec)

    print(f"Raw saved: {RAW_OUT} ({len(raw)} bytes, sha256 {sha[:16]}...)")
    print(f"Source: {source_url}")
    print(f"Tidy saved: {TIDY_OUT} ({len(months)} months, 2004-01..2023-12)")
    print()
    print("| currency | first month | last month | missing months 2004-01..2023-12 |")
    print("|---|---|---|---|")
    for ccy in SERIES.values():
        vals = [monthly.get((m.year, m.month), {}).get(ccy) for m in months]
        present = [m for m, v in zip(months, vals) if v is not None]
        missing = [m.strftime("%Y-%m") for m, v in zip(months, vals) if v is None]
        if present:
            print(f"| {ccy} | {present[0]:%Y-%m} | {present[-1]:%Y-%m} | "
                  f"{len(missing)} ({', '.join(missing[:6])}{'...' if len(missing) > 6 else ''}) |")
        else:
            print(f"| {ccy} | none | none | ALL |")
    print()
    print("Sanity checks (month-end, percent):")
    for label, m, ccy, known in [
        ("USD 2007-07", datetime(2007, 7, 1), "US", "~5.25"),
        ("USD 2021-12", datetime(2021, 12, 1), "US", "~0.125/0.25"),
        ("EUR 2007-07", datetime(2007, 7, 1), "XM", "MRR 4.00 / DFR 3.25"),
        ("EUR 2021-12", datetime(2021, 12, 1), "XM", "MRR 0.00 / DFR -0.50"),
        ("GBP 2007-12", datetime(2007, 12, 1), "GB", "~5.50"),
        ("GBP 2021-12", datetime(2021, 12, 1), "GB", "~0.10"),
        ("JPY 2007-12", datetime(2007, 12, 1), "JP", "~0.50"),
        ("JPY 2021-12", datetime(2021, 12, 1), "JP", "~-0.10"),
        ("AUD 2007-12", datetime(2007, 12, 1), "AU", "~6.75"),
        ("AUD 2021-12", datetime(2021, 12, 1), "AU", "~0.10"),
        ("CAD 2007-12", datetime(2007, 12, 1), "CA", "~4.25"),
        ("CAD 2021-12", datetime(2021, 12, 1), "CA", "~0.25"),
        ("CHF 2007-12", datetime(2007, 12, 1), "CH", "~2.75"),
        ("CHF 2021-12", datetime(2021, 12, 1), "CH", "~-0.75"),
        ("NZD 2007-12", datetime(2007, 12, 1), "NZ", "~8.25"),
        ("NZD 2021-12", datetime(2021, 12, 1), "NZ", "~0.75"),
    ]:
        v = monthly.get((m.year, m.month), {}).get(ccy)
        print(f"  {label}: {v} (known {known})")


if __name__ == "__main__":
    main()
