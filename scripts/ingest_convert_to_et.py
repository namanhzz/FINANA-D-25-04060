#!/usr/bin/env python3
"""
Convert ts_event timestamps from UTC/offset to Eastern Time (America/New_York)
for the 11 Bitcoin ETF CSVs. Updates files in place, preserving all other
columns exactly and keeping original fractional seconds (nanoseconds) as-is.

- Detects timestamps like: 2024-01-11T09:01:00.000000000Z or with +HH:MM/-HH:MM
- Writes: ISO-8601 local ET time with numeric offset and EST/EDT suffix, e.g.:
  2024-01-11T04:01:00.000000000-05:00 EST

Usage:
  python ingest_convert_to_et.py             # process default 11 ETF files
  python ingest_convert_to_et.py <paths...>  # process given CSV paths
"""
from __future__ import annotations
import os
import re
import sys
import argparse
from datetime import datetime, timezone, timedelta
from zoneinfo import ZoneInfo
from typing import Iterable, List, Tuple

ET = ZoneInfo("America/New_York")
# Regex to capture: base datetime, optional .fraction, timezone (Z or ±HH:MM)
TS_RE = re.compile(r"^(?P<base>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?P<frac>\.\d+)?(?P<tz>Z|[\+\-]\d{2}:?\d{2})?$")

def parse_utc(ts: str) -> tuple[datetime, str]:
    """Parse an ISO-ish timestamp into a UTC-aware datetime and return (dt, frac_str).
    Keeps the fractional seconds (including leading '.') to reattach later.
    """
    ts = ts.strip()
    m = TS_RE.match(ts)
    if not m:
        raise ValueError(f"Unrecognized timestamp format: {ts}")
    base = m.group("base")
    frac = m.group("frac") or ""
    tz = m.group("tz") or "Z"

    # Build datetime for the seconds component only
    dt_seconds = datetime.strptime(base, "%Y-%m-%dT%H:%M:%S")
    # Normalize timezone to UTC
    if tz == "Z":
        aware = dt_seconds.replace(tzinfo=timezone.utc)
    else:
        # tz like +HH:MM or -HH:MM (maybe without colon per regex)
        tz_clean = tz
        if len(tz_clean) >= 6 and tz_clean[3] == ":":
            sign = 1 if tz_clean[0] == "+" else -1
            hours = int(tz_clean[1:3])
            minutes = int(tz_clean[4:6])
        else:
            # handle formats like +hhmm (e.g., +0500)
            sign = 1 if tz_clean[0] == "+" else -1
            hours = int(tz_clean[1:3])
            minutes = int(tz_clean[3:5])
        offset = timedelta(hours=hours, minutes=minutes) * sign
        aware = dt_seconds.replace(tzinfo=timezone(offset))
    # Convert to UTC
    dt_utc = aware.astimezone(timezone.utc)
    return dt_utc, frac


def to_et_string(dt_utc: datetime, frac: str) -> str:
    """Convert UTC datetime to ET string with frac and EST/EDT suffix and numeric offset."""
    dt_et = dt_utc.astimezone(ET)
    # Offset like -05:00 or -04:00
    offset_td = dt_et.utcoffset() or timedelta(0)
    total_minutes = int(offset_td.total_seconds() // 60)
    sign = "+" if total_minutes >= 0 else "-"
    total_minutes = abs(total_minutes)
    hh = total_minutes // 60
    mm = total_minutes % 60
    offset_str = f"{sign}{hh:02d}:{mm:02d}"
    abbr = dt_et.tzname() or "ET"
    return f"{dt_et.strftime('%Y-%m-%dT%H:%M:%S')}{frac}{offset_str} {abbr}"


def _normalize_frac(frac: str, force_nanos: bool) -> str:
    """Return a fractional seconds string beginning with '.' and up to 9 digits.
    If force_nanos is True and no fraction provided, use .000000000.
    If fewer than 9 digits, right-pad with zeros to 9.
    If more than 9, truncate to 9.
    """
    if not frac:
        return ".000000000" if force_nanos else ""
    if frac[0] != '.':
        return frac  # unexpected; leave as-is
    digits = frac[1:]
    if not digits:
        return ".000000000" if force_nanos else frac
    if len(digits) >= 9:
        return "." + digits[:9]
    return "." + digits.ljust(9, '0') if force_nanos else frac


def process_file(path: str, force_nanos: bool = False) -> tuple[str, int]:
    temp_path = path + ".tmp"
    converted = 0
    with open(path, "r", encoding="utf-8", newline="") as src, open(temp_path, "w", encoding="utf-8", newline="") as dst:
        first = src.readline()
        if not first:
            dst.write("")
            return path, 0
        # Write header unchanged
        dst.write(first)
        for line in src:
            # Keep line endings consistent by stripping and re-adding \n
            ln = line.rstrip("\r\n")
            if not ln:
                dst.write("\n")
                continue
            # Split only on the first comma
            idx = ln.find(',')
            if idx == -1:
                # Unexpected line; write back as-is
                dst.write(line)
                continue
            ts_raw = ln[:idx]
            rest = ln[idx:]
            try:
                dt_utc, frac = parse_utc(ts_raw)
                frac = _normalize_frac(frac, force_nanos)
                ts_et = to_et_string(dt_utc, frac)
                dst.write(ts_et + rest + "\n")
                converted += 1
            except Exception:
                # If parsing fails, write original line back unchanged
                dst.write(line)
    # Replace original file
    os.replace(temp_path, path)
    return path, converted

# --- Verification helpers ---
ET_OUTPUT_RE = re.compile(r"^(?P<base>\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})(?P<frac>\.\d+)?(?P<offset>[\+\-]\d{2}:\d{2})\s+(?P<abbr>[A-Z]{3})$")

def parse_et_output(ts: str) -> Tuple[str, str, str]:
    """Return (base, offset, abbr) from formatted ET timestamp string."""
    m = ET_OUTPUT_RE.match(ts.strip())
    if not m:
        raise ValueError(f"Unrecognized ET output format: {ts}")
    return m.group("base"), m.group("offset"), m.group("abbr")


def verify_dst_samples() -> None:
    """Verify known DST boundaries for 2024 and 2025 using UTC instants."""
    checks = [
        ("Before 2024 DST start", datetime(2024, 3, 10, 6, 59, tzinfo=timezone.utc), "EST", "-05:00"),
        ("After 2024 DST start",  datetime(2024, 3, 10, 7, 1,  tzinfo=timezone.utc), "EDT", "-04:00"),
        ("Before 2024 DST end",   datetime(2024, 11, 3, 5, 59, tzinfo=timezone.utc), "EDT", "-04:00"),
        ("After 2024 DST end",    datetime(2024, 11, 3, 7, 1,  tzinfo=timezone.utc), "EST", "-05:00"),
        ("Before 2025 DST start", datetime(2025, 3, 9, 6, 59, tzinfo=timezone.utc), "EST", "-05:00"),
        ("After 2025 DST start",  datetime(2025, 3, 9, 7, 1,  tzinfo=timezone.utc), "EDT", "-04:00"),
        ("Before 2025 DST end",   datetime(2025, 11, 2, 5, 59, tzinfo=timezone.utc), "EDT", "-04:00"),
        ("After 2025 DST end",    datetime(2025, 11, 2, 7, 1,  tzinfo=timezone.utc), "EST", "-05:00"),
    ]
    print("DST boundary checks (UTC -> ET):")
    for label, dt_utc, exp_abbr, exp_offset in checks:
        dt_et = dt_utc.astimezone(ET)
        offset_td = dt_et.utcoffset() or timedelta(0)
        total_minutes = int(offset_td.total_seconds() // 60)
        sign = "+" if total_minutes >= 0 else "-"
        total_minutes = abs(total_minutes)
        hh = total_minutes // 60
        mm = total_minutes % 60
        got_offset = f"{sign}{hh:02d}:{mm:02d}"
        got_abbr = dt_et.tzname()
        ok = (got_offset == exp_offset and got_abbr == exp_abbr)
        print(f"  - {label}: got {got_offset} {got_abbr}  expected {exp_offset} {exp_abbr}  => {'OK' if ok else 'MISMATCH'}")


def verify_files(files: List[str]) -> None:
    print("\nSampling first and last rows from files to confirm offsets:")
    for p in files:
        if not os.path.exists(p):
            print(f"  [skip] {p} (not found)")
            continue
        with open(p, "r", encoding="utf-8") as f:
            header = f.readline()
            first = None
            last = None
            for line in f:
                if not first:
                    first = line.rstrip("\r\n")
                last = line.rstrip("\r\n")
        def show(ts_line: str) -> str:
            idx = ts_line.find(',')
            if idx == -1:
                return "(no data)"
            ts = ts_line[:idx]
            try:
                base, offset, abbr = parse_et_output(ts)
                return f"{base} {offset} {abbr}"
            except Exception:
                return ts
        print(f"  {p}:")
        print(f"    first: {show(first) if first else '(no data)'}")
        print(f"    last:  {show(last) if last else '(no data)'}")


def resolve_default_files() -> List[str]:
    base = os.path.join("data", "etf", "et_1m")
    return [
        os.path.join(base, fn)
        for fn in (
            "ARKB.csv","BITB.csv","BRRR.csv","BTCO.csv","BTCW.csv",
            "DEFI.csv","EZBC.csv","FBTC.csv","GBTC.csv","HODL.csv","IBIT.csv",
        )
    ]


def main(argv: List[str]) -> int:
    parser = argparse.ArgumentParser(description="Convert ts_event timestamps to ET and/or verify DST handling.")
    parser.add_argument("paths", nargs="*", help="CSV paths to process (defaults to the 11 ETF files)")
    parser.add_argument("--verify", action="store_true", help="Verify DST transition handling and sample file offsets; no conversion")
    parser.add_argument("--force-nanos", action="store_true", help="If set, ensure output timestamps have 9 fractional digits even if input had none")
    args = parser.parse_args(argv[1:])

    files = args.paths if args.paths else resolve_default_files()

    if args.verify:
        verify_dst_samples()
        verify_files(files)
        return 0

    total = 0
    for p in files:
        if not os.path.exists(p):
            print(f"WARN: File not found: {p}")
            continue
        path, n = process_file(p, force_nanos=args.force_nanos)
        print(f"Converted {n} rows in {path}")
        total += n
    print(f"Total rows converted: {total}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))

