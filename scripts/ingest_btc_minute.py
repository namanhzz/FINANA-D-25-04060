#!/usr/bin/env python3
"""
Fetch BTC-USD 1-minute OHLCV data from the CoinDesk Data API and export to CSV.

- Endpoint family (per docs): https://developers.coindesk.com/documentation/data-api/spot
  Historical OHLCV+ Minute: /spot/v1/historical/minutes
- Base URL: https://data-api.coindesk.com
- Auth header: Authorization: Apikey <YOUR_API_KEY>

Notes/assumptions:
- We use market=CCCAGG (CoinDesk/CCData aggregated spot market) to represent an aggregate BTC-USD.
  If you prefer a specific exchange, change MARKET to e.g. "COINBASE" or another supported market.
- We request groups=OHLCV and aggregate=1 minute.
- The API typically supports limit and to_ts (UNIX seconds) for pagination. We iterate backwards
  from the end toward the start using chunks, then sort ascending for CSV output.
- The script is robust to API rate limiting (429) and 5xx with exponential backoff, and attempts to
  adapt the requested chunk size if the API rejects the limit.
- Input time window (ET) is converted to UTC.

Outputs:
- CSV with columns: timestamp,open,high,low,close,volume (timestamp is ISO8601 UTC, e.g. 2024-01-11T05:00:00Z)

Run:
  python ingest_btc_minute.py
"""
from __future__ import annotations
import csv
import json
import sys
import time
import math
import os
import typing as t
from datetime import datetime, timezone
from zoneinfo import ZoneInfo
from urllib import request, parse, error

# ========================= User-configurable constants =========================
API_KEY = os.environ.get("COINDESK_API_KEY", "")
if not API_KEY:
    raise SystemExit(
        "COINDESK_API_KEY environment variable is required. "
        "Obtain a key at https://developers.coindesk.com/ and set it before running. "
        "PowerShell:  $env:COINDESK_API_KEY = '<your_key>'    "
        "bash:        export COINDESK_API_KEY=<your_key>"
    )
BASE_URL = "https://data-api.coindesk.com/spot/v1/historical/minutes"
MARKET = "coinbase"         # specific spot market; e.g., coinbase, binance, kraken (must be lowercase per API)
INSTRUMENT = "BTC-USD"      # pair format per docs: BASE-QUOTE
GROUPS = "OHLCV"            # request only OHLCV to keep payload smaller
AGGREGATE = 1               # 1-minute bars
FILL = "true"               # backfill missing minutes
RESPONSE_FORMAT = "JSON"
MAPPING_PRIORITY = "CHECK_MAPPED_FIRST"
APPLY_MAPPING = "true"

# Requested Eastern Time window from the prompt
START_ET = datetime(2024, 1, 11, 0, 0, 0, tzinfo=ZoneInfo("America/New_York"))
END_ET   = datetime(2025, 7, 31, 23, 59, 0, tzinfo=ZoneInfo("America/New_York"))

# Effective end is min(requested end, now)
NOW_UTC = datetime.now(timezone.utc)

# CSV output path (save under project structure)
CSV_PATH = os.path.join("market", "btc-usd", "btc_usd_1min_ohlcv.csv")

# Initial chunk size in minutes. The API commonly supports up to ~2000 per request.
# The code will auto-reduce this if the API rejects the limit.
INITIAL_LIMIT = 2000
MIN_LIMIT = 200

# Rate limit/backoff settings
MAX_RETRIES = 6
BASE_BACKOFF_SECONDS = 1.0
MAX_BACKOFF_SECONDS = 60.0
REQUEST_DELAY_SECONDS = 0.0  # add a fixed delay between successful requests if needed

# =================================================================================

class ApiError(Exception):
    pass


def to_unix_seconds(dt: datetime) -> int:
    return int(dt.timestamp())


def iso_utc(ts: t.Union[int, float]) -> str:
    # Support both seconds and milliseconds
    if ts > 1e12:  # ms
        ts /= 1000.0
    return datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def iso_et(ts: t.Union[int, float]) -> str:
    """Return ISO8601 string in America/New_York with offset, e.g. 2024-01-11T00:00:00-05:00.
    Supports seconds or milliseconds epoch input.
    """
    if ts > 1e12:  # milliseconds
        ts /= 1000.0
    dt_utc = datetime.fromtimestamp(ts, tz=timezone.utc)
    dt_et = dt_utc.astimezone(ZoneInfo("America/New_York"))
    return dt_et.isoformat(timespec="seconds")



def build_query(limit: int, to_ts: int) -> str:
    params = {
        "market": MARKET,
        "instrument": INSTRUMENT,
        "groups": GROUPS,
        "aggregate": str(AGGREGATE),
        "fill": FILL,
        "response_format": RESPONSE_FORMAT,
        "mapping_priority": MAPPING_PRIORITY,
        "apply_mapping": APPLY_MAPPING,
        # Pagination controls (typical for historical endpoints)
        "limit": str(limit),
        "to_ts": str(to_ts),
    }
    return parse.urlencode(params)


def http_get_json(url: str, headers: dict[str, str]) -> dict:
    req = request.Request(url, headers=headers, method="GET")
    last_exc: Exception | None = None
    backoff = BASE_BACKOFF_SECONDS
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            with request.urlopen(req, timeout=60) as resp:
                status = resp.getcode()
                body = resp.read().decode("utf-8", errors="replace")
                if status == 200:
                    try:
                        return json.loads(body)
                    except json.JSONDecodeError as je:
                        raise ApiError(f"Failed to parse JSON (status 200): {je}\nBody head: {body[:200]}")
                elif status in (429, 500, 502, 503, 504):
                    # Rate limit or transient server error -> backoff and retry
                    retry_after = resp.headers.get("Retry-After")
                    reset_hdr = resp.headers.get("X-RateLimit-Reset") or resp.headers.get("X-Ratelimit-Reset")
                    wait_s: float | None = None
                    if retry_after:
                        try:
                            wait_s = float(retry_after)
                        except ValueError:
                            wait_s = None
                    if wait_s is None and reset_hdr:
                        try:
                            reset_epoch = int(reset_hdr)
                            now_epoch = int(time.time())
                            wait_s = max(0, reset_epoch - now_epoch)
                        except ValueError:
                            wait_s = None
                    if wait_s is None:
                        wait_s = min(MAX_BACKOFF_SECONDS, backoff)
                    if attempt < MAX_RETRIES:
                        print(f"[{attempt}/{MAX_RETRIES}] HTTP {status}. Retrying after {wait_s:.1f}s...", flush=True)
                        time.sleep(wait_s)
                        backoff *= 2
                        continue
                    else:
                        raise ApiError(f"HTTP {status} after {attempt} attempts. Body: {body[:300]}")
                else:
                    raise ApiError(f"HTTP {status}. Body: {body[:300]}")
        except error.HTTPError as he:
            # HTTPError still has status and body
            status = he.code
            body = he.read().decode("utf-8", errors="replace") if he.fp else ""
            if status in (429, 500, 502, 503, 504) and attempt < MAX_RETRIES:
                # Similar backoff logic
                retry_after = he.headers.get("Retry-After") if he.headers else None
                wait_s = None
                if retry_after:
                    try:
                        wait_s = float(retry_after)
                    except ValueError:
                        wait_s = None
                if wait_s is None:
                    wait_s = min(MAX_BACKOFF_SECONDS, backoff)
                print(f"[{attempt}/{MAX_RETRIES}] HTTPError {status}. Retrying after {wait_s:.1f}s...", flush=True)
                time.sleep(wait_s)
                backoff *= 2
                continue
            raise ApiError(f"HTTPError {status}: {body[:300]}")
        except error.URLError as ue:
            last_exc = ue
            if attempt < MAX_RETRIES:
                print(f"[{attempt}/{MAX_RETRIES}] URLError: {ue}. Retrying after {backoff:.1f}s...", flush=True)
                time.sleep(min(MAX_BACKOFF_SECONDS, backoff))
                backoff *= 2
                continue
            raise ApiError(f"URLError after {attempt} attempts: {ue}")
        except Exception as e:
            last_exc = e
            if attempt < MAX_RETRIES:
                print(f"[{attempt}/{MAX_RETRIES}] Exception: {e}. Retrying after {backoff:.1f}s...", flush=True)
                time.sleep(min(MAX_BACKOFF_SECONDS, backoff))
                backoff *= 2
                continue
            raise
    assert False, f"Unreachable; last exception: {last_exc}"


def extract_candles(payload: dict) -> list[dict]:
    """
    Attempt to extract the list of candles from the API response.
    This function is defensive to small schema variations. It tries a few common layouts.
    Expected final fields per item (case-insensitive variants handled): timestamp/time, open, high, low, close, volume.
    """
    # Common patterns: top-level { "Data": { "Data": [ { ... } ] } } or { "Data": [ ... ] } or { "data": [ ... ]}
    candidates: list | None = None
    for key in ("Data", "data"):
        if key in payload:
            inner = payload[key]
            if isinstance(inner, dict):
                for key2 in ("Data", "data", "result", "Result"):
                    if key2 in inner and isinstance(inner[key2], list):
                        candidates = inner[key2]
                        break
                if candidates is None and isinstance(inner, dict):
                    # Some endpoints put list directly under Data
                    for v in inner.values():
                        if isinstance(v, list):
                            candidates = v
                            break
            elif isinstance(inner, list):
                candidates = inner
    if candidates is None:
        # last resort: find first array of dicts
        for v in payload.values():
            if isinstance(v, list) and (len(v) == 0 or isinstance(v[0], dict)):
                candidates = v
                break
    if candidates is None:
        raise ApiError(f"Could not locate candles array in payload keys={list(payload.keys())}")
    # Normalize each candle to expected schema
    norm: list[dict] = []
    for it in candidates:
        if not isinstance(it, dict):
            continue
        # Timestamp: check common keys
        ts = None
        for k in ("time", "timestamp", "TIMESTAMP", "TS", "T", "ts"):
            if k in it:
                ts = it[k]
                break
        if ts is None:
            # Some group structures nest under ID or TIME group
            tgroup = it.get("ID") or it.get("Time") or it.get("TIME")
            if isinstance(tgroup, dict):
                for k in ("TIMESTAMP", "timestamp", "time", "TS", "T", "ts"):
                    if k in tgroup:
                        ts = tgroup[k]
                        break
        # OHLCV: try common keys and fallbacks
        getv = lambda keys: next((it[k] for k in keys if k in it), None)
        o = getv(["open", "OPEN", "o", "O"]) or (it.get("OHLCV", {}) if isinstance(it.get("OHLCV"), dict) else {}).get("OPEN")
        h = getv(["high", "HIGH", "h", "H"]) or (it.get("OHLCV", {}) if isinstance(it.get("OHLCV"), dict) else {}).get("HIGH")
        l = getv(["low", "LOW", "l", "L"]) or (it.get("OHLCV", {}) if isinstance(it.get("OHLCV"), dict) else {}).get("LOW")
        c = getv(["close", "CLOSE", "c", "C"]) or (it.get("OHLCV", {}) if isinstance(it.get("OHLCV"), dict) else {}).get("CLOSE")
        v = getv(["volume", "VOLUME", "v", "V", "VOLUME_TOTAL", "volume_total"]) or \
            (it.get("OHLCV", {}) if isinstance(it.get("OHLCV"), dict) else {}).get("VOLUME")
        if ts is None or any(x is None for x in (o, h, l, c, v)):
            # skip incomplete row
            continue
        try:
            ts_int = int(ts)
        except Exception:
            # maybe float string
            ts_int = int(float(ts))
        try:
            row = {
                "timestamp": iso_et(ts_int),
                "open": float(o),
                "high": float(h),
                "low": float(l),
                "close": float(c),
                "volume": float(v),
                "ts": ts_int,  # keep raw for sorting/dedup
            }
            # Basic validation
            for k in ("open", "high", "low", "close", "volume"):
                val = row[k]
                if not math.isfinite(val):
                    raise ValueError(f"Non-finite {k}")
            norm.append(row)
        except Exception:
            # Skip row if casting fails
            continue
    return norm


def fetch_chunk(limit: int, to_ts: int) -> tuple[list[dict], int | None]:
    """Fetch one chunk ending at to_ts inclusive. Returns (candles, earliest_ts_in_chunk).
    earliest_ts_in_chunk is None if no data returned.
    """
    headers = {
        "Authorization": f"Apikey {API_KEY}",
        "Accept": "application/json",
    }
    url = f"{BASE_URL}?{build_query(limit=limit, to_ts=to_ts)}"
    payload = http_get_json(url, headers=headers)
    candles = extract_candles(payload)
    if not candles:
        return [], None
    # Sort by ts ascending within the chunk

    # Resume support: if CSV exists, continue from the last timestamp + 60s
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    append_mode = False
    last_ts_utc = _read_last_csv_ts_utc(CSV_PATH)
    if last_ts_utc is not None:
        new_start = max(start_ts, last_ts_utc + 60)
        if new_start != start_ts:
            print(
                "Resume: existing CSV ends at "
                f"{datetime.fromtimestamp(last_ts_utc, tz=timezone.utc).isoformat(timespec='seconds')}Z; "
                f"resuming from {datetime.fromtimestamp(new_start, tz=timezone.utc).isoformat(timespec='seconds')}Z",
                flush=True,
            )
            start_ts = new_start
            append_mode = True

    candles.sort(key=lambda r: r["ts"])  # ascending
    return candles, candles[0]["ts"]


def _read_last_csv_ts_utc(path: str) -> int | None:
    """Read the last non-empty data row's timestamp from an existing CSV and return UTC epoch seconds.
    The CSV's first column is an ET ISO8601 timestamp with offset (e.g., 2024-01-11T00:00:00-05:00).
    Returns None if file missing or unreadable.
    """
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            size = f.tell()
            if size == 0:
                return None
            # Read up to last 64KB
            read_size = min(65536, size)
            f.seek(size - read_size)
            tail = f.read(read_size)
        lines = tail.splitlines()
        # Walk backwards to find last non-empty, non-header line
        for i in range(len(lines) - 1, -1, -1):
            try:
                line = lines[i].decode("utf-8", errors="ignore").strip()
            except Exception:
                continue
            if not line:
                continue
            if line.lower().startswith("timestamp,"):
                # header reached without data
                return None
            parts = line.split(",")
            if not parts:
                continue
            ts_str = parts[0].strip()
            try:
                dt_et = datetime.fromisoformat(ts_str)
                if dt_et.tzinfo is None:
                    # assume ET if missing tzinfo
                    dt_et = dt_et.replace(tzinfo=ZoneInfo("America/New_York"))
                ts_utc = int(dt_et.astimezone(timezone.utc).timestamp())
                return ts_utc
            except Exception:
                continue
        return None
    except FileNotFoundError:
        return None
    except Exception:
        return None


def main() -> int:
    # Determine effective window
    start_utc = START_ET.astimezone(timezone.utc)
    end_utc = min(END_ET.astimezone(timezone.utc), NOW_UTC)
    start_ts = to_unix_seconds(start_utc)
    end_ts = to_unix_seconds(end_utc)
    print(f"Requested window ET: {START_ET} -> {END_ET}")
    print(f"Effective window UTC: {start_utc} -> {end_utc} (now={NOW_UTC})")

    # Ensure output directory exists and set up resume if CSV already exists
    os.makedirs(os.path.dirname(CSV_PATH), exist_ok=True)
    append_mode = False
    last_ts_utc = _read_last_csv_ts_utc(CSV_PATH)
    if last_ts_utc is not None:
        new_start = max(start_ts, last_ts_utc + 60)
        if new_start != start_ts:
            print(
                "Resume: existing CSV ends at "
                f"{datetime.fromtimestamp(last_ts_utc, tz=timezone.utc).isoformat(timespec='seconds')}Z; "
                f"resuming from {datetime.fromtimestamp(new_start, tz=timezone.utc).isoformat(timespec='seconds')}Z",
                flush=True,
            )
            start_ts = new_start
            append_mode = True


    # Iterate backwards from end_ts to start_ts
    all_rows: list[dict] = []
    seen_ts: set[int] = set()

    current_to = end_ts
    limit = INITIAL_LIMIT

    while current_to >= start_ts:
        try:
            rows, earliest = fetch_chunk(limit=limit, to_ts=current_to)
        except ApiError as e:
            # Try reducing limit on known 4xx/validation failures
            msg = str(e)
            if "limit" in msg.lower() and limit > MIN_LIMIT:
                new_limit = max(MIN_LIMIT, limit // 2)
                print(f"API rejected limit={limit}. Reducing to {new_limit} and retrying...", flush=True)
                limit = new_limit
                time.sleep(1.0)
                continue
            raise

        if not rows:
            # No more data or gap; move window backward conservatively
            current_to -= limit * 60  # step back by the limit window in seconds
            print(f"No data returned. Stepping back to to_ts={current_to}", flush=True)
            if current_to < start_ts:
                break
            time.sleep(REQUEST_DELAY_SECONDS)
            continue

        # Filter to only within [start_ts, end_ts]
        added = 0
        for r in rows:
            ts = r["ts"]
            if ts < start_ts or ts > end_ts:
                continue
            if ts not in seen_ts:
                seen_ts.add(ts)
                all_rows.append(r)
                added += 1
        print(f"Fetched {len(rows)} rows (added {added}) for window ending at {current_to}", flush=True)

        # Prepare for next loop: step to just before earliest ts in this batch
        earliest_ts = rows[0]["ts"]
        if earliest_ts <= start_ts:
            break
        current_to = earliest_ts - 60  # previous minute
        time.sleep(REQUEST_DELAY_SECONDS)

    if not all_rows:
        print("No data collected for the requested window.", file=sys.stderr)
        return 2

    # Sort globally by timestamp ascending and write CSV
    all_rows.sort(key=lambda r: r["ts"])  # ascending

    # Validate monotonic timestamps and non-empty columns
    last_ts = None
    for r in all_rows:
        ts = r["ts"]
        if last_ts is not None and ts <= last_ts:
            print(f"Warning: non-increasing timestamp detected at {ts}", file=sys.stderr)
        last_ts = ts

    # Write or append CSV with ET timestamps
    file_exists = os.path.exists(CSV_PATH)
    mode = "a" if append_mode and file_exists else "w"
    with open(CSV_PATH, mode, newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if mode == "w":
            w.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        for r in all_rows:
            w.writerow([
                iso_et(r["ts"]),
                f"{r['open']:.8f}",
                f"{r['high']:.8f}",
                f"{r['low']:.8f}",
                f"{r['close']:.8f}",
                f"{r['volume']:.8f}",
            ])

    action = "Appended" if mode == "a" else "Wrote"
    print(f"{action} {len(all_rows)} rows to {CSV_PATH}")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except KeyboardInterrupt:
        print("Interrupted.")
        raise SystemExit(130)

