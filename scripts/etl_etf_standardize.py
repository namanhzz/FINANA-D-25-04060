#!/usr/bin/env python3
"""
ETF data standardization & cleaning pipeline (no external deps).

Inputs (if present):
- raw/etf/utc_1m/*.csv  (UTC 1-minute intraday)
- data/etf/et_1m/*.csv  (ET 1-minute intraday, already converted)

Outputs:
- data/etf/standardized_daily/<TICKER>.csv  with columns:
  date(YYYY-MM-DD, ET), ticker, open, high, low, close, volume(int)
- data/etf/standardized_daily/etf_pooled.csv  pooled across passing tickers
- output/etf_clean/<ts>/*.json|.md reports

Steps implemented:
- Step 2: Unified schema (aggregate intraday to daily in ET)
- Step 3: Adjusted close handling (only if adj_close is present; otherwise skipped)
- Step 4: Cleaning rules (invalid rows, IPO window, late_open days)
- Step 5: Coverage QC between 2024-01-11 and 2025-06-30 (>=85%)
- Step 6: Reporting per step

Assumptions:
- Market session considered 09:30:00 to 16:00:00 ET inclusive for daily aggregation
- Listing date approximated by first trading date encountered in input
"""
from __future__ import annotations
import os
import csv
import json
from dataclasses import dataclass, asdict
from datetime import datetime, timezone, time, date, timedelta
from zoneinfo import ZoneInfo
from typing import Dict, List, Tuple, Optional

ET = ZoneInfo("America/New_York")

IN_UTC_DIR = os.path.join("raw", "etf", "utc_1m")
IN_ET_DIR = os.path.join("data", "etf", "et_1m")
OUT_DIR = os.path.join("data", "etf", "standardized_daily")
REPORT_DIR = os.path.join("output", "etf_clean")

SESSION_OPEN = time(9, 30)
SESSION_CLOSE = time(16, 0)
LATE_OPEN_CUTOFF = time(9, 35)

COVERAGE_START = date(2024, 1, 11)
COVERAGE_END = date(2025, 6, 30)
COVERAGE_MIN_PCT = 85.0

# NYSE holiday closures (subset adequate for COVERAGE range)
NYSE_HOLIDAYS = set([
    date(2024, 1, 1),   # New Year's Day
    date(2024, 1, 15),  # MLK Day
    date(2024, 2, 19),  # Presidents' Day
    date(2024, 3, 29),  # Good Friday
    date(2024, 5, 27),  # Memorial Day
    date(2024, 6, 19),  # Juneteenth
    date(2024, 7, 4),   # Independence Day
    date(2024, 9, 2),   # Labor Day (out of our end range, but harmless)
    date(2024, 11, 28), # Thanksgiving
    date(2024, 12, 25), # Christmas
    date(2025, 1, 1),
    date(2025, 1, 20),
    date(2025, 2, 17),
    date(2025, 4, 18),
    date(2025, 5, 26),
    date(2025, 6, 19),
])

@dataclass
class DayBar:
    d: date
    ticker: str
    open: float
    high: float
    low: float
    close: float
    volume: int

@dataclass
class TickerReport:
    ticker: str
    source: str
    rows_read: int = 0
    rows_invalid: int = 0
    days_late_open: int = 0
    ipo_days_dropped: int = 0
    daily_rows_kept: int = 0
    coverage_expected: int = 0
    coverage_actual: int = 0
    coverage_pct: float = 0.0
    coverage_pass: bool = False
    adjusted: bool = False
    adjust_failed: bool = False
    notes: List[str] = None

    def to_dict(self):
        d = asdict(self)
        d["notes"] = self.notes or []
        return d


def _list_csvs(dir_path: str) -> List[str]:
    if not os.path.isdir(dir_path):
        return []
    return [os.path.join(dir_path, f) for f in os.listdir(dir_path) if f.lower().endswith(".csv")]


def _parse_float(x: str) -> Optional[float]:
    try:
        v = float(x)
        return v
    except Exception:
        return None


def _parse_int(x: str) -> Optional[int]:
    try:
        return int(float(x))
    except Exception:
        return None


def expected_trading_days(start: date, end: date) -> List[date]:
    days = []
    d = start
    while d <= end:
        if d.weekday() < 5 and d not in NYSE_HOLIDAYS:
            days.append(d)
        d += timedelta(days=1)
    return days


def parse_timestamp_et(ts_str: str) -> datetime:
    # Accept ISO UTC with Z or ET with offset/labels; convert to aware ET
    try:
        if ts_str.endswith("Z"):
            # UTC
            dt_utc = datetime.fromisoformat(ts_str.replace("Z", "+00:00"))
            return dt_utc.astimezone(ET)
        # Some files add a label like " EST" at the end -> strip label
        if ts_str.endswith(" EST") or ts_str.endswith(" EDT"):
            ts_str = ts_str.rsplit(" ", 1)[0]
        dt_any = datetime.fromisoformat(ts_str)
        if dt_any.tzinfo is None:
            # assume ET if not provided
            return dt_any.replace(tzinfo=ET)
        return dt_any.astimezone(ET)
    except Exception:
        # last resort: try to trim fractional seconds to 6 or 0
        if "." in ts_str:
            base, frac = ts_str.split(".", 1)
            frac = ''.join(ch for ch in frac if ch.isdigit())
            for n in (6, 3, 0):
                try:
                    s = base + ("." + frac[:n] if n > 0 else "")
                    if ts_str.endswith("Z"):
                        s += "+00:00"
                    dt_any = datetime.fromisoformat(s)
                    return (dt_any.replace(tzinfo=timezone.utc) if ts_str.endswith("Z") else dt_any).astimezone(ET)
                except Exception:
                    pass
        raise


def process_ticker(path: str, ticker: str) -> Tuple[List[DayBar], TickerReport]:
    src = os.path.basename(os.path.dirname(path))
    rep = TickerReport(ticker=ticker, source=src, notes=[])
    # Group minute bars per ET date
    per_day: Dict[date, List[Tuple[datetime, float, float, float, float, int]]] = {}

    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        fields = [c.strip().lower() for c in rdr.fieldnames or []]
        has_adj = "adj_close" in fields
        rep.adjusted = False
        for row in rdr:
            rep.rows_read += 1
            ts_raw = row.get("ts_event") or row.get("timestamp") or row.get("time")
            if not ts_raw:
                rep.rows_invalid += 1
                continue
            try:
                dt_et = parse_timestamp_et(ts_raw)
            except Exception:
                rep.rows_invalid += 1
                continue
            o = _parse_float(row.get("open", ""))
            h = _parse_float(row.get("high", ""))
            l = _parse_float(row.get("low", ""))
            c = _parse_float(row.get("close", ""))
            v = _parse_int(row.get("volume", ""))
            if None in (o, h, l, c, v):
                rep.rows_invalid += 1
                continue
            if o > h or l > h or v <= 0:
                rep.rows_invalid += 1
                continue
            # If adj_close present, compute ratio; adjust intraday OHLC accordingly
            if has_adj:
                adj = _parse_float(row.get("adj_close", ""))
                if adj is None or c == 0:
                    rep.adjust_failed = True
                    rep.notes.append("adjust: missing adj_close or zero close")
                    # Mark failure and stop using this ticker in pooled dataset later
                else:
                    ratio = adj / c
                    o, h, l, c = o * ratio, h * ratio, l * ratio, c * ratio
                    rep.adjusted = True
            d = dt_et.date()
            per_day.setdefault(d, []).append((dt_et, o, h, l, c, v))

    # Build daily bars per day, applying late_open rule and session window
    daily: List[DayBar] = []
    for d, rows in sorted(per_day.items()):
        # Keep only regular session minutes
        sess = [(t, o, h, l, c, v) for (t, o, h, l, c, v) in rows if SESSION_OPEN <= t.timetz().replace(tzinfo=None) <= SESSION_CLOSE]
        if not sess:
            continue
        first_bar = min(sess, key=lambda x: x[0])
        if first_bar[0].timetz().replace(tzinfo=None) > LATE_OPEN_CUTOFF:
            rep.days_late_open += 1
            rep.notes.append(f"late_open {d.isoformat()} first={first_bar[0].timetz()} > 09:35:00")
            continue
        # Aggregate
        sess_sorted = sorted(sess, key=lambda x: x[0])
        open_px = sess_sorted[0][1]
        close_px = sess_sorted[-1][4]
        high_px = max(x[2] for x in sess_sorted)
        low_px = min(x[3] for x in sess_sorted)
        vol = sum(x[5] for x in sess_sorted)
        daily.append(DayBar(d=d, ticker=ticker, open=open_px, high=high_px, low=low_px, close=close_px, volume=vol))

    # Drop first 10 trading sessions (IPO window)
    daily.sort(key=lambda b: b.d)
    if len(daily) >= 10:
        rep.ipo_days_dropped = 10
        daily = daily[10:]

    rep.daily_rows_kept = len(daily)
    return daily, rep


def write_standardized_csv(ticker: str, bars: List[DayBar]) -> str:
    os.makedirs(OUT_DIR, exist_ok=True)
    out_path = os.path.join(OUT_DIR, f"{ticker}.csv")
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "ticker", "open", "high", "low", "close", "volume"])
        for b in bars:
            w.writerow([b.d.isoformat(), b.ticker, f"{b.open:.6f}", f"{b.high:.6f}", f"{b.low:.6f}", f"{b.close:.6f}", int(b.volume)])
    return out_path


def coverage_qc(dates_present: List[date]) -> Tuple[int, int, float]:
    expected = expected_trading_days(COVERAGE_START, COVERAGE_END)
    present_set = set([d for d in dates_present if COVERAGE_START <= d <= COVERAGE_END])
    exp = len(expected)
    act = len(present_set)
    pct = (act / exp * 100.0) if exp > 0 else 0.0
    return exp, act, pct


def main() -> int:
    ts = datetime.now(tz=ET).strftime("%Y%m%d_%H%M%S")
    rep_dir = os.path.join(REPORT_DIR, ts)
    os.makedirs(rep_dir, exist_ok=True)

    # Discover input files (prefer ET directory if present, else UTC)
    # Prefer UTC intraday inputs if both exist; convert to ET internally
    in_paths = _list_csvs(IN_UTC_DIR) or _list_csvs(IN_ET_DIR)
    tickers = []
    for p in sorted(in_paths):
        t = os.path.splitext(os.path.basename(p))[0].upper()
        tickers.append((t, p))

    step_reports = {
        "schema": {},
        "adjust": {},
        "clean": {},
        "coverage": {},
        "excluded": {},
    }

    pooled_rows: List[List[str]] = []
    pooled_tickers: List[str] = []

    for ticker, path in tickers:
        daily, trep = process_ticker(path, ticker)
        # Coverage
        exp, act, pct = coverage_qc([b.d for b in daily])
        trep.coverage_expected = exp
        trep.coverage_actual = act
        trep.coverage_pct = round(pct, 2)
        trep.coverage_pass = pct >= COVERAGE_MIN_PCT
        # Exclusion logic for Step 3 failures
        if trep.adjust_failed:
            step_reports["excluded"][ticker] = {"reason": "adjust_failed"}
        if not trep.coverage_pass:
            step_reports["excluded"].setdefault(ticker, {})["coverage"] = trep.coverage_pct
        # Write per-ticker output regardless; pooled includes only passing
        out_path = write_standardized_csv(ticker, daily)
        # Collect reports
        step_reports["schema"][ticker] = {"out": out_path}
        step_reports["adjust"][ticker] = {"adjusted": trep.adjusted, "adjust_failed": trep.adjust_failed}
        step_reports["clean"][ticker] = {
            "rows_read": trep.rows_read,
            "rows_invalid": trep.rows_invalid,
            "days_late_open": trep.days_late_open,
            "ipo_days_dropped": trep.ipo_days_dropped,
            "daily_rows_kept": trep.daily_rows_kept,
            "notes": trep.notes,
        }
        step_reports["coverage"][ticker] = {
            "expected": trep.coverage_expected,
            "actual": trep.coverage_actual,
            "pct": trep.coverage_pct,
            "pass": trep.coverage_pass,
        }
        # Add to pooled only if passes all criteria
        if trep.coverage_pass and not trep.adjust_failed:
            pooled_tickers.append(ticker)
            with open(out_path, "r", encoding="utf-8") as f:
                rdr = csv.DictReader(f)
                for r in rdr:
                    pooled_rows.append([r["date"], r["ticker"], r["open"], r["high"], r["low"], r["close"], r["volume"]])

    # Write pooled dataset
    os.makedirs(OUT_DIR, exist_ok=True)
    pooled_path = os.path.join(OUT_DIR, "etf_pooled.csv")
    with open(pooled_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["date", "ticker", "open", "high", "low", "close", "volume"])
        pooled_rows.sort(key=lambda r: (r[1], r[0]))
        w.writerows(pooled_rows)

    # Write reports
    with open(os.path.join(rep_dir, "schema_report.json"), "w", encoding="utf-8") as f:
        json.dump(step_reports["schema"], f, indent=2)
    with open(os.path.join(rep_dir, "adjust_report.json"), "w", encoding="utf-8") as f:
        json.dump(step_reports["adjust"], f, indent=2)
    with open(os.path.join(rep_dir, "clean_report.json"), "w", encoding="utf-8") as f:
        json.dump(step_reports["clean"], f, indent=2)
    with open(os.path.join(rep_dir, "coverage_report.json"), "w", encoding="utf-8") as f:
        json.dump(step_reports["coverage"], f, indent=2)
    with open(os.path.join(rep_dir, "excluded.json"), "w", encoding="utf-8") as f:
        json.dump(step_reports["excluded"], f, indent=2)

    # Summary markdown
    summary_md = ["# ETF Cleaning Summary", "", f"Tickers processed: {len(tickers)}", f"Pooled tickers: {len(pooled_tickers)}"]
    if step_reports["excluded"]:
        summary_md += ["", "## Exclusions", "", "Ticker | Reason", "---|---"]
        for t, info in step_reports["excluded"].items():
            reason = ", ".join([f"{k}:{v}" for k, v in info.items()]) if info else "unspecified"
            summary_md.append(f"{t} | {reason}")
    with open(os.path.join(rep_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(summary_md) + "\n")

    print("Outputs:")
    print(f"  Pooled: {pooled_path}")
    print(f"  Reports: {rep_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

