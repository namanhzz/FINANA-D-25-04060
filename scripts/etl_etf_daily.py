#!/usr/bin/env python3
"""
Build standardized ETF daily panel from 1-min ET intraday bars.

Inputs per-ticker: data/etf/et_1m/<TICKER>.csv
Expected columns (case-insensitive subset handled):
- ts_event (ET timestamp string, may include ' EST'/' EDT')
- open, high, low, close, volume

Session: 09:30:00–16:00:00 ET (baseline; early-close detection not yet implemented -> is_early_close=0)

Outputs:
- data/etf/etf_daily.csv with columns:
  date,ticker,open5vwap,open_first_trade,close_last,high_day,low_day,
  vol_shares_day,vol_dollar_day,is_monday,is_after_holiday,is_dst_switch,is_early_close,
  open_missing_flag,late_open_flag,halt_flag
- output/etl/<ts>/etf_daily_report.json

Notes:
- VWAP over first 5 minutes uses minute close as proxy for price (no tick-level data).
- is_after_holiday/is_dst_switch sourced from data/reference/holidays.csv if present; otherwise computed from built-in lists.
"""
from __future__ import annotations
import os
import csv
import json
from collections import defaultdict
from datetime import datetime, date, time, timedelta
from zoneinfo import ZoneInfo
from typing import Dict, List, Tuple

ET = ZoneInfo("America/New_York")
ROOT_INTR = os.path.join("data", "etf", "et_1m")
OUT_DAILY = os.path.join("data", "etf", "etf_daily.csv")
HOLI_CSV = os.path.join("data", "reference", "holidays.csv")
OUT_ROOT = os.path.join("output", "etl")
SESSION_OPEN = time(9,30)
SESSION_CLOSE = time(16,0)

# Built-in holidays and DST switches (minimal, 2024–2025)
HOLIDAYS = {
    date(2024,1,1):"New Year", date(2024,1,15):"MLK", date(2024,2,19):"Presidents",
    date(2024,3,29):"Good Friday", date(2024,5,27):"Memorial", date(2024,6,19):"Juneteenth",
    date(2024,7,4):"Independence", date(2024,11,28):"Thanksgiving", date(2024,12,25):"Christmas",
    date(2025,1,1):"New Year", date(2025,1,20):"MLK", date(2025,2,17):"Presidents",
    date(2025,4,18):"Good Friday", date(2025,5,26):"Memorial", date(2025,6,19):"Juneteenth",
}
DST_SWITCHES = {date(2024,3,10):"DST start", date(2024,11,3):"DST end", date(2025,3,9):"DST start"}


def parse_ts_et(s: str) -> datetime:
    s = s.strip()
    if s.endswith(" EST") or s.endswith(" EDT"):
        s = s.rsplit(" ",1)[0]
    # Trim possible nanoseconds
    if ".000000000" in s:
        s = s.replace(".000000000", "")
    try:
        return datetime.fromisoformat(s)
    except Exception:
        # Fallback: strip timezone name remnants
        return datetime.fromisoformat(s.split()[0])


def load_holidays() -> Tuple[Dict[date,int], Dict[date,int], Dict[date,int], Dict[date,int]]:
    is_hol: Dict[date,int] = defaultdict(int)
    is_dst_first_trade: Dict[date,int] = defaultdict(int)
    is_after_hol: Dict[date,int] = defaultdict(int)
    is_early_close: Dict[date,int] = defaultdict(int)
    if os.path.exists(HOLI_CSV):
        with open(HOLI_CSV, "r", encoding="utf-8") as f:
            rdr = csv.DictReader(f)
            rows = list(rdr)
            for r in rows:
                d = datetime.strptime(r["date"], "%Y-%m-%d").date()
                if r.get("is_holiday") in ("1","true","True"): is_hol[d]=1
                if r.get("is_dst_switch") in ("1","true","True"): is_dst_first_trade[d]=1
                if r.get("is_after_holiday") in ("1","true","True"): is_after_hol[d]=1
                if r.get("is_early_close") in ("1","true","True"): is_early_close[d]=1
            return is_hol, is_after_hol, is_dst_first_trade, is_early_close
    # Fallback compute minimal
    for d, _ in HOLIDAYS.items():
        is_hol[d]=1
    # Mark first trading day after DST switch (typically Monday following Sunday switch)
    for sw in DST_SWITCHES:
        # First trading day after switch: same day if weekday and not holiday else next weekday
        dd = sw
        while dd.weekday()>=5 or dd in HOLIDAYS:
            dd += timedelta(days=1)
        is_dst_first_trade[dd]=1
    # After-holiday: next weekday
    for h in HOLIDAYS:
        dd = h + timedelta(days=1)
        while dd.weekday()>=5 or dd in HOLIDAYS:
            dd += timedelta(days=1)
        is_after_hol[dd]=1
    # No explicit early-close info in fallback
    return is_hol, is_after_hol, is_dst_first_trade, is_early_close


def process_ticker(path: str, ticker: str, holidays) -> List[List[str]]:
    is_hol, is_after_hol, is_dst_first, is_early_close_map = holidays
    rows: List[List[str]] = []
    # collect per date minute bars
    by_date: Dict[date, List[Tuple[datetime,float,float,float,float,float]]] = defaultdict(list)
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        cols = {c.lower():c for c in rdr.fieldnames or []}
        ts_col = cols.get("ts_event") or next(iter(rdr.fieldnames))
        for r in rdr:
            ts = parse_ts_et(r[ts_col])
            px_o = float(r.get(cols.get("open","open")) or 0.0)
            px_h = float(r.get(cols.get("high","high")) or 0.0)
            px_l = float(r.get(cols.get("low","low")) or 0.0)
            px_c = float(r.get(cols.get("close","close")) or 0.0)
            vol  = float(r.get(cols.get("volume","volume")) or 0.0)
            if ts.tzinfo is None:
                ts = ts.replace(tzinfo=ET)
            # Keep all minutes; we'll filter session later
            by_date[ts.date()].append((ts, px_o, px_h, px_l, px_c, vol))
    for d in sorted(by_date.keys()):
        minutes = [m for m in by_date[d] if SESSION_OPEN <= m[0].timetz().replace(tzinfo=None) <= SESSION_CLOSE]
        minutes.sort(key=lambda x: x[0])
        # metrics
        first5 = [m for m in minutes if time(9,30) <= m[0].time() <= time(9,34)]
        vol5 = sum(m[5] for m in first5)
        vwap5 = (sum(m[4]*m[5] for m in first5)/vol5) if vol5>0 else float("nan")
        # first valid trade >=09:30
        first_valid = next((m for m in minutes if m[5]>0 and m[4]>0), None)
        open_first = first_valid[1] if first_valid else float("nan")
        # last valid <=16:00
        last_valid = next((m for m in reversed(minutes) if m[5]>0 and m[4]>0), None)
        close_last = last_valid[4] if last_valid else float("nan")
        high_day = max((m[2] for m in minutes), default=float("nan"))
        low_day  = min((m[3] for m in minutes), default=float("nan"))
        vol_sh = sum(m[5] for m in minutes)
        vol_dol = sum(m[4]*m[5] for m in minutes)
        open_missing_flag = 1 if vol5 == 0 else 0
        late_open_flag = 0
        if first_valid:
            if first_valid[0].time() > time(9,35):
                late_open_flag = 1
        rows.append([
            d.isoformat(), ticker,
            f"{vwap5:.8f}" if vwap5==vwap5 else "",
            f"{open_first:.8f}" if open_first==open_first else "",
            f"{close_last:.8f}" if close_last==close_last else "",
            f"{high_day:.8f}" if high_day==high_day else "",
            f"{low_day:.8f}" if low_day==low_day else "",
            str(int(vol_sh)),
            f"{vol_dol:.2f}",
            "1" if d.weekday()==0 else "0",
            "1" if is_after_hol.get(d,0)==1 else "0",
            "1" if is_dst_first.get(d,0)==1 else "0",
            "1" if is_early_close_map.get(d,0)==1 else "0",
            str(open_missing_flag),
            str(late_open_flag),
            "0"  # halt_flag placeholder
        ])
    return rows


def main() -> int:
    holidays = load_holidays()
    tickers = [os.path.splitext(f)[0].upper() for f in os.listdir(ROOT_INTR) if f.lower().endswith('.csv')]
    header = [
        "date","ticker","open5vwap","open_first_trade","close_last","high_day","low_day",
        "vol_shares_day","vol_dollar_day","is_monday","is_after_holiday","is_dst_switch","is_early_close",
        "open_missing_flag","late_open_flag","halt_flag"
    ]
    os.makedirs(os.path.dirname(OUT_DAILY), exist_ok=True)
    rows_all: List[List[str]] = []
    counts = {"tickers": len(tickers), "rows": 0}
    for t in sorted(tickers):
        path = os.path.join(ROOT_INTR, f"{t}.csv")
        if not os.path.exists(path):
            continue
        rows = process_ticker(path, t, holidays)
        rows_all.extend(rows)
    rows_all.sort(key=lambda r: (r[1], r[0]))
    with open(OUT_DAILY, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows_all)
    counts["rows"] = len(rows_all)
    # Report
    ts = datetime.now(tz=ET).strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "etf_daily_report.json"), "w", encoding="utf-8") as f:
        json.dump(counts, f, indent=2)
    print("Outputs:")
    print(f"  ETF daily: {OUT_DAILY}")
    print(f"  Report: {os.path.join(out_dir, 'etf_daily_report.json')}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

