#!/usr/bin/env python3
"""
Produce a simple holidays.csv with columns:
 date, name, is_holiday, is_after_holiday, is_early_close, is_dst_switch

Covers 2024-01-01 to 2025-12-31 with a curated set. Early close days are approximations
(Thanksgiving Friday and Christmas Eve if weekday). DST switch marks the first
trading day after the Sunday DST transition.
"""
from __future__ import annotations
import os
import csv
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

ET = ZoneInfo("America/New_York")
OUT = os.path.join("data", "reference", "holidays.csv")

HOLIDAYS = {
    date(2024,1,1):"New Year", date(2024,1,15):"MLK", date(2024,2,19):"Presidents",
    date(2024,3,29):"Good Friday", date(2024,5,27):"Memorial", date(2024,6,19):"Juneteenth",
    date(2024,7,4):"Independence", date(2024,11,28):"Thanksgiving", date(2024,12,25):"Christmas",
    date(2025,1,1):"New Year", date(2025,1,20):"MLK", date(2025,2,17):"Presidents",
    date(2025,4,18):"Good Friday", date(2025,5,26):"Memorial", date(2025,6,19):"Juneteenth",
}

DST_SUNDAYS = [date(2024,3,10), date(2024,11,3), date(2025,3,9)]

EARLY_CLOSE = set()
# Thanksgiving Friday
EARLY_CLOSE.add(date(2024,11,29))
EARLY_CLOSE.add(date(2025,11,28))
# Christmas Eve if weekday
if date(2024,12,24).weekday() < 5: EARLY_CLOSE.add(date(2024,12,24))
if date(2025,12,24).weekday() < 5: EARLY_CLOSE.add(date(2025,12,24))


def is_business_day(d: date) -> bool:
    return d.weekday() < 5 and d not in HOLIDAYS


def first_trading_day_after(d: date) -> date:
    dd = d
    while not is_business_day(dd):
        dd += timedelta(days=1)
    return dd


def main() -> int:
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    start = date(2024,1,1)
    end = date(2025,12,31)
    dst_first_trade_days = set(first_trading_day_after(s) for s in DST_SUNDAYS)

    rows = [["date","name","is_holiday","is_after_holiday","is_early_close","is_dst_switch"]]

    # Build is_after_holiday flags (next business day after each official holiday)
    after_hol = set()
    for h in HOLIDAYS:
        dd = h + timedelta(days=1)
        while not is_business_day(dd):
            dd += timedelta(days=1)
        after_hol.add(dd)

    d = start
    while d <= end:
        rows.append([
            d.isoformat(),
            HOLIDAYS.get(d, ""),
            "1" if d in HOLIDAYS else "0",
            "1" if d in after_hol else "0",
            "1" if d in EARLY_CLOSE else "0",
            "1" if d in dst_first_trade_days else "0",
        ])
        d += timedelta(days=1)

    with open(OUT, "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(rows)

    print(f"Wrote {OUT}")
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

