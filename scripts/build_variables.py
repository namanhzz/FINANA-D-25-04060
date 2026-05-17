#!/usr/bin/env python3
"""
Construct variables for ETF weekend gap analysis using only stdlib.

Inputs:
- ETF daily (cleaned & pooled): data/etf/standardized_daily/etf_pooled.csv
- BTC 1-min OHLCV (ET timestamps): data/market/btc-usd/btc_usd_1min_ohlcv.csv
  (also try market/btc-usd/btc_usd_1min_ohlcv.csv if the first path is missing)
- NAV daily per ETF: data/etf/nav/<TICKER>.csv (Date,NAV, ... with mm/dd/yyyy)

Outputs:
- data/analysis/weekend_gap_variables.csv
- output/variable_construction/<ts>/
  * qc.json (metrics, correlations, medians, flags)
  * stats_gap_by_dow.csv
  * summary.md

What we compute:
- Gap_i,t (ETF Monday open gap): ln(Open_Mon) - ln(Close_Fri)
- Weekend BTC return rW: ln(P_mon_09:30) - ln(P_fri_16:00) [primary]; alt snapshots if needed
- Premium/Discount Prem_i,t = (Close_ETF_t - NAV_i,t)/NAV_i,t
- Tracking Error TE_i,t = |(ln Close_i,t - ln Close_i,t-1) - (ln CloseBTC_t - ln CloseBTC_t-1)|
- Holiday indicators and holiday return rHol_t (Close before holiday 16:00 -> Open after 09:30)

Notes:
- We parse only the BTC minute timestamps needed (pre-compute required ET datetimes) to avoid loading entire file into memory.
"""
from __future__ import annotations
import os
import csv
import math
import json
from collections import defaultdict
from datetime import datetime, date, time, timedelta, timezone
from zoneinfo import ZoneInfo
from typing import Dict, List, Tuple, Optional, Set

ET = ZoneInfo("America/New_York")

ETF_POOLED = os.path.join("data", "etf", "standardized_daily", "etf_pooled.csv")
BTC_ET_PRI = os.path.join("data", "market", "btc-usd", "btc_usd_1min_ohlcv.csv")
BTC_ET_ALT = os.path.join("market", "btc-usd", "btc_usd_1min_ohlcv.csv")
NAV_DIR = os.path.join("data", "etf", "nav")
# Allow overriding output data path via env, and allow suffixing for forced-alt runs
OUT_DATA_DEFAULT = os.path.join("data", "analysis", "weekend_gap_variables.csv")
ETF_DAILY = os.path.join("data", "etf", "etf_daily.csv")
NAV_DAILY = os.path.join("data", "etf", "nav_daily.csv")

OUT_ROOT = os.path.join("output", "variable_construction")

SESSION_OPEN = time(9, 30)
SESSION_CLOSE = time(16, 0)

# Holiday CSV preferred paths
HOLIDAYS_CSV_ETF = os.path.join("data", "etf", "holidays.csv")
HOLIDAYS_CSV_REF = os.path.join("data", "reference", "holidays.csv")

# Default NYSE holiday closures (fallback)
DEFAULT_NYSE_HOLIDAYS = set([
    date(2024, 1, 1), date(2024, 1, 15), date(2024, 2, 19), date(2024, 3, 29),
    date(2024, 5, 27), date(2024, 6, 19), date(2024, 7, 4), date(2024, 11, 28), date(2024, 12, 25),
    date(2025, 1, 1), date(2025, 1, 20), date(2025, 2, 17), date(2025, 4, 18), date(2025, 5, 26), date(2025, 6, 19)
])

# ---------- Utilities ----------

def parse_date_yyyy_mm_dd(s: str) -> date:
    return datetime.strptime(s, "%Y-%m-%d").date()


def ln(x: float) -> float:
    return math.log(x) if x is not None and x > 0 else float("nan")


def winsorize(values: List[float], p: float = 0.01) -> List[float]:
    xs = [v for v in values if v == v]  # drop NaN
    if not xs:
        return []
    xs_sorted = sorted(xs)
    n = len(xs_sorted)
    lo = xs_sorted[int(p * n)]
    hi = xs_sorted[int((1 - p) * n) - 1] if n > 1 else xs_sorted[0]
    out = []
    for v in values:
        if v != v:
            continue
        out.append(min(max(v, lo), hi))
    return out


def pearson_corr(x: List[float], y: List[float]) -> float:
    pairs = [(a, b) for a, b in zip(x, y) if a == a and b == b]
    if len(pairs) < 2:
        return float("nan")
    xs, ys = zip(*pairs)
    mx = sum(xs) / len(xs)
    my = sum(ys) / len(ys)
    num = sum((a - mx) * (b - my) for a, b in pairs)
    denx = math.sqrt(sum((a - mx) ** 2 for a in xs))
    deny = math.sqrt(sum((b - my) ** 2 for b in ys))
    return num / (denx * deny) if denx > 0 and deny > 0 else float("nan")


def expected_trading_days(start: date, end: date) -> List[date]:
    days = []
    d = start
    while d <= end:
        if d.weekday() < 5 and d not in NYSE_HOLIDAYS:
            days.append(d)
        d += timedelta(days=1)
    return days

# ---------- Load ETF daily pooled ----------

def load_etf_pooled(path: str) -> Dict[str, Dict[date, Dict[str, float]]]:
    data: Dict[str, Dict[date, Dict[str, float]]] = defaultdict(dict)
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            d = parse_date_yyyy_mm_dd(r["date"])  # ET date
            t = r["ticker"].upper()
            data[t][d] = {
                "open": float(r["open"]),
                "high": float(r["high"]),
                "low": float(r["low"]),
                "close": float(r["close"]),
                "volume": int(float(r["volume"]))
            }
    return data

# ---------- Load ETF daily (new contract) ----------

def load_etf_daily(path: str) -> Dict[str, Dict[date, Dict[str, float]]]:
    data: Dict[str, Dict[date, Dict[str, float]]] = defaultdict(dict)
    if not os.path.exists(path):
        return data
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            d = parse_date_yyyy_mm_dd(r["date"])  # ET date
            t = r["ticker"].upper()
            # parse floats safely; blanks -> NaN
            def pf(k):
                v = r.get(k, "").strip()
                if v == "":
                    return float("nan")
                try:
                    return float(v)
                except Exception:
                    return float("nan")
            data[t][d] = {
                "open5vwap": pf("open5vwap"),
                "open_first_trade": pf("open_first_trade"),
                "close_last": pf("close_last"),
                "high_day": pf("high_day"),
                "low_day": pf("low_day"),
                "vol_shares_day": pf("vol_shares_day"),
                "vol_dollar_day": pf("vol_dollar_day"),
            }
    return data

# ---------- Load NAV daily (parity) ----------

def load_nav_daily(path: str) -> Dict[str, Dict[date, float]]:
    navs: Dict[str, Dict[date, float]] = defaultdict(dict)
    if not os.path.exists(path):
        return navs
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            try:
                d = parse_date_yyyy_mm_dd(r["date"])  # ET
            except Exception:
                continue
            t = r["ticker"].upper()
            v = r.get("nav_close", "").strip()
            try:
                navs[t][d] = float(v) if v != "" else float("nan")
            except Exception:
                continue
    return navs


# ---------- Load NAVs ----------

def load_nav_dir(nav_dir: str) -> Dict[str, Dict[date, float]]:
    navs: Dict[str, Dict[date, float]] = {}
    if not os.path.isdir(nav_dir):
        return navs
    for fn in os.listdir(nav_dir):
        if not fn.lower().endswith(".csv"):
            continue
        ticker = os.path.splitext(fn)[0].upper()
        navs[ticker] = {}
        with open(os.path.join(nav_dir, fn), "r", encoding="utf-8") as f:
            rdr = csv.reader(f)
            header = next(rdr, None)
            for row in rdr:
                if not row or len(row) < 2:
                    continue
                # e.g., "1/5/2024" and "24.95"
                try:
                    d = datetime.strptime(row[0].strip(), "%m/%d/%Y").date()
                except Exception:
                    continue
                try:
                    nav = float(row[1])
                except Exception:
                    continue
                navs[ticker][d] = nav
    return navs

# ---------- NAV scale normalization (align NAV units to price units) ----------

def compute_nav_scale_factors(etf: Dict[str, Dict[date, Dict[str, float]]], navs: Dict[str, Dict[date, float]], tol: float = 0.06, min_obs: int = 20) -> Dict[str, int]:
    """
    Detect per-ticker integer scale factors to align NAV per-share units to market close per-share units.
    If median(close_last / nav_close) is near an integer n (|median - n| <= tol) and n != 1, return n.
    This captures cases like ARKB (≈3x) and HODL (≈4x) where NAVs are reported per different share unit.
    """
    from statistics import median
    factors: Dict[str, int] = {}
    for t, nav_map in navs.items():
        et = etf.get(t, {})
        ratios: List[float] = []
        for d, nav in nav_map.items():
            if not (nav == nav) or nav <= 0:
                continue
            v = et.get(d, {})
            cl = v.get("close_last", v.get("close"))
            if cl and cl == cl and cl > 0:
                ratios.append(cl / nav)
        if len(ratios) >= min_obs:
            med = median(ratios)
            n = int(round(med))
            if n != 1 and abs(med - n) <= tol and 0 < n < 10:
                factors[t] = n
    return factors


def apply_nav_scale(navs: Dict[str, Dict[date, float]], factors: Dict[str, int]) -> Dict[str, Dict[date, float]]:
    for t, s in factors.items():
        if t not in navs:
            continue
        for d in list(navs[t].keys()):
            v = navs[t][d]
            if v == v:
                navs[t][d] = v * float(s)
    return navs

# Optional: month-level scaling to handle share-unit changes over time

def compute_nav_scale_factors_by_month(etf: Dict[str, Dict[date, Dict[str, float]]], navs: Dict[str, Dict[date, float]], tol: float = 0.06, min_obs: int = 8) -> Dict[str, Dict[str, int]]:
    """
    Compute per-ticker, per-month integer scale factors when median(close/nav) is near an integer.
    Returns mapping like { 'ARKB': { '2025-07': 5, '2024-02': 3 }, ... }.
    """
    from statistics import median
    factors: Dict[str, Dict[str, int]] = {}
    for t, nav_map in navs.items():
        et = etf.get(t, {})
        by_month: Dict[str, List[float]] = defaultdict(list)
        for d, nav in nav_map.items():
            if not (nav == nav) or nav <= 0:
                continue
            v = et.get(d, {})
            cl = v.get("close_last", v.get("close"))
            if cl and cl == cl and cl > 0:
                ym = f"{d.year:04d}-{d.month:02d}"
                by_month[ym].append(cl / nav)
        month_factors: Dict[str, int] = {}
        for ym, ratios in by_month.items():
            if len(ratios) < min_obs:
                continue
            med = median(ratios)
            n = int(round(med))
            if n != 1 and abs(med - n) <= tol and 0 < n < 10:
                month_factors[ym] = n
        if month_factors:
            factors[t] = month_factors
    return factors


def apply_nav_scale_by_month(navs: Dict[str, Dict[date, float]], factors_by_month: Dict[str, Dict[str, int]]) -> Dict[str, Dict[date, float]]:
    for t, month_map in factors_by_month.items():
        if t not in navs:
            continue
        for d in list(navs[t].keys()):
            ym = f"{d.year:04d}-{d.month:02d}"
            s = month_map.get(ym)
            if s:
                v = navs[t][d]
                if v == v:
                    navs[t][d] = v * float(s)
    return navs
# Fine-grained: date-level scaling for mid-month unit changes

def compute_nav_scale_factors_by_date(etf: Dict[str, Dict[date, Dict[str, float]]], navs: Dict[str, Dict[date, float]], tol: float = 0.06) -> Dict[str, Dict[date, int]]:
    """
    For each ticker/date where close/nav is near an integer n (n!=1), record that factor.
    """
    factors: Dict[str, Dict[date, int]] = {}
    for t, nav_map in navs.items():
        et = etf.get(t, {})
        per_date: Dict[date, int] = {}
        for d, nav in nav_map.items():
            if not (nav == nav) or nav <= 0:
                continue
            v = et.get(d, {})
            cl = v.get("close_last", v.get("close"))
            if cl and cl == cl and cl > 0:
                r = cl / nav
                n = int(round(r))
                if n != 1 and 0 < n < 10 and abs(r - n) <= tol:
                    per_date[d] = n
        if per_date:
            factors[t] = per_date
    return factors


def apply_nav_scale_by_date(navs: Dict[str, Dict[date, float]], factors_by_date: Dict[str, Dict[date, int]]) -> Dict[str, Dict[date, float]]:
    for t, dmap in factors_by_date.items():
        if t not in navs:
            continue
        for d, s in dmap.items():
            if d in navs[t]:
                v = navs[t][d]
                if v == v:
                    navs[t][d] = v * float(s)
    return navs




# ---------- BTC minute extraction ----------

def prev_trading_day(d: date, trading_set: Set[date], holidays: Set[date]) -> Optional[date]:
    dd = d - timedelta(days=1)
    while dd >= min(trading_set) if trading_set else False:
        if dd.weekday() < 5 and dd in trading_set and dd not in holidays:
            return dd
        dd -= timedelta(days=1)
    return None

def needed_btc_timestamps(etf: Dict[str, Dict[date, Dict[str, float]]], holidays: Set[date]) -> Set[datetime]:
    need: Set[datetime] = set()
    all_dates = sorted({d for t in etf.values() for d in t.keys()})
    all_set: Set[date] = set(all_dates)
    # For gaps: need prev trading day close before each Monday and Mon 09:30
    for d in all_dates:
        if d.weekday() == 0:  # Monday
            prev = prev_trading_day(d, all_set, holidays)
            if prev is not None:
                need.add(datetime.combine(prev, SESSION_CLOSE, tzinfo=ET))
                need.add(datetime.combine(d, SESSION_OPEN, tzinfo=ET))
                # alt snapshots (prev 15:55, Mon 09:35)
                need.add(datetime.combine(prev, time(15, 55), tzinfo=ET))
                need.add(datetime.combine(d, time(9, 35), tzinfo=ET))
    # For TE and holiday: need all days' 16:00 closes and 09:30 opens
    for d in all_dates:
        need.add(datetime.combine(d, SESSION_CLOSE, tzinfo=ET))
        need.add(datetime.combine(d, SESSION_OPEN, tzinfo=ET))
    return need


def read_btc_prices_for(target_times: Set[datetime], path: str) -> Dict[datetime, float]:
    prices: Dict[datetime, float] = {}
    if not os.path.exists(path):
        return prices
    target_iso = set(dt.isoformat(timespec="seconds") for dt in target_times)
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        ts_col = None
        for c in rdr.fieldnames or []:
            cl = c.strip().lower()
            if cl in ("timestamp", "ts", "time", "ts_event"):
                ts_col = c
                break
        if ts_col is None:
            ts_col = (rdr.fieldnames or [])[0]
        for r in rdr:
            ts = (r.get(ts_col) or "").strip()
            # Normalize EST/EDT label if present
            if ts.endswith(" EST") or ts.endswith(" EDT"):
                ts = ts.rsplit(" ", 1)[0]
            # Reduce to seconds precision: drop fractional seconds if present
            if "." in ts:
                try:
                    # remove fraction between '.' and timezone offset sign
                    frac_idx = ts.find('.')
                    plus_idx = ts.rfind('+')
                    minus_idx = ts.rfind('-')
                    sign_idx = max(plus_idx, minus_idx)
                    if sign_idx > frac_idx >= 0:
                        ts = ts[:frac_idx] + ts[sign_idx:]
                    else:
                        ts = ts.split('.', 1)[0]
                except Exception:
                    ts = ts.split('.', 1)[0]
            # Keep seconds-level match
            if ts in target_iso:
                try:
                    p = float(r.get("close") or r.get("price") or r.get("Close") or 0.0)
                except Exception:
                    continue
                try:
                    dt = datetime.fromisoformat(ts)
                    prices[dt] = p
                except Exception:
                    continue
    return prices

# ---------- Constructions ----------

def compute_monday_gaps(etf: Dict[str, Dict[date, Dict[str, float]]]) -> Dict[str, Dict[date, float]]:
    gaps: Dict[str, Dict[date, float]] = defaultdict(dict)
    for tkr, series in etf.items():
        dts = sorted(series.keys())
        for i in range(1, len(dts)):
            d = dts[i]
            if d.weekday() != 0:
                continue
            prev_d = dts[i-1]
            # Use immediate previous trading day (Thu if Fri is a holiday)
            mon_open = series[d].get("open5vwap", series[d].get("open"))
            prev_close = series[prev_d].get("close_last", series[prev_d].get("close"))
            if mon_open and prev_close and mon_open > 0 and prev_close > 0:
                gaps[tkr][d] = ln(mon_open) - ln(prev_close)
    return gaps


def compute_weekend_returns(mondays: List[date], btc_prices: Dict[datetime, float], use_alt: bool = False) -> Dict[date, Dict[str, float]]:
    """Compute weekend return using primary or alternative snapshots with daily-close proxy fallback.

    Primary: Fri 16:00 -> Mon 09:30
    Alt:     Fri 15:55 -> Mon 09:35
    Fallback (proxy): use Fri 16:00 -> Mon 16:00 closes with is_proxy=1 if minute snapshots missing.
    """


def compute_te_open_proxy(etf: Dict[str, Dict[date, Dict[str, float]]], wkend: Dict[date, Dict[str, float]]) -> Dict[str, Dict[date, float]]:
    """TE_open for Mondays: | (ln Open5VWAP_t - ln Close_{t-1}) - r_wkend_t |"""
    te_o: Dict[str, Dict[date, float]] = defaultdict(dict)
    for tkr, series in etf.items():
        dts = sorted(series.keys())
        for i in range(1, len(dts)):
            d = dts[i]
            if d.weekday() != 0:
                continue
            prev_d = dts[i-1]
            open5 = series[d].get("open5vwap", float('nan'))
            prev_close = series[prev_d].get("close_last", series[prev_d].get("close"))
            rW = wkend.get(d, {}).get("r_wkend", float('nan'))
            if open5 and prev_close and rW == rW and open5>0 and prev_close>0:
                te_o[tkr][d] = abs((ln(open5) - ln(prev_close)) - rW)
    return te_o

def compute_weekend_returns(mondays: List[date], btc_prices: Dict[datetime, float], use_alt: bool, all_trading: List[date], holidays: Set[date]) -> Dict[date, Dict[str, float]]:
    out: Dict[date, Dict[str, float]] = {}
    all_set = set(all_trading)
    for d in mondays:
        prev = prev_trading_day(d, all_set, holidays)
        if prev is None:
            out[d] = {"is_proxy": 0, "p_fri": float("nan"), "p_mon": float("nan"), "used_alt": 1 if use_alt else 0, "r_wkend": float("nan")}
            continue
        prev_main = datetime.combine(prev, SESSION_CLOSE, tzinfo=ET)
        mon_main = datetime.combine(d, SESSION_OPEN, tzinfo=ET)
        prev_alt = datetime.combine(prev, time(15, 55), tzinfo=ET)
        mon_alt = datetime.combine(d, time(9, 35), tzinfo=ET)

        # Select target snapshots based on variant
        prev_dt = prev_alt if use_alt else prev_main
        mon_dt = mon_alt if use_alt else mon_main

        p_prev = btc_prices.get(prev_dt)
        p_mon = btc_prices.get(mon_dt)

        is_proxy = 0
        if p_prev is None or p_mon is None:
            # Fallback to daily closes prev 16:00 -> Mon 16:00
            p_prev = btc_prices.get(prev_main)
            p_mon = btc_prices.get(datetime.combine(d, SESSION_CLOSE, tzinfo=ET))
            if p_prev is not None and p_mon is not None:
                is_proxy = 1

        rec = {
            "is_proxy": is_proxy,
            "p_fri": p_prev if p_prev is not None else float("nan"),
            "p_mon": p_mon if p_mon is not None else float("nan"),
            "used_alt": 1 if use_alt else 0,
        }
        if p_prev and p_mon and p_prev > 0 and p_mon > 0:
            rec["r_wkend"] = ln(p_mon) - ln(p_prev)
        else:
            rec["r_wkend"] = float("nan")
        out[d] = rec
    return out


def compute_btc_close_prices(all_dates: List[date], btc_prices: Dict[datetime, float]) -> Dict[date, float]:
    res: Dict[date, float] = {}
    for d in all_dates:
        dt = datetime.combine(d, SESSION_CLOSE, tzinfo=ET)
        p = btc_prices.get(dt)
        res[d] = p if p is not None else float("nan")
    return res


def compute_premium_discount(etf: Dict[str, Dict[date, Dict[str, float]]], navs: Dict[str, Dict[date, float]]) -> Dict[str, Dict[date, float]]:
    prem: Dict[str, Dict[date, float]] = defaultdict(dict)
    for tkr, series in etf.items():
        nav_map = navs.get(tkr, {})
        for d, v in series.items():
            nav = nav_map.get(d)
            if nav and nav > 0:
                close_v = v.get("close_last", v.get("close"))
                if close_v and close_v > 0:
                    prem[tkr][d] = (close_v - nav) / nav
    return prem


def compute_tracking_error(etf: Dict[str, Dict[date, Dict[str, float]]], btc_close: Dict[date, float]) -> Dict[str, Dict[date, float]]:
    te: Dict[str, Dict[date, float]] = defaultdict(dict)
    for tkr, series in etf.items():
        dts = sorted(series.keys())
        for i in range(1, len(dts)):
            d0, d1 = dts[i - 1], dts[i]
            e0 = series[d0].get("close_last", series[d0].get("close"))
            e1 = series[d1].get("close_last", series[d1].get("close"))
            b0 = btc_close.get(d0)
            b1 = btc_close.get(d1)
            if e0 and e1 and b0 and b1 and e0 > 0 and e1 > 0 and b0 > 0 and b1 > 0:
                te[tkr][d1] = abs((ln(e1) - ln(e0)) - (ln(b1) - ln(b0)))
    return te


def load_holidays_set() -> Tuple[Set[date], str]:
    """Load holiday dates from CSV if available. Returns (set, source_path_or_default)."""
    paths = [HOLIDAYS_CSV_ETF, HOLIDAYS_CSV_REF]
    for p in paths:
        if os.path.exists(p):
            try:
                hol: Set[date] = set()
                with open(p, "r", encoding="utf-8") as f:
                    rdr = csv.DictReader(f)
                    cols = [c.lower() for c in (rdr.fieldnames or [])]
                    # pick date column
                    date_col = None
                    for c in ("date", "day", "dt"):
                        if c in cols:
                            date_col = (rdr.fieldnames or [])[cols.index(c)]
                            break
                    if date_col is None:
                        date_col = (rdr.fieldnames or [])[0]
                    # determine holiday flag column if present
                    hol_col = None
                    for c in ("is_holiday", "holiday", "is_closed", "closed"):
                        if c in cols:
                            hol_col = (rdr.fieldnames or [])[cols.index(c)]
                            break
                    for r in rdr:
                        try:
                            d = parse_date_yyyy_mm_dd(r[date_col])
                        except Exception:
                            continue
                        is_h = 1
                        if hol_col is not None:
                            v = (r.get(hol_col, "") or "").strip().lower()
                            is_h = 1 if v in ("1", "true", "yes", "y", "t") else 0
                        else:
                            # If file lacks explicit flag, be conservative: treat only rows with non-empty name=holiday? try not to overflag
                            is_h = 1 if (r.get("name", "") or "").strip() != "" else 0
                        if is_h:
                            hol.add(d)
                return hol, p
            except Exception:
                pass
    return DEFAULT_NYSE_HOLIDAYS, "default"


def is_after_holiday(prev_trading: date, current: date, holidays: Set[date]) -> int:
    # If gap between prev_trading and current > 1 calendar day and any holiday lies in between
    d = prev_trading + timedelta(days=1)
    while d < current:
        if d in holidays and d.weekday() < 5:
            return 1
        d += timedelta(days=1)
    return 0


def compute_holiday_returns(all_trading: List[date], btc_prices: Dict[datetime, float], holidays: Set[date]) -> Dict[date, Dict[str, float]]:
    out: Dict[date, Dict[str, float]] = {}
    for i in range(1, len(all_trading)):
        prev_d = all_trading[i - 1]
        d = all_trading[i]
        flag = is_after_holiday(prev_trading=prev_d, current=d, holidays=holidays)
        if flag:
            p_close = btc_prices.get(datetime.combine(prev_d, SESSION_CLOSE, tzinfo=ET))
            p_open = btc_prices.get(datetime.combine(d, SESSION_OPEN, tzinfo=ET))
            r = float("nan")
            if p_close and p_open and p_close > 0 and p_open > 0:
                r = ln(p_open) - ln(p_close)
            out[d] = {"is_after_hol": 1, "r_hol": r}
        else:
            out[d] = {"is_after_hol": 0, "r_hol": float("nan")}
    # For the very first day, set default
    if all_trading:
        out.setdefault(all_trading[0], {"is_after_hol": 0, "r_hol": float("nan")})
    return out

# ---------- Main ----------

def main() -> int:
    # Prefer new daily contract; fallback to pooled standardized
    etf = load_etf_daily(ETF_DAILY) if os.path.exists(ETF_DAILY) else load_etf_pooled(ETF_POOLED)
    # NAVs: prefer parity nav_daily
    navs = load_nav_daily(NAV_DAILY) if os.path.exists(NAV_DAILY) else load_nav_dir(NAV_DIR)
    # Normalize NAV units per ticker (detect near-integer close/nav ratios)
    nav_scale_factors_by_date = compute_nav_scale_factors_by_date(etf, navs)
    if nav_scale_factors_by_date:
        navs = apply_nav_scale_by_date(navs, nav_scale_factors_by_date)
        nav_scale_factors_by_month = {}
        nav_scale_factors = {}
    else:
        nav_scale_factors_by_month = compute_nav_scale_factors_by_month(etf, navs)
        if nav_scale_factors_by_month:
            navs = apply_nav_scale_by_month(navs, nav_scale_factors_by_month)
            nav_scale_factors = {}
        else:
            nav_scale_factors = compute_nav_scale_factors(etf, navs)
            if nav_scale_factors:
                navs = apply_nav_scale(navs, nav_scale_factors)

    tickers = sorted(etf.keys())
    all_dates = sorted({d for t in etf.values() for d in t.keys()})
    # Load holidays (CSV preferred) for after-holiday detection
    holidays_set, holidays_source = load_holidays_set()

    # Prepare BTC timestamps needed and read prices
    need_times = needed_btc_timestamps(etf, holidays_set)
    btc_path = BTC_ET_PRI if os.path.exists(BTC_ET_PRI) else BTC_ET_ALT
    btc_prices = read_btc_prices_for(need_times, btc_path)

    # Constructions
    gaps = compute_monday_gaps(etf)  # per ticker, per Monday date
    mondays = sorted({d for g in gaps.values() for d in g.keys()})
    # Weekend returns: compute primary and alternative variants
    wkend_primary = compute_weekend_returns(mondays, btc_prices, use_alt=False, all_trading=all_dates, holidays=holidays_set)
    wkend_alt = compute_weekend_returns(mondays, btc_prices, use_alt=True, all_trading=all_dates, holidays=holidays_set)
    btc_close = compute_btc_close_prices(all_dates, btc_prices)
    prem = compute_premium_discount(etf, navs)
    te = compute_tracking_error(etf, btc_close)
    hol = compute_holiday_returns(all_dates, btc_prices, holidays_set)
    # Decide weekend-return variant via correlation with |Gap|
    abs_gaps_primary: List[float] = []
    abs_wk_primary: List[float] = []
    abs_wk_alt: List[float] = []
    for t in tickers:
        for d, g in gaps.get(t, {}).items():
            rw_p = wkend_primary.get(d, {}).get("r_wkend", float("nan"))
            rw_a = wkend_alt.get(d, {}).get("r_wkend", float("nan"))
            if g == g and rw_p == rw_p:
                abs_gaps_primary.append(abs(g))
                abs_wk_primary.append(abs(rw_p))
            if g == g and rw_a == rw_a:
                abs_wk_alt.append(abs(rw_a))
    corr_primary = pearson_corr(abs_gaps_primary, abs_wk_primary)
    corr_alt = pearson_corr(abs_gaps_primary, abs_wk_alt)
    # Allow forcing variant via env: FORCE_VARIANT in {"primary","alt"}; default auto-select by correlation
    import os as _os
    force_variant = (_os.environ.get("FORCE_VARIANT", "").strip().lower())
    best_variant = "primary"
    selected_wkend = wkend_primary
    corr_best = corr_primary
    if force_variant in ("primary", "alt"):
        best_variant = force_variant
        selected_wkend = wkend_alt if force_variant == "alt" else wkend_primary
        corr_best = corr_alt if force_variant == "alt" else corr_primary
    else:
        if (corr_alt == corr_alt) and (corr_primary != corr_primary or corr_alt > corr_primary):
            best_variant = "alt"
            selected_wkend = wkend_alt
            corr_best = corr_alt
    # Winsorized correlation for the selected variant
    w_abs_gaps = winsorize(abs_gaps_primary, 0.01)
    w_abs_wk_sel = winsorize(abs_wk_alt if best_variant == "alt" else abs_wk_primary, 0.01)
    corr_winsor_best = pearson_corr(w_abs_gaps, w_abs_wk_sel)
    used_proxy_count = sum(1 for d in mondays if selected_wkend.get(d, {}).get("is_proxy", 0) == 1)
    # Compute TE_open for Mondays using selected weekend variant
    te_open_map = compute_te_open_proxy(etf, selected_wkend)



    # Assemble row-wise dataset
    # Determine output data path (allow override and alt suffix) before writing
    _out_env = os.environ.get("OUT_DATA_PATH", "").strip()
    if _out_env:
        out_data_path = _out_env
    else:
        suffix = "_alt" if (force_variant if 'force_variant' in locals() else "") == "alt" else ""
        base, ext = os.path.splitext(OUT_DATA_DEFAULT)
        out_data_path = f"{base}{suffix}{ext}"

    os.makedirs(os.path.dirname(out_data_path), exist_ok=True)
    rows_out: List[List[str]] = []
    header = [
        "date","ticker","weekday","is_monday","is_after_holiday",
        "gap","abs_gap","r_wkend","abs_r_wkend","is_proxy","used_alt_snapshots",
        "prem","abs_prem","te","te_open","abs_te_open","vol_dollar_day",
        "btc_close_t","btc_close_t_minus1","btc_fri_1600_or_alt","btc_mon_0930_or_alt"
    ]

    # Collections for per-$1M cost analysis (bps and $ computed later)
    prem_mon_bps: List[float] = []
    te_mon_bps: List[float] = []
    te_open_mon_bps: List[float] = []
    monday_turnover_list: List[float] = []

    # Precompute ETF prev date per ticker
    prev_date: Dict[str, Optional[date]] = {}
    for t in tickers:
        prev_date[t] = None

    for t in tickers:
        dts = sorted(etf[t].keys())
        for d in dts:
            wd = d.weekday()
            is_mon = 1 if wd == 0 else 0
            # Base Monday gap (Fri->Mon) if available
            g = gaps.get(t, {}).get(d, float("nan"))
            # If not Monday gap, compute after-holiday first-trading-day gap for any weekday:
            # gap_after_hol = ln(Open5VWAP_t) - ln(Close_{t-1}) when current day is flagged as after-holiday
            is_after_hol = hol.get(d, {"is_after_hol": 0})["is_after_hol"]
            if not (g == g) and is_after_hol == 1:
                # Use immediate prior trading day for this ticker (tracked as prev_date[t])
                pd = prev_date[t]
                if pd:
                    o = etf[t][d].get("open5vwap", etf[t][d].get("open"))
                    cprev = etf[t][pd].get("close_last", etf[t][pd].get("close"))
                    if o and cprev and o > 0 and cprev > 0:
                        g = ln(o) - ln(cprev)
            rW = selected_wkend.get(d, {}).get("r_wkend", float("nan")) if is_mon else float("nan")
            used_alt = selected_wkend.get(d, {}).get("used_alt", 0) if is_mon else 0
            is_proxy = selected_wkend.get(d, {}).get("is_proxy", 0) if is_mon else 0
            pr = prem.get(t, {}).get(d, float("nan"))
            te_v = te.get(t, {}).get(d, float("nan"))
            te_open_v = te_open_map.get(t, {}).get(d, float("nan")) if is_mon else float("nan")
            vd = etf[t][d].get("vol_dollar_day", float("nan"))
            if is_mon == 1:
                if pr == pr:
                    prem_mon_bps.append(abs(pr) * 10000.0)
                if te_v == te_v:
                    te_mon_bps.append(abs(te_v) * 10000.0)
                if te_open_v == te_open_v:
                    te_open_mon_bps.append(abs(te_open_v) * 10000.0)
                if vd == vd:
                    monday_turnover_list.append(vd)
            btc_c_t = btc_close.get(d, float("nan"))
            pd = prev_date[t]
            btc_c_tm1 = btc_close.get(pd, float("nan")) if pd else float("nan")
            btc_fri = selected_wkend.get(d, {}).get("p_fri", float("nan")) if is_mon else float("nan")
            btc_mon = selected_wkend.get(d, {}).get("p_mon", float("nan")) if is_mon else float("nan")
            rows_out.append([
                d.isoformat(), t, str(wd), str(is_mon), str(is_after_hol),
                f"{g:.8f}" if g == g else "",
                f"{abs(g):.8f}" if g == g else "",
                f"{rW:.8f}" if rW == rW else "",
                f"{abs(rW):.8f}" if rW == rW else "",
                str(is_proxy),
                str(used_alt),
                f"{pr:.8f}" if pr == pr else "",
                f"{abs(pr):.8f}" if pr == pr else "",
                f"{te_v:.8f}" if te_v == te_v else "",
                f"{te_open_v:.8f}" if te_open_v == te_open_v else "",
                f"{abs(te_open_v):.8f}" if te_open_v == te_open_v else "",
                f"{vd:.2f}" if vd == vd else "",
                f"{btc_c_t:.2f}" if btc_c_t == btc_c_t else "",
                f"{btc_c_tm1:.2f}" if btc_c_tm1 == btc_c_tm1 else "",
                f"{btc_fri:.2f}" if btc_fri == btc_fri else "",
                f"{btc_mon:.2f}" if btc_mon == btc_mon else "",
            ])
            prev_date[t] = d



    # Determine output data path (allow override and alt suffix)
    _out_env = os.environ.get("OUT_DATA_PATH", "").strip()
    if _out_env:
        out_data_path = _out_env
    else:
        suffix = "_alt" if (force_variant if 'force_variant' in locals() else "") == "alt" else ""
        base, ext = os.path.splitext(OUT_DATA_DEFAULT)
        out_data_path = f"{base}{suffix}{ext}"
    os.makedirs(os.path.dirname(out_data_path), exist_ok=True)
    with open(out_data_path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows_out)

    # QC metrics and gap-by-DOW stats
    rep_ts = datetime.now(tz=ET).strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(OUT_ROOT, rep_ts)
    os.makedirs(out_dir, exist_ok=True)

    # Correlations computed earlier for variant selection (corr_primary, corr_alt, corr_best, corr_winsor_best)

    # DOW gap stats (Mon vs TueFri)
    # Build weekday stats per ticker using Monday weekend gaps and TueFri overnight gaps
    stats_rows = [["ticker", "weekday", "n", "median_abs_gap"]]
    from statistics import median
    for t in tickers:
        by_wd: Dict[int, List[float]] = defaultdict(list)
        dts = sorted(etf[t].keys())
        prev_d = None
        for d in dts:
            wd = d.weekday()
            if wd == 0 and d in gaps.get(t, {}):
                # Monday weekend gap as constructed earlier
                by_wd[0].append(abs(gaps[t][d]))
            elif prev_d is not None and 0 <= wd <= 4:
                # Non-Monday overnight gap: ln(Open_t) - ln(Close_{t-1})
                o = etf[t][d].get("open5vwap", etf[t][d].get("open"))
                cprev = etf[t][prev_d].get("close_last", etf[t][prev_d].get("close"))
                if o and cprev and o > 0 and cprev > 0:
                    by_wd[wd].append(abs(ln(o) - ln(cprev)))
            prev_d = d
        for wd in range(5):
            xs = by_wd.get(wd, [])
            m = median(xs) if xs else float("nan")
            stats_rows.append([t, str(wd), str(len(xs)), f"{m:.8f}" if m == m else ""])

    with open(os.path.join(out_dir, "stats_gap_by_dow.csv"), "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerows(stats_rows)

    qc = {
        "records": len(rows_out),
        "tickers": len(tickers),
        "monday_pairs": len(abs_gaps_primary),
        "corr_abs_gap_abs_rW_primary": round(corr_primary, 4) if corr_primary == corr_primary else None,
        "corr_abs_gap_abs_rW_alt": round(corr_alt, 4) if corr_alt == corr_alt else None,
        "best_variant": best_variant,
        "corr_best": round(corr_best, 4) if corr_best == corr_best else None,
        "nav_scale_factors": nav_scale_factors,
        "nav_scale_factors_by_month": nav_scale_factors_by_month,


        "corr_best_winsor01": round(corr_winsor_best, 4) if corr_winsor_best == corr_winsor_best else None,
        "nav_scale_factors_by_date_counts": {t: len(dmap) for t, dmap in (nav_scale_factors_by_date or {}).items()},

        "threshold": 0.4,
        "pass_primary": bool(corr_primary == corr_primary and corr_primary >= 0.4),
        "pass_best": bool((corr_best == corr_best and corr_best >= 0.4) or (corr_winsor_best == corr_winsor_best and corr_winsor_best >= 0.4)),
        "n_proxy": int(used_proxy_count),
        "notes": [
            "Primary snapshots: Fri 16:00 -> Mon 09:30 (ET); Alt: Fri 15:55 -> Mon 09:35",
            "If target minute missing, used daily-close proxy (Fri 16:00 -> Mon 16:00) and set is_proxy=1",
            "Winsorization at 1% tails reported only for diagnostics",
            "Cost figures are lower bounds (no quote-level spread data)"
        ]
    }

    # Monday turnover deciles (for context)
    monday_turnover: List[float] = []
    # Rulebook: record parameters and sources for reproducibility
    etf_source = ETF_DAILY if os.path.exists(ETF_DAILY) else ETF_POOLED
    nav_source = NAV_DAILY if os.path.exists(NAV_DAILY) else NAV_DIR
    # Date windows for inputs
    etf_date_min = all_dates[0].isoformat() if all_dates else None
    etf_date_max = all_dates[-1].isoformat() if all_dates else None
    nav_dates_all = sorted({d for m in navs.values() for d in m.keys()})
    nav_date_min = nav_dates_all[0].isoformat() if nav_dates_all else None
    nav_date_max = nav_dates_all[-1].isoformat() if nav_dates_all else None
    btc_dates_all = sorted({dt.date() for dt in btc_prices.keys()})
    btc_date_min = btc_dates_all[0].isoformat() if btc_dates_all else None
    btc_date_max = btc_dates_all[-1].isoformat() if btc_dates_all else None

    rulebook = {
        "session_times_et": {"open": "09:30", "close": "16:00"},
        "primary_snapshots": {"fri": "16:00", "mon": "09:30"},
        "alt_snapshots": {"fri": "15:55", "mon": "09:35"},
        "correlation_threshold": 0.4,
        "winsor_alpha": 0.01,
        "proxy_fallback": {
            "enabled": True,
            "rule": "Use Fri 16:00 -> Mon 16:00 daily closes when minute snapshots missing",
            "flag_field": "is_proxy"
        },
        "gap_definition": "ln(Open5VWAP_Mon) - ln(Close_Fri)",
        "te_definition": "abs((ln Close_t - ln Close_{t-1}) - (ln BTC_t - ln BTC_{t-1}))",
        "te_open_definition": "abs((ln Open5VWAP_t - ln Close_{t-1}) - r_wkend_t)",
        "inputs": {
            "etf_source": etf_source,
            "nav_source": nav_source,
            "btc_source": btc_path,
            "holidays_source": holidays_source
        },
        "date_windows": {
            "etf": {"min": etf_date_min, "max": etf_date_max},
            "nav": {"min": nav_date_min, "max": nav_date_max},
            "btc_minute": {"min": btc_date_min, "max": btc_date_max}
        },
        "selected_variant": best_variant,
        "forced_variant_env": force_variant if 'force_variant' in locals() else "",
        "cluster_scheme": "none",
        "notes": [
            "Cost figures are lower bounds due to absence of quote-level spread data"
        ]
    }
    with open(os.path.join(out_dir, "rulebook.json"), "w", encoding="utf-8") as f:
        json.dump(rulebook, f, indent=2)

    # Cost stats for Mondays (bps and $ per $1M)
    def _pct(vs: List[float], p: float) -> float:
        if not vs:
            return float("nan")
        xs = sorted(vs)
        idx = int(round(p * (len(xs) - 1)))
        idx = max(0, min(len(xs) - 1, idx))
        return xs[idx]
    def _mean(vs: List[float]) -> float:
        if not vs:
            return float("nan")
        return sum(vs) / len(vs)
    def _fmt(x: float, nd: int = 2) -> str:
        return f"{x:.{nd}f}" if x == x else ""

    costs = {
        "overpay_bps": prem_mon_bps,
        "te_bps": te_mon_bps,
        "te_open_bps": te_open_mon_bps,
    }
    cost_stats = {}
    for k, arr in costs.items():
        cost_stats[k] = {
            "mean": _mean(arr),
            "median": _pct(arr, 0.5),
            "p25": _pct(arr, 0.25),
            "p75": _pct(arr, 0.75),
            "p90": _pct(arr, 0.90),
        }
    # $ per $1M = bps * 100
    def bps_to_dollars(x: float) -> float:
        return x * 100.0 if x == x else float("nan")

    turnover_median = _pct(monday_turnover_list, 0.5)

    for t in tickers:
        for d in sorted(etf[t].keys()):
            if d.weekday() == 0:
                vd = etf[t][d].get("vol_dollar_day", float('nan'))
                if vd == vd:
                    monday_turnover.append(vd)
    monday_turnover.sort()
    deciles_rows = [["decile","pct","value"]]
    if monday_turnover:
        n = len(monday_turnover)
        for k in range(1,10):
            idx = max(0, min(n-1, int(round(k/10*n))-1))
            deciles_rows.append([str(k), f"{k*10}", f"{monday_turnover[idx]:.2f}"])
    with open(os.path.join(out_dir, "monday_turnover_deciles.csv"), "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows(deciles_rows)


    with open(os.path.join(out_dir, "qc.json"), "w", encoding="utf-8") as f:
        json.dump(qc, f, indent=2)

    # Summary markdown
    md = []
    md.append("# Weekend Gap Variable Construction Summary")
    md.append("")
    md.append(f"Variables CSV: {out_data_path}")
    md.append(f"Tickers: {len(tickers)} | Records: {len(rows_out)}")
    md.append("")
    md.append("## Key QC Metrics")
    md.append(f"- Corr(|Gap|, |r^Wkend|) primary: {qc['corr_abs_gap_abs_rW_primary']}")
    md.append(f"- Corr(|Gap|, |r^Wkend|) alt (15:55/09:35): {qc['corr_abs_gap_abs_rW_alt']}")
    md.append(f"- Best variant: {qc['best_variant']} | Corr_best: {qc['corr_best']} | Winsor01: {qc['corr_best_winsor01']}")
    md.append("")

    md.append("## Per-$1M Cost Analysis (Mondays)")
    md.append("Figures shown in basis points (bps) and $ per $1M notional. Log-return metrics converted to bps by ×10,000.")

    def _tbl_for(metric_name: str, key: str) -> List[str]:
        s = cost_stats[key]
        row_bps = f"| bps | {_fmt(s['median'])} | {_fmt(s['mean'])} | {_fmt(s['p25'])} | {_fmt(s['p75'])} | {_fmt(s['p90'])} |"
        row_usd = f"| $/$1M | {_fmt(bps_to_dollars(s['median']))} | {_fmt(bps_to_dollars(s['mean']))} | {_fmt(bps_to_dollars(s['p25']))} | {_fmt(bps_to_dollars(s['p75']))} | {_fmt(bps_to_dollars(s['p90']))} |"
        lines = [
            f"### {metric_name}",
            "| unit | median | mean | p25 | p75 | p90 |",
            "|---|---:|---:|---:|---:|---:|",
            row_bps,
            row_usd,
            "",
        ]
        return lines

    md.extend(_tbl_for("Overpay (|Premium| at Monday close)", "overpay_bps"))
    md.extend(_tbl_for("TE shortfall (TE on Monday close-to-close)", "te_bps"))
    md.extend(_tbl_for("Opening stress (TE_open on Monday open)", "te_open_bps"))

    md.append("## Turnover context")
    md.append(f"- Monday turnover deciles written to: {os.path.join(out_dir, 'monday_turnover_deciles.csv')}")
    md.append(f"- Monday turnover median (across all tickers): {_fmt(turnover_median, 2)}")
    md.append("")

    md.append("## Notes")
    md.extend([f"- {n}" for n in qc["notes"]])
    # Also record sources and variant in summary
    md.append("")
    md.append("## Run configuration")
    md.append(f"- ETF source: {etf_source}")
    md.append(f"- NAV source: {nav_source}")
    md.append(f"- BTC source: {btc_path}")
    md.append(f"- Holidays source: {holidays_source}")
    md.append(f"- Selected variant: {best_variant}")

    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")

    print("Outputs:")
    try:
        print(f"  Variables: {out_data_path}")
    except Exception:
        print("  Variables: <path unavailable>")
    print(f"  Reports: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

