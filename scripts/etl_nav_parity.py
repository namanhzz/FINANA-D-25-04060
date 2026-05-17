#!/usr/bin/env python3
"""
Build NAV parity table with proxying/interpolation rules.

Inputs:
- Raw per-ticker NAV CSVs: data/etf/nav/<TICKER>.csv with columns like: Date,NAV
- BTC minute prices in ET: data/market/btc-usd/btc_usd_1min_ohlcv.csv (or market/btc-usd/...)
- ETF daily dates (optional reference): data/etf/etf_daily.csv used to limit date range

Rules:
- Interpolate (linear) gaps per ETF up to length 2 days
- For any day t where ANY ETF NAV is missing after interpolation -> apply Parity Rule:
  set ALL ETFs' nav_close(t) to a proxy using BTC close-to-close change from t-1 to t:
    nav_proxy_i(t) = nav_i(t-1) * [BTC_close(t)/BTC_close(t-1)]
  and set nav_is_proxy_day(t) = 1 for all ETFs

Outputs:
- data/etf/nav_daily.csv with date,ticker,nav_close,nav_is_proxy_day
- output/etl/<ts>/nav_parity_report.json
"""
from __future__ import annotations
import os,csv,json
from datetime import datetime,date,time,timedelta
from zoneinfo import ZoneInfo
from typing import Dict,List,Set

ET = ZoneInfo("America/New_York")
NAV_DIR = os.path.join("data","etf","nav")
ETF_DAILY = os.path.join("data","etf","etf_daily.csv")
BTC_ET_PRI = os.path.join("data","market","btc-usd","btc_usd_1min_ohlcv.csv")
BTC_ET_ALT = os.path.join("market","btc-usd","btc_usd_1min_ohlcv.csv")
OUT_NAV = os.path.join("data","etf","nav_daily.csv")
OUT_ROOT = os.path.join("output","etl")

SESSION_CLOSE=time(16,0)


def parse_nav_dir() -> Dict[str,Dict[date,float]]:
    out: Dict[str,Dict[date,float]] = {}
    if not os.path.isdir(NAV_DIR):
        return out
    for fn in os.listdir(NAV_DIR):
        if not fn.lower().endswith('.csv'): continue
        t = os.path.splitext(fn)[0].upper()
        out[t] = {}
        with open(os.path.join(NAV_DIR,fn),'r',encoding='utf-8') as f:
            rdr = csv.reader(f)
            header = next(rdr, None)
            for row in rdr:
                if not row or len(row)<2: continue
                try:
                    d = datetime.strptime(row[0].strip(), "%m/%d/%Y").date()
                    v = float(row[1])
                except Exception:
                    continue
                out[t][d]=v
    return out


def load_etf_dates() -> List[date]:
    if not os.path.exists(ETF_DAILY): return []
    ds: List[date] = []
    with open(ETF_DAILY,'r',encoding='utf-8') as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            ds.append(datetime.strptime(r['date'], '%Y-%m-%d').date())
    return sorted(sorted(set(ds)))


def read_btc_closes_for(dates: Set[date]) -> Dict[date,float]:
    path = BTC_ET_PRI if os.path.exists(BTC_ET_PRI) else BTC_ET_ALT
    need_ts = {datetime.combine(d, SESSION_CLOSE, tzinfo=ET) for d in dates}
    need_iso = {dt.isoformat(timespec='seconds') for dt in need_ts}
    out: Dict[date,float] = {}
    if not os.path.exists(path): return out
    with open(path,'r',encoding='utf-8') as f:
        rdr = csv.DictReader(f)
        ts_col = next((c for c in (rdr.fieldnames or []) if c.lower() in ('timestamp','ts','time','ts_event')), (rdr.fieldnames or [''])[0])
        for r in rdr:
            ts = (r.get(ts_col) or '').strip()
            if ts.endswith(' EST') or ts.endswith(' EDT'):
                ts = ts.rsplit(' ',1)[0]
            if ts in need_iso:
                try:
                    v = float(r.get('close') or r.get('price') or 0.0)
                except Exception:
                    continue
                dt = datetime.fromisoformat(ts)
                out[dt.date()]=v
    return out


def linear_interpolate(series: Dict[date,float], all_dates: List[date]) -> Dict[date,float]:
    s = dict(series)
    prev_d=None; prev_v=None
    # Forward fill with interpolation for up to 2-day gaps
    for i,d in enumerate(all_dates):
        if d in s and s[d]==s[d]:
            prev_d,prev_v = d,s[d]
            continue
        # find next value
        j=i+1
        next_d=None; next_v=None
        while j < len(all_dates):
            dd=all_dates[j]
            if dd in s and s[dd]==s[dd]:
                next_d,next_v = dd,s[dd]
                break
            j+=1
        if prev_v is not None and next_v is not None:
            gap = (next_d - prev_d).days
            if gap-1 <= 2:  # <=2 missing in-between
                # linear interpolation position k from 1..gap-1
                for k in range(1, gap):
                    md = prev_d + timedelta(days=k)
                    if md not in s:
                        s[md] = prev_v + (next_v - prev_v) * (k / gap)
        # otherwise leave missing
    return s


def apply_parity(navs: Dict[str,Dict[date,float]], all_dates: List[date], btc_close: Dict[date,float]) -> Dict[str,Dict[date,Tuple[float,int]]]:
    # 0/1 proxy flag per day (same across tickers on parity days)
    out: Dict[str,Dict[date,Tuple[float,int]]] = {t:{} for t in navs}
    # Ensure all tickers present
    tickers = sorted(navs.keys())
    for d in all_dates:
        # after interpolation, check missing
        missing = any(d not in navs[t] or navs[t][d] != navs[t][d] for t in tickers)
        if missing:
            # parity proxy for all
            b0 = btc_close.get(d)
            bprev = btc_close.get(all_dates[all_dates.index(d)-1]) if all_dates.index(d)>0 else None
            for t in tickers:
                prev_v = navs[t].get(all_dates[all_dates.index(d)-1]) if all_dates.index(d)>0 else None
                proxy = None
                if prev_v and b0 and bprev and prev_v>0 and bprev>0:
                    proxy = prev_v * (b0 / bprev)
                out[t][d] = (proxy if proxy is not None else float('nan'), 1)
        else:
            for t in tickers:
                out[t][d] = (navs[t][d], 0)
    return out


def main() -> int:
    navs = parse_nav_dir()
    tickers = sorted(navs.keys())
    all_dates = load_etf_dates()
    if not all_dates:
        # fall back to union of NAV dates
        s=set()
        for m in navs.values(): s.update(m.keys())
        all_dates = sorted(s)
    btc_close = read_btc_closes_for(set(all_dates))
    # Interpolate up to 2 days per ticker
    navs_interp = {t: linear_interpolate(navs[t], all_dates) for t in tickers}
    # Apply parity rule per day
    combined = apply_parity(navs_interp, all_dates, btc_close)
    # Write
    os.makedirs(os.path.dirname(OUT_NAV), exist_ok=True)
    with open(OUT_NAV,'w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(['date','ticker','nav_close','nav_is_proxy_day'])
        for d in all_dates:
            for t in tickers:
                v,flag = combined[t].get(d,(float('nan'),1))
                w.writerow([d.isoformat(), t, f"{v:.8f}" if v==v else '', str(flag)])
    # Report
    ts = datetime.now(tz=ET).strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)
    report = {
        'tickers': len(tickers),
        'dates': len(all_dates),
        'parity_days': sum(1 for d in all_dates if any(combined[t][d][1]==1 for t in tickers))
    }
    with open(os.path.join(out_dir,'nav_parity_report.json'),'w',encoding='utf-8') as f:
        json.dump(report, f, indent=2)
    print('Outputs:')
    print(f'  NAV daily: {OUT_NAV}')
    print(f"  Report: {os.path.join(out_dir,'nav_parity_report.json')}")
    return 0

if __name__ == '__main__':
    raise SystemExit(main())

