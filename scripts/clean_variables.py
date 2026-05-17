#!/usr/bin/env python3
"""
Per-ETF cleaning for weekend gap variables prior to pooling.

Inputs:
- data/analysis/weekend_gap_variables.csv (constructed features)
- data/etf/etf_daily.csv (for anomaly flags and close_last/halt detection)

Outputs:
- data/analysis/weekend_gap_variables_cleaned.csv               (winsor 1%)
- data/analysis/weekend_gap_variables_cleaned_w02.csv           (winsor 2%)
- output/cleaning/<ts>/cleaning_report.json                     (metrics)

Cleaning steps (in order):
1) IPO window exclusion: drop first 10 trading days per ticker
2) Trading anomaly filtering: remove open_missing_flag==1 or late_open_flag==1
3) Market halt handling: remove rows with halt_flag==1, missing/invalid close_last,
   and extreme outliers in close_last via per-ticker IQR filter (Q1-1.5*IQR, Q3+1.5*IQR)
4) Per-ETF winsorization at 1% and 2% tails for variables: abs_gap, abs_prem, te, te_open
   - Preserve original values as *_orig
   - Add winsorized columns: *_w01 and *_w02
"""
from __future__ import annotations
import csv
import json
import os
from collections import defaultdict
from datetime import datetime
from typing import Dict, List, Tuple

VAR_PATH_DEFAULT = os.path.join("data", "analysis", "weekend_gap_variables.csv")
ETF_DAILY = os.path.join("data", "etf", "etf_daily.csv")
OUT_CLEAN_01_DEFAULT = os.path.join("data", "analysis", "weekend_gap_variables_cleaned.csv")
OUT_CLEAN_02_DEFAULT = os.path.join("data", "analysis", "weekend_gap_variables_cleaned_w02.csv")
OUT_ROOT = os.path.join("output", "cleaning")

# ---------- Helpers ----------

def parse_float(s: str) -> float:
    try:
        return float(s)
    except Exception:
        return float("nan")

def isnan(x: float) -> bool:
    return not (x == x)

def quantile(sorted_vals: List[float], q: float) -> float:
    n = len(sorted_vals)
    if n == 0:
        return float("nan")
    if n == 1:
        return sorted_vals[0]
    idx = q * (n - 1)
    lo = int(idx)
    hi = min(n - 1, lo + 1)
    w = idx - lo
    return sorted_vals[lo] * (1 - w) + sorted_vals[hi] * w

def iqr_bounds(vals: List[float]) -> Tuple[float, float]:
    xs = sorted(v for v in vals if v == v)
    if not xs:
        return float("nan"), float("nan")
    q1 = quantile(xs, 0.25)
    q3 = quantile(xs, 0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr

def winsorize_vals(vals: List[float], alpha: float) -> Tuple[List[float], float, float]:
    xs = [v for v in vals if v == v]
    if not xs:
        return vals[:], float("nan"), float("nan")
    xs_sorted = sorted(xs)
    lo = quantile(xs_sorted, alpha)
    hi = quantile(xs_sorted, 1 - alpha)
    out = []
    it = iter(vals)
    for v in it:
        if isnan(v):
            out.append(v)
        else:
            if v < lo:
                out.append(lo)
            elif v > hi:
                out.append(hi)
            else:
                out.append(v)
    return out, lo, hi

def summarize(vals: List[float]) -> Dict[str, float]:
    xs = sorted(v for v in vals if v == v)
    if not xs:
        return {"count": 0, "mean": float("nan"), "median": float("nan"), "p25": float("nan"), "p75": float("nan")}
    n = len(xs)
    mean = sum(xs) / n
    med = quantile(xs, 0.5)
    p25 = quantile(xs, 0.25)
    p75 = quantile(xs, 0.75)
    return {"count": n, "mean": mean, "median": med, "p25": p25, "p75": p75}

# ---------- Load inputs ----------

def read_etf_daily_flags() -> Dict[Tuple[str, str], Dict[str, str]]:
    flags: Dict[Tuple[str, str], Dict[str, str]] = {}
    if not os.path.exists(ETF_DAILY):
        return flags
    with open(ETF_DAILY, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        for r in rdr:
            key = (r.get("ticker", "").strip(), r.get("date", "").strip())
            flags[key] = {
                "open_missing_flag": r.get("open_missing_flag", "0"),
                "late_open_flag": r.get("late_open_flag", "0"),
                "halt_flag": r.get("halt_flag", "0"),
                "close_last": r.get("close_last", "")
            }
    return flags


def read_variables(path: str = VAR_PATH_DEFAULT) -> Tuple[List[Dict[str, str]], List[str]]:
    rows: List[Dict[str, str]] = []
    header: List[str] = []
    with open(path, "r", encoding="utf-8") as f:
        rdr = csv.DictReader(f)
        header = rdr.fieldnames or []
        for r in rdr:
            rows.append(r)
    return rows, header

# ---------- Cleaning ----------

def main() -> int:
    # Resolve input/output paths with optional env overrides
    import os as _os
    VAR_PATH = _os.environ.get("CLEAN_INPUT_PATH", VAR_PATH_DEFAULT)
    # Derive suffix from input name (e.g., *_alt.csv)
    _bn = os.path.basename(VAR_PATH)
    _suffix = "_alt" if _bn.endswith("_alt.csv") else ""
    base1, ext1 = os.path.splitext(OUT_CLEAN_01_DEFAULT)
    base2, ext2 = os.path.splitext(OUT_CLEAN_02_DEFAULT)
    OUT_CLEAN_01 = _os.environ.get("CLEAN_OUT_01", f"{base1}{_suffix}{ext1}")
    OUT_CLEAN_02 = _os.environ.get("CLEAN_OUT_02", f"{base2}{_suffix}{ext2}")

    rows, header = read_variables(VAR_PATH)
    flags = read_etf_daily_flags()

    # Map per-ticker dates (to determine IPO window)
    per_t_dates: Dict[str, List[str]] = defaultdict(list)
    for r in rows:
        t = r.get("ticker", "").strip()
        d = r.get("date", "").strip()
        if t and d:
            per_t_dates[t].append(d)
    for t in per_t_dates:
        per_t_dates[t] = sorted(set(per_t_dates[t]))

    removed_counts = defaultdict(lambda: defaultdict(int))  # reason -> ticker -> count
    removed_dates = defaultdict(list)  # reason -> list of {ticker,date}
    ipo_excluded_ranges: Dict[str, Dict[str, str]] = {}

    # Step 1: IPO exclusion (first 10 trading days per ticker)
    ipo_skip_set = set()
    for t, dates in per_t_dates.items():
        if dates:
            first_n = dates[:10]
            if first_n:
                ipo_excluded_ranges[t] = {"start": first_n[0], "end": first_n[-1], "count": len(first_n)}
            for d in first_n:
                ipo_skip_set.add((t, d))
    rows_s1 = []
    for r in rows:
        key = (r.get("ticker", "").strip(), r.get("date", "").strip())
        if key in ipo_skip_set:
            removed_counts["ipo_window"][key[0]] += 1
            removed_dates["ipo_window"].append({"ticker": key[0], "date": key[1]})
        else:
            rows_s1.append(r)

    # Step 2: Open anomalies (open_missing_flag or late_open_flag)
    rows_s2 = []
    for r in rows_s1:
        t = r.get("ticker", "").strip(); d = r.get("date", "").strip()
        fl = flags.get((t, d), {})
        if fl.get("open_missing_flag", "0") in ("1", "true", "True"):
            removed_counts["open_missing"][t] += 1
            removed_dates["open_missing"].append({"ticker": t, "date": d})
            continue
        if fl.get("late_open_flag", "0") in ("1", "true", "True"):
            removed_counts["late_open"][t] += 1
            removed_dates["late_open"].append({"ticker": t, "date": d})
            continue
        rows_s2.append(r)

    # Step 3: Halts / invalid or outlier close_last
    by_t_closevals: Dict[str, List[float]] = defaultdict(list)
    key_to_close: Dict[Tuple[str, str], float] = {}
    for r in rows_s2:
        t = r.get("ticker", "").strip(); d = r.get("date", "").strip()
        fl = flags.get((t, d), {})
        v = parse_float(fl.get("close_last", ""))
        key_to_close[(t, d)] = v
        if v == v and v > 0:
            by_t_closevals[t].append(v)
    bounds_per_t: Dict[str, Tuple[float, float]] = {}
    for t, arr in by_t_closevals.items():
        bounds_per_t[t] = iqr_bounds(arr)

    rows_s3 = []
    for r in rows_s2:
        t = r.get("ticker", "").strip(); d = r.get("date", "").strip()
        fl = flags.get((t, d), {})
        if fl.get("halt_flag", "0") in ("1", "true", "True"):
            removed_counts["halt"][t] += 1
            removed_dates["halt"].append({"ticker": t, "date": d})
            continue
        v = key_to_close.get((t, d), float("nan"))
        if isnan(v) or v <= 0:
            removed_counts["invalid_close"][t] += 1
            removed_dates["invalid_close"].append({"ticker": t, "date": d})
            continue
        lo, hi = bounds_per_t.get(t, (float("nan"), float("nan")))
        if lo == lo and hi == hi and (v < lo or v > hi):
            removed_counts["close_outlier"][t] += 1
            removed_dates["close_outlier"].append({"ticker": t, "date": d})
            continue
        rows_s3.append(r)

    # Step 4: Per-ETF winsorization for variables
    # Prepare containers per ticker for the 4 variables
    per_t_vals = defaultdict(lambda: {"abs_gap": [], "abs_prem": [], "te": [], "te_open": []})
    for r in rows_s3:
        t = r.get("ticker", "").strip()
        per_t_vals[t]["abs_gap"].append(parse_float(r.get("abs_gap", "")))
        per_t_vals[t]["abs_prem"].append(parse_float(r.get("abs_prem", "")))
        per_t_vals[t]["te"].append(parse_float(r.get("te", "")))
        per_t_vals[t]["te_open"].append(parse_float(r.get("te_open", "")))

    # Compute winsorized series per ticker/variable for alpha=0.01 and 0.02
    # We will apply clamping in the original order
    per_t_w01 = {}
    per_t_w02 = {}
    per_t_bounds = {}
    for t, cols in per_t_vals.items():
        per_t_w01[t] = {}
        per_t_w02[t] = {}
        per_t_bounds[t] = {}
        for k, arr in cols.items():
            w01, lo01, hi01 = winsorize_vals(arr, 0.01)
            w02, lo02, hi02 = winsorize_vals(arr, 0.02)
            per_t_w01[t][k] = w01
            per_t_w02[t][k] = w02
            per_t_bounds[t][k] = {"w01": {"lo": lo01, "hi": hi01}, "w02": {"lo": lo02, "hi": hi02}}

    # Build cleaned outputs with original and winsorized columns
    # Also compute before/after summaries per variable overall
    os.makedirs(os.path.dirname(OUT_CLEAN_01), exist_ok=True)
    cleaned01_rows: List[List[str]] = []
    cleaned02_rows: List[List[str]] = []

    # Compose output header
    out_header = list(header)
    # Add original backups
    add_cols = [
        "abs_gap_orig", "abs_prem_orig", "te_orig", "te_open_orig",
        "abs_gap_w01", "abs_prem_w01", "te_w01", "te_open_w01",
        "abs_gap_w02", "abs_prem_w02", "te_w02", "te_open_w02"
    ]
    out_header.extend(add_cols)

    # Summaries
    before_stats = {k: summarize([parse_float(r.get(k, "")) for r in rows_s3]) for k in ("abs_gap","abs_prem","te","te_open")}
    # We'll compute after stats by reconstructing series below

    # We need to iterate per ticker in the same order used to compute winsorization arrays
    pos_per_t = defaultdict(int)
    series_after01 = defaultdict(list)
    series_after02 = defaultdict(list)

    for r in rows_s3:
        t = r.get("ticker", "").strip()
        idx = pos_per_t[t]
        pos_per_t[t] += 1
        # Extract originals
        g = parse_float(r.get("abs_gap", ""))
        p = parse_float(r.get("abs_prem", ""))
        te = parse_float(r.get("te", ""))
        teo = parse_float(r.get("te_open", ""))
        # Winsorized values
        g01 = per_t_w01[t]["abs_gap"][idx]
        p01 = per_t_w01[t]["abs_prem"][idx]
        te01 = per_t_w01[t]["te"][idx]
        teo01 = per_t_w01[t]["te_open"][idx]
        g02 = per_t_w02[t]["abs_gap"][idx]
        p02 = per_t_w02[t]["abs_prem"][idx]
        te02 = per_t_w02[t]["te"][idx]
        teo02 = per_t_w02[t]["te_open"][idx]
        series_after01["abs_gap"].append(g01); series_after01["abs_prem"].append(p01); series_after01["te"].append(te01); series_after01["te_open"].append(teo01)
        series_after02["abs_gap"].append(g02); series_after02["abs_prem"].append(p02); series_after02["te"].append(te02); series_after02["te_open"].append(teo02)

        # Build row arrays
        base = [r.get(h, "") for h in header]
        ext = [
            f"{g:.8f}" if g==g else "", f"{p:.8f}" if p==p else "", f"{te:.8f}" if te==te else "", f"{teo:.8f}" if teo==teo else "",
            f"{g01:.8f}" if g01==g01 else "", f"{p01:.8f}" if p01==p01 else "", f"{te01:.8f}" if te01==te01 else "", f"{teo01:.8f}" if teo01==teo01 else "",
            f"{g02:.8f}" if g02==g02 else "", f"{p02:.8f}" if p02==p02 else "", f"{te02:.8f}" if te02==te02 else "", f"{teo02:.8f}" if teo02==teo02 else "",
        ]
        cleaned01_rows.append(base + ext)
        cleaned02_rows.append(base + ext)

    after01_stats = {k: summarize(series_after01[k]) for k in ("abs_gap","abs_prem","te","te_open")}
    after02_stats = {k: summarize(series_after02[k]) for k in ("abs_gap","abs_prem","te","te_open")}

    # Write outputs
    with open(OUT_CLEAN_01, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(out_header); w.writerows(cleaned01_rows)
    with open(OUT_CLEAN_02, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(out_header); w.writerows(cleaned02_rows)

    # Build report
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    report = {
        "inputs": {"variables": VAR_PATH, "etf_daily": ETF_DAILY},
        "outputs": {"cleaned_01": OUT_CLEAN_01, "cleaned_02": OUT_CLEAN_02},
        "removals": {
            "ipo_window": {t: removed_counts["ipo_window"].get(t, 0) for t in sorted(per_t_dates.keys())},
            "open_missing": {t: removed_counts["open_missing"].get(t, 0) for t in sorted(per_t_dates.keys())},
            "late_open": {t: removed_counts["late_open"].get(t, 0) for t in sorted(per_t_dates.keys())},
            "halt": {t: removed_counts["halt"].get(t, 0) for t in sorted(per_t_dates.keys())},
            "invalid_close": {t: removed_counts["invalid_close"].get(t, 0) for t in sorted(per_t_dates.keys())},
            "close_outlier": {t: removed_counts["close_outlier"].get(t, 0) for t in sorted(per_t_dates.keys())},
        },
        "ipo_excluded_ranges": ipo_excluded_ranges,
        "anomalies": {
            "open_missing": removed_dates["open_missing"],
            "late_open": removed_dates["late_open"],
            "halt": removed_dates["halt"],
            "invalid_close": removed_dates["invalid_close"],
            "close_outlier": removed_dates["close_outlier"],
        },
        "winsorization": {
            "variables": ["abs_gap","abs_prem","te","te_open"],
            "alpha01": {"bounds": per_t_bounds},
            "alpha02": {"bounds": per_t_bounds},
            "summary_before": before_stats,
            "summary_after_w01": after01_stats,
            "summary_after_w02": after02_stats,
        },
        "notes": [
            "IPO window = first 10 trading days per ticker removed.",
            "Trading anomalies removed where open_missing_flag=1 or late_open_flag=1 from ETF daily.",
            "Halts and invalid/negative close_last removed; close_last outliers detected via per-ticker IQR (1.5x).",
            "Winsorization applied per ticker for abs_gap, abs_prem, te, te_open at 1% and 2% tails, with original values preserved in *_orig columns.",
            "Use data/analysis/weekend_gap_variables_cleaned.csv for downstream correlation/regression; w02 variant available for robustness."
        ]
    }

    with open(os.path.join(out_dir, "cleaning_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Outputs:\n  Cleaned (1%):", OUT_CLEAN_01, "\n  Cleaned (2%):", OUT_CLEAN_02, "\n  Report:", os.path.join(out_dir, "cleaning_report.json"))
    return 0

if __name__ == "__main__":
    raise SystemExit(main())

