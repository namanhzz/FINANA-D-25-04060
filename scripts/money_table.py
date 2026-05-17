import os
import json
from datetime import datetime
from typing import List

import numpy as np
import pandas as pd

INPUT_PATH = "data/analysis/weekend_gap_variables_normalized.csv"
OUT_ROOT = "output/money_table"
INCLUDED = ["ARKB", "BITB", "BRRR", "BTCO", "EZBC", "FBTC", "GBTC", "IBIT"]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    # Ensure required columns exist
    required = [
        "date", "ticker", "is_monday", "abs_r_wkend_pct",
        "abs_prem_bps", "te_bps", "te_open_bps", "vol_dollar_day"
    ]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    # Parse date
    df["date"] = pd.to_datetime(df["date"]).dt.date
    return df


def compute_top_decile_filter(df: pd.DataFrame) -> pd.Series:
    # Monday rows, included ETFs only
    sub = df[(df["is_monday"] == 1) & (df["ticker"].isin(INCLUDED))]
    # Quantile on |r_wkend|
    q90 = sub["abs_r_wkend_pct"].quantile(0.9)
    return (df["is_monday"] == 1) & (df["ticker"].isin(INCLUDED)) & (df["abs_r_wkend_pct"] >= q90)


def dollars_per_1m(bps: pd.Series) -> pd.Series:
    # bps * 1,000,000 / 10,000 = bps * 100
    return pd.to_numeric(bps, errors="coerce") * 100.0


def summarize_iqr(x: pd.Series) -> dict:
    x = pd.to_numeric(x, errors="coerce").dropna()
    if x.empty:
        return {"median": np.nan, "p25": np.nan, "p75": np.nan}
    return {
        "median": float(x.median()),
        "p25": float(x.quantile(0.25)),
        "p75": float(x.quantile(0.75)),
    }

# --- Enhancements helpers: event-level aggregation, bootstrap CIs, rounding, and per-$10M scaling ---

def round_to_10(x: float) -> float:
    try:
        if pd.isna(x):
            return float("nan")
        return float(round(x, -1))  # nearest $10
    except Exception:
        return float("nan")


def series_round_to_10(s: pd.Series) -> pd.Series:
    return pd.to_numeric(s, errors="coerce").apply(round_to_10)


def compute_top_decile_selection(df: pd.DataFrame):
    """
    Return (mask, q90_threshold, include_ties=True) for Monday rows in INCLUDED ETFs
    using the 90th percentile of abs_r_wkend_pct computed on that subset.
    """
    sub = df[(df["is_monday"] == 1) & (df["ticker"].isin(INCLUDED))]
    q90 = float(pd.to_numeric(sub["abs_r_wkend_pct"], errors="coerce").quantile(0.9))
    mask = (df["is_monday"] == 1) & (df["ticker"].isin(INCLUDED)) & (pd.to_numeric(df["abs_r_wkend_pct"], errors="coerce") >= q90)
    return mask, q90, True  # include ties at threshold


def block_bootstrap_ci_median(df: pd.DataFrame, block_col: str, value_col: str, B: int = 2000, random_state: int = 42) -> dict:
    """
    Block-bootstrap 95% CI for the median of value_col, resampling blocks in block_col with replacement.
    Returns dict with keys: low, high, B.
    """
    rng = np.random.default_rng(random_state)
    blocks = sorted(df[block_col].dropna().unique())
    if not blocks:
        return {"low": float("nan"), "high": float("nan"), "B": B}
    reps = []
    for _ in range(B):
        samp_blocks = rng.choice(blocks, size=len(blocks), replace=True)
        sample = pd.concat([df[df[block_col] == b] for b in samp_blocks], ignore_index=True)
        reps.append(pd.to_numeric(sample[value_col], errors="coerce").median())
    arr = np.array(reps, dtype=float)
    return {"low": float(np.nanpercentile(arr, 2.5)), "high": float(np.nanpercentile(arr, 97.5)), "B": B}


def block_bootstrap_ci_event_median(df: pd.DataFrame, block_col: str, value_col: str, B: int = 2000, random_state: int = 42) -> dict:
    """
    For each bootstrap draw: resample blocks, within each block compute the per-event median across ETFs,
    then take the median across events. Return 95% CI for that event-level median.
    """
    rng = np.random.default_rng(random_state)
    blocks = sorted(df[block_col].dropna().unique())
    if not blocks:
        return {"low": float("nan"), "high": float("nan"), "B": B}
    reps = []
    for _ in range(B):
        samp_blocks = rng.choice(blocks, size=len(blocks), replace=True)
        # Build sample and compute per-event median, then median across events
        parts = [df[df[block_col] == b] for b in samp_blocks]
        if not parts:
            reps.append(float("nan"))
            continue
        sample = pd.concat(parts, ignore_index=True)
        per_event = sample.groupby(block_col)[value_col].median(numeric_only=True)
        reps.append(float(pd.to_numeric(per_event, errors="coerce").median()))
    arr = np.array(reps, dtype=float)
    return {"low": float(np.nanpercentile(arr, 2.5)), "high": float(np.nanpercentile(arr, 97.5)), "B": B}



def build_money_tables(df: pd.DataFrame, out_dir: str):
    # Selection with transparency (q90 and ties policy)
    sel, q90, include_ties = compute_top_decile_selection(df)
    top = df.loc[sel].copy()

    # Compute dollar metrics per $1M (raw, unrounded)
    # |Prem_close|, |TE|, |TE_open| in bps multiplied by $100 = dollars per $1M
    top["overpay_per_1m"] = dollars_per_1m(top["abs_prem_bps"])  # |Prem_close| in bps * $100
    top["te_per_1m"] = dollars_per_1m(top["te_bps"])            # signed
    top["abs_te_per_1m"] = top["te_per_1m"].abs()
    top["te_open_per_1m"] = dollars_per_1m(top["te_open_bps"])  # signed
    top["abs_te_open_per_1m"] = top["te_open_per_1m"].abs()

    # Event-level medians (per Monday date across ETFs)
    per_event = top.groupby("date").agg(
        overpay_per_1m=("overpay_per_1m", "median"),
        abs_te_per_1m=("abs_te_per_1m", "median"),
        abs_te_open_per_1m=("abs_te_open_per_1m", "median"),
    ).reset_index()

    # Bootstrap CIs (block by Monday date)
    B = int(os.environ.get("MONEY_BOOT_B", "2000"))
    ci_etf_overpay = block_bootstrap_ci_median(top, "date", "overpay_per_1m", B=B)
    ci_etf_te = block_bootstrap_ci_median(top, "date", "abs_te_per_1m", B=B)
    ci_etf_teo = block_bootstrap_ci_median(top, "date", "abs_te_open_per_1m", B=B)

    ci_evt_overpay = block_bootstrap_ci_event_median(top, "date", "overpay_per_1m", B=B)
    ci_evt_te = block_bootstrap_ci_event_median(top, "date", "abs_te_per_1m", B=B)
    ci_evt_teo = block_bootstrap_ci_event_median(top, "date", "abs_te_open_per_1m", B=B)

    # Summaries (medians & IQR)  ETF-date level and event-level
    etf_summary = {
        "N_etf_dates": int(len(top)),
        "N_distinct_mondays": int(top["date"].nunique()),
        "included_etfs": INCLUDED,
        "overpay_per_1m": summarize_iqr(top["overpay_per_1m"]),
        "te_per_1m_abs": summarize_iqr(top["abs_te_per_1m"]),
        "te_open_per_1m_abs": summarize_iqr(top["abs_te_open_per_1m"]),
    }
    evt_summary = {
        "N_mondays": int(per_event["date"].nunique()),
        "overpay_per_1m": summarize_iqr(per_event["overpay_per_1m"]),
        "te_per_1m_abs": summarize_iqr(per_event["abs_te_per_1m"]),
        "te_open_per_1m_abs": summarize_iqr(per_event["abs_te_open_per_1m"]),
    }

    # Rounding to nearest $10 and add per-$10M scale
    def enrich_row(stats: dict, ci: dict) -> dict:
        med = round_to_10(stats["median"])
        p25 = round_to_10(stats["p25"])
        p75 = round_to_10(stats["p75"])
        low = round_to_10(ci.get("low", float("nan")))
        high = round_to_10(ci.get("high", float("nan")))
        out = {
            "median_1m": med,
            "p25_1m": p25,
            "p75_1m": p75,
            "ci95_low_1m": low,
            "ci95_high_1m": high,
            "median_10m": round_to_10(med * 10.0),
            "p25_10m": round_to_10(p25 * 10.0),
            "p75_10m": round_to_10(p75 * 10.0),
            "ci95_low_10m": round_to_10(low * 10.0),
            "ci95_high_10m": round_to_10(high * 10.0),
        }
        return out

    # Build combined summary table
    rows = []
    rows.append({"level": "etf_date", "metric": "Primary Overpay"} | enrich_row(etf_summary["overpay_per_1m"], ci_etf_overpay))
    rows.append({"level": "etf_date", "metric": "Tracking Shortfall (|TE|)"} | enrich_row(etf_summary["te_per_1m_abs"], ci_etf_te))
    rows.append({"level": "etf_date", "metric": "Open Stress (|TE_open|)"} | enrich_row(etf_summary["te_open_per_1m_abs"], ci_etf_teo))

    rows.append({"level": "event", "metric": "Primary Overpay"} | enrich_row(evt_summary["overpay_per_1m"], ci_evt_overpay))
    rows.append({"level": "event", "metric": "Tracking Shortfall (|TE|)"} | enrich_row(evt_summary["te_per_1m_abs"], ci_evt_te))
    rows.append({"level": "event", "metric": "Open Stress (|TE_open|)"} | enrich_row(evt_summary["te_open_per_1m_abs"], ci_evt_teo))

    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "summary.csv"), index=False)

    # Top-5 Monday events by highest ETF overpay (event-level case studies)
    idx = top.groupby("date")["overpay_per_1m"].idxmax()
    top_events = top.loc[idx].sort_values("overpay_per_1m", ascending=False).head(5).copy()
    # Add per-$10M and round dollar figures
    for col in ["overpay_per_1m", "te_per_1m", "te_open_per_1m"]:
        top_events[col] = series_round_to_10(top_events[col])
        top_events[col.replace("_1m", "_10m")] = series_round_to_10(top_events[col] * 10.0)
    cases_cols = [
        "date", "ticker", "abs_r_wkend_pct", "overpay_per_1m", "overpay_per_10m",
        "te_per_1m", "te_per_10m", "te_open_per_1m", "te_open_per_10m", "vol_dollar_day"
    ]
    top_events[cases_cols].to_csv(os.path.join(out_dir, "top5_cases.csv"), index=False)

    # Liquidity context: vol_dollar_day deciles within selected sample
    v = pd.to_numeric(top["vol_dollar_day"], errors="coerce").dropna()
    if len(v) >= 10:
        deciles = {f"p{int(p*10)}": float(v.quantile(p/10.0)) for p in range(1, 10)}
    else:
        deciles = {}
    vol_ctx = {
        "n": int(len(v)),
        "deciles": deciles,
        "mean": float(v.mean()) if len(v) else np.nan,
        "median": float(v.median()) if len(v) else np.nan,
    }
    with open(os.path.join(out_dir, "vol_dollar_deciles.json"), "w", encoding="utf-8") as f:
        json.dump(vol_ctx, f, indent=2)

    # Save consolidated JSON report with transparency and levels
    report = {
        "timestamp": os.path.basename(out_dir),
        "selection": {
            "rule": "Top-decile by |r^{Wkend}| among Monday observations for included ETFs",
            "q": 0.90,
            "p90_threshold_abs_r_wkend_pct": q90,
            "include_ties": include_ties,
            "n_etf_dates": etf_summary["N_etf_dates"],
            "n_mondays": etf_summary["N_distinct_mondays"],
        },
        "levels": {
            "etf_date": {
                "included_etfs": INCLUDED,
                "overpay_per_1m": enrich_row(etf_summary["overpay_per_1m"], ci_etf_overpay),
                "te_per_1m_abs": enrich_row(etf_summary["te_per_1m_abs"], ci_etf_te),
                "te_open_per_1m_abs": enrich_row(etf_summary["te_open_per_1m_abs"], ci_etf_teo),
            },
            "event": {
                "N_mondays": evt_summary["N_mondays"],
                "overpay_per_1m": enrich_row(evt_summary["overpay_per_1m"], ci_evt_overpay),
                "te_per_1m_abs": enrich_row(evt_summary["te_per_1m_abs"], ci_evt_te),
                "te_open_per_1m_abs": enrich_row(evt_summary["te_open_per_1m_abs"], ci_evt_teo),
            }
        },
        "bootstrap": {"B": B, "block": "date", "ci": "percentile 2.5-97.5"},
        "top5_cases_csv": os.path.join(out_dir, "top5_cases.csv"),
        "summary_csv": os.path.join(out_dir, "summary.csv"),
        "vol_dollar_deciles_json": os.path.join(out_dir, "vol_dollar_deciles.json"),
        "disclaimer": (
            "Dollar figures represent lower bounds as quote-level bid-ask spreads are not observed. "
            "Per-$1M normalization follows standard execution-cost reporting practices when AUM/SoS data are unavailable. "
            "Costs scale approximately linearly with investment size."
        ),
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Print concise summary with threshold disclosure
    print(f"Money Table selection: q90(|r^Wkend|_%) = {q90:.4f}; include_ties={include_ties}; Mondays={etf_summary['N_distinct_mondays']}; ETF-dates={etf_summary['N_etf_dates']}")


def main():
    df = load_data(INPUT_PATH)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)
    build_money_tables(df, out_dir)
    print("Wrote money table outputs to:", out_dir)


if __name__ == "__main__":
    main()

