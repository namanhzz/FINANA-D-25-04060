#!/usr/bin/env python3
"""
Diagnostics plots for DST and early-close validation.

Inputs (defaults can be overridden via env):
- DIAG_INPUT_PATH: normalized dataset CSV (default: data/analysis/weekend_gap_variables_normalized.csv)
- ETF_DAILY_PATH: ETF daily CSV (default: data/etf/etf_daily.csv)
- OUTPUT_FIG_DIR: Directory to write figures (default: output/figures/<timestamp>/)

Outputs:
- gaps_ts.png: Pooled Monday Open – Friday Close gap (bps) time series
  * Pooled via per-date median across ETFs
  * Vertical lines at DST switch Mondays (is_dst_switch == 1)
  * Markers for early-close Mondays (is_early_close == 1)
- volume_ts.png: Pooled Monday dollar volume (sum across ETFs) time series
  * Same DST/early-close annotations

Methodology notes:
- Signed gap_bps is preferred if available; else, falls back to abs_gap_bps (plotted as absolute values)
- Dollar volume is taken from column 'dollar_volume' if present in ETF daily; else computed as close_last * volume
- Robust to missing columns with clear error messages
"""
from __future__ import annotations
import os
from datetime import datetime
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DEFAULT_NORM = "data/analysis/weekend_gap_variables_normalized.csv"
DEFAULT_ETF_DAILY = "data/etf/etf_daily.csv"


def load_normalized(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"Normalized dataset not found: {path}")
    df = pd.read_csv(path)
    # Ensure date parsed
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    # Filter Mondays only if weekday present or infer from date
    if "weekday" in df.columns:
        df = df[df["weekday"].astype(str).str.lower().eq("monday") | (df["weekday"].astype(str) == "0")] if not df["weekday"].dtype.kind in "bi" else df[df["weekday"] == 0]
    # Keep needed columns if exist
    return df


def pooled_by_date(df: pd.DataFrame, col: str, how: str = "median") -> pd.DataFrame:
    s = pd.to_numeric(df[col], errors="coerce")
    g = df.assign(val=s).groupby("date")["val"]
    if how == "median":
        series = g.median()
    elif how == "sum":
        series = g.sum()
    else:
        series = g.mean()
    out = series.reset_index().sort_values("date").rename(columns={"val": col})
    return out


def load_etf_daily(path: str) -> pd.DataFrame:
    if not os.path.exists(path):
        raise FileNotFoundError(f"ETF daily dataset not found: {path}")
    df = pd.read_csv(path)
    df["date"] = pd.to_datetime(df["date"], errors="coerce")
    return df


def compute_dollar_volume(df_daily: pd.DataFrame) -> pd.DataFrame:
    # Expect columns: date, ticker, dollar_volume or (close_last, volume)
    if "dollar_volume" in df_daily.columns:
        dv = pd.to_numeric(df_daily["dollar_volume"], errors="coerce")
    else:
        close = pd.to_numeric(df_daily.get("close_last", np.nan), errors="coerce")
        vol = pd.to_numeric(df_daily.get("volume", np.nan), errors="coerce")
        dv = close * vol
    out = df_daily.assign(dollar_volume=dv).groupby("date")["dollar_volume"].sum().reset_index()
    return out


def annotate_dst_early(ax, dates: pd.Series, flags_dst: pd.Series | None, flags_early: pd.Series | None):
    if flags_dst is not None and len(flags_dst) == len(dates):
        try:
            x = dates[flags_dst.fillna(0).astype(int) == 1]
            for dt in x:
                ax.axvline(pd.to_datetime(dt), color="tab:purple", linestyle=":", linewidth=1.2, alpha=0.8)
        except Exception:
            pass
    if flags_early is not None and len(flags_early) == len(dates):
        try:
            x = dates[flags_early.fillna(0).astype(int) == 1]
            ax.plot(x, [np.nan] * len(x), marker="v", linestyle="None", color="tab:red", label="early close (marker at bottom)")
        except Exception:
            pass


def main() -> int:
    norm_path = os.environ.get("DIAG_INPUT_PATH", DEFAULT_NORM)
    etf_daily_path = os.environ.get("ETF_DAILY_PATH", DEFAULT_ETF_DAILY)

    df = load_normalized(norm_path)
    # Determine which gap column to use
    gap_col = "gap_bps" if "gap_bps" in df.columns else ("abs_gap_bps" if "abs_gap_bps" in df.columns else None)
    if gap_col is None:
        raise ValueError("Neither 'gap_bps' nor 'abs_gap_bps' found in normalized dataset")

    gap_ts = pooled_by_date(df, gap_col, how="median")
    # Flags: derive per-date via max across ETFs if available
    flag_cols = [c for c in ["is_dst_switch", "is_early_close"] if c in df.columns]
    if flag_cols:
        agg_map = {c: "max" for c in flag_cols}
        flags = df.groupby("date").agg(agg_map).reset_index()
        gap_ts = gap_ts.merge(flags, on="date", how="left")
    else:
        flags = gap_ts[["date"]].copy()

    daily = load_etf_daily(etf_daily_path)
    vol_ts = compute_dollar_volume(daily)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.environ.get("OUTPUT_FIG_DIR", os.path.join("output", "figures", ts))
    os.makedirs(out_dir, exist_ok=True)

    # Plot 1: gaps time series
    plt.figure(figsize=(10, 4))
    ax = plt.gca()
    ax.plot(gap_ts["date"], pd.to_numeric(gap_ts[gap_col], errors="coerce"), color="tab:blue", lw=1.5)
    ax.set_title("Monday Open – Friday Close gap (pooled median across ETFs)")
    ax.set_ylabel("bps" if gap_col == "gap_bps" else "abs bps")
    ax.set_xlabel("Date")
    annotate_dst_early(ax, gap_ts["date"], gap_ts.get("is_dst_switch"), gap_ts.get("is_early_close"))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    gaps_path = os.path.join(out_dir, "gaps_ts.png")
    plt.savefig(gaps_path, dpi=150)
    plt.close()

    # Plot 2: volume time series (sum across ETFs per day)
    plt.figure(figsize=(10, 4))
    ax = plt.gca()
    ax.plot(vol_ts["date"], pd.to_numeric(vol_ts["dollar_volume"], errors="coerce"), color="tab:green", lw=1.5)
    ax.set_title("ETF Dollar Volume (sum across ETFs)")
    ax.set_ylabel("USD")
    ax.set_xlabel("Date")
    # Align flags to volume dates (left join)
    vol_flags = vol_ts.merge(flags, on="date", how="left") if "date" in flags.columns else vol_ts
    annotate_dst_early(ax, vol_flags["date"], vol_flags.get("is_dst_switch"), vol_flags.get("is_early_close"))
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    vol_path = os.path.join(out_dir, "volume_ts.png")
    plt.savefig(vol_path, dpi=150)
    plt.close()

    print("Figures written:")
    print("  ", gaps_path)
    print("  ", vol_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

