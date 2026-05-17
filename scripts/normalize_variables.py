import os
import json
from datetime import datetime
from typing import Dict, List, Any

import pandas as pd
import numpy as np

# Paths (relative to repo root)
INPUT_PATH_DEFAULT = "data/analysis/weekend_gap_variables_cleaned.csv"
OUTPUT_DATA_PATH_DEFAULT = "data/analysis/weekend_gap_variables_normalized.csv"
OUTPUT_REPORT_DIR = "output/normalization"


def safe_std(s: pd.Series) -> float:
    s = pd.to_numeric(s, errors="coerce")
    s = s.replace([np.inf, -np.inf], np.nan).dropna()
    if s.size == 0:
        return float("nan")
    val = float(s.std(ddof=1))
    if val == 0.0:
        return float("nan")
    return val


def summarize_series(s: pd.Series) -> Dict[str, Any]:
    s = pd.to_numeric(s, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna()
    if s.size == 0:
        return {
            "count": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "p25": float("nan"),
            "median": float("nan"),
            "p75": float("nan"),
            "max": float("nan"),
        }
    return {
        "count": int(s.size),
        "mean": float(s.mean()),
        "std": float(s.std(ddof=1)),
        "min": float(s.min()),
        "p25": float(s.quantile(0.25)),
        "median": float(s.quantile(0.5)),
        "p75": float(s.quantile(0.75)),
        "max": float(s.max()),
    }


def main() -> None:
    # Resolve paths with optional env overrides
    inp = os.environ.get("NORMALIZE_INPUT_PATH", INPUT_PATH_DEFAULT)
    out_target = os.environ.get("NORMALIZE_OUTPUT_PATH", "").strip()
    # If no explicit output, derive _alt suffix from input filename
    if not out_target:
        bn = os.path.basename(inp)
        suffix = "_alt" if bn.endswith("_alt.csv") else ""
        base, ext = os.path.splitext(OUTPUT_DATA_PATH_DEFAULT)
        out_target = f"{base}{suffix}{ext}"
    # Load
    if not os.path.exists(inp):
        raise FileNotFoundError(f"Input cleaned dataset not found: {inp}")
    df = pd.read_csv(inp)

    # Ensure expected columns exist (gracefully handle missing optional ones)
    expected = {
        "abs_gap_w01": "gap (winsorized 1%)",
        "te_w01": "tracking error (winsorized 1%)",
        "te_open_w01": "tracking error at open (winsorized 1%)",
        "abs_prem_w01": "premium/discount (winsorized 1%)",
        "abs_r_wkend": "absolute weekend return (log)",
    }
    missing = [c for c in expected.keys() if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in cleaned dataset: {missing}")

    # Optional columns
    has_gap = "gap" in df.columns
    has_prem = "prem" in df.columns
    has_r_wkend_signed = "r_wkend" in df.columns

    # Scaling factors
    BASIS_POINTS = 10_000.0
    PCT_POINTS = 100.0

    # Before/after summaries container
    before_after: Dict[str, Dict[str, Any]] = {}

    def add_before_after(name_before: str, series_before: pd.Series, name_after: str, series_after: pd.Series):
        before_after[name_after] = {
            "source": name_before,
            "before": summarize_series(series_before),
            "after": summarize_series(series_after),
        }

    # 1) Gap/TE/Prem to basis points (winsorized variants for main results)
    df["abs_gap_bps"] = pd.to_numeric(df["abs_gap_w01"], errors="coerce") * BASIS_POINTS
    add_before_after("abs_gap_w01", df["abs_gap_w01"], "abs_gap_bps", df["abs_gap_bps"])

    if has_gap:
        df["gap_bps"] = pd.to_numeric(df["gap"], errors="coerce") * BASIS_POINTS
        add_before_after("gap", df["gap"], "gap_bps", df["gap_bps"])

    df["te_bps"] = pd.to_numeric(df["te_w01"], errors="coerce") * BASIS_POINTS
    add_before_after("te_w01", df["te_w01"], "te_bps", df["te_bps"])

    df["te_open_bps"] = pd.to_numeric(df["te_open_w01"], errors="coerce") * BASIS_POINTS
    add_before_after("te_open_w01", df["te_open_w01"], "te_open_bps", df["te_open_bps"])

    df["abs_prem_bps"] = pd.to_numeric(df["abs_prem_w01"], errors="coerce") * BASIS_POINTS
    add_before_after("abs_prem_w01", df["abs_prem_w01"], "abs_prem_bps", df["abs_prem_bps"])

    if has_prem:
        df["prem_bps"] = pd.to_numeric(df["prem"], errors="coerce") * BASIS_POINTS
        add_before_after("prem", df["prem"], "prem_bps", df["prem_bps"])

    # 2) Weekend return to percentage points
    df["abs_r_wkend_pct"] = pd.to_numeric(df["abs_r_wkend"], errors="coerce") * PCT_POINTS
    add_before_after("abs_r_wkend", df["abs_r_wkend"], "abs_r_wkend_pct", df["abs_r_wkend_pct"])

    if has_r_wkend_signed:
        df["r_wkend_pct"] = pd.to_numeric(df["r_wkend"], errors="coerce") * PCT_POINTS
        add_before_after("r_wkend", df["r_wkend"], "r_wkend_pct", df["r_wkend_pct"])

    # 4) Z-score normalization (on winsorized variables for main features; and abs_r_wkend raw)
    z_vars: Dict[str, pd.Series] = {
        "abs_gap_w01_zscore": pd.to_numeric(df["abs_gap_w01"], errors="coerce"),
        "abs_r_wkend_zscore": pd.to_numeric(df["abs_r_wkend"], errors="coerce"),
        "abs_prem_w01_zscore": pd.to_numeric(df["abs_prem_w01"], errors="coerce"),
        "te_w01_zscore": pd.to_numeric(df["te_w01"], errors="coerce"),
        "te_open_w01_zscore": pd.to_numeric(df["te_open_w01"], errors="coerce"),
    }

    z_params: Dict[str, Dict[str, float]] = {}
    for zname, base_series in z_vars.items():
        mu = float(pd.to_numeric(base_series, errors="coerce").replace([np.inf, -np.inf], np.nan).dropna().mean())
        sd = safe_std(base_series)
        z_params[zname] = {"mean": mu, "std": sd}
        if np.isnan(sd) or sd == 0.0:
            df[zname] = np.nan
        else:
            df[zname] = (base_series - mu) / sd

    # Prepare report
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_dir = os.path.join(OUTPUT_REPORT_DIR, ts)
    os.makedirs(report_dir, exist_ok=True)
    report_path = os.path.join(report_dir, "normalization_report.json")

    report: Dict[str, Any] = {
        "timestamp": ts,
        "input_path": inp,
        "output_path": out_target,
        "scaling_factors": {
            "basis_points_factor": BASIS_POINTS,
            "percent_points_factor": PCT_POINTS,
        },
        "variables_scaled": {
            "bps": [
                "abs_gap_bps",
                *( ["gap_bps"] if has_gap else [] ),
                "te_bps",
                "te_open_bps",
                "abs_prem_bps",
                *( ["prem_bps"] if has_prem else [] ),
            ],
            "pct_points": [
                "abs_r_wkend_pct",
                *( ["r_wkend_pct"] if has_r_wkend_signed else [] ),
            ],
        },
        "zscore_variables": {
            name: {"mean": params["mean"], "std": params["std"]}
            for name, params in z_params.items()
        },
        "before_after_summary": before_after,
        "record_count": int(len(df)),
        "tickers": sorted(list(map(str, set(df.get("ticker", pd.Series(dtype=str)).dropna().unique())))),
    }

    with open(report_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Save normalized dataset
    os.makedirs(os.path.dirname(out_target), exist_ok=True)
    df.to_csv(out_target, index=False)

    print(f"Wrote normalized dataset to {out_target}")
    print(f"Wrote normalization report to {report_path}")


if __name__ == "__main__":
    main()

