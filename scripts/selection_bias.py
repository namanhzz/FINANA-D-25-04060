"""
Selection-bias test for M1 sample attrition (reviewer item 6).

The cleaning step in `clean_variables.py` drops rows where
`open_missing_flag == 1` (no trades 09:30-09:34:59 ET). Reviewer #2 asks
whether this missingness correlates with the weekend BTC return |r_wkend|,
since missing-open Mondays plausibly cluster on high-volatility weekends.

Test: Linear probability model
    P(open_missing_flag = 1) ~ |r_wkend|_pct + ETF FE + Month FE
on the **pre-clean** panel (`data/analysis/weekend_gap_variables.csv`),
Monday rows only, merged with the `open_missing_flag` column from
`data/etf/etf_daily.csv`. SE clustered by ISO calendar week.

Two samples reported:
  - "full"     : all 11 ETFs (pre-cleaning population).
  - "included" : the 8 ETFs that pass M1 inclusion gates
                 (ARKB, BITB, BRRR, BTCO, EZBC, FBTC, GBTC, IBIT).

Interpretation: coefficient sign on |r_wkend|_pct determines the direction
of induced bias on M1's beta_1:
  - coef > 0 (significant)  =>  high-volatility weekends preferentially dropped
                             =>  M1 beta_1 biased TOWARD ZERO (true effect larger).
  - coef ~ 0               =>  no selection bias on M1.
  - coef < 0 (significant)  =>  high-vol weekends preferentially retained
                             =>  M1 beta_1 biased AWAY from zero (true effect smaller).

Outputs to `output/selection_bias/<ts>/`:
  - selection_bias_table.csv (coefficients with cluster-robust SE)
  - selection_bias_report.json (full results both samples)
  - summary.md (one-paragraph interpretation)
"""
from __future__ import annotations
import os
import json
from datetime import datetime
from typing import Dict, List, Tuple, Any

import numpy as np
import pandas as pd

VAR_PATH = os.path.join("data", "analysis", "weekend_gap_variables.csv")
ETF_DAILY_PATH = os.path.join("data", "etf", "etf_daily.csv")
OUT_ROOT = os.path.join("output", "selection_bias")

INCLUDED_ETFS = ["ARKB", "BITB", "BRRR", "BTCO", "EZBC", "FBTC", "GBTC", "IBIT"]


# ---- Regression helpers (cluster-robust OLS, mirrors M1 style) ----

def _ols_solve(y: np.ndarray, X: np.ndarray) -> Dict[str, Any]:
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)
    yhat = X @ beta
    resid = y - yhat
    n = y.shape[0]
    k = X.shape[1]
    sst = float(((y - y.mean()) ** 2).sum()) if n > 0 else float("nan")
    ssr = float((resid ** 2).sum())
    return {
        "beta": beta,
        "resid": resid,
        "XtX_inv": XtX_inv,
        "n": n,
        "k": k,
        "r2": (1.0 - ssr / sst) if sst > 0 else float("nan"),
    }


def _vcov_cluster(resid: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    n, k = X.shape
    uniq = pd.Series(clusters).astype(str).unique()
    G = len(uniq)
    if G < 2:
        sigma2 = float((resid @ resid) / max(n - k, 1))
        return sigma2 * np.linalg.pinv(X.T @ X)
    M = np.zeros((k, k), dtype=float)
    for g in uniq:
        idx = np.where(clusters == g)[0]
        Xg = X[idx, :]
        ug = resid[idx][:, None]
        M += Xg.T @ (ug @ ug.T) @ Xg
    XtX_inv = np.linalg.pinv(X.T @ X)
    c = (G / (G - 1.0)) * ((n - 1.0) / (n - k)) if n > k and G > 1 else 1.0
    return c * (XtX_inv @ M @ XtX_inv)


def _two_sided_p(t: np.ndarray) -> np.ndarray:
    from math import erf, sqrt
    phi = np.vectorize(lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0))))
    return 2.0 * (1.0 - phi(np.abs(t)))


def _iso_week_key(d: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(d)
    iso = dt.dt.isocalendar()
    return (
        iso["year"].astype(int).astype(str)
        + "-W"
        + iso["week"].astype(int).astype(str).str.zfill(2)
    ).to_numpy()


def _build_dummies(s: pd.Series) -> Tuple[np.ndarray, List[str]]:
    cats = s.astype(str).fillna("NA").astype("category")
    d = pd.get_dummies(cats, drop_first=True)
    return d.to_numpy(dtype=float), list(d.columns.astype(str))


def _run_lpm(df: pd.DataFrame, sample_label: str) -> Dict[str, Any]:
    """Fit linear probability model with ETF FE + Month FE, cluster SE by ISO week."""
    df = df.copy()
    df = df.dropna(subset=["abs_r_wkend_pct", "open_missing_flag", "ticker", "date"])
    if df.empty:
        return {"sample": sample_label, "n": 0, "note": "no rows"}
    y = df["open_missing_flag"].astype(float).to_numpy()
    x_target = df["abs_r_wkend_pct"].astype(float).to_numpy()
    etf_d, etf_cols = _build_dummies(df["ticker"])
    months = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    mon_d, mon_cols = _build_dummies(months)
    intercept = np.ones((len(df), 1))
    X = np.column_stack([intercept, x_target[:, None], etf_d, mon_d])
    coef_names = ["Intercept", "abs_r_wkend_pct"] + [f"ETF:{c}" for c in etf_cols] + [f"Mon:{c}" for c in mon_cols]
    clusters = _iso_week_key(df["date"])

    fit = _ols_solve(y, X)
    V = _vcov_cluster(fit["resid"], X, clusters)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    with np.errstate(divide="ignore", invalid="ignore"):
        t = fit["beta"] / se
    p = _two_sided_p(t)
    i = 1  # abs_r_wkend_pct index
    bias_direction = (
        "TOWARD_ZERO" if (fit["beta"][i] > 0 and p[i] < 0.10)
        else "AWAY_FROM_ZERO" if (fit["beta"][i] < 0 and p[i] < 0.10)
        else "NEGLIGIBLE"
    )
    return {
        "sample": sample_label,
        "n": int(fit["n"]),
        "n_clusters_iso_week": int(len(np.unique(clusters))),
        "p_missing_unconditional": float(y.mean()),
        "n_missing": int(y.sum()),
        "r2": float(fit["r2"]),
        "target_coef": {
            "name": "abs_r_wkend_pct",
            "beta": float(fit["beta"][i]),
            "se_cluster_week": float(se[i]),
            "t_stat": float(t[i]),
            "p_value_two_sided": float(p[i]),
            "interpretation": (
                "Change in P(open_missing) per 1% absolute weekend BTC return, "
                "conditional on ETF FE + Month FE."
            ),
            "implied_bias_direction_on_M1_beta_1": bias_direction,
            "implied_bias_explanation": {
                "TOWARD_ZERO": (
                    "Positive coef => high-|r_wkend| Mondays are preferentially dropped from the "
                    "M1 sample (missing opening prints). M1 therefore under-weights the most "
                    "informative observations, biasing beta_1 toward zero. The true pass-through "
                    "is likely LARGER than reported."
                ),
                "AWAY_FROM_ZERO": (
                    "Negative coef => high-|r_wkend| Mondays are preferentially retained. M1 "
                    "over-represents the extreme tails, potentially biasing beta_1 away from "
                    "zero. The true pass-through is likely SMALLER than reported."
                ),
                "NEGLIGIBLE": (
                    "Coefficient is statistically indistinguishable from zero at conventional "
                    "thresholds (p >= 0.10). Selection on |r_wkend| does not appear to drive M1 "
                    "attrition; the inferred beta_1 is plausibly unbiased on this dimension."
                ),
            }[bias_direction],
        },
        "all_coefs": {
            "names": coef_names,
            "beta": [float(b) for b in fit["beta"]],
            "se_cluster_week": [float(s) for s in se],
            "t_stat": [float(x) for x in t],
            "p_value": [float(x) for x in p],
        },
    }


def main() -> int:
    if not os.path.exists(VAR_PATH):
        raise FileNotFoundError(f"Missing: {VAR_PATH}")
    if not os.path.exists(ETF_DAILY_PATH):
        raise FileNotFoundError(f"Missing: {ETF_DAILY_PATH}")

    var_df = pd.read_csv(VAR_PATH)
    etf_df = pd.read_csv(ETF_DAILY_PATH)

    # Normalize date columns to YYYY-MM-DD strings for clean merge
    var_df["date"] = pd.to_datetime(var_df["date"]).dt.strftime("%Y-%m-%d")
    etf_df["date"] = pd.to_datetime(etf_df["date"]).dt.strftime("%Y-%m-%d")

    # Restrict to Mondays from the pre-clean panel (the rows actually subject to the M1 filter)
    if "is_monday" in var_df.columns:
        mon = var_df[var_df["is_monday"] == 1].copy()
    else:
        mon = var_df[pd.to_datetime(var_df["date"]).dt.weekday == 0].copy()

    # Bring in the missing-open flag from etf_daily on (date, ticker)
    flag_cols = ["date", "ticker", "open_missing_flag", "late_open_flag", "halt_flag"]
    flag_cols = [c for c in flag_cols if c in etf_df.columns]
    merged = mon.merge(etf_df[flag_cols], on=["date", "ticker"], how="left")
    # Tickers/dates with no etf_daily row => assume not-missing (the row isn't in the closed cleaning pipeline either)
    merged["open_missing_flag"] = pd.to_numeric(merged["open_missing_flag"], errors="coerce").fillna(0).astype(int)

    # Scale weekend return to % (consistent with M1's abs_r_wkend_pct = abs_r_wkend * 100)
    merged["abs_r_wkend_pct"] = pd.to_numeric(merged["abs_r_wkend"], errors="coerce") * 100.0

    # Fit on full panel (all tickers present in the pre-clean Monday subset)
    full_res = _run_lpm(merged, sample_label="full_pre_clean_monday")
    # Fit on the M1-included subset
    incl_df = merged[merged["ticker"].astype(str).isin(INCLUDED_ETFS)].copy()
    incl_res = _run_lpm(incl_df, sample_label="m1_included_8_etfs")

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    # CSV: target coefficient for both samples
    rows = []
    for r in (full_res, incl_res):
        tc = r.get("target_coef", {}) or {}
        rows.append({
            "sample": r.get("sample"),
            "n": r.get("n"),
            "n_clusters_iso_week": r.get("n_clusters_iso_week"),
            "n_missing": r.get("n_missing"),
            "p_missing_unconditional": r.get("p_missing_unconditional"),
            "beta_abs_r_wkend_pct": tc.get("beta"),
            "se_cluster_week": tc.get("se_cluster_week"),
            "t_stat": tc.get("t_stat"),
            "p_value_two_sided": tc.get("p_value_two_sided"),
            "implied_bias_direction_on_M1_beta_1": tc.get("implied_bias_direction_on_M1_beta_1"),
            "r2": r.get("r2"),
        })
    pd.DataFrame(rows).to_csv(os.path.join(out_dir, "selection_bias_table.csv"), index=False)

    report = {
        "timestamp": ts,
        "inputs": {"weekend_gap_variables_csv": VAR_PATH, "etf_daily_csv": ETF_DAILY_PATH},
        "model": "P(open_missing_flag = 1) ~ |r_wkend|_pct + ETF FE + Month FE (linear probability model, cluster SE by ISO week)",
        "rationale": (
            "Reviewer item 6: test whether the 435 missing-opening-print Mondays "
            "correlate with high-volatility weekends, which would induce a selection "
            "bias on M1's pass-through coefficient."
        ),
        "results": {"full_panel": full_res, "m1_included_subset": incl_res},
    }
    with open(os.path.join(out_dir, "selection_bias_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # One-paragraph human-readable summary
    def _fmt_block(r: Dict[str, Any]) -> str:
        tc = r.get("target_coef", {}) or {}
        return (
            f"- **{r.get('sample')}**: n = {r.get('n')}, ISO-week clusters = {r.get('n_clusters_iso_week')}, "
            f"n_missing = {r.get('n_missing')} ({100*r.get('p_missing_unconditional', 0):.1f}% unconditional). "
            f"Coef on |r^Wkend|_% = {tc.get('beta'):+.4f} (cluster SE {tc.get('se_cluster_week'):.4f}; "
            f"t = {tc.get('t_stat'):+.2f}; p = {tc.get('p_value_two_sided'):.3f}). "
            f"Implied bias direction on M1 β₁: **{tc.get('implied_bias_direction_on_M1_beta_1')}**. "
            f"{tc.get('implied_bias_explanation')}"
        )

    with open(os.path.join(out_dir, "summary.md"), "w", encoding="utf-8") as f:
        f.write("# Selection-bias test on `open_missing_flag` (M1 attrition)\n\n")
        f.write(report["model"] + "\n\n")
        f.write(_fmt_block(full_res) + "\n\n")
        f.write(_fmt_block(incl_res) + "\n")

    print(f"Wrote outputs to: {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
