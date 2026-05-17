#!/usr/bin/env python3
"""
Placebo tests for M1: Corrected specifications without post-treatment controls.

P1 (Minimal):
  |Gap_t| × 10,000 = α_i + τ_m + γ · |r^{Wkend}_{t+1}| + ε_{i,t}

P2 (Volatility-controlled):
  |Gap_t| × 10,000 = α_i + τ_m + β · |r^{Wkend}_{t}| + γ · |r^{Wkend}_{t+1}| + ε_{i,t}

- Fixed effects: ETF FE + Month FE (YYYY-MM) to match M1
- Cluster: ISO calendar week; Wild cluster bootstrap-t (B configurable; default 2000)
- Outputs written to output/placebo_tests/<ts>/
"""
from __future__ import annotations
import os
import json
from datetime import datetime
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd

INPUT_PATH = "data/analysis/weekend_gap_variables_normalized.csv"
OUT_ROOT = "output/placebo_tests"
BOOTSTRAP_B = int(os.environ.get("PLACEBO_BOOTSTRAP_B", "2000"))

# ---------------- Helpers copied/adapted from scripts/m1_gap_equation.py ---------------- #

def build_dummies(series: pd.Series, drop_first: bool = True) -> Tuple[np.ndarray, List[str]]:
    cats = series.astype(str).fillna("NA").astype("category")
    dummies = pd.get_dummies(cats, drop_first=drop_first)
    return dummies.to_numpy(dtype=float), list(dummies.columns.astype(str))

def add_intercept(X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(X.shape[0]), X])

def isoweek_key(d: pd.Series) -> np.ndarray:
    dt = pd.to_datetime(d)
    iso = dt.dt.isocalendar()
    return (iso['year'].astype(int).astype(str) + "-W" + iso['week'].astype(int).astype(str).str.zfill(2)).to_numpy()

# ---------------- BTC weekend return (Mon 09:30 vs prior Fri 16:00) from raw BTC minute data ---------------- #

def _parse_ts_to_et(s: pd.Series) -> pd.Series:
    # robust parser for timestamps possibly containing ' EST'/' EDT' suffixes
    ss = s.astype(str).str.replace(" EDT", "", regex=False).str.replace(" EST", "", regex=False)
    ts = pd.to_datetime(ss, errors='coerce')
    return ts  # treat as ET-naive for minute alignment

def compute_btc_monday_weekend_returns(btc_csv_path: str) -> pd.DataFrame:
    if not os.path.exists(btc_csv_path):
        raise FileNotFoundError(btc_csv_path)
    btc = pd.read_csv(btc_csv_path)
    # guess timestamp and price columns
    ts_col = None
    for c in ["ts", "timestamp", "time", "datetime"]:
        if c in btc.columns:
            ts_col = c
            break
    if ts_col is None:
        ts_col = btc.columns[0]
    px_col = None
    for c in ["close", "price", "Close", "PX_CLOSE"]:
        if c in btc.columns:
            px_col = c
            break
    if px_col is None:
        # fall back to first numeric
        for c in btc.columns:
            if pd.api.types.is_numeric_dtype(btc[c]):
                px_col = c
                break
    if px_col is None:
        raise ValueError("Cannot identify BTC price column")
    btc['ts'] = _parse_ts_to_et(btc[ts_col])
    btc = btc.dropna(subset=['ts'])
    btc['date'] = btc['ts'].dt.date
    btc['time'] = btc['ts'].dt.time
    # Extract exact 16:00:00 and 09:30:00 prints
    from datetime import time as dtime
    fri_close = btc[btc['time'] == dtime(16,0,0)].copy()
    mon_open = btc[btc['time'] == dtime(9,30,0)].copy()
    fri_close['dow'] = pd.to_datetime(fri_close['date']).dt.dayofweek
    mon_open['dow'] = pd.to_datetime(mon_open['date']).dt.dayofweek
    fri_close = fri_close[fri_close['dow'] == 4]  # Friday
    mon_open = mon_open[mon_open['dow'] == 0]     # Monday
    fri_px = fri_close.groupby('date')[px_col].first()
    mon_px = mon_open.groupby('date')[px_col].first()
    # Align Monday with prior Friday
    mon_dates = pd.to_datetime(mon_px.index)
    prior_fri = (mon_dates - pd.to_timedelta(((mon_dates.dt.dayofweek - 4) % 7) + 3, unit='D')).date
    # The above is complex; simpler: Monday - 3 days = Friday
    prior_fri = (mon_dates - pd.to_timedelta(3, unit='D')).date
    df_ret = pd.DataFrame({
        'date': mon_dates.date,
        'mon_px': mon_px.values,
        'fri_date': prior_fri,
    })
    df_ret['fri_px'] = df_ret['fri_date'].map(fri_px)
    df_ret = df_ret.dropna(subset=['mon_px','fri_px'])
    df_ret['r_t'] = 100.0 * (np.log(df_ret['mon_px']) - np.log(df_ret['fri_px']))
    df_ret = df_ret.sort_values('date').reset_index(drop=True)
    # Add leads and consecutiveness (exact +7 day Monday sequence)
    df_ret['date_next'] = df_ret['date'].shift(-1)
    df_ret['r_t1'] = df_ret['r_t'].shift(-1)
    df_ret['r_t2'] = df_ret['r_t'].shift(-2)
    df_ret['delta_days'] = (pd.to_datetime(df_ret['date_next']) - pd.to_datetime(df_ret['date'])).dt.days
    df_ret['is_consecutive'] = df_ret['delta_days'] == 7
    return df_ret[['date','r_t','r_t1','r_t2','is_consecutive','date_next']]

def ols_solve(y: np.ndarray, X: np.ndarray) -> Dict[str, Any]:
    XtX = X.T @ X
    XtX_inv = np.linalg.pinv(XtX)
    beta = XtX_inv @ (X.T @ y)
    yhat = X @ beta
    resid = y - yhat
    n = y.shape[0]
    k = X.shape[1]
    ssr = float((resid ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum()) if n > 0 else np.nan
    r2 = 1.0 - ssr / sst if sst > 0 else np.nan
    return {"beta": beta, "resid": resid, "XtX_inv": XtX_inv, "X": X, "n": n, "k": k, "r2": r2}

def vcov_cluster(resid: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    n, k = X.shape
    keys = pd.Series(clusters).astype(str)
    uniq = keys.unique()
    G = len(uniq)
    if G < 2:
        sigma2 = float((resid @ resid) / max(n - k, 1))
        return sigma2 * np.linalg.pinv(X.T @ X)
    M = np.zeros((k, k), dtype=float)
    for g in uniq:
        idx = np.where(keys.to_numpy() == g)[0]
        Xg = X[idx, :]
        ug = resid[idx][:, None]
        M += Xg.T @ (ug @ ug.T) @ Xg
    XtX_inv = np.linalg.pinv(X.T @ X)
    c = (G / (G - 1.0)) * ((n - 1.0) / (n - k)) if n > k and G > 1 else 1.0
    V = c * (XtX_inv @ M @ XtX_inv)
    return V

def inference_cluster(y: np.ndarray, X: np.ndarray, clusters: np.ndarray, coef_index: int) -> Dict[str, Any]:
    fit = ols_solve(y, X)
    V = vcov_cluster(fit["resid"], fit["X"], clusters)
    beta = fit["beta"]
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        t = beta / se
    from math import erf, sqrt
    phi = np.vectorize(lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0))))
    pvals = 2.0 * (1.0 - phi(np.abs(t)))
    i = coef_index
    return {
        "beta": beta, "se": se, "t": t, "p": pvals,
        "r2": fit["r2"], "n": fit["n"], "k": fit["k"],
        "coef_index": i,
        "beta_target": float(beta[i]),
        "se_target": float(se[i]),
        "t_target": float(t[i]),
        "p_target": float(pvals[i]),
        "clusters": int(len(pd.Series(clusters).astype(str).unique())),
    }

def wild_cluster_bootstrap_t_null(y: np.ndarray, X_full: np.ndarray, clusters: np.ndarray, coef_index: int, B: int = 2000, seed: int = 42) -> Dict[str, Any]:
    rng = np.random.default_rng(seed)
    n, k = X_full.shape
    keep_cols = [j for j in range(k) if j != coef_index]
    X_r = X_full[:, keep_cols]
    fit_r = ols_solve(y, X_r)
    u_hat_r = fit_r["resid"].copy()
    keys = pd.Series(clusters).astype(str).to_numpy()
    uniq = np.unique(keys)
    if len(uniq) < 2:
        return {"B": B, "t_obs": float("nan"), "p_wild_cluster": float("nan"), "note": "<2 clusters"}
    cluster_indices = {g: np.where(keys == g)[0] for g in uniq}
    for g, idx in cluster_indices.items():
        u_hat_r[idx] = u_hat_r[idx] - float(np.mean(u_hat_r[idx]))
    base_full = ols_solve(y, X_full)
    V = vcov_cluster(base_full["resid"], X_full, clusters)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        t_obs = float(base_full["beta"][coef_index] / se[coef_index])
    t_stats = np.empty(B, dtype=float)
    mu_r = X_r @ fit_r["beta"]
    for b in range(B):
        signs = rng.choice([-1.0, 1.0], size=len(uniq))
        u_star = np.zeros_like(u_hat_r)
        for j, g in enumerate(uniq):
            idx = cluster_indices[g]
            u_star[idx] = u_hat_r[idx] * signs[j]
        y_star = mu_r + u_star
        fit_b = ols_solve(y_star, X_full)
        Vb = vcov_cluster(fit_b["resid"], X_full, clusters)
        seb = np.sqrt(np.maximum(np.diag(Vb), 0.0))
        with np.errstate(divide='ignore', invalid='ignore'):
            t_stats[b] = float(fit_b["beta"][coef_index] / seb[coef_index])
    p_boot = float(np.mean(np.abs(t_stats) >= abs(t_obs)))
    return {"B": B, "t_obs": t_obs, "p_wild_cluster": p_boot}

# ---------------- Core placebo construction ---------------- #

def load_included_from_latest_m1() -> List[str]:
    import glob
    dirs = [d for d in sorted(glob.glob("output/models_inference/*")) if os.path.isdir(d)]
    for d in reversed(dirs):
        p = os.path.join(d, "m1_full_full.json")
        if os.path.exists(p):
            j = json.load(open(p, "r", encoding="utf-8"))
            incl = j.get("etf_filtering", {}).get("included")
            if incl:
                return list(map(str, incl))
    # Fallback: common 8-ETF set
    return ["ARKB","BITB","BRRR","BTCO","EZBC","FBTC","GBTC","IBIT"]


def prepare_design_p1(df: pd.DataFrame) -> Tuple[np.ndarray, List[str], np.ndarray]:
    # ETF FE and Month FE (YYYY-MM) to match M1
    etf_d, etf_cols = build_dummies(df["ticker"])  # drop first
    month = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    mon_d, mon_cols = build_dummies(month)  # drop first

    X_parts: List[np.ndarray] = []
    names: List[str] = []
    # Lead regressor only
    X_parts.append(df["abs_r_wkend_pct_lead"].to_numpy(float)[:, None])
    names.append("abs_r_wkend_pct_lead")
    # Fixed effects
    X_parts.append(etf_d); names.extend([f"ETF:{c}" for c in etf_cols])
    X_parts.append(mon_d); names.extend([f"Mon:{c}" for c in mon_cols])

    X = np.column_stack(X_parts)
    clusters = isoweek_key(df["date"])  # calendar-week clustering
    return X, names, clusters


def prepare_design_p2(df: pd.DataFrame) -> Tuple[np.ndarray, List[str], np.ndarray]:
    # ETF FE and Month FE (YYYY-MM) to match M1
    etf_d, etf_cols = build_dummies(df["ticker"])  # drop first
    month = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    mon_d, mon_cols = build_dummies(month)  # drop first

    X_parts: List[np.ndarray] = []
    names: List[str] = []
    # Contemporaneous and Lead regressors
    X_parts.append(df["abs_r_wkend_pct"].to_numpy(float)[:, None])
    names.append("abs_r_wkend_pct")
    X_parts.append(df["abs_r_wkend_pct_lead"].to_numpy(float)[:, None])
    names.append("abs_r_wkend_pct_lead")
    # Fixed effects
    X_parts.append(etf_d); names.extend([f"ETF:{c}" for c in etf_cols])
    X_parts.append(mon_d); names.extend([f"Mon:{c}" for c in mon_cols])

    X = np.column_stack(X_parts)
    clusters = isoweek_key(df["date"])  # calendar-week clustering
    return X, names, clusters


def main() -> None:
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Missing normalized dataset: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH)

    # Restrict to included ETFs from latest M1 run to match sample
    included = load_included_from_latest_m1()
    df = df[df["ticker"].astype(str).isin(included)].copy()

    # Build Monday-level series and robust lead mappings using exact Monday dates
    df["date"] = pd.to_datetime(df["date"])  # ensure datetime
    # Prefer BTC raw minute feed for constructing Monday weekend returns; fall back to normalized if needed
    try:
        btc_path = os.path.join("data", "market", "btc-usd", "btc_usd_1min_ohlcv.csv")
        mon_df = compute_btc_monday_weekend_returns(btc_path)
    except Exception:
        mon_series = (
            df.dropna(subset=["abs_r_wkend_pct"])  # Mondays only
              .groupby("date")["abs_r_wkend_pct"].median()  # robust date-level aggregator across ETFs
              .sort_index()
        )
        mon_df = mon_series.reset_index().rename(columns={"abs_r_wkend_pct": "r_t"})
        mon_df["r_t1"] = mon_df["r_t"].shift(-1)
        mon_df["r_t2"] = mon_df["r_t"].shift(-2)
        mon_df["date_next"] = mon_df["date"].shift(-1)
        mon_df["delta_days"] = (mon_df["date_next"] - mon_df["date"]).dt.days
        mon_df["is_consecutive"] = mon_df["delta_days"] == 7
    # Drop last Monday and non-consecutive for lead usage
    mon_map = mon_df.set_index("date")[
        ["r_t", "r_t1", "r_t2", "is_consecutive", "date_next"]
    ]
    # Diagnostics: correlation between |r|_t and |r|_{t+1} on consecutive pairs
    try:
        cdf = mon_df[mon_df["is_consecutive"] & mon_df["r_t1"].notna()].copy()
        corr_t_t1 = float(pd.Series(cdf["r_t"].abs()).corr(pd.Series(cdf["r_t1"].abs())))
    except Exception:
        corr_t_t1 = float("nan")

    # Map back to ETF rows
    for col_src, col_dst in [("r_t1", "abs_r_wkend_pct_lead"), ("r_t2", "abs_r_wkend_pct_lead2")]:
        df[col_dst] = df["date"].map(mon_map[col_src])
    df["is_consecutive_pair"] = df["date"].map(mon_map["is_consecutive"]).fillna(False)

    # Build lead mapping done above. Now prepare two samples.
    # P1 requires: abs_gap_bps, abs_r_wkend_pct_lead, and consecutive Monday pair
    keep_p1 = (
        df['date'].notna() & df['ticker'].notna() &
        pd.to_numeric(df['abs_gap_bps'], errors='coerce').notna() &
        pd.to_numeric(df['abs_r_wkend_pct_lead'], errors='coerce').notna() &
        df['is_consecutive_pair']
    )
    dfx_p1 = df.loc[keep_p1].copy()

    # P2 requires: abs_gap_bps, abs_r_wkend_pct (Mon contemporaneous), abs_r_wkend_pct_lead, and consecutive Monday pair
    keep_p2 = (
        df['date'].notna() & df['ticker'].notna() &
        pd.to_numeric(df['abs_gap_bps'], errors='coerce').notna() &
        pd.to_numeric(df['abs_r_wkend_pct'], errors='coerce').notna() &
        pd.to_numeric(df['abs_r_wkend_pct_lead'], errors='coerce').notna() &
        df['is_consecutive_pair']
    )
    dfx_p2 = df.loc[keep_p2].copy()

    # Enforce per-date completeness: only Mondays with all included ETFs present at t
    def _enforce_full_panel(d: pd.DataFrame) -> pd.DataFrame:
        vc = d.groupby('date')['ticker'].nunique()
        good_dates = set(vc[vc == len(included)].index)
        return d[d['date'].isin(good_dates)].copy()

    dfx_p1 = _enforce_full_panel(dfx_p1)
    dfx_p2 = _enforce_full_panel(dfx_p2)

    # Output directory
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(OUT_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    # ---------------- P1: Minimal placebo ----------------
    y1 = pd.to_numeric(dfx_p1["abs_gap_bps"], errors='coerce').to_numpy(float)
    X1, names1, cl1 = prepare_design_p1(dfx_p1)
    X1_i = add_intercept(X1)
    idx_lead_p1 = 1
    res1 = inference_cluster(y1, X1_i, cl1, coef_index=idx_lead_p1)
    boot1 = wild_cluster_bootstrap_t_null(y1, X1_i, cl1, coef_index=idx_lead_p1, B=BOOTSTRAP_B, seed=321)
    # Table P1
    full_names1 = ["Intercept"] + names1
    main_vars1 = ["Intercept", "abs_r_wkend_pct_lead"]
    rows1 = []
    for var in main_vars1:
        if var in full_names1:
            j = full_names1.index(var)
            rows1.append({
                "var": var,
                "coef": float(res1["beta"][j]),
                "se_cluster_week": float(res1["se"][j]),
                "t_stat": float(res1["t"][j]),
                "p_value": float(res1["p"][j]),
            })
    p1_table = os.path.join(out_dir, "placebo_p1_table.csv")
    pd.DataFrame(rows1).to_csv(p1_table, index=False)
    p1_report = {
        "timestamp": ts,
        "spec": "P1: |Gap| ~ FE + |r_wkend|_{t+1}",
        "input": INPUT_PATH,
        "included_etfs": included,
        "n": int(res1["n"]),
        "r2": float(res1["r2"]),
        "clusters": int(res1["clusters"]),
        "gamma_lead": float(res1["beta_target"]),
        "se_lead": float(res1["se_target"]),
        "t_lead": float(res1["t_target"]),
        "p_lead_cluster": float(res1["p_target"]),
        "p_lead_boot": float(boot1.get("p_wild_cluster", float("nan"))),
        "table": p1_table,
    }
    with open(os.path.join(out_dir, "placebo_p1_report.json"), "w", encoding="utf-8") as f:
        json.dump(p1_report, f, indent=2)

    # ---------------- P2: Volatility-controlled placebo ----------------
    y2 = pd.to_numeric(dfx_p2["abs_gap_bps"], errors='coerce').to_numpy(float)
    X2, names2, cl2 = prepare_design_p2(dfx_p2)
    X2_i = add_intercept(X2)
    # Intercept=0, abs_r_wkend_pct at 1, abs_r_wkend_pct_lead at 2
    idx_lead_p2 = 2
    res2 = inference_cluster(y2, X2_i, cl2, coef_index=idx_lead_p2)
    boot2 = wild_cluster_bootstrap_t_null(y2, X2_i, cl2, coef_index=idx_lead_p2, B=BOOTSTRAP_B, seed=654)
    # Table P2
    full_names2 = ["Intercept"] + names2
    main_vars2 = ["Intercept", "abs_r_wkend_pct", "abs_r_wkend_pct_lead"]
    rows2 = []
    for var in main_vars2:
        if var in full_names2:
            j = full_names2.index(var)
            rows2.append({
                "var": var,
                "coef": float(res2["beta"][j]),
                "se_cluster_week": float(res2["se"][j]),
                "t_stat": float(res2["t"][j]),
                "p_value": float(res2["p"][j]),
            })
    p2_table = os.path.join(out_dir, "placebo_p2_table.csv")
    pd.DataFrame(rows2).to_csv(p2_table, index=False)
    p2_report = {
        "timestamp": ts,
        "spec": "P2: |Gap| ~ FE + |r_wkend|_t + |r_wkend|_{t+1}",
        "input": INPUT_PATH,
        "included_etfs": included,
        "n": int(res2["n"]),
        "r2": float(res2["r2"]),
        "clusters": int(res2["clusters"]),
        "beta_contemp": float(res2["beta"][1]),
        "gamma_lead": float(res2["beta_target"]),
        "se_lead": float(res2["se_target"]),
        "t_lead": float(res2["t_target"]),
        "p_lead_cluster": float(res2["p_target"]),
        "p_lead_boot": float(boot2.get("p_wild_cluster", float("nan"))),
        "table": p2_table,
    }
    with open(os.path.join(out_dir, "placebo_p2_report.json"), "w", encoding="utf-8") as f:
        json.dump(p2_report, f, indent=2)

    # ---------------- P2+: Add t+2 lead ----------------
    # Keep rows with non-missing lead2 and consecutive pairs for two steps ahead
    keep_p2p = (
        dfx_p2['abs_r_wkend_pct_lead2'].notna() & dfx_p2['is_consecutive_pair']
    )
    dfx_p2p = dfx_p2.loc[keep_p2p].copy()
    y2p = pd.to_numeric(dfx_p2p["abs_gap_bps"], errors='coerce').to_numpy(float)
    # Build design: r_t, r_t+1, r_t+2 + FE
    etf_d3, etf_cols3 = build_dummies(dfx_p2p["ticker"])  # drop first
    month3 = pd.to_datetime(dfx_p2p["date"]).dt.to_period("M").astype(str)
    mon_d3, mon_cols3 = build_dummies(month3)
    X_parts3: List[np.ndarray] = []
    names3: List[str] = []
    X_parts3.append(dfx_p2p["abs_r_wkend_pct"].to_numpy(float)[:, None]); names3.append("abs_r_wkend_pct")
    X_parts3.append(dfx_p2p["abs_r_wkend_pct_lead"].to_numpy(float)[:, None]); names3.append("abs_r_wkend_pct_lead")
    X_parts3.append(dfx_p2p["abs_r_wkend_pct_lead2"].to_numpy(float)[:, None]); names3.append("abs_r_wkend_pct_lead2")
    X_parts3.append(etf_d3); names3.extend([f"ETF:{c}" for c in etf_cols3])
    X_parts3.append(mon_d3); names3.extend([f"Mon:{c}" for c in mon_cols3])
    X3 = np.column_stack(X_parts3)
    cl3 = isoweek_key(dfx_p2p["date"])  # Monday_t clusters
    X3_i = add_intercept(X3)
    idx_lead2 = 3  # intercept=0, r_t=1, lead1=2, lead2=3
    res3 = inference_cluster(y2p, X3_i, cl3, coef_index=idx_lead2)
    boot3 = wild_cluster_bootstrap_t_null(y2p, X3_i, cl3, coef_index=idx_lead2, B=BOOTSTRAP_B, seed=777)

    p2p_table = os.path.join(out_dir, "placebo_p2plus_table.csv")
    full_names3 = ["Intercept"] + names3
    main_vars3 = ["Intercept", "abs_r_wkend_pct", "abs_r_wkend_pct_lead", "abs_r_wkend_pct_lead2"]
    rows3 = []
    for var in main_vars3:
        if var in full_names3:
            j = full_names3.index(var)
            rows3.append({
                "var": var,
                "coef": float(res3["beta"][j]),
                "se_cluster_week": float(res3["se"][j]),
                "t_stat": float(res3["t"][j]),
                "p_value": float(res3["p"][j]),
            })
    pd.DataFrame(rows3).to_csv(p2p_table, index=False)
    p2p_report = {
        "timestamp": ts,
        "spec": "P2+: |Gap| ~ FE + |r_wkend|_t + |r_wkend|_{t+1} + |r_wkend|_{t+2}",
        "n": int(res3["n"]),
        "r2": float(res3["r2"]),
        "clusters": int(res3["clusters"]),
        "gamma2_lead2": float(res3["beta_target"]),
        "se_lead2": float(res3["se_target"]),
        "t_lead2": float(res3["t_target"]),
        "p_lead2_cluster": float(res3["p_target"]),
        "p_lead2_boot": float(boot3.get("p_wild_cluster", float("nan"))),
        "table": p2p_table,
    }
    with open(os.path.join(out_dir, "placebo_p2plus_report.json"), "w", encoding="utf-8") as f:
        json.dump(p2p_report, f, indent=2)

    # ---------------- FWL residualization: y~FE+|r_t|; lead~FE+|r_t| ----------------
    # Build Z from P2 design: intercept + r_t + ETF FE + Month FE
    full_names2 = ["Intercept"] + names2
    idx_intercept = 0
    idx_rt = full_names2.index("abs_r_wkend_pct") if "abs_r_wkend_pct" in full_names2 else 1
    fe_idx = [j for j, nm in enumerate(full_names2) if nm.startswith("ETF:") or nm.startswith("Mon:")]
    Z_cols = [idx_intercept, idx_rt] + fe_idx
    Z = X2_i[:, Z_cols]
    # Projections
    Zpinv = np.linalg.pinv(Z.T @ Z) @ Z.T
    y2_res = y2 - Z @ (Zpinv @ y2)
    xlead = X2_i[:, full_names2.index("abs_r_wkend_pct_lead")]
    xlead_res = xlead - Z @ (Zpinv @ xlead)
    # OLS of residuals with intercept for convenience
    Xres = add_intercept(xlead_res[:, None])
    res_fwl = inference_cluster(y2_res, Xres, cl2, coef_index=1)
    fwl_report = {
        "beta_res": float(res_fwl["beta"][1]),
        "se_res": float(res_fwl["se"][1]),
        "t_res": float(res_fwl["t"][1]),
        "p_res_cluster": float(res_fwl["p"][1]),
    }

    # ---------------- Debug JSON ----------------
    # Random spot-check of 5 consecutive pairs
    try:
        spot = mon_df[mon_df["is_consecutive"] & mon_df["r_t1"].notna()].copy().iloc[:5][["date", "r_t", "date_next", "r_t1"]]
        spot_list = [
            {
                "monday_t": str(row["date"].date()),
                "abs_r_t": float(abs(row["r_t"])) if pd.notna(row["r_t"]) else None,
                "monday_t1": str(row["date_next"].date()) if pd.notna(row["date_next"]) else None,
                "abs_r_t1": float(abs(row["r_t1"])) if pd.notna(row["r_t1"]) else None,
            }
            for _, row in spot.iterrows()
        ]
    except Exception:
        spot_list = []

    debug = {
        "corr_abs_r_t_r_t1": corr_t_t1,
        "n_mondays": int(len(mon_df)),
        "n_consecutive_pairs": int(mon_df["is_consecutive"].sum()),
        "p1": {"n": p1_report["n"], "clusters": p1_report["clusters"]},
        "p2": {"n": p2_report["n"], "clusters": p2_report["clusters"]},
        "fwl": fwl_report,
        "spot_check": spot_list,
    }
    with open(os.path.join(out_dir, "debug.json"), "w", encoding="utf-8") as f:
        json.dump(debug, f, indent=2)

    # Summary
    with open(os.path.join(out_dir, "summary.txt"), "w", encoding="utf-8") as f:
        f.write(
            f"P1 lead-only: gamma = {p1_report['gamma_lead']:.4f}, SE = {p1_report['se_lead']:.4f}, t = {p1_report['t_lead']:.3f}, "
            f"p_cluster = {p1_report['p_lead_cluster']:.3f}, p_boot = {p1_report['p_lead_boot']:.3f}, "
            f"R2 = {p1_report['r2']:.3f}, n = {p1_report['n']}, clusters = {p1_report['clusters']}\n"
        )
        f.write(
            f"P2 w/ volatility control: beta = {p2_report['beta_contemp']:.4f}, gamma = {p2_report['gamma_lead']:.4f}, "
            f"SE_gamma = {p2_report['se_lead']:.4f}, t_gamma = {p2_report['t_lead']:.3f}, "
            f"p_gamma_cluster = {p2_report['p_lead_cluster']:.3f}, p_gamma_boot = {p2_report['p_lead_boot']:.3f}, "
            f"R2 = {p2_report['r2']:.3f}, n = {p2_report['n']}, clusters = {p2_report['clusters']}\n"
        )
        f.write(
            f"P2+ (t+2): gamma2 = {p2p_report['gamma2_lead2']:.4f}, SE = {p2p_report['se_lead2']:.4f}, t = {p2p_report['t_lead2']:.3f}, "
            f"p_cluster = {p2p_report['p_lead2_cluster']:.3f}, p_boot = {p2p_report['p_lead2_boot']:.3f}, "
            f"R2 = {p2p_report['r2']:.3f}, n = {p2p_report['n']}, clusters = {p2p_report['clusters']}\n"
        )
        f.write(
            f"FWL residual test: beta_res = {fwl_report['beta_res']:.4f}, SE = {fwl_report['se_res']:.4f}, t = {fwl_report['t_res']:.3f}, "
            f"p_cluster = {fwl_report['p_res_cluster']:.3f}; corr(|r_t|,|r_t+1|) = {debug['corr_abs_r_t_r_t1']:.3f}\n"
        )

    print("Wrote placebo outputs to:", out_dir)


if __name__ == "__main__":
    main()

