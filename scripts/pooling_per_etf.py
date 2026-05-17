import os
import json
from datetime import datetime
from typing import Dict, Any, List

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

INPUT_PATH = "data/analysis/weekend_gap_variables_normalized.csv"
OUTPUT_DIR_ROOT = "output/analysis_pooling"

REQ_COLS = [
    "date", "ticker", "abs_gap_bps", "abs_r_wkend_pct", "abs_prem_bps", "te_bps"
]

MIN_PER_ETF_OBS = 30


def ols_with_intercept(y: np.ndarray, X: np.ndarray) -> Dict[str, Any]:
    # X assumed already includes all regressors; we'll add intercept here
    n = y.shape[0]
    X_i = np.column_stack([np.ones(n), X])
    # Solve OLS
    beta, *_ = np.linalg.lstsq(X_i, y, rcond=None)
    yhat = X_i @ beta
    resid = y - yhat
    k = X_i.shape[1]
    # Variance estimates
    ssr = float((resid ** 2).sum())
    sst = float(((y - y.mean()) ** 2).sum()) if n > 0 else np.nan
    r2 = 1.0 - ssr / sst if sst > 0 else np.nan
    dof = max(n - k, 1)
    sigma2 = ssr / dof
    XtX_inv = np.linalg.pinv(X_i.T @ X_i)
    vcov = sigma2 * XtX_inv
    se = np.sqrt(np.diag(vcov))
    tstat = beta / se
    # 95% CI using normal approx
    z = 1.96
    ci_l = beta - z * se
    ci_u = beta + z * se
    return {
        "beta": beta,
        "se": se,
        "t": tstat,
        "ci95_l": ci_l,
        "ci95_u": ci_u,
        "r2": r2,
        "n": n,
        "k": k,
        "ssr": ssr,
        "sigma2": sigma2,
    }


def build_dummies(series: pd.Series) -> (np.ndarray, List[str]):
    cats = series.astype(str).fillna("NA").astype("category")
    dummies = pd.get_dummies(cats, drop_first=True)
    return dummies.to_numpy(dtype=float), list(dummies.columns.astype(str))


def run_pooled(df: pd.DataFrame) -> Dict[str, Any]:
    # Construct FE dummies
    etf_d, etf_cols = build_dummies(df["ticker"])  # ETF FE (drop first)
    month = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    mon_d, mon_cols = build_dummies(month)  # Month FE (drop first)

    X_base = np.column_stack([
        df["abs_r_wkend_pct"].to_numpy(float),
        df["abs_prem_bps"].to_numpy(float),
        df["te_bps"].to_numpy(float),
    ])
    X = np.column_stack([X_base, etf_d, mon_d])
    y = df["abs_gap_bps"].to_numpy(float)

    res = ols_with_intercept(y, X)

    # Names: intercept + base + etf + month
    names = ["Intercept", "abs_r_wkend_pct", "abs_prem_bps", "te_bps"] + \
            [f"ETF:{c}" for c in etf_cols] + [f"Mon:{c}" for c in mon_cols]

    # Build a table for the main variables
    main_idx = [0, 1, 2, 3]
    table = []
    for i in main_idx:
        table.append({
            "var": names[i],
            "coef": float(res["beta"][i]),
            "se": float(res["se"][i]),
            "t": float(res["t"][i]),
            "ci95_l": float(res["ci95_l"][i]),
            "ci95_u": float(res["ci95_u"][i]),
        })

    return {
        "names": names,
        "result": res,
        "main_table": table,
    }


def run_per_etf(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    by_ticker = df.groupby("ticker", dropna=False)
    for ticker, g in by_ticker:
        n = len(g)
        if n < MIN_PER_ETF_OBS:
            continue
        # Month FE within ETF
        mon_d, mon_cols = build_dummies(pd.to_datetime(g["date"]).dt.to_period("M").astype(str))
        X_base = np.column_stack([
            g["abs_r_wkend_pct"].to_numpy(float),
            g["abs_prem_bps"].to_numpy(float),
            g["te_bps"].to_numpy(float),
        ])
        X = np.column_stack([X_base, mon_d])
        y = g["abs_gap_bps"].to_numpy(float)
        res = ols_with_intercept(y, X)
        # Index: 0 intercept, 1 abs_r_wkend_pct, 2 abs_prem_bps, 3 te_bps
        b1 = float(res["beta"][1])
        se1 = float(res["se"][1])
        t1 = float(res["t"][1])
        ci_l = float(res["ci95_l"][1])
        ci_u = float(res["ci95_u"][1])
        rows.append({
            "ticker": str(ticker),
            "n": int(n),
            "beta_abs_r_wkend_pct": b1,
            "se": se1,
            "t": t1,
            "ci95_l": ci_l,
            "ci95_u": ci_u,
        })
    return pd.DataFrame(rows)


def forest_plot(df_coef: pd.DataFrame, out_png: str) -> None:
    if df_coef.empty:
        return
    d = df_coef.sort_values("beta_abs_r_wkend_pct")
    y_pos = np.arange(len(d))
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(d))))
    ax.errorbar(d["beta_abs_r_wkend_pct"], y_pos, xerr=1.96 * d["se"], fmt='o', color='navy', ecolor='lightgray', capsize=3)
    ax.axvline(0, color='black', linewidth=0.8, linestyle='--')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(d["ticker"].tolist())
    ax.set_xlabel("Beta on abs_r_wkend_pct (bps per 1% BTC weekend return)")
    ax.set_title("Per-ETF Beta Estimates with 95% CI")
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, dpi=150)
    plt.close(fig)


def main():
    if not os.path.exists(INPUT_PATH):
        raise FileNotFoundError(f"Missing normalized dataset: {INPUT_PATH}")
    df = pd.read_csv(INPUT_PATH)

    # Keep rows with required data
    for c in REQ_COLS:
        if c not in df.columns:
            raise ValueError(f"Required column missing: {c}")
    msk = df[REQ_COLS].apply(lambda s: pd.to_numeric(s, errors='coerce') if s.name not in ('date','ticker') else s)
    # Ensure date/ticker are present and non-null
    good = (
        df['date'].notna() & df['ticker'].notna() &
        df['abs_gap_bps'].apply(lambda x: pd.to_numeric(x, errors='coerce')).notna() &
        df['abs_r_wkend_pct'].apply(lambda x: pd.to_numeric(x, errors='coerce')).notna() &
        df['abs_prem_bps'].apply(lambda x: pd.to_numeric(x, errors='coerce')).notna() &
        df['te_bps'].apply(lambda x: pd.to_numeric(x, errors='coerce')).notna()
    )
    dfx = df.loc[good, REQ_COLS].copy()

    ts = datetime.now().strftime('%Y%m%d_%H%M%S')
    out_dir = os.path.join(OUTPUT_DIR_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)

    # 1) Pooled OLS with ETF and Month FE
    pooled = run_pooled(dfx)
    pooled_table = pd.DataFrame(pooled["main_table"])  # intercept + main vars
    pooled_table.to_csv(os.path.join(out_dir, "pooled_main_table.csv"), index=False)

    pooled_json = {
        "n": pooled["result"]["n"],
        "k": pooled["result"]["k"],
        "r2": pooled["result"]["r2"],
        "variables": pooled["names"],
        "beta": [float(x) for x in pooled["result"]["beta"]],
        "se": [float(x) for x in pooled["result"]["se"]],
        "t": [float(x) for x in pooled["result"]["t"]],
        "ci95_l": [float(x) for x in pooled["result"]["ci95_l"]],
        "ci95_u": [float(x) for x in pooled["result"]["ci95_u"]],
        "interpretation": "Coefficients represent basis points of ETF gap per 1% weekend BTC return (for abs_r_wkend_pct) and per unit of the scaled control variables.",
    }
    with open(os.path.join(out_dir, "pooled_results.json"), "w", encoding="utf-8") as f:
        json.dump(pooled_json, f, indent=2)

    # 2) Per-ETF heterogeneity (if feasible)
    per_etf_df = run_per_etf(dfx)
    feasible = not per_etf_df.empty
    if feasible:
        per_etf_df.to_csv(os.path.join(out_dir, "per_etf_beta_abs_r_wkend_pct.csv"), index=False)
        # Summary stats
        stats = {
            "n_etfs": int(per_etf_df.shape[0]),
            "min_obs_threshold": MIN_PER_ETF_OBS,
            "n_total_obs_included": int(dfx.shape[0]),
            "beta_mean": float(per_etf_df["beta_abs_r_wkend_pct"].mean()),
            "beta_median": float(per_etf_df["beta_abs_r_wkend_pct"].median()),
            "beta_std": float(per_etf_df["beta_abs_r_wkend_pct"].std(ddof=1)),
            "beta_min": float(per_etf_df["beta_abs_r_wkend_pct"].min()),
            "beta_max": float(per_etf_df["beta_abs_r_wkend_pct"].max()),
        }
        # Forest plot
        plot_path = os.path.join(out_dir, "forest_plot_per_etf_beta.png")
        forest_plot(per_etf_df, plot_path)
    else:
        stats = {
            "n_etfs": 0,
            "min_obs_threshold": MIN_PER_ETF_OBS,
            "n_total_obs_included": int(dfx.shape[0]),
            "note": "Insufficient observations per ETF for heterogeneity analysis.",
        }
        plot_path = None

    # 3) Summary report
    report = {
        "timestamp": ts,
        "input": INPUT_PATH,
        "output_dir": out_dir,
        "pooled": {
            "n": pooled_json["n"],
            "k": pooled_json["k"],
            "r2": pooled_json["r2"],
            "main_vars": [
                v for v in pooled_json["variables"][:4]
            ],
            "main_table_path": os.path.join(out_dir, "pooled_main_table.csv"),
            "pooled_results_path": os.path.join(out_dir, "pooled_results.json"),
        },
        "heterogeneity": {
            "feasible": feasible,
            "per_etf_table_path": os.path.join(out_dir, "per_etf_beta_abs_r_wkend_pct.csv") if feasible else None,
            "forest_plot_path": plot_path,
            "stats": stats,
        },
        "interpretation_guide": {
            "pooled": "Beta on abs_r_wkend_pct = basis points of ETF gap per 1% weekend BTC return.",
            "per_etf": "Each beta is estimated within a ticker with month FE; CI is 95% normal approximation.",
        }
    }
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print("Wrote outputs to:", out_dir)


if __name__ == "__main__":
    main()

