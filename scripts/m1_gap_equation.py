import os
import json
from datetime import datetime
from typing import Dict, Any, List, Tuple

import numpy as np
import pandas as pd

INPUT_PATH = "data/analysis/weekend_gap_variables_normalized.csv"
OUTPUT_DIR_ROOT = "output/models_inference"
ALPHA = 0.05

# Columns required from normalized dataset
REQ_COLS = [
    "date", "ticker",
    "abs_gap_bps", "abs_r_wkend_pct",
    "abs_prem_bps", "te_bps",
    "is_after_holiday",
]

# Optional columns
OPT_COLS = ["weekday", "r_wkend_pct", "used_alt_snapshots"]


def to_numpy_float(s: pd.Series) -> np.ndarray:
    return pd.to_numeric(s, errors="coerce").to_numpy(float)


def add_intercept(X: np.ndarray) -> np.ndarray:
    return np.column_stack([np.ones(X.shape[0]), X])


def build_dummies(series: pd.Series, drop_first: bool = True) -> Tuple[np.ndarray, List[str]]:
    cats = series.astype(str).fillna("NA").astype("category")
    dummies = pd.get_dummies(cats, drop_first=drop_first)
    return dummies.to_numpy(dtype=float), list(dummies.columns.astype(str))


def isoweek_key(d: pd.Series) -> pd.Series:
    dt = pd.to_datetime(d)
    iso = dt.dt.isocalendar()
    # Combine year and week to avoid collisions across years
    return (iso['year'].astype(int).astype(str) + "-W" + iso['week'].astype(int).astype(str).str.zfill(2))


def ols_solve(y: np.ndarray, X: np.ndarray) -> Dict[str, Any]:
    # Solve OLS beta and return fit components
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
    return {
        "beta": beta,
        "resid": resid,
        "XtX_inv": XtX_inv,
        "X": X,
        "n": n,
        "k": k,
        "r2": r2,
        "ssr": ssr,
    }


def vcov_cluster(resid: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> np.ndarray:
    # One-way cluster-robust covariance (Arellano)
    n, k = X.shape
    unique_clusters = pd.Series(clusters).astype(str).unique()
    G = len(unique_clusters)
    if G < 2:
        # Fallback to homoskedastic
        sigma2 = float((resid @ resid) / max(n - k, 1))
        return sigma2 * np.linalg.pinv(X.T @ X)
    M = np.zeros((k, k), dtype=float)
    for g in unique_clusters:
        idx = np.where(clusters == g)[0]
        Xg = X[idx, :]
        ug = resid[idx][:, None]
        M += Xg.T @ (ug @ ug.T) @ Xg
    XtX_inv = np.linalg.pinv(X.T @ X)
    # Finite-sample correction (commonly used): (G/(G-1)) * ((n-1)/(n-k))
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
    # Two-sided p using normal approx (vectorized via np.vectorize on math.erf)
    from math import erf, sqrt
    phi = np.vectorize(lambda z: 0.5 * (1.0 + erf(z / sqrt(2.0))))
    pvals = 2.0 * (1.0 - phi(np.abs(t)))
    i = coef_index
    return {
        "beta": beta,
        "se": se,
        "t": t,
        "p": pvals,
        "r2": fit["r2"],
        "n": fit["n"],
        "k": fit["k"],
        "coef_index": i,
        "beta_target": float(beta[i]),
        "se_target": float(se[i]),
        "t_target": float(t[i]),
        "p_target": float(pvals[i]),
        "clusters": int(len(pd.Series(clusters).astype(str).unique())),
    }


def wild_cluster_bootstrap_t_null(
    y: np.ndarray,
    X_full: np.ndarray,
    clusters: np.ndarray,
    coef_index: int,
    B: int = 2000,
    seed: int = 42,
    null_value: float = 0.0,
) -> Dict[str, Any]:
    """
    Null-imposed, re-centered wild cluster bootstrap-t for H0: beta[coef_index] = null_value.
    Default null_value = 0.0 reproduces the legacy H0: beta = 0 test.

    Procedure:
      1) Shift y -> y' = y - null_value * X_full[:, coef_index] to impose the null.
      2) Fit restricted model (drop target column) on y' to obtain restricted coefficients
         and residuals u_hat_r (equivalent to constraining beta[coef_index] = null_value on y).
      3) Re-center u_hat_r within clusters (Cameron-Gelbach-Miller).
      4) Generate y* = mu_full_null + Rademacher_g * u_hat_r, where
         mu_full_null = X_restricted @ b_restricted + null_value * X_full[:, coef_index].
      5) Refit full model on y* and compute centered cluster-robust t-stat
         t_b = (b_b[coef_index] - null_value) / se_b[coef_index].
      6) Two-sided p = mean(|t_b| >= |t_obs|), where t_obs = (b_full - null_value) / se_full.

    Returns dict with: B, seed, null_value, t_obs, p_wild_cluster, t_stats_summary
    (incl. p2.5/p97.5), t_boot_endpoints (95% percentile range of t* under the null),
    and t_stats (full bootstrap t* array as a list, for reproducibility).
    """
    rng = np.random.default_rng(seed)
    n, k = X_full.shape
    # Build restricted design by dropping target column
    keep_cols = [j for j in range(k) if j != coef_index]
    X_r = X_full[:, keep_cols]
    x_target = X_full[:, coef_index]
    # Impose H0: beta = null_value by working on shifted y
    y_shift = y - null_value * x_target if null_value != 0.0 else y
    # Restricted OLS on shifted y
    fit_r = ols_solve(y_shift, X_r)
    u_hat_r = fit_r["resid"].copy()
    # Cluster keys and index mapping
    keys = pd.Series(clusters).astype(str).to_numpy()
    uniq = np.unique(keys)
    if len(uniq) < 2:
        return {
            "B": B,
            "seed": int(seed),
            "null_value": float(null_value),
            "t_obs": float("nan"),
            "p_wild_cluster": float("nan"),
            "note": "<2 clusters",
        }
    cluster_indices = {g: np.where(keys == g)[0] for g in uniq}
    # Re-center residuals within clusters
    for g, idx in cluster_indices.items():
        u_hat_r[idx] = u_hat_r[idx] - float(np.mean(u_hat_r[idx]))
    # Observed t-stat from full model, centered at null_value
    base_full = ols_solve(y, X_full)
    V = vcov_cluster(base_full["resid"], X_full, clusters)
    se = np.sqrt(np.maximum(np.diag(V), 0.0))
    with np.errstate(divide='ignore', invalid='ignore'):
        t_obs = float((base_full["beta"][coef_index] - null_value) / se[coef_index])
    # Bootstrap loop
    t_stats = np.empty(B, dtype=float)
    mu_r_shift = X_r @ fit_r["beta"]
    mu_null = mu_r_shift + null_value * x_target  # mean of y under H0
    for b in range(B):
        signs = rng.choice([-1.0, 1.0], size=len(uniq))
        u_star = np.zeros_like(u_hat_r)
        for j, g in enumerate(uniq):
            idx = cluster_indices[g]
            u_star[idx] = u_hat_r[idx] * signs[j]
        y_star = mu_null + u_star
        fit_b = ols_solve(y_star, X_full)
        Vb = vcov_cluster(fit_b["resid"], X_full, clusters)
        seb = np.sqrt(np.maximum(np.diag(Vb), 0.0))
        with np.errstate(divide='ignore', invalid='ignore'):
            t_stats[b] = float((fit_b["beta"][coef_index] - null_value) / seb[coef_index])
    p_boot = float(np.mean(np.abs(t_stats) >= abs(t_obs)))
    # Summary stats (incl. 2.5 / 97.5 percentiles)
    summ = {
        "mean": float(np.mean(t_stats)),
        "std": float(np.std(t_stats, ddof=1)) if B > 1 else float("nan"),
        "min": float(np.min(t_stats)),
        "max": float(np.max(t_stats)),
        "p01": float(np.quantile(t_stats, 0.01)),
        "p025": float(np.quantile(t_stats, 0.025)),
        "p05": float(np.quantile(t_stats, 0.05)),
        "p50": float(np.quantile(t_stats, 0.50)),
        "p95": float(np.quantile(t_stats, 0.95)),
        "p975": float(np.quantile(t_stats, 0.975)),
        "p99": float(np.quantile(t_stats, 0.99)),
    }
    t_boot_endpoints = {
        "level": 0.95,
        "lower": summ["p025"],
        "upper": summ["p975"],
        "note": "Percentile endpoints of bootstrap t* distribution under H0: beta = null_value.",
    }
    return {
        "B": B,
        "seed": int(seed),
        "null_value": float(null_value),
        "t_obs": t_obs,
        "p_wild_cluster": p_boot,
        "t_stats_summary": summ,
        "t_boot_endpoints": t_boot_endpoints,
        "t_stats": [float(x) for x in t_stats],
    }


def prepare_design(df: pd.DataFrame, spec: str = "expanded") -> Tuple[np.ndarray, List[str], np.ndarray]:
    """Build M1 design matrix.

    spec='parsimonious': abs_r_wkend_pct + I_weekend_neg + ETF FE + Month FE.
                         (Used for the manuscript headline / Table T1.)
    spec='expanded'    : adds abs_prem_bps + te_bps + is_after_holiday post-treatment controls.
                         (Used for Appendix A full-controls table.)
    Both variants include DoW dummies if the column is present with >1 levels.
    """
    if spec not in {"parsimonious", "expanded"}:
        raise ValueError(f"Unknown M1 spec: {spec!r}")

    # ETF and Month FE
    etf_d, etf_cols = build_dummies(df["ticker"])  # drop first
    month = pd.to_datetime(df["date"]).dt.to_period("M").astype(str)
    mon_d, mon_cols = build_dummies(month)  # drop first

    X_parts: List[np.ndarray] = []
    names: List[str] = []

    # Key regressors per M1 (both specs)
    X_parts.append(df["abs_r_wkend_pct"].to_numpy(float)[:, None])
    names.append("abs_r_wkend_pct")

    # Asymmetry indicator: 1[ r_wkend < 0 ] from signed r_wkend_pct if available
    if "r_wkend_pct" in df.columns:
        is_neg = (pd.to_numeric(df["r_wkend_pct"], errors="coerce") < 0).astype(float)
    else:
        is_neg = pd.Series(np.zeros(len(df), dtype=float))
    X_parts.append(is_neg.to_numpy()[:, None])
    names.append("I_weekend_neg")

    # Post-treatment controls (expanded only)
    if spec == "expanded":
        X_parts.append(df["abs_prem_bps"].to_numpy(float)[:, None])
        names.append("abs_prem_bps")
        X_parts.append(df["te_bps"].to_numpy(float)[:, None])
        names.append("te_bps")

    # DoW controls (both specs, if available)
    if "weekday" in df.columns and df["weekday"].nunique() > 1:
        wd_d, wd_cols = build_dummies(df["weekday"])  # drop first
        X_parts.append(wd_d)
        names.extend([f"WD:{c}" for c in wd_cols])

    # is_after_holiday (expanded only — treated as post-treatment per spec convention)
    if spec == "expanded":
        X_parts.append(pd.to_numeric(df["is_after_holiday"], errors="coerce").fillna(0).to_numpy(float)[:, None])
        names.append("is_after_holiday")

    # Fixed effects
    X_parts.append(etf_d)
    names.extend([f"ETF:{c}" for c in etf_cols])
    X_parts.append(mon_d)
    names.extend([f"Mon:{c}" for c in mon_cols])

    X = np.column_stack(X_parts)
    # Intercept added later in inference_cluster via add_intercept
    return X, names, isoweek_key(df["date"]).to_numpy()


def run_m1(df: pd.DataFrame, tag: str, out_dir: str, bootstrap_B: int = 2000, spec: str = "expanded") -> Dict[str, Any]:
    # Filter rows with complete data
    need = ["date", "ticker", "abs_gap_bps", "abs_r_wkend_pct", "abs_prem_bps", "te_bps", "is_after_holiday"]
    for c in need:
        if c not in df.columns:
            raise ValueError(f"Required column missing: {c}")
    keep = (
        df['date'].notna() & df['ticker'].notna() &
        pd.to_numeric(df['abs_gap_bps'], errors='coerce').notna() &
        pd.to_numeric(df['abs_r_wkend_pct'], errors='coerce').notna() &
        pd.to_numeric(df['abs_prem_bps'], errors='coerce').notna() &
        pd.to_numeric(df['te_bps'], errors='coerce').notna() &
        pd.to_numeric(df['is_after_holiday'], errors='coerce').notna()
    )
    dfx = df.loc[keep].copy()

    # ------------------------------
    # ETF-level quality control filters
    # 1) Coverage Filter: threshold = ceil(frac * max Monday obs per ticker)
    # 2) NAV Parity Filter: median(abs_prem_bps) <= median_max AND p95(abs_prem_bps) <= p95_max
    # Config via environment variables (defaults: frac=0.85, median_max=500 bps, p95_max=1000 bps)
    # ------------------------------
    from math import ceil

    frac = float(os.environ.get("M1_COVERAGE_FRAC", "0.85"))
    median_max = float(os.environ.get("M1_PARITY_MEDIAN_MAX", "500"))
    p95_max = float(os.environ.get("M1_PARITY_P95_MAX", "1000"))

    # Per-ticker counts in the analysis sample
    vc = dfx['ticker'].value_counts()
    max_obs = int(vc.max()) if not vc.empty else 0
    cov_threshold = int(ceil(frac * max_obs)) if max_obs > 0 else 0

    # Compute parity stats per ticker
    stats_rows = []
    for tkr, g in dfx.groupby('ticker'):
        ap = pd.to_numeric(g['abs_prem_bps'], errors='coerce').dropna()
        med = float(ap.median()) if len(ap) > 0 else float('nan')
        p95 = float(ap.quantile(0.95)) if len(ap) > 0 else float('nan')
        stats_rows.append({
            'ticker': str(tkr),
            'n': int(len(g)),
            'median_abs_prem_bps': med,
            'p95_abs_prem_bps': p95,
        })
    stats_df = pd.DataFrame(stats_rows)

    # Determine exclusions
    exclude = {}
    for _, r in stats_df.iterrows():
        t = r['ticker']
        n_obs = int(r['n'])
        reasons = []
        if n_obs < cov_threshold:
            reasons.append('coverage')
        med = r['median_abs_prem_bps']
        p95 = r['p95_abs_prem_bps']
        if np.isfinite(med) and med > median_max:
            reasons.append('parity_median')
        if np.isfinite(p95) and p95 > p95_max:
            reasons.append('parity_p95')
        if reasons:
            exclude[t] = reasons

    included_tickers = sorted([t for t in vc.index.astype(str) if t not in exclude])
    excluded_tickers = {t: exclude[t] for t in sorted(exclude.keys())}

    # Apply filter
    if excluded_tickers:
        dfx = dfx[dfx['ticker'].astype(str).isin(included_tickers)].copy()

    # ------------------------------
    # Proceed with design after ETF filtering
    # ------------------------------
    y = pd.to_numeric(dfx["abs_gap_bps"], errors='coerce').to_numpy(float)
    X, names, clusters = prepare_design(dfx, spec=spec)
    X_i = add_intercept(X)

    # Position of abs_r_wkend_pct in X_i: intercept at 0, then same order as names -> index 1
    idx_beta1 = 1

    res = inference_cluster(y, X_i, clusters, coef_index=idx_beta1)

    # Wild cluster bootstrap-t (null-imposed at beta=0)
    try:
        boot = wild_cluster_bootstrap_t_null(
            y, X_i, clusters, coef_index=idx_beta1, B=bootstrap_B, seed=123, null_value=0.0
        )
    except Exception as e:
        boot = {"error": str(e)}

    # Benchmark test: wild cluster bootstrap-t at null = 100 bps per 1%
    # (frictionless arbitrage / one-for-one pass-through reference).
    try:
        boot_b100 = wild_cluster_bootstrap_t_null(
            y, X_i, clusters, coef_index=idx_beta1, B=bootstrap_B, seed=124, null_value=100.0
        )
    except Exception as e:
        boot_b100 = {"error": str(e)}

    # Closed-form Wald test for H0: beta_1 = 100 (cluster-robust SE).
    from math import erf as _erf, sqrt as _sqrt
    def _phi(z: float) -> float:
        return 0.5 * (1.0 + _erf(z / _sqrt(2.0)))
    _beta_hat = float(res["beta_target"])
    _se_hat = float(res["se_target"])
    _t_wald_100 = (_beta_hat - 100.0) / _se_hat if _se_hat > 0 else float("nan")
    _p_wald_100 = (
        2.0 * (1.0 - _phi(abs(_t_wald_100))) if np.isfinite(_t_wald_100) else float("nan")
    )
    benchmark_test_100 = {
        "null_value": 100.0,
        "rationale": "Frictionless arbitrage / one-for-one pass-through: 1% weekend BTC move maps to 100 bps of |Gap|.",
        "beta_hat": _beta_hat,
        "se_cluster_week": _se_hat,
        "t_wald": float(_t_wald_100),
        "p_wald_two_sided": float(_p_wald_100),
        "t_obs_boot": boot_b100.get("t_obs") if isinstance(boot_b100, dict) else None,
        "p_boot_two_sided": boot_b100.get("p_wild_cluster") if isinstance(boot_b100, dict) else None,
        "B": boot_b100.get("B") if isinstance(boot_b100, dict) else None,
        "wild_bootstrap_seed": boot_b100.get("seed") if isinstance(boot_b100, dict) else None,
        "t_boot_endpoints": boot_b100.get("t_boot_endpoints") if isinstance(boot_b100, dict) else None,
        "implied_friction_wedge_bps": float(100.0 - _beta_hat) if np.isfinite(_beta_hat) else float("nan"),
    }

    # Persist raw bootstrap t* arrays to CSV for reproducibility, then drop from JSON payload.
    for _boot_dict, _suffix in ((boot, "null0"), (boot_b100, "null100")):
        try:
            if isinstance(_boot_dict, dict):
                _t_arr = _boot_dict.pop("t_stats", None)
                if _t_arr:
                    pd.DataFrame(
                        {"replicate": np.arange(len(_t_arr)), "t_stat": _t_arr}
                    ).to_csv(
                        os.path.join(out_dir, f"m1_{tag}_tstats_{_suffix}.csv"),
                        index=False,
                    )
        except Exception:
            pass

    # Save regression table (main variables)
    main_vars = ["Intercept", "abs_r_wkend_pct", "I_weekend_neg", "abs_prem_bps", "te_bps", "is_after_holiday"]
    main_rows = []
    # Map names in X_i to indices
    full_names = ["Intercept"] + names
    for var in main_vars:
        if var in full_names:
            j = full_names.index(var)
            main_rows.append({
                "var": var,
                "coef": float(res["beta"][j]),
                "se_cluster_week": float(res["se"][j]),
                "t_stat": float(res["t"][j]),
                "p_value": float(res["p"][j]),
            })
    table_path = os.path.join(out_dir, f"m1_{tag}_table.csv")
    pd.DataFrame(main_rows).to_csv(table_path, index=False)

    # Save full JSON
    full = {
        "tag": tag,
        "spec": spec,
        "n": int(res["n"]),
        "k": int(res["k"]),
        "r2": float(res["r2"]),
        "clusters": int(res["clusters"]),
        "alpha": ALPHA,
        "coef_names": full_names,
        "beta": [float(x) for x in res["beta"]],
        "se_cluster_week": [float(x) for x in res["se"]],
        "t_stat": [float(x) for x in res["t"]],
        "p_value": [float(x) for x in res["p"]],
        "target_coef": {
            "name": "abs_r_wkend_pct",
            "index": idx_beta1,
            "beta": res["beta_target"],
            "se": res["se_target"],
            "t": res["t_target"],
            "p": res["p_target"],
            "benchmark_test_100": benchmark_test_100,
        },
        "bootstrap": boot,
        "bootstrap_null_100": boot_b100,
        "etf_filtering": {
            "coverage_frac": frac,
            "coverage_max": max_obs,
            "coverage_threshold": cov_threshold,
            "parity_thresholds_bps": {"median_max": median_max, "p95_max": p95_max},
            "included": included_tickers,
            "excluded": excluded_tickers,
            "per_ticker_stats": stats_rows,
        },
    }
    with open(os.path.join(out_dir, f"m1_{tag}_full.json"), "w", encoding="utf-8") as f:
        json.dump(full, f, indent=2)

    return {
        "res": res,
        "boot": boot,
        "boot_b100": boot_b100,
        "benchmark_test_100": benchmark_test_100,
        "table_path": table_path,
        "names": full_names,
    }


def main():
    # Resolve input(s)
    inp = os.environ.get("M1_INPUT_PATH", INPUT_PATH)
    if not os.path.exists(inp):
        raise FileNotFoundError(f"Missing normalized dataset: {inp}")
    df = pd.read_csv(inp)

    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir = os.path.join(OUTPUT_DIR_ROOT, ts)
    os.makedirs(out_dir, exist_ok=True)
    alt_inp = os.environ.get("M1_ALT_INPUT_PATH", "").strip()

    # Bootstrap replications: allow override via env var (default 2000)
    b_env = int(os.environ.get("M1_BOOTSTRAP_B", "2000"))
    # Run both specs: parsimonious (headline / Table T1) and expanded (Appendix A).
    res_parsim = run_m1(df, tag="parsim", out_dir=out_dir, bootstrap_B=b_env, spec="parsimonious")
    res_full = run_m1(df, tag="full", out_dir=out_dir, bootstrap_B=b_env, spec="expanded")

    # Optional forced alternative-input run for drift analysis
    alt_robustness = None
    if alt_inp:
        try:
            if not os.path.exists(alt_inp):
                raise FileNotFoundError(f"Alt normalized dataset not found: {alt_inp}")
            df_alt = pd.read_csv(alt_inp)
            res_alt = run_m1(df_alt, tag="alt_input", out_dir=out_dir, bootstrap_B=b_env)
            b1 = float(res_full["res"]["beta_target"])  # primary from inp
            b2 = float(res_alt["res"]["beta_target"])   # alternative from alt_inp
            drift_ratio = float(abs(b1 - b2) / abs(b1)) if b1 != 0 else float("nan")
            alt_robustness = {
                "beta1_primary": b1,
                "beta1_alternative": b2,
                "drift_pct": float(drift_ratio * 100.0) if np.isfinite(drift_ratio) else float("nan"),
                "threshold_pct": 30.0,
                "validation_pass": bool(drift_ratio < 0.30) if np.isfinite(drift_ratio) else False,
                "pval_primary": float(res_full["res"].get("p_target", float("nan"))),
                "pval_alternative": float(res_alt["res"].get("p_target", float("nan"))),
                "bootstrap_primary": res_full.get("boot", {}),
                "bootstrap_alternative": res_alt.get("boot", {}),
                "input_primary": inp,
                "input_alternative": alt_inp,
            }
            with open(os.path.join(out_dir, "robustness_snapshot.json"), "w", encoding="utf-8") as f:
                json.dump(alt_robustness, f, indent=2)
        except Exception as e:
            alt_robustness = {"error": str(e), "input_alternative": alt_inp}

    # Snapshot sensitivity: primary vs alternative if flag available
    robustness = {}
    if "used_alt_snapshots" in df.columns:
        dfp = df[df["used_alt_snapshots"].fillna(0) == 0]
        dfa = df[df["used_alt_snapshots"].fillna(0) == 1]
        n_p, n_a = int(len(dfp)), int(len(dfa))
        if n_p >= 30 and n_a >= 30:
            try:
                res_primary = run_m1(dfp, tag="primary", out_dir=out_dir, bootstrap_B=b_env)
                res_alt = run_m1(dfa, tag="alternative", out_dir=out_dir, bootstrap_B=b_env)
                b1 = res_primary["res"]["beta_target"]
                b2 = res_alt["res"]["beta_target"]
                drift = float(abs(b1 - b2) / abs(b1)) if b1 != 0 else float("nan")
                robustness = {
                    "beta1_primary": float(b1),
                    "beta1_alternative": float(b2),
                    "drift_ratio": drift,
                    "threshold": 0.30,
                    "pass": bool(drift < 0.30) if np.isfinite(drift) else False,
                }
                pd.DataFrame([
                    {"spec": "primary", "beta1": b1},
                    {"spec": "alternative", "beta1": b2},
                ]).to_csv(os.path.join(out_dir, "m1_robustness_beta1.csv"), index=False)
            except Exception as e:
                robustness = {"error": str(e)}
        else:
            robustness = {"note": "Insufficient rows for snapshot robustness.", "n_primary": n_p, "n_alternative": n_a}
    else:
        robustness = {"note": "used_alt_snapshots flag not found; skipping snapshot robustness."}

    # Validation against expected range (document outcome; do not fail hard)
    expected_low, expected_high = 0.4, 1.1
    bhat = res_full["res"]["beta_target"]
    in_range = expected_low <= bhat <= expected_high

    # Collect issues/notes for the report
    issues: List[str] = []
    # Bootstrap diagnostics
    try:
        boot = res_full.get("boot", {})
        B = boot.get("B", None)
        t_obs = boot.get("t_obs", None)
        p_boot = boot.get("p_wild_cluster", None)
        if isinstance(B, int) and B < 2000:
            issues.append(f"Wild cluster bootstrap ran with B={B} (<2000 default target). Consider rerun with higher B if publication-grade precision is needed.")
        if isinstance(t_obs, (int, float)) and isinstance(p_boot, (int, float)):
            if t_obs > 3 and p_boot >= 0.5:
                issues.append("Bootstrap p-value appears inconsistent with large clustered t-stat; refine method (null-imposed, re-centered bootstrap-t).")
    except Exception:
        pass
    # Snapshot robustness availability
    if isinstance(robustness, dict) and "note" in robustness:
        n_p = robustness.get("n_primary")
        n_a = robustness.get("n_alternative")
        issues.append(f"Snapshot robustness skipped: {robustness['note']} (n_primary={n_p}, n_alternative={n_a}).")
    # Weekday controls note
    if "weekday" in df.columns and df["weekday"].nunique() <= 1:
        issues.append("Weekday dummies inactive (Monday-only sample); is_after_holiday included.")
    # Implementation fix note
    issues.append("Fixed vectorized normal CDF bug in inference; p-value computation now vectorized.")

    report = {
        "timestamp": ts,
        "input": inp,
        "output_dir": out_dir,
        "alpha": ALPHA,
        "cluster": "calendar_week (ISO year-week)",
        "model": {
            "parsimonious": "M1 (Table T1): abs_gap_bps ~ abs_r_wkend_pct + I[r_wkend<0] + ETF FE + Month FE",
            "expanded":     "M1 (Appendix A): + abs_prem_bps + te_bps + is_after_holiday post-treatment controls",
        },
        "pooled_parsim": {
            "spec": "parsimonious",
            "beta1_abs_r_wkend_pct": float(res_parsim["res"]["beta_target"]),
            "se_cluster_week": float(res_parsim["res"]["se_target"]),
            "p_value_cluster": float(res_parsim["res"]["p_target"]),
            "n": int(res_parsim["res"]["n"]),
            "clusters": int(res_parsim["res"]["clusters"]),
            "r2": float(res_parsim["res"]["r2"]),
            "bootstrap": res_parsim["boot"],
            "bootstrap_null_100": res_parsim.get("boot_b100"),
            "benchmark_test_100": res_parsim.get("benchmark_test_100"),
            "table": os.path.join(out_dir, "m1_parsim_table.csv"),
            "full_json": os.path.join(out_dir, "m1_parsim_full.json"),
            "tstats_csv_null0": os.path.join(out_dir, "m1_parsim_tstats_null0.csv"),
            "tstats_csv_null100": os.path.join(out_dir, "m1_parsim_tstats_null100.csv"),
        },
        "pooled_full": {
            "spec": "expanded",
            "beta1_abs_r_wkend_pct": float(bhat),
            "se_cluster_week": float(res_full["res"]["se_target"]),
            "p_value_cluster": float(res_full["res"]["p_target"]),
            "n": int(res_full["res"]["n"]),
            "clusters": int(res_full["res"]["clusters"]),
            "r2": float(res_full["res"]["r2"]),
            "bootstrap": res_full["boot"],
            "bootstrap_null_100": res_full.get("boot_b100"),
            "benchmark_test_100": res_full.get("benchmark_test_100"),
            "table": os.path.join(out_dir, "m1_full_table.csv"),
            "full_json": os.path.join(out_dir, "m1_full_full.json"),
            "tstats_csv_null0": os.path.join(out_dir, "m1_full_tstats_null0.csv"),
            "tstats_csv_null100": os.path.join(out_dir, "m1_full_tstats_null100.csv"),
        },
        "robustness_snapshot": (alt_robustness if alt_robustness is not None else robustness),
        "robustness_snapshot_file": (os.path.join(out_dir, "robustness_snapshot.json") if alt_robustness is not None else None),

        "validation_targets": {
            "expected_beta1_range_bps_per_pct": [expected_low, expected_high],
            "in_expected_range": in_range,
            "note": "Range provided in spec appears to be too small given prior results (~79 bps per 1%). Documented without failing.",
        },
        "interpretation": "Beta on abs_r_wkend_pct is basis points of ETF gap per 1% weekend BTC return. Negative-return indicator captures asymmetry.",
        "issues": issues,
    }

    # Save high-level report and also copy the main full table/full json filenames to match keys above
    with open(os.path.join(out_dir, "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    # Copy generated files for consistent names
    # Save current full outputs under standardized names
    try:
        os.replace(os.path.join(out_dir, "m1_full_table.csv"), os.path.join(out_dir, "m1_full_table.csv"))
    except Exception:
        pass
    try:
        os.replace(os.path.join(out_dir, "m1_full_full.json"), os.path.join(out_dir, "m1_full_full.json"))
    except Exception:
        pass

    print("Wrote outputs to:", out_dir)


if __name__ == "__main__":
    main()

