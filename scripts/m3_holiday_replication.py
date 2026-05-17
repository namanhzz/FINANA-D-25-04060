import os
import json
import math
from datetime import datetime, date, time, timedelta
from typing import List, Dict, Tuple

import pandas as pd
import numpy as np
import statsmodels.api as sm

try:
    from zoneinfo import ZoneInfo  # py>=3.9
except Exception:  # pragma: no cover
    from backports.zoneinfo import ZoneInfo  # type: ignore

# Paths and config
DATA_PATH = 'data/analysis/weekend_gap_variables_normalized.csv'
BTC_MINUTE_PATHS = [
    'data/market/btc-usd/btc_usd_1min_ohlcv.csv',
    'market/btc-usd/btc_usd_1min_ohlcv.csv',
]
HOLIDAY_CSV = 'data/reference/holidays.csv'
OUT_DIR = 'output/m3_holiday_replication'
M1_RUN_DIR_GLOB = 'output/models_inference/*'
INCLUDED_ETFS_FALLBACK = ["ARKB", "BITB", "BRRR", "BTCO", "EZBC", "FBTC", "GBTC", "IBIT"]

# Wild cluster bootstrap configuration
BOOT_REPS = int(os.environ.get('M3_BOOT_REPS', '2000'))
BOOT_SEED = int(os.environ.get('M3_BOOT_SEED', '42'))

ET = ZoneInfo('America/New_York')
SESSION_OPEN = time(9, 30)
SESSION_CLOSE = time(16, 0)


def _ensure_dir(p: str) -> None:
    os.makedirs(p, exist_ok=True)


def load_included_etfs_from_m1() -> List[str]:
    import glob
    try:
        dirs = [d for d in sorted(glob.glob(M1_RUN_DIR_GLOB)) if os.path.isdir(d)]
        for d in reversed(dirs):
            p = os.path.join(d, 'm1_full_full.json')
            if os.path.exists(p):
                j = json.load(open(p, 'r', encoding='utf-8'))
                incl = j.get('etf_filtering', {}).get('included')
                if incl:
                    return list(map(str, incl))
        for d in reversed(dirs):
            p = os.path.join(d, 'report.json')
            if os.path.exists(p):
                j = json.load(open(p, 'r', encoding='utf-8'))
                incl = j.get('included') or j.get('pooled_full', {}).get('included')
                if incl:
                    return list(map(str, incl))
    except Exception:
        pass
    return INCLUDED_ETFS_FALLBACK


def _iso_week_str(d: pd.Timestamp) -> str:
    iso = d.isocalendar()
    return f"{iso.year}-W{int(iso.week):02d}"


def _month_str(d: pd.Timestamp) -> str:
    return d.strftime('%Y-%m')


# ===================== BTC minute helpers =====================

def _load_btc_minutes() -> pd.DataFrame:
    path = None
    for p in BTC_MINUTE_PATHS:
        if os.path.exists(p):
            path = p
            break
    if path is None:
        raise FileNotFoundError(f"BTC 1m CSV not found in any of: {BTC_MINUTE_PATHS}")
    df = pd.read_csv(path)
    # Parse timestamps robustly: support UTC 'Z', explicit offsets, or naive ET
    ts_str = df['timestamp'].astype(str)
    # Remove trailing timezone abbreviations like ' EST'/' EDT' that break parsing
    ts_str = ts_str.str.replace(' EST', '', regex=False).str.replace(' EDT', '', regex=False)
    # Parse with utc=True to handle mixed offsets uniformly, then convert to ET
    ts = pd.to_datetime(ts_str, utc=True, errors='coerce')
    ts_et = ts.dt.tz_convert(ET)
    df['_ts_et'] = ts_et
    # Standardize numeric columns
    for c in ['open', 'high', 'low', 'close']:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')
    # Index for fast lookup
    df = df.set_index('_ts_et').sort_index()
    return df


def _load_holidays() -> Dict[date, int]:
    is_hol = {}
    if os.path.exists(HOLIDAY_CSV):
        h = pd.read_csv(HOLIDAY_CSV)
        h['date'] = pd.to_datetime(h['date']).dt.date
        for _, r in h.iterrows():
            is_hol[r['date']] = int(r.get('is_holiday', 0))
    return is_hol


def _prev_business_day(d: date, holiday_map: Dict[date, int]) -> date:
    cur = d - timedelta(days=1)
    while cur.weekday() >= 5 or holiday_map.get(cur, 0) == 1:
        cur -= timedelta(days=1)
    return cur


def _pick_price(dfbtc: pd.DataFrame, dt_et: datetime, field: str) -> float:
    """Pick a price for a target ET time robustly.
    - For 'close' (16:00 prev day): pick the last timestamp at or before dt_et on that date.
    - For 'open' (09:30 same day): pick the first timestamp at or after dt_et on that date.
    Fallback: nearest within the same date.
    """
    try:
        day_mask = (dfbtc.index.date == dt_et.date())
        day_slice = dfbtc.loc[day_mask]
        if day_slice.empty:
            return float('nan')
        if field == 'close':
            sub = day_slice[day_slice.index <= dt_et]
            if not sub.empty:
                idx = sub.index[-1]
                return float(sub.loc[idx, field])
        else:  # 'open' or others -> at or after
            sub = day_slice[day_slice.index >= dt_et]
            if not sub.empty:
                idx = sub.index[0]
                return float(sub.loc[idx, field])
        # Fallback: nearest within the day
        idx = min(day_slice.index, key=lambda t: abs((t - dt_et).total_seconds()))
        return float(day_slice.loc[idx, field])
    except Exception:
        return float('nan')


def compute_abs_r_holiday_pct(dates_after_hol: List[date], dfbtc: pd.DataFrame, holiday_map: Dict[date, int]) -> Dict[date, float]:
    out: Dict[date, float] = {}
    for d in dates_after_hol:
        # prev business day's close @16:00 ET
        prev_d = _prev_business_day(d, holiday_map)
        dt_close = datetime.combine(prev_d, SESSION_CLOSE, tzinfo=ET)
        p_close = _pick_price(dfbtc, dt_close, 'close')
        # current day's open @9:30 ET
        dt_open = datetime.combine(d, SESSION_OPEN, tzinfo=ET)
        p_open = _pick_price(dfbtc, dt_open, 'open')
        r = float('nan')
        if p_close and p_open and p_close > 0 and p_open > 0 and math.isfinite(p_close) and math.isfinite(p_open):
            r = math.log(p_open) - math.log(p_close)
        out[d] = abs(r) * 100.0 if r == r else float('nan')
    return out


# ===================== Regression helpers =====================

def build_design(df: pd.DataFrame, y_col: str, x_col: str) -> Tuple[pd.Series, pd.DataFrame]:
    idx = df.index
    tickers = pd.get_dummies(df['ticker'].astype(str), prefix='ETF', drop_first=True, dtype=float)
    # Use month-of-year fixed effects (1..12) instead of YYYY-MM to avoid near-saturation when there is only one after-holiday date per month
    mon_num = df['date'].dt.month.astype(int)
    months = pd.get_dummies(mon_num, prefix='Mon', drop_first=True, dtype=float)
    x_series = pd.Series(pd.to_numeric(df[x_col], errors='coerce'), index=idx, name=x_col)
    # Base design as DataFrame
    X = pd.DataFrame({'Intercept': 1.0, x_col: x_series}, index=idx)
    # Align and join FE blocks
    tickers = tickers.reindex(idx)
    months = months.reindex(idx)
    if tickers.shape[1] > 0:
        X = X.join(tickers, how='left')
    if months.shape[1] > 0:
        X = X.join(months, how='left')
    X = X.apply(pd.to_numeric, errors='coerce').astype(float).fillna(0.0)
    y = pd.Series(pd.to_numeric(df[y_col], errors='coerce'), index=idx, name=y_col).astype(float)
    return y, X


def fit_ols_cluster(y: pd.Series, X: pd.DataFrame, clusters: pd.Series):
    model = sm.OLS(y, X, missing='drop')
    res = model.fit(cov_type='cluster', cov_kwds={'groups': clusters})
    return res


def _cluster_index_map(clusters: pd.Series) -> Dict[object, np.ndarray]:
    groups = {}
    for idx, g in enumerate(clusters.to_numpy()):
        groups.setdefault(g, []).append(idx)
    return {g: np.array(ix, dtype=int) for g, ix in groups.items()}


def _fit_restricted(y: pd.Series, X: pd.DataFrame, target_var: str):
    Xr = X.drop(columns=[target_var])
    model_r = sm.OLS(y, Xr, missing='drop')
    res_r = model_r.fit()
    yhat_r = pd.Series(res_r.fittedvalues, index=y.index)
    uhat_r = y - yhat_r
    return res_r, yhat_r, uhat_r, Xr


def wild_cluster_bootstrap_t(y: pd.Series, X: pd.DataFrame, clusters: pd.Series, target_var: str, B: int = BOOT_REPS, seed: int = BOOT_SEED) -> float:
    res_u = fit_ols_cluster(y, X, clusters)
    if target_var not in res_u.params.index:
        return float('nan')
    t_obs = float(res_u.tvalues.loc[target_var])
    res_r, yhat_r, uhat_r, _ = _fit_restricted(y, X, target_var)
    rng = np.random.default_rng(seed)
    grp_map = _cluster_index_map(clusters)
    t_boot = np.zeros(B, dtype=float)
    for b in range(B):
        signs = {g: 1 if rng.random() < 0.5 else -1 for g in grp_map.keys()}
        u_star = np.zeros(len(y), dtype=float)
        for g, ix in grp_map.items():
            u_star[ix] = signs[g] * uhat_r.to_numpy()[ix]
        y_star = yhat_r.to_numpy() + u_star
        res_b = sm.OLS(y_star, X, missing='drop').fit(cov_type='cluster', cov_kwds={'groups': clusters})
        if target_var in res_b.params.index:
            t_boot[b] = float(res_b.tvalues.loc[target_var])
        else:
            t_boot[b] = np.nan
    valid = np.isfinite(t_boot)
    if not np.any(valid):
        return float('nan')
    count = np.sum(np.abs(t_boot[valid]) >= abs(t_obs))
    p_boot = (count + 1.0) / (np.sum(valid) + 1.0)
    return float(p_boot)



def wild_cluster_bootstrap_coef_percentile(y: pd.Series, X: pd.DataFrame, clusters: pd.Series, target_var: str, B: int = BOOT_REPS, seed: int = BOOT_SEED, ci_level: float = 0.95):
    """Percentile wild-cluster bootstrap CI for the coefficient on target_var.
    Implementation uses unrestricted residuals (re-centered) with Rademacher weights
    at the cluster level. Returns (lower, upper, valid_B, percentiles_dict).
    """
    # Unrestricted fit for residuals and point estimate
    res_u = fit_ols_cluster(y, X, clusters)
    if target_var not in res_u.params.index:
        return (float('nan'), float('nan'), 0, {})
    beta_hat = float(res_u.params.loc[target_var])
    yhat_u = pd.Series(res_u.fittedvalues, index=y.index)
    uhat_u = y - yhat_u

    rng = np.random.default_rng(seed)
    grp_map = _cluster_index_map(clusters)
    beta_boot = np.full(B, np.nan, dtype=float)

    for b in range(B):
        signs = {g: 1 if rng.random() < 0.5 else -1 for g in grp_map.keys()}
        u_star = np.zeros(len(y), dtype=float)
        for g, ix in grp_map.items():
            u_star[ix] = signs[g] * uhat_u.to_numpy()[ix]
        y_star = yhat_u.to_numpy() + u_star
        res_b = sm.OLS(y_star, X, missing='drop').fit(cov_type='cluster', cov_kwds={'groups': clusters})
        if target_var in res_b.params.index:
            beta_boot[b] = float(res_b.params.loc[target_var])

    valid = np.isfinite(beta_boot)
    if not np.any(valid):
        return (float('nan'), float('nan'), 0, {})
    alpha = 1.0 - ci_level
    lo, hi = np.nanpercentile(beta_boot[valid], [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)])
    pct_summary = {
        'mean': float(np.nanmean(beta_boot[valid])),
        'std': float(np.nanstd(beta_boot[valid], ddof=1)),
        'min': float(np.nanmin(beta_boot[valid])),
        'max': float(np.nanmax(beta_boot[valid])),
        'p01': float(np.nanpercentile(beta_boot[valid], 1)),
        'p05': float(np.nanpercentile(beta_boot[valid], 5)),
        'p50': float(np.nanpercentile(beta_boot[valid], 50)),
        'p95': float(np.nanpercentile(beta_boot[valid], 95)),
        'p99': float(np.nanpercentile(beta_boot[valid], 99))
    }
    return (float(lo), float(hi), int(np.sum(valid)), pct_summary)


def m3_loco(
    df: pd.DataFrame,
    y_col: str,
    x_col: str,
    cluster_col: str = 'week',
) -> Dict[str, object]:
    """Leave-one-cluster-out (LOCO) diagnostic for M3.

    For each unique cluster value, drop the cluster, refit the M3 specification
    (with ETF FE + Month FE, cluster-robust SE on the remaining clusters), and
    record beta, SE, t, p for the target coefficient. Returns the per-drop rows
    and summary statistics (min/max/median range of beta across drops).
    """
    clusters_all = sorted(df[cluster_col].astype(str).unique())
    rows: List[Dict[str, object]] = []
    for g in clusters_all:
        sub = df[df[cluster_col].astype(str) != g].copy()
        if len(sub) < 5 or sub[cluster_col].nunique() < 2:
            rows.append({
                'dropped_cluster': g,
                'n': int(len(sub)),
                'clusters_after_drop': int(sub[cluster_col].nunique()),
                'beta': float('nan'),
                'se_cluster_week': float('nan'),
                't_stat': float('nan'),
                'p_value': float('nan'),
                'r2': float('nan'),
                'note': 'insufficient remaining sample',
            })
            continue
        try:
            y_s, X_s = build_design(sub, y_col=y_col, x_col=x_col)
            res_s = fit_ols_cluster(y_s, X_s, clusters=sub[cluster_col])
            if x_col in res_s.params.index:
                rows.append({
                    'dropped_cluster': g,
                    'n': int(res_s.nobs),
                    'clusters_after_drop': int(sub[cluster_col].nunique()),
                    'beta': float(res_s.params.loc[x_col]),
                    'se_cluster_week': float(res_s.bse.loc[x_col]),
                    't_stat': float(res_s.tvalues.loc[x_col]),
                    'p_value': float(res_s.pvalues.loc[x_col]),
                    'r2': float(res_s.rsquared),
                })
            else:
                rows.append({
                    'dropped_cluster': g,
                    'n': int(res_s.nobs),
                    'clusters_after_drop': int(sub[cluster_col].nunique()),
                    'beta': float('nan'),
                    'se_cluster_week': float('nan'),
                    't_stat': float('nan'),
                    'p_value': float('nan'),
                    'r2': float(res_s.rsquared),
                    'note': 'target coef not in fitted params',
                })
        except Exception as e:
            rows.append({
                'dropped_cluster': g,
                'n': int(len(sub)),
                'clusters_after_drop': int(sub[cluster_col].nunique()),
                'beta': float('nan'),
                'se_cluster_week': float('nan'),
                't_stat': float('nan'),
                'p_value': float('nan'),
                'r2': float('nan'),
                'note': f'fit_error: {e}',
            })

    betas = np.array([r['beta'] for r in rows], dtype=float)
    valid = np.isfinite(betas)
    if np.any(valid):
        bvals = betas[valid]
        summary = {
            'n_drops': int(len(rows)),
            'n_valid': int(valid.sum()),
            'beta_min': float(np.min(bvals)),
            'beta_max': float(np.max(bvals)),
            'beta_median': float(np.median(bvals)),
            'beta_mean': float(np.mean(bvals)),
            'beta_std': float(np.std(bvals, ddof=1)) if len(bvals) > 1 else float('nan'),
            'max_abs_drop_from_baseline': None,  # filled by caller if baseline provided
        }
    else:
        summary = {
            'n_drops': int(len(rows)),
            'n_valid': 0,
            'note': 'no valid LOCO fits',
        }
    return {'rows': rows, 'summary': summary}


def m3_exact_signflip_permutation(
    y: pd.Series,
    X: pd.DataFrame,
    clusters: pd.Series,
    target_var: str,
    max_clusters: int = 20,
) -> Dict[str, object]:
    """Exact cluster-level sign-flip permutation test for the target coefficient.

    Enumerates all 2^G Rademacher sign vectors over the G unique clusters (assumes
    G <= max_clusters; default 20 => 1,048,576 fits as the hard ceiling). For each
    sign vector, applies signs to the restricted residuals to form y*, refits the
    unrestricted model, and records the cluster-robust t-statistic. Two-sided
    p-value is mean(|t*| >= |t_obs|) over all 2^G enumerations.

    This complements the random-draw wild_cluster_bootstrap_t (which samples B
    draws): the exact enumeration is the limit of B -> 2^G and is tractable when
    G is small (<= ~20). With G = 13, total fits = 8,192.
    """
    res_u = fit_ols_cluster(y, X, clusters)
    if target_var not in res_u.params.index:
        return {'p_perm': float('nan'), 'note': 'target_var not in fitted params'}
    t_obs = float(res_u.tvalues.loc[target_var])
    res_r, yhat_r, uhat_r, _ = _fit_restricted(y, X, target_var)
    grp_map = _cluster_index_map(clusters)
    cluster_keys = list(grp_map.keys())
    G = len(cluster_keys)
    if G > max_clusters:
        return {
            'p_perm': float('nan'),
            'G': int(G),
            'max_clusters': int(max_clusters),
            'note': f'G={G} exceeds max_clusters={max_clusters}; use sampled wild bootstrap instead',
        }
    total = 1 << G  # 2^G
    t_perm = np.zeros(total, dtype=float)
    uhat_arr = uhat_r.to_numpy()
    yhat_arr = yhat_r.to_numpy()
    for mask in range(total):
        u_star = np.empty_like(uhat_arr)
        for j, g in enumerate(cluster_keys):
            sign = 1.0 if ((mask >> j) & 1) == 1 else -1.0
            ix = grp_map[g]
            u_star[ix] = sign * uhat_arr[ix]
        y_star = yhat_arr + u_star
        try:
            res_b = sm.OLS(y_star, X, missing='drop').fit(
                cov_type='cluster', cov_kwds={'groups': clusters}
            )
            if target_var in res_b.params.index:
                t_perm[mask] = float(res_b.tvalues.loc[target_var])
            else:
                t_perm[mask] = np.nan
        except Exception:
            t_perm[mask] = np.nan
    valid = np.isfinite(t_perm)
    if not np.any(valid):
        return {'p_perm': float('nan'), 'G': int(G), 'note': 'all permutation fits failed'}
    count = int(np.sum(np.abs(t_perm[valid]) >= abs(t_obs)))
    p_perm = float(count / int(valid.sum()))
    return {
        't_obs': float(t_obs),
        'G': int(G),
        'total_enumerations': int(total),
        'valid_fits': int(valid.sum()),
        'count_extreme_or_equal': count,
        'p_perm': p_perm,
        't_perm_summary': {
            'mean': float(np.mean(t_perm[valid])),
            'std': float(np.std(t_perm[valid], ddof=1)) if valid.sum() > 1 else float('nan'),
            'min': float(np.min(t_perm[valid])),
            'max': float(np.max(t_perm[valid])),
            'p025': float(np.quantile(t_perm[valid], 0.025)),
            'p05':  float(np.quantile(t_perm[valid], 0.05)),
            'p50':  float(np.quantile(t_perm[valid], 0.50)),
            'p95':  float(np.quantile(t_perm[valid], 0.95)),
            'p975': float(np.quantile(t_perm[valid], 0.975)),
        },
        't_perm_array': [float(x) for x in t_perm],
        'method': 'Exact 2^G enumeration of Rademacher cluster sign-flips on restricted (null-imposed) residuals.',
    }


def summarize_result(res: sm.regression.linear_model.RegressionResultsWrapper, target_var: str):
    tbl = []
    for j in range(len(res.params)):
        name = res.params.index[j]
        coef = res.params.iloc[j]
        se = res.bse.iloc[j]
        t = res.tvalues.iloc[j]
        p = res.pvalues.iloc[j]
        tbl.append({
            'var': name,
            'coef': float(coef),
            'se_cluster_week': float(se),
            't_stat': float(t),
            'p_value': float(p)
        })
    target = None
    if target_var in res.params.index:
        i = list(res.params.index).index(target_var)
        target = {
            'name': target_var,
            'index': i,
            'beta': float(res.params.iloc[i]),
            'se': float(res.bse.iloc[i]),
            't': float(res.tvalues.iloc[i]),
            'p': float(res.pvalues.iloc[i])
        }
    return tbl, target


def run_m3():
    _ensure_dir(OUT_DIR)

    # Load main dataset and restrict to after-holiday days
    df = pd.read_csv(DATA_PATH)
    df['date'] = pd.to_datetime(df['date'])
    df['week'] = df['date'].apply(_iso_week_str)
    df['month'] = df['date'].apply(_month_str)
    df = df[df.get('is_after_holiday', 0) == 1].copy()

    # Included ETFs from latest M1 run
    incl = load_included_etfs_from_m1()
    df = df[df['ticker'].astype(str).isin(incl)].copy()

    # Compute abs_r_hol_pct from BTC minute OHLCV
    dfbtc = _load_btc_minutes()
    holmap = _load_holidays()
    dates_h = sorted(df['date'].dt.date.unique())
    abs_r_hol_pct_map = compute_abs_r_holiday_pct(dates_h, dfbtc, holmap)
    df['abs_r_hol_pct'] = df['date'].dt.date.map(abs_r_hol_pct_map)

    # Dependent variable: prefer abs_gap_bps; fallback to |gap_bps|
    y_abs_gap = pd.to_numeric(df.get('abs_gap_bps'), errors='coerce')
    gap_bps_alt = pd.to_numeric(df.get('gap_bps'), errors='coerce').abs()
    y_dep = y_abs_gap.fillna(gap_bps_alt)
    df['y_m3_bps'] = y_dep

    # Drop rows with missing variables
    keep = (
        pd.to_numeric(df['y_m3_bps'], errors='coerce').notna() &
        pd.to_numeric(df['abs_r_hol_pct'], errors='coerce').notna()
    )
    dfx = df.loc[keep].copy()

    # Debug stats
    dbg = {
        'total_after_holiday_rows': int(len(df)),
        'non_nan_abs_r_hol_pct': int(pd.to_numeric(df['abs_r_hol_pct'], errors='coerce').notna().sum()),
        'non_nan_y_m3_bps': int(pd.to_numeric(df['y_m3_bps'], errors='coerce').notna().sum()),
        'regression_rows': int(len(dfx)),
        'unique_dates_non_nan': len(set(dfx['date'].dt.date.unique())) if not dfx.empty else 0,
        'first_five_dates_non_nan': [d.strftime('%Y-%m-%d') for d in sorted(set(dfx['date'].dt.date))[:5]] if not dfx.empty else [],
    }

    if len(dfx) == 0:
        # Save debug and minimal report, then return
        _ensure_dir(OUT_DIR)
        with open(os.path.join(OUT_DIR, 'm3_debug.json'), 'w', encoding='utf-8') as f:
            json.dump(dbg, f, indent=2)
        report = {
            'n': 0,
            'r2': float('nan'),
            'clusters': 0,
            'included_etfs': incl,
            'target_coef': None,
            'notes': {
                'spec': 'M3: y_m3_bps ~ abs_r_hol_pct + ETF FE + Month FE',
                'cluster': 'calendar-week (ISO year-week)',
                'bootstrap_B': BOOT_REPS,
                'warning': 'No usable rows after computing variables; verify data availability.'
            },
            'debug': dbg,
        }
        with open(os.path.join(OUT_DIR, 'm3_report.json'), 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2)
        return

    # Build design and fit
    y, X = build_design(dfx, y_col='y_m3_bps', x_col='abs_r_hol_pct')
    res = fit_ols_cluster(y, X, clusters=dfx['week'])
    tbl, target = summarize_result(res, target_var='abs_r_hol_pct')
    p_boot = wild_cluster_bootstrap_t(y, X, dfx['week'], 'abs_r_hol_pct', B=BOOT_REPS, seed=BOOT_SEED)
    # Percentile wild-cluster bootstrap CI (95%) for beta(abs_r_hol_pct)
    ci_lo, ci_hi, valid_B, pct_summ = wild_cluster_bootstrap_coef_percentile(y, X, dfx['week'], 'abs_r_hol_pct', B=BOOT_REPS, seed=BOOT_SEED, ci_level=0.95)
    if target is not None:
        target['p_boot'] = float(p_boot)
        target['ci_boot_pct'] = {
            'level': 0.95,
            'lower': float(ci_lo),
            'upper': float(ci_hi),
            'valid_B': int(valid_B),
            'method': 'percentile',
        }

    # Small-cluster robustness: LOCO + exact sign-flip permutation
    # (Reviewer item 4 — wild bootstrap is asymptotically suspect at G=13.)
    baseline_beta = float(target['beta']) if target is not None else float('nan')
    loco = m3_loco(dfx, y_col='y_m3_bps', x_col='abs_r_hol_pct', cluster_col='week')
    # Fill baseline-relative drop if baseline is finite
    if np.isfinite(baseline_beta) and 'n_valid' in loco['summary'] and loco['summary']['n_valid'] > 0:
        bvals = np.array([r['beta'] for r in loco['rows']], dtype=float)
        bvals = bvals[np.isfinite(bvals)]
        loco['summary']['max_abs_drop_from_baseline'] = float(np.max(np.abs(bvals - baseline_beta)))
        loco['summary']['baseline_beta'] = baseline_beta

    perm = m3_exact_signflip_permutation(
        y, X, dfx['week'], target_var='abs_r_hol_pct', max_clusters=20
    )

    # Save LOCO table
    pd.DataFrame(loco['rows']).to_csv(os.path.join(OUT_DIR, 'm3_loco_table.csv'), index=False)
    # Save permutation t* array if available
    perm_to_save = dict(perm)
    perm_array = perm_to_save.pop('t_perm_array', None)
    if perm_array is not None:
        pd.DataFrame({'enum_index': np.arange(len(perm_array)), 't_stat': perm_array}).to_csv(
            os.path.join(OUT_DIR, 'm3_signflip_tstats.csv'), index=False
        )

    # Save outputs
    pd.DataFrame(tbl).to_csv(os.path.join(OUT_DIR, 'm3_table.csv'), index=False)
    report = {
        'n': int(res.nobs),
        'r2': float(res.rsquared),
        'clusters': int(dfx['week'].nunique()),
        'included_etfs': list(map(str, sorted(set(dfx['ticker'].astype(str))))),
        'target_coef': target,
        'notes': {
            'spec': 'M3: abs_gap_bps ~ abs_r_hol_pct + ETF FE + Month FE',
            'cluster': 'calendar-week (ISO year-week)',
            'bootstrap_B': BOOT_REPS,
        },
        'bootstrap_ci_percentile': {
            'level': 0.95,
            'lower': float(ci_lo),
            'upper': float(ci_hi),
            'valid_B': int(valid_B),
            'summary': pct_summ,
        },
        'loco': loco,
        'exact_signflip': perm_to_save,
        'debug': dbg,
    }
    with open(os.path.join(OUT_DIR, 'm3_report.json'), 'w', encoding='utf-8') as f:
        json.dump(report, f, indent=2)

    # Write short summary
    with open(os.path.join(OUT_DIR, 'm3_summary.txt'), 'w', encoding='utf-8') as f:
        beta = target['beta'] if target else float('nan')
        p = target['p'] if target else float('nan')
        pboot = target.get('p_boot') if target else float('nan')
        f.write(
            f"M3 pooled OLS: beta(abs_r_hol_pct) = {beta:.6f}, p_cluster = {p:.3f}, p_boot = {pboot:.3f}, "
            f"CI95 = [{ci_lo:.3f}, {ci_hi:.3f}], R2 = {report['r2']:.3f}, n = {report['n']}, clusters = {report['clusters']}\n"
        )
        # LOCO small-cluster robustness
        loco_s = loco.get('summary', {})
        if loco_s.get('n_valid', 0) > 0:
            f.write(
                f"LOCO (drop one ISO-week cluster at a time): "
                f"beta in [{loco_s.get('beta_min', float('nan')):.3f}, {loco_s.get('beta_max', float('nan')):.3f}], "
                f"median = {loco_s.get('beta_median', float('nan')):.3f}, "
                f"max |drop| from baseline = {loco_s.get('max_abs_drop_from_baseline', float('nan')):.3f}, "
                f"n_drops = {loco_s.get('n_drops')}, n_valid = {loco_s.get('n_valid')}\n"
            )
        else:
            f.write("LOCO: no valid fits (insufficient remaining sample after drops).\n")
        # Exact sign-flip permutation
        if 'p_perm' in perm and np.isfinite(perm.get('p_perm', float('nan'))):
            f.write(
                f"Exact sign-flip permutation (2^{perm.get('G')} = {perm.get('total_enumerations')} enumerations): "
                f"p_perm = {perm['p_perm']:.4f}, t_obs = {perm.get('t_obs', float('nan')):.3f}\n"
            )
        else:
            f.write(f"Exact sign-flip permutation: skipped ({perm.get('note', 'unknown')}).\n")


if __name__ == '__main__':
    run_m3()

