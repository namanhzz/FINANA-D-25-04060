import os
import json
import math
from datetime import datetime
from typing import List, Dict

import pandas as pd
import numpy as np
import statsmodels.api as sm

# Configuration
DATA_PATH = 'data/analysis/weekend_gap_variables_normalized.csv'
M1_RUN_DIR_GLOB = 'output/models_inference/*'
OUT_DIR = 'output/m2_liquidity_stress'
INCLUDED_ETFS_FALLBACK = ["ARKB", "BITB", "BRRR", "BTCO", "EZBC", "FBTC", "GBTC", "IBIT"]

# Bootstrap config (Priority 1): wild cluster bootstrap-t
BOOT_REPS = int(os.environ.get('M2_BOOT_REPS', '2000'))
BOOT_SEED = int(os.environ.get('M2_BOOT_SEED', '42'))

# Optional robustness (Priority 2): winsorization levels as percent (e.g., '1,2')
WINSOR_LEVELS_ENV = os.environ.get('M2_WINSOR', '')  # e.g., '1,2'


def _ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def _latest_m1_run_dir() -> str:
    # choose lexicographically last
    dirs = [d for d in sorted(glob.glob(M1_RUN_DIR_GLOB)) if os.path.isdir(d)]
    return dirs[-1] if dirs else ''


def load_included_etfs_from_m1() -> List[str]:
    import glob
    # Try latest M1 run's report json where we stored included list
    try:
        dirs = [d for d in sorted(glob.glob(M1_RUN_DIR_GLOB)) if os.path.isdir(d)]
        for d in reversed(dirs):
            p = os.path.join(d, 'm1_full_full.json')
            if os.path.exists(p):
                j = json.load(open(p, 'r', encoding='utf-8'))
                incl = j.get('etf_filtering', {}).get('included')
                if incl:
                    return incl
        # Fallback to report.json
        for d in reversed(dirs):
            p = os.path.join(d, 'report.json')
            if os.path.exists(p):
                j = json.load(open(p, 'r', encoding='utf-8'))
                incl = j.get('included') or j.get('pooled_full', {}).get('included')
                if incl:
                    return incl
    except Exception:
        pass
    return INCLUDED_ETFS_FALLBACK


def _iso_week_str(d: pd.Timestamp) -> str:
    iso = d.isocalendar()
    return f"{iso.year}-W{int(iso.week):02d}"


def _month_str(d: pd.Timestamp) -> str:
    return d.strftime('%Y-%m')


def build_design(df: pd.DataFrame, y_col: str, x_gap_col: str = 'abs_gap_bps'):
    # Fixed effects: ETF and Month
    tickers = pd.get_dummies(df['ticker'], prefix='ETF', drop_first=True, dtype=float)
    months = pd.get_dummies(df['month'], prefix='Mon', drop_first=True, dtype=float)
    X = pd.concat([
        pd.Series(1.0, index=df.index, name='Intercept'),
        pd.to_numeric(df[x_gap_col], errors='coerce'),
        tickers,
        months
    ], axis=1)
    # Coerce all to float and drop non-numeric
    X = X.apply(pd.to_numeric, errors='coerce').astype(float)
    y = pd.to_numeric(df[y_col], errors='coerce').astype(float)
    return y, X

# --- Wild cluster bootstrap-t (Priority 1) ---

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
    # Unrestricted fit for observed t-stat
    res_u = fit_ols_cluster(y, X, clusters)
    if target_var not in res_u.params.index:
        return float('nan')
    t_obs = float(res_u.tvalues.loc[target_var]) if hasattr(res_u.tvalues, 'loc') else float(res_u.tvalues[list(res_u.params.index).index(target_var)])

    # Restricted fit for residuals
    res_r, yhat_r, uhat_r, Xr = _fit_restricted(y, X, target_var)

    rng = np.random.default_rng(seed)
    grp_map = _cluster_index_map(clusters)
    t_boot = np.zeros(B, dtype=float)

    for b in range(B):
        # Rademacher weights at cluster level
        signs = {g: 1 if rng.random() < 0.5 else -1 for g in grp_map.keys()}
        u_star = np.zeros(len(y), dtype=float)
        for g, ix in grp_map.items():
            u_star[ix] = signs[g] * uhat_r.to_numpy()[ix]
        y_star = yhat_r.to_numpy() + u_star
        # Refit unrestricted on bootstrap sample
        model_b = sm.OLS(y_star, X, missing='drop')
        res_b = model_b.fit(cov_type='cluster', cov_kwds={'groups': clusters})
        if target_var in res_b.params.index:
            t_b = float(res_b.tvalues.loc[target_var]) if hasattr(res_b.tvalues, 'loc') else float(res_b.tvalues[list(res_b.params.index).index(target_var)])
        else:
            t_b = np.nan
        t_boot[b] = t_b

    # Two-sided bootstrap p-value with +1 correction
    valid = np.isfinite(t_boot)
    if not np.any(valid):
        return float('nan')
    count = np.sum(np.abs(t_boot[valid]) >= abs(t_obs))
    p_boot = (count + 1.0) / (np.sum(valid) + 1.0)
    return float(p_boot)


def wild_cluster_bootstrap_coef_percentile(
    y: pd.Series,
    X: pd.DataFrame,
    clusters: pd.Series,
    target_var: str,
    B: int = BOOT_REPS,
    seed: int = BOOT_SEED,
    ci_level: float = 0.95,
):
    """Percentile wild-cluster bootstrap CI for the coefficient on target_var.
    Mirrors `wild_cluster_bootstrap_coef_percentile` in m3_holiday_replication.py: unrestricted
    residual wild bootstrap with Rademacher cluster weights, refit OLS each draw,
    collect beta* distribution and return percentile [alpha/2, 1-alpha/2].

    Returns (lower, upper, valid_B, summary_dict, beta_boot_array).
    """
    res_u = fit_ols_cluster(y, X, clusters)
    if target_var not in res_u.params.index:
        return (float('nan'), float('nan'), 0, {}, np.array([]))
    yhat_u = pd.Series(res_u.fittedvalues, index=y.index)
    uhat_u = y - yhat_u

    rng = np.random.default_rng(seed + 7)  # offset from t-stat seed so two passes are independent
    grp_map = _cluster_index_map(clusters)
    beta_boot = np.full(B, np.nan, dtype=float)

    for b in range(B):
        signs = {g: 1 if rng.random() < 0.5 else -1 for g in grp_map.keys()}
        u_star = np.zeros(len(y), dtype=float)
        for g, ix in grp_map.items():
            u_star[ix] = signs[g] * uhat_u.to_numpy()[ix]
        y_star = yhat_u.to_numpy() + u_star
        res_b = sm.OLS(y_star, X, missing='drop').fit(
            cov_type='cluster', cov_kwds={'groups': clusters}
        )
        if target_var in res_b.params.index:
            beta_boot[b] = float(res_b.params.loc[target_var])

    valid = np.isfinite(beta_boot)
    if not np.any(valid):
        return (float('nan'), float('nan'), 0, {}, beta_boot)
    alpha = 1.0 - ci_level
    lo, hi = np.nanpercentile(
        beta_boot[valid], [100.0 * (alpha / 2.0), 100.0 * (1.0 - alpha / 2.0)]
    )
    summ = {
        'mean': float(np.nanmean(beta_boot[valid])),
        'std': float(np.nanstd(beta_boot[valid], ddof=1)) if valid.sum() > 1 else float('nan'),
        'min': float(np.nanmin(beta_boot[valid])),
        'max': float(np.nanmax(beta_boot[valid])),
        'p01':  float(np.nanpercentile(beta_boot[valid], 1)),
        'p025': float(np.nanpercentile(beta_boot[valid], 2.5)),
        'p05':  float(np.nanpercentile(beta_boot[valid], 5)),
        'p50':  float(np.nanpercentile(beta_boot[valid], 50)),
        'p95':  float(np.nanpercentile(beta_boot[valid], 95)),
        'p975': float(np.nanpercentile(beta_boot[valid], 97.5)),
        'p99':  float(np.nanpercentile(beta_boot[valid], 99)),
    }
    return (float(lo), float(hi), int(valid.sum()), summ, beta_boot)


def _ci_block(y, X, clusters, target_var, B, seed, out_dir, ci_csv_name):
    """Helper: compute percentile CI and persist the raw beta* array."""
    lo, hi, valid_B, summ, arr = wild_cluster_bootstrap_coef_percentile(
        y, X, clusters, target_var=target_var, B=B, seed=seed, ci_level=0.95
    )
    ci_block = {
        'level': 0.95,
        'lower': float(lo) if np.isfinite(lo) else float('nan'),
        'upper': float(hi) if np.isfinite(hi) else float('nan'),
        'valid_B': int(valid_B),
        'method': 'percentile',
        'summary': summ,
    }
    # Save raw beta* for reproducibility
    if isinstance(arr, np.ndarray) and arr.size > 0:
        pd.DataFrame({'replicate': np.arange(len(arr)), 'beta_star': arr}).to_csv(
            os.path.join(out_dir, ci_csv_name), index=False
        )
    return ci_block



def fit_ols_cluster(y: pd.Series, X: pd.DataFrame, clusters: pd.Series):
    model = sm.OLS(y, X, missing='drop')
    res = model.fit(cov_type='cluster', cov_kwds={'groups': clusters})
    return res


def summarize_result(res: sm.regression.linear_model.RegressionResultsWrapper, target_var: str):
    tbl = []
    # Use iloc to avoid FutureWarning on positional indexing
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
    # Pull the coefficient on abs_gap_bps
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


def run_m2():
    _ensure_dir(OUT_DIR)

    # Load data
    df = pd.read_csv(DATA_PATH)
    # Basic filters
    df = df.copy()
    # parse date
    df['date'] = pd.to_datetime(df['date'])
    df = df[df['is_monday'] == 1]

    # Included ETFs from M1
    included = load_included_etfs_from_m1()
    df = df[df['ticker'].isin(included)]

    # Derived fields
    df['week'] = df['date'].apply(_iso_week_str)
    df['month'] = df['date'].apply(_month_str)

    # Ensure numeric
    for col in ['abs_gap_bps', 'abs_prem_bps', 'te_bps', 'vol_dollar_day']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')

    # Drop rows missing any required var
    base_keep = df['abs_gap_bps'].notna()
    # Volume model: require vol_dollar_day > 0
    d_vol = df[base_keep & df['vol_dollar_day'].gt(0)].copy()
    d_vol['ln_vol_dollar_day'] = np.log(d_vol['vol_dollar_day'])

    # Premium model
    d_prem = df[base_keep & df['abs_prem_bps'].notna()].copy()

    # TE model
    d_te = df[base_keep & df['te_bps'].notna()].copy()

    results = {}

    # Empirical percentiles for |Gap| (bps) on the Monday sample
    pct = df['abs_gap_bps'].quantile([0.5, 0.9, 0.95, 0.99]).to_dict()
    results['gap_bps_percentiles'] = {str(k): float(v) for k, v in pct.items()}

    # Volume regression: ln(Vol) ~ abs_gap_bps + ETF FE + Month FE
    if len(d_vol) > 0:
        y, X = build_design(d_vol, y_col='ln_vol_dollar_day')
        res = fit_ols_cluster(y, X, clusters=d_vol['week'])
        tbl, target = summarize_result(res, target_var='abs_gap_bps')
        p_boot = wild_cluster_bootstrap_t(y, X, d_vol['week'], 'abs_gap_bps', B=BOOT_REPS, seed=BOOT_SEED)
        ci_block = _ci_block(y, X, d_vol['week'], 'abs_gap_bps', BOOT_REPS, BOOT_SEED, OUT_DIR, 'm2_volume_beta_boot.csv')
        if target is not None:
            target['p_boot'] = float(p_boot)
            target['ci_boot_pct'] = ci_block
        results['volume'] = {
            'n': int(res.nobs),
            'r2': float(res.rsquared),
            'clusters': int(d_vol['week'].nunique()),
            'table': tbl,
            'target_coef': target,
            'ci_boot_pct': ci_block,
        }
        pd.DataFrame(tbl).to_csv(os.path.join(OUT_DIR, 'm2_volume_table.csv'), index=False)

    # Premium regression: abs_prem_bps ~ abs_gap_bps + FE
    if len(d_prem) > 0:
        y, X = build_design(d_prem, y_col='abs_prem_bps')
        res = fit_ols_cluster(y, X, clusters=d_prem['week'])
        tbl, target = summarize_result(res, target_var='abs_gap_bps')
        p_boot = wild_cluster_bootstrap_t(y, X, d_prem['week'], 'abs_gap_bps', B=BOOT_REPS, seed=BOOT_SEED)
        ci_block = _ci_block(y, X, d_prem['week'], 'abs_gap_bps', BOOT_REPS, BOOT_SEED, OUT_DIR, 'm2_premium_beta_boot.csv')
        if target is not None:
            target['p_boot'] = float(p_boot)
            target['ci_boot_pct'] = ci_block
        results['premium'] = {
            'n': int(res.nobs),
            'r2': float(res.rsquared),
            'clusters': int(d_prem['week'].nunique()),
            'table': tbl,
            'target_coef': target,
            'ci_boot_pct': ci_block,
        }
        pd.DataFrame(tbl).to_csv(os.path.join(OUT_DIR, 'm2_premium_table.csv'), index=False)

    # TE regression: te_bps ~ abs_gap_bps + FE
    if len(d_te) > 0:
        y, X = build_design(d_te, y_col='te_bps')
        res = fit_ols_cluster(y, X, clusters=d_te['week'])
        tbl, target = summarize_result(res, target_var='abs_gap_bps')
        p_boot = wild_cluster_bootstrap_t(y, X, d_te['week'], 'abs_gap_bps', B=BOOT_REPS, seed=BOOT_SEED)
        ci_block = _ci_block(y, X, d_te['week'], 'abs_gap_bps', BOOT_REPS, BOOT_SEED, OUT_DIR, 'm2_te_beta_boot.csv')
        if target is not None:
            target['p_boot'] = float(p_boot)
            target['ci_boot_pct'] = ci_block
        results['te'] = {
            'n': int(res.nobs),
            'r2': float(res.rsquared),
            'clusters': int(d_te['week'].nunique()),
            'table': tbl,
            'target_coef': target,
            'ci_boot_pct': ci_block,
        }
        pd.DataFrame(tbl).to_csv(os.path.join(OUT_DIR, 'm2_te_table.csv'), index=False)

    # Optional winsorization sensitivity (Priority 2)
    winsor_levels = []
    if WINSOR_LEVELS_ENV:
        for tok in WINSOR_LEVELS_ENV.split(','):
            tok = tok.strip()
            if tok:
                try:
                    winsor_levels.append(float(tok) / 100.0)
                except Exception:
                    pass
    if winsor_levels:
        results['winsor'] = {}
        for a in winsor_levels:
            a_key = f"{int(a*100)}pct"
            lwr, upr = df['abs_gap_bps'].quantile([a, 1-a]).tolist()
            dfw = df.copy()
            dfw['abs_gap_bps_w'] = dfw['abs_gap_bps'].clip(lwr, upr)
            # subsets
            d_vol_w = dfw[base_keep & dfw['vol_dollar_day'].gt(0)].copy()
            d_vol_w['ln_vol_dollar_day'] = np.log(d_vol_w['vol_dollar_day'])
            d_prem_w = dfw[base_keep & dfw['abs_prem_bps'].notna()].copy()
            d_te_w = dfw[base_keep & dfw['te_bps'].notna()].copy()
            results['winsor'][a_key] = {}
            if len(d_vol_w) > 0:
                y, X = build_design(d_vol_w, y_col='ln_vol_dollar_day', x_gap_col='abs_gap_bps_w')
                res = fit_ols_cluster(y, X, clusters=d_vol_w['week'])
                tbl, target = summarize_result(res, target_var='abs_gap_bps_w')
                pd.DataFrame(tbl).to_csv(os.path.join(OUT_DIR, f'm2_volume_table_winsor{a_key}.csv'), index=False)
                results['winsor'][a_key]['volume'] = {'target_coef': target, 'n': int(res.nobs), 'r2': float(res.rsquared)}
            if len(d_prem_w) > 0:
                y, X = build_design(d_prem_w, y_col='abs_prem_bps', x_gap_col='abs_gap_bps_w')
                res = fit_ols_cluster(y, X, clusters=d_prem_w['week'])
                tbl, target = summarize_result(res, target_var='abs_gap_bps_w')
                pd.DataFrame(tbl).to_csv(os.path.join(OUT_DIR, f'm2_premium_table_winsor{a_key}.csv'), index=False)
                results['winsor'][a_key]['premium'] = {'target_coef': target, 'n': int(res.nobs), 'r2': float(res.rsquared)}
            if len(d_te_w) > 0:
                y, X = build_design(d_te_w, y_col='te_bps', x_gap_col='abs_gap_bps_w')
                res = fit_ols_cluster(y, X, clusters=d_te_w['week'])
                tbl, target = summarize_result(res, target_var='abs_gap_bps_w')
                pd.DataFrame(tbl).to_csv(os.path.join(OUT_DIR, f'm2_te_table_winsor{a_key}.csv'), index=False)
                results['winsor'][a_key]['te'] = {'target_coef': target, 'n': int(res.nobs), 'r2': float(res.rsquared)}

    # Rank transformation robustness on |Gap| (independent variable)
    # Compute percentile rank in [0,1] over the Monday sample (included ETFs only)
    try:
        df['abs_gap_rank'] = df['abs_gap_bps'].rank(method='average', pct=True)
    except Exception:
        df['abs_gap_rank'] = np.nan
    d_vol_r = df[base_keep & df['vol_dollar_day'].gt(0) & df['abs_gap_rank'].notna()].copy()
    d_vol_r['ln_vol_dollar_day'] = np.log(d_vol_r['vol_dollar_day'])
    d_prem_r = df[base_keep & df['abs_prem_bps'].notna() & df['abs_gap_rank'].notna()].copy()
    d_te_r = df[base_keep & df['te_bps'].notna() & df['abs_gap_rank'].notna()].copy()
    results['rank'] = {}
    if len(d_vol_r) > 0:
        y, X = build_design(d_vol_r, y_col='ln_vol_dollar_day', x_gap_col='abs_gap_rank')
        res = fit_ols_cluster(y, X, clusters=d_vol_r['week'])
        tbl, target = summarize_result(res, target_var='abs_gap_rank')
        p_boot = wild_cluster_bootstrap_t(y, X, d_vol_r['week'], 'abs_gap_rank', B=BOOT_REPS, seed=BOOT_SEED)
        if target is not None:
            target['p_boot'] = float(p_boot)
        results['rank']['volume'] = {
            'n': int(res.nobs),
            'r2': float(res.rsquared),
            'clusters': int(d_vol_r['week'].nunique()),
            'table_head': tbl[:5],
            'target_coef': target
        }
        pd.DataFrame(tbl).to_csv(os.path.join(OUT_DIR, 'm2_volume_table_rank.csv'), index=False)
    if len(d_prem_r) > 0:
        y, X = build_design(d_prem_r, y_col='abs_prem_bps', x_gap_col='abs_gap_rank')
        res = fit_ols_cluster(y, X, clusters=d_prem_r['week'])
        tbl, target = summarize_result(res, target_var='abs_gap_rank')
        p_boot = wild_cluster_bootstrap_t(y, X, d_prem_r['week'], 'abs_gap_rank', B=BOOT_REPS, seed=BOOT_SEED)
        if target is not None:
            target['p_boot'] = float(p_boot)
        results['rank']['premium'] = {
            'n': int(res.nobs),
            'r2': float(res.rsquared),
            'clusters': int(d_prem_r['week'].nunique()),
            'table_head': tbl[:5],
            'target_coef': target
        }
        pd.DataFrame(tbl).to_csv(os.path.join(OUT_DIR, 'm2_premium_table_rank.csv'), index=False)
    if len(d_te_r) > 0:
        y, X = build_design(d_te_r, y_col='te_bps', x_gap_col='abs_gap_rank')
        res = fit_ols_cluster(y, X, clusters=d_te_r['week'])
        tbl, target = summarize_result(res, target_var='abs_gap_rank')
        p_boot = wild_cluster_bootstrap_t(y, X, d_te_r['week'], 'abs_gap_rank', B=BOOT_REPS, seed=BOOT_SEED)
        if target is not None:
            target['p_boot'] = float(p_boot)
        results['rank']['te'] = {
            'n': int(res.nobs),
            'r2': float(res.rsquared),
            'clusters': int(d_te_r['week'].nunique()),
            'table_head': tbl[:5],
            'target_coef': target
        }
        pd.DataFrame(tbl).to_csv(os.path.join(OUT_DIR, 'm2_te_table_rank.csv'), index=False)


    # Save a compact report
    results['included_etfs'] = included
    with open(os.path.join(OUT_DIR, 'm2_report.json'), 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2)

    # Also emit a tiny human-readable summary
    lines = []
    for k in ['volume','premium','te']:
        if k in results:
            tg = results[k]['target_coef']
            if tg:
                lines.append(f"{k}: beta(|Gap|_bps) = {tg['beta']:.4f} (se={tg['se']:.4f}, t={tg['t']:.2f}, p={tg['p']:.3f}); n={results[k]['n']}, R2={results[k]['r2']:.3f}, clusters={results[k]['clusters']}")
    with open(os.path.join(OUT_DIR, 'm2_summary.txt'), 'w', encoding='utf-8') as f:
        f.write("\n".join(lines))


if __name__ == '__main__':
    run_m2()

