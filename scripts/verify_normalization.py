import os, json, sys
import glob
import pandas as pd
import numpy as np

DATA_PATH = "data/analysis/weekend_gap_variables_normalized.csv"
REPORT_GLOB = os.path.join("output", "normalization", "*", "normalization_report.json")

EXPECTED_COLUMNS = [
    "abs_gap_bps", "te_bps", "te_open_bps", "abs_prem_bps", "abs_r_wkend_pct",
]
Z_KEYS = [
    "abs_gap_w01_zscore", "abs_r_wkend_zscore", "abs_prem_w01_zscore", "te_w01_zscore", "te_open_w01_zscore"
]

problems = []

# 1) Check dataset exists
if not os.path.exists(DATA_PATH):
    problems.append(f"Missing normalized dataset: {DATA_PATH}")
else:
    try:
        df = pd.read_csv(DATA_PATH)
    except Exception as e:
        problems.append(f"Failed to read normalized dataset: {e}")
        df = None

# 2) Find the most recent normalization report
report_path = None
reports = sorted(glob.glob(REPORT_GLOB))
if reports:
    report_path = reports[-1]
else:
    problems.append("No normalization report found under output/normalization/*/normalization_report.json")

# 3) Check expected columns
if 'df' in locals() and df is not None:
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        problems.append(f"Missing expected scaled columns in dataset: {missing_cols}")

# 4) Check z-score params
z_ok = True
if report_path and os.path.exists(report_path):
    try:
        with open(report_path, 'r', encoding='utf-8') as f:
            rpt = json.load(f)
        zvars = rpt.get('zscore_variables', {})
        for k in Z_KEYS:
            if k not in zvars:
                problems.append(f"Missing z-score parameters for {k} in report")
                z_ok = False
                continue
            m = zvars[k].get('mean')
            s = zvars[k].get('std')
            if m is None or s is None or (isinstance(s, float) and (np.isnan(s) or s == 0.0)):
                problems.append(f"Invalid z-score mean/std for {k}: mean={m}, std={s}")
                z_ok = False
    except Exception as e:
        problems.append(f"Failed to parse normalization report: {e}")

if problems:
    print("VERIFICATION: FAIL")
    for p in problems:
        print("- "+p)
    sys.exit(2)
else:
    print("VERIFICATION: OK")
    print(f"Dataset: {DATA_PATH}")
    print(f"Report:  {report_path}")
    print("Columns present:", ", ".join(EXPECTED_COLUMNS))
    print("Z-score params validated for:", ", ".join(Z_KEYS))

