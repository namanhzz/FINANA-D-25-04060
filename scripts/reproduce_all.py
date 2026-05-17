"""
One-shot orchestrator: reproduces every paper-cited number from the current
pipeline state, anchored to a single run timestamp.

Pipeline order (later steps depend on earlier ones):
  1.  build_variables.py            (primary panel)
  2.  build_variables.py            (alt-snapshot panel, FORCE_VARIANT=alt)
  3.  clean_variables.py            (primary + alt -> cleaned CSVs)
  4.  normalize_variables.py        (primary + alt -> normalized CSVs)
  5.  verify_normalization.py       (smoke test)
  6.  m1_gap_equation.py            (M1 parsimonious + expanded; benchmark vs beta=100; drift)
  7.  m2_liquidity_stress.py        (M2 volume/premium/TE + percentile CIs)
  8.  m3_holiday_replication.py     (M3 + LOCO + exact sign-flip permutation)
  9.  placebo_m1_lead.py            (M1 lead-placebo)
 10.  pooling_per_etf.py            (per-ETF betas)
 11.  money_table.py                (per-$1M costs incl. te_open panel)
 12.  selection_bias.py             (open_missing_flag attrition test)
 13.  diagnostics_plots.py          (DST / early-close diagnostic figures)

Outputs:
  - output/_paper_run/<ts>/manifest.json
      Maps every paper-cited number to {script, output_file, json_path, value}.
  - output/_paper_run/<ts>/rulebook.json
      Records env vars, seeds, threshold parameters, and SHA-256 hashes of every
      raw input CSV. This is the "reproducibility fingerprint".
  - output/_paper_run/<ts>/run_log.txt
      Per-step stdout/stderr capture.

Usage (PowerShell):
  python scripts/reproduce_all.py
Optional env vars override the defaults (M1_BOOTSTRAP_B, M2_BOOT_REPS, etc.).

This script does NOT regenerate the 1-min raw bars (xnas-itch split, ET conversion,
CoinDesk fetch) since those depend on external APIs / vendor inputs (see the
ingest_*.py scripts and the README for the one-off raw-data path). The pre-built
ETF daily and BTC minute CSVs are treated as fixed inputs whose hashes are
recorded in the rulebook.
"""
from __future__ import annotations
import os
import sys
import json
import time
import hashlib
import shutil
import subprocess
from datetime import datetime
from typing import Dict, List, Any, Optional

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir))
SCRIPTS = os.path.join(REPO_ROOT, "scripts")
OUTPUT_ROOT = os.path.join(REPO_ROOT, "output")
PAPER_RUN_ROOT = os.path.join(OUTPUT_ROOT, "_paper_run")


# Inputs whose SHA-256 we record so the rulebook can certify exact reproducibility.
HASHED_INPUTS = [
    os.path.join("data", "etf", "etf_daily.csv"),
    os.path.join("data", "etf", "nav_daily.csv"),
    os.path.join("data", "etf", "standardized_daily", "etf_pooled.csv"),
    os.path.join("data", "market", "btc-usd", "btc_usd_1min_ohlcv.csv"),
    os.path.join("data", "reference", "holidays.csv"),
]


def _sha256(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(64 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _run(cmd: List[str], log_fh, env: Optional[Dict[str, str]] = None) -> int:
    """Run a step and tee stdout/stderr to the log."""
    log_fh.write(f"\n$ {' '.join(cmd)}\n")
    log_fh.flush()
    proc = subprocess.run(cmd, cwd=REPO_ROOT, capture_output=True, text=True, env=env)
    log_fh.write(proc.stdout)
    if proc.stderr:
        log_fh.write("\n[STDERR]\n" + proc.stderr)
    log_fh.flush()
    return proc.returncode


def _latest_dir(glob_root: str) -> Optional[str]:
    if not os.path.isdir(glob_root):
        return None
    subs = [os.path.join(glob_root, d) for d in os.listdir(glob_root)]
    subs = [d for d in subs if os.path.isdir(d)]
    if not subs:
        return None
    return max(subs, key=os.path.basename)


def _load_json(path: str) -> Optional[Dict[str, Any]]:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception:
        return None


def main() -> int:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join(PAPER_RUN_ROOT, ts)
    os.makedirs(run_dir, exist_ok=True)
    log_path = os.path.join(run_dir, "run_log.txt")
    log_fh = open(log_path, "w", encoding="utf-8")

    log_fh.write(f"# reproduce_all run\nstart_ts: {ts}\nrepo: {REPO_ROOT}\n")

    # Pull a frozen set of env overrides (or defaults) and record them
    env_override = {
        **os.environ,
        "M1_BOOTSTRAP_B":         os.environ.get("M1_BOOTSTRAP_B", "2000"),
        "M2_BOOT_REPS":           os.environ.get("M2_BOOT_REPS", "2000"),
        "M2_BOOT_SEED":           os.environ.get("M2_BOOT_SEED", "42"),
        "M3_BOOT_REPS":           os.environ.get("M3_BOOT_REPS", "2000"),
        "M3_BOOT_SEED":           os.environ.get("M3_BOOT_SEED", "42"),
        "PLACEBO_BOOTSTRAP_B":    os.environ.get("PLACEBO_BOOTSTRAP_B", "2000"),
        "MONEY_BOOT_B":           os.environ.get("MONEY_BOOT_B", "2000"),
        "M1_COVERAGE_FRAC":       os.environ.get("M1_COVERAGE_FRAC", "0.85"),
        "M1_PARITY_MEDIAN_MAX":   os.environ.get("M1_PARITY_MEDIAN_MAX", "500"),
        "M1_PARITY_P95_MAX":      os.environ.get("M1_PARITY_P95_MAX", "1000"),
    }

    rulebook: Dict[str, Any] = {
        "timestamp": ts,
        "repo_root": REPO_ROOT,
        "python": sys.version.split()[0],
        "env_overrides": {k: env_override[k] for k in env_override if k.startswith(("M1_", "M2_", "M3_", "PLACEBO_", "MONEY_"))},
        "input_hashes_sha256": {p: _sha256(os.path.join(REPO_ROOT, p)) for p in HASHED_INPUTS},
    }

    # ----------------------------------------------------------------------
    # Sequential pipeline steps
    # ----------------------------------------------------------------------
    steps: List[Dict[str, Any]] = []

    def step(name: str, cmd: List[str]) -> Dict[str, Any]:
        t0 = time.time()
        rc = _run(cmd, log_fh, env=env_override)
        dt = time.time() - t0
        steps.append({"name": name, "cmd": cmd, "returncode": rc, "elapsed_sec": round(dt, 1)})
        log_fh.write(f"# step {name} rc={rc} elapsed={dt:.1f}s\n")
        return steps[-1]

    py = sys.executable

    def step_env(name: str, cmd: List[str], extra: Dict[str, str]) -> Dict[str, Any]:
        """Run a step with extra env-var overrides on top of env_override."""
        env = dict(env_override)
        env.update(extra)
        t0 = time.time()
        rc = _run(cmd, log_fh, env=env)
        dt = time.time() - t0
        steps.append({"name": name, "cmd": cmd, "env_extra": extra, "returncode": rc, "elapsed_sec": round(dt, 1)})
        log_fh.write(f"# step {name} rc={rc} elapsed={dt:.1f}s\n")
        return steps[-1]

    # Variable construction (primary panel)
    step("build_variables_primary", [py, "scripts/build_variables.py"])

    # Variable construction (alt-snapshot panel) — force the alt snapshot via env var
    step_env(
        "build_variables_alt",
        [py, "scripts/build_variables.py"],
        {
            "FORCE_VARIANT": "alt",
            "OUT_DATA_PATH": "data/analysis/weekend_gap_variables_alt.csv",
        },
    )

    # Clean (primary + alt) — pass input via CLEAN_INPUT_PATH env var
    step_env(
        "clean_primary",
        [py, "scripts/clean_variables.py"],
        {"CLEAN_INPUT_PATH": "data/analysis/weekend_gap_variables.csv"},
    )
    step_env(
        "clean_alt",
        [py, "scripts/clean_variables.py"],
        {"CLEAN_INPUT_PATH": "data/analysis/weekend_gap_variables_alt.csv"},
    )

    # Normalize (primary + alt) — pass input via NORMALIZE_INPUT_PATH env var
    step_env(
        "normalize_primary",
        [py, "scripts/normalize_variables.py"],
        {"NORMALIZE_INPUT_PATH": "data/analysis/weekend_gap_variables_cleaned.csv"},
    )
    step_env(
        "normalize_alt",
        [py, "scripts/normalize_variables.py"],
        {"NORMALIZE_INPUT_PATH": "data/analysis/weekend_gap_variables_cleaned_alt.csv"},
    )

    # Smoke check
    step("verify_normalization", [py, "scripts/verify_normalization.py"])

    # M1 (parsimonious + expanded specs internally; drift via M1_ALT_INPUT_PATH)
    step_env(
        "m1_gap_equation_with_drift",
        [py, "scripts/m1_gap_equation.py"],
        {
            "M1_INPUT_PATH":     "data/analysis/weekend_gap_variables_normalized.csv",
            "M1_ALT_INPUT_PATH": "data/analysis/weekend_gap_variables_normalized_alt.csv",
        },
    )

    # M2 + M3
    step("m2_liquidity_stress",     [py, "scripts/m2_liquidity_stress.py"])
    step("m3_holiday_replication",  [py, "scripts/m3_holiday_replication.py"])

    # Placebo + heterogeneity + money + selection-bias + diagnostics
    step("placebo_m1_lead",       [py, "scripts/placebo_m1_lead.py"])
    step("pooling_per_etf",       [py, "scripts/pooling_per_etf.py"])
    step("money_table",           [py, "scripts/money_table.py"])
    step("selection_bias",        [py, "scripts/selection_bias.py"])
    step("diagnostics_plots",     [py, "scripts/diagnostics_plots.py"])

    # ----------------------------------------------------------------------
    # Build manifest: map each paper-cited number to a concrete artifact
    # ----------------------------------------------------------------------
    m1_dir       = _latest_dir(os.path.join(OUTPUT_ROOT, "models_inference"))
    m2_dir       = os.path.join(OUTPUT_ROOT, "m2_liquidity_stress")
    m3_dir       = os.path.join(OUTPUT_ROOT, "m3_holiday_replication")
    placebo_dir  = _latest_dir(os.path.join(OUTPUT_ROOT, "placebo_tests"))
    money_dir    = _latest_dir(os.path.join(OUTPUT_ROOT, "money_table"))
    sel_dir      = _latest_dir(os.path.join(OUTPUT_ROOT, "selection_bias"))
    pool_dir     = _latest_dir(os.path.join(OUTPUT_ROOT, "analysis_pooling"))

    manifest: Dict[str, Any] = {
        "timestamp": ts,
        "rulebook": "rulebook.json",
        "run_log": "run_log.txt",
        "step_summary": steps,
        "canonical_artifacts": {
            "m1": m1_dir,
            "m2": m2_dir,
            "m3": m3_dir,
            "placebo": placebo_dir,
            "money_table": money_dir,
            "selection_bias": sel_dir,
            "pooling_heterogeneity": pool_dir,
        },
    }

    # M1 (parsimonious headline + expanded for Appendix)
    if m1_dir:
        report = _load_json(os.path.join(m1_dir, "report.json")) or {}
        m1_par = report.get("pooled_parsim", {})
        m1_full = report.get("pooled_full", {})
        manifest["paper_numbers"] = {
            "M1_parsimonious_headline": {
                "spec": "abs_gap_bps ~ abs_r_wkend_pct + I[r_wkend<0] + ETF FE + Month FE",
                "beta_1": m1_par.get("beta1_abs_r_wkend_pct"),
                "se_cluster_week": m1_par.get("se_cluster_week"),
                "p_cluster": m1_par.get("p_value_cluster"),
                "p_boot": (m1_par.get("bootstrap") or {}).get("p_wild_cluster"),
                "r2": m1_par.get("r2"),
                "n": m1_par.get("n"),
                "clusters": m1_par.get("clusters"),
                "benchmark_test_vs_100": m1_par.get("benchmark_test_100"),
                "source_json": os.path.join(m1_dir, "m1_parsim_full.json"),
                "source_tstats_null0": os.path.join(m1_dir, "m1_parsim_tstats_null0.csv"),
                "source_tstats_null100": os.path.join(m1_dir, "m1_parsim_tstats_null100.csv"),
            },
            "M1_expanded_appendix": {
                "spec": "M1 + abs_prem_bps + te_bps + is_after_holiday",
                "beta_1": m1_full.get("beta1_abs_r_wkend_pct"),
                "se_cluster_week": m1_full.get("se_cluster_week"),
                "p_cluster": m1_full.get("p_value_cluster"),
                "p_boot": (m1_full.get("bootstrap") or {}).get("p_wild_cluster"),
                "r2": m1_full.get("r2"),
                "n": m1_full.get("n"),
                "clusters": m1_full.get("clusters"),
                "benchmark_test_vs_100": m1_full.get("benchmark_test_100"),
                "source_json": os.path.join(m1_dir, "m1_full_full.json"),
                "source_tstats_null0": os.path.join(m1_dir, "m1_full_tstats_null0.csv"),
                "source_tstats_null100": os.path.join(m1_dir, "m1_full_tstats_null100.csv"),
            },
            "M1_drift_check": report.get("robustness_snapshot"),
        }

    # M2 (volume / premium / TE)
    m2_rep = _load_json(os.path.join(m2_dir, "m2_report.json"))
    if m2_rep:
        m2_summary = {}
        for k in ("volume", "premium", "te"):
            blk = m2_rep.get(k)
            if not blk:
                continue
            tc = blk.get("target_coef", {}) or {}
            m2_summary[k] = {
                "beta_target": tc.get("beta"),
                "se_cluster_week": tc.get("se"),
                "p_cluster": tc.get("p"),
                "p_boot": tc.get("p_boot"),
                "ci_boot_pct": tc.get("ci_boot_pct"),
                "r2": blk.get("r2"),
                "n": blk.get("n"),
                "clusters": blk.get("clusters"),
                "source_table": os.path.join(m2_dir, f"m2_{k}_table.csv"),
                "source_beta_boot": os.path.join(m2_dir, f"m2_{k}_beta_boot.csv"),
            }
        manifest.setdefault("paper_numbers", {})["M2_liquidity_stress"] = m2_summary

    # M3 (holiday + LOCO + permutation)
    m3_rep = _load_json(os.path.join(m3_dir, "m3_report.json"))
    if m3_rep:
        tc = m3_rep.get("target_coef") or {}
        manifest.setdefault("paper_numbers", {})["M3_holiday_replication"] = {
            "beta": tc.get("beta"),
            "se_cluster_week": tc.get("se"),
            "p_cluster": tc.get("p"),
            "p_boot": tc.get("p_boot"),
            "ci_boot_pct": tc.get("ci_boot_pct"),
            "r2": m3_rep.get("r2"),
            "n": m3_rep.get("n"),
            "clusters": m3_rep.get("clusters"),
            "loco": m3_rep.get("loco"),
            "exact_signflip": m3_rep.get("exact_signflip"),
            "source_table": os.path.join(m3_dir, "m3_table.csv"),
            "source_loco_table": os.path.join(m3_dir, "m3_loco_table.csv"),
            "source_signflip_tstats": os.path.join(m3_dir, "m3_signflip_tstats.csv"),
        }

    # Placebo
    if placebo_dir:
        for fname in os.listdir(placebo_dir):
            if fname.endswith(".json"):
                placebo_rep = _load_json(os.path.join(placebo_dir, fname))
                if placebo_rep:
                    manifest.setdefault("paper_numbers", {})["placebo_lead"] = {
                        "report_json": os.path.join(placebo_dir, fname),
                        "summary": placebo_rep,
                    }
                    break

    # Money table
    money_rep = _load_json(os.path.join(money_dir, "report.json")) if money_dir else None
    if money_rep:
        manifest.setdefault("paper_numbers", {})["money_table"] = {
            "selection": money_rep.get("selection"),
            "levels": money_rep.get("levels"),
            "bootstrap": money_rep.get("bootstrap"),
            "source_summary": os.path.join(money_dir, "summary.csv"),
            "source_top5_cases": os.path.join(money_dir, "top5_cases.csv"),
        }

    # Selection-bias test
    sel_rep = _load_json(os.path.join(sel_dir, "selection_bias_report.json")) if sel_dir else None
    if sel_rep:
        manifest.setdefault("paper_numbers", {})["selection_bias"] = {
            "model": sel_rep.get("model"),
            "results": sel_rep.get("results"),
            "source_summary": os.path.join(sel_dir, "summary.md"),
            "source_table": os.path.join(sel_dir, "selection_bias_table.csv"),
        }

    # Per-ETF heterogeneity (forest plot)
    if pool_dir:
        manifest.setdefault("paper_numbers", {})["per_etf_heterogeneity"] = {
            "dir": pool_dir,
        }

    # Save rulebook + manifest
    with open(os.path.join(run_dir, "rulebook.json"), "w", encoding="utf-8") as f:
        json.dump(rulebook, f, indent=2)
    with open(os.path.join(run_dir, "manifest.json"), "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    log_fh.write("\n# Done.\n")
    log_fh.close()

    # Summary banner
    failed = [s for s in steps if s["returncode"] != 0]
    print(f"reproduce_all run: {ts}")
    print(f"  Pipeline steps: {len(steps)} run, {len(failed)} failed")
    if failed:
        print("  FAILED:")
        for s in failed:
            print(f"    - {s['name']} (rc={s['returncode']})")
    print(f"  Run dir: {run_dir}")
    print(f"  Manifest: {os.path.join(run_dir, 'manifest.json')}")
    return 0 if not failed else 1


if __name__ == "__main__":
    raise SystemExit(main())
