# Opening-gap pass-through from Bitcoin to ETFs

Code, data, and revision artifacts for the manuscript

> **Le, A. N.** *Opening-gap pass-through from Bitcoin to ETFs: Measurement, robustness, and design implications.* International Review of Financial Analysis (FINANA-D-25-04060), revise-and-resubmit.

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

## What is in this repository

| Path | Contents |
|------|----------|
| `paper/elsarticle-template-harv.tex` | Revised manuscript source (Elsevier `elsarticle`, author-year). |
| `paper/elsarticle-template-harv.pdf` | Compiled manuscript PDF (47 pages). |
| `paper/response_to_reviewers.docx` | Point-by-point response letter. |
| `paper/response_to_reviewers.md` | Markdown source of the response letter. |
| `paper/highlights.{tex,pdf,docx,md}` | Stand-alone Highlights file in Elsevier format (5 bullets, each within the 85-character limit) for upload under item type *Highlights*. PDF and DOCX are both included; either is accepted by Editorial Manager. |
| `paper/revised_manuscript_abstract.{docx,md}` | Word abstract placeholder for the Editorial Manager *Revised Manuscript (Clean Version)* slot (which does not accept PDF). Includes a redirect note pointing the editor and reviewers to the LaTeX Source File item for the full revised manuscript. |
| `paper/FINANA-D-25-04060_latex_source.zip` | Self-contained LaTeX source bundle (`manuscript.tex`, `mybib.bib`, `elsarticle.cls`, `elsarticle-harv.bst`, all figures, and the compiled `manuscript.pdf`); the artefact to upload to Editorial Manager under item type *LaTeX source file*. |
| `paper/mybib.bib` | Bibliography. |
| `paper/*.png`, `paper/graphic_abstract.pdf` | Figures used in the manuscript. |
| `scripts/` | Full analysis pipeline (see [Pipeline](#pipeline) below). |
| `scripts/reproduce_all.py` | One-shot orchestrator that regenerates every paper-cited number. |
| `data/` | Analysis-ready intermediates (small CSVs; large raw files are excluded — see [Data](#data) below). |
| `output/_paper_run/<ts>/` | The canonical reproducibility receipt: rulebook + manifest + per-step run log. |
| `CLAUDE.md` | Internal guide to the codebase (kept for transparency about the build process). |

## Quick start

```bash
# 1. Clone and install Python deps
git clone https://github.com/namanhz/FINANA-D-25-04060.git
cd FINANA-D-25-04060
python -m venv .venv && source .venv/bin/activate   # or .venv\Scripts\Activate on Windows
pip install -r requirements.txt

# 2. Re-run the entire analysis pipeline (≈ 4 minutes on a recent laptop)
python scripts/reproduce_all.py

# 3. Inspect the canonical receipt
ls output/_paper_run/<latest_ts>/
#   manifest.json       — maps every paper-cited statistic to its source artifact
#   rulebook.json       — SHA-256 hashes of inputs, env vars, bootstrap seeds
#   run_log.txt         — full stdout/stderr capture
```

The pipeline runs against the analysis-ready intermediates that are committed to this repository (~3 MB total). Regenerating those intermediates from raw vendor data requires the one-off ingestion step described under [Data](#data) below.

## Pipeline

The complete pipeline is documented in `CLAUDE.md`. At a high level:

```
ingest_*       →  data/etf/et_1m/ + data/market/btc-usd/  +  data/reference/holidays.csv
   ↓
etl_*          →  data/etf/etf_daily.csv  +  data/etf/nav_daily.csv  +  data/etf/standardized_daily/
   ↓
build_variables.py     →  data/analysis/weekend_gap_variables.csv     (primary panel)
                       →  data/analysis/weekend_gap_variables_alt.csv (alt snapshot)
   ↓
clean_variables.py     →  data/analysis/weekend_gap_variables_cleaned.csv
   ↓
normalize_variables.py →  data/analysis/weekend_gap_variables_normalized.csv  (bps / pct units)
   ↓
m1_gap_equation.py     →  output/models_inference/<ts>/
                          • parsimonious + expanded specs
                          • H₀: β₁=0 and H₀: β₁=100 wild cluster bootstrap-t (B=2000)
                          • β=100 frictionless-arbitrage benchmark test
                          • drift check vs alt-snapshot input
m2_liquidity_stress.py →  output/m2_liquidity_stress/
                          • volume / premium / TE regressions
                          • percentile bootstrap CIs for δ₁, φ₁, θ₁
m3_holiday_replication.py →  output/m3_holiday_replication/
                          • post-holiday gap on |r^Holiday|
                          • LOCO (leave-one-cluster-out) diagnostic
                          • Exact 2¹³ sign-flip permutation
placebo_m1_lead.py     →  output/placebo_tests/<ts>/
pooling_per_etf.py     →  output/analysis_pooling/<ts>/
money_table.py         →  output/money_table/<ts>/  (EOD + open-time costs per $1M)
selection_bias.py      →  output/selection_bias/<ts>/  (open_missing_flag attrition test)
diagnostics_plots.py   →  output/figures/<ts>/  (DST / early-close annotations)
```

All inference is **cluster-robust on ISO calendar week**, with wild cluster bootstrap-*t* (Rademacher signs, null-imposed and re-centered, *B*=2000) as the primary inference criterion for target coefficients.

## Data

The repository ships with the analysis-ready intermediates needed to reproduce M1, M2, M3, the money table, the selection-bias test, and all figures **without** requiring the raw vendor data:

- `data/etf/etf_daily.csv` — per-(date, ticker) daily panel (ET-aligned, with session/calendar flags).
- `data/etf/nav_daily.csv` — per-(date, ticker) EOD NAV with the parity rule applied.
- `data/etf/standardized_daily/etf_pooled.csv` — pooled standardized daily panel.
- `data/etf/nav/<TICKER>.csv` — per-ETF raw NAV CSVs (small).
- `data/analysis/weekend_gap_variables*.csv` — the constructed panels feeding M1/M2/M3.
- `data/reference/holidays.csv` — NYSE holiday calendar with DST / early-close annotations.

The raw inputs needed to regenerate `data/etf/etf_daily.csv` and `data/market/btc-usd/btc_usd_1min_ohlcv.csv` from scratch are excluded from this repository because of size and vendor licensing:

| Raw input | Size | How to obtain |
|-----------|------|--------------|
| XNAS-ITCH OHLCV 1-min (all 11 ETFs, 2024-01-11 → 2025-07-31) | ≈100 MB | Vendor (Databento / NASDAQ); place under `raw/xnas/` and run `python scripts/ingest_split_xnas.py`. |
| BTC/USD 1-min OHLCV (CoinDesk CCCAGG / Coinbase) | ≈80 MB | Free CoinDesk Data API key from https://developers.coindesk.com/ ; set `COINDESK_API_KEY` and run `python scripts/ingest_btc_minute.py`. |

The `output/_paper_run/<latest>/rulebook.json` records SHA-256 hashes of the five canonical inputs so that an independent re-derivation can be checked byte-for-byte against the version that produced the manuscript's numbers.

## Reproducing every cited statistic

After running `scripts/reproduce_all.py`, every number reported in the manuscript can be traced back to its source artifact via `output/_paper_run/<latest>/manifest.json`. Selected anchors:

| Manuscript statistic | Manifest key | Source file |
|---|---|---|
| M1 parsimonious β₁ ≈ 76.73 (headline) | `paper_numbers.M1_parsimonious_headline` | `m1_parsim_full.json` |
| M1 expanded β₁ ≈ 77.57 (Appendix A.1) | `paper_numbers.M1_expanded_appendix` | `m1_full_full.json` |
| β = 100 frictionless benchmark Wald and bootstrap p | `…benchmark_test_vs_100` | same |
| M3 β ≈ 114.98 (holiday replication) | `paper_numbers.M3_holiday_replication` | `m3_report.json` |
| M3 LOCO range and per-cluster drops | `…loco` | `m3_loco_table.csv` |
| M3 exact permutation p (G=13, 2¹³ enumerations) | `…exact_signflip` | `m3_signflip_tstats.csv` |
| M2 δ₁ / φ₁ / θ₁ with percentile bootstrap CIs | `paper_numbers.M2_liquidity_stress` | `m2_report.json`, `m2_*_beta_boot.csv` |
| Selection-bias regression (open_missing on \|r^Wkend\|) | `paper_numbers.selection_bias` | `selection_bias_report.json` |
| Top-decile open-time cost (Panel B of Table 6) | `paper_numbers.money_table` | `money_table_te_open.csv` |

## Requirements

- Python ≥ 3.9 (uses `zoneinfo`).
- `pandas`, `numpy`, `statsmodels`, `matplotlib` — see `requirements.txt`.
- For raw-data ingestion: `COINDESK_API_KEY` environment variable and (separately) a vendor-supplied XNAS-ITCH OHLCV file.
- For building the manuscript PDF: a TeX distribution (tested with MiKTeX 26.2) and the Elsevier `elsarticle` class (included).

## Cite

If you use the code or any of the figures in further work, please cite the manuscript above. The DOI will be issued upon acceptance; in the meantime please cite as `Le, A. N. (2026). Opening-gap pass-through from Bitcoin to ETFs. Working paper, FINANA-D-25-04060.`

## License

MIT — see [LICENSE](LICENSE). The Elsevier `elsarticle` class files and the per-ETF NAV CSVs retain their original vendor licenses.
