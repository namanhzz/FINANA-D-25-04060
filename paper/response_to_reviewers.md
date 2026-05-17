# Response to Reviewers, FINANA-D-25-04060

**Manuscript:** *Opening-gap pass-through from Bitcoin to ETFs: Measurement, robustness, and design implications*

**Author:** Anh Nam Le (National Economics University)

**Editor:** Oskar Kowalewski

---

Dear Editor and Reviewers,

I thank the editor and both reviewers for their careful reading and constructive comments. Reviewer #1 endorsed the manuscript without specific requests; Reviewer #2 raised nine substantive points, all addressed below. The complete code, data, and reproducibility receipt are publicly available at:

**Code and data repository:** https://github.com/namanhz/FINANA-D-25-04060

A single command, `python scripts/reproduce_all.py`, regenerates every table, figure, and statistic in the manuscript from the analysis-ready intermediates shipped in that repository.

Each response below opens with an explicit status label. The nine numbered comments correspond one-to-one to Reviewer #2's nine items. Reviewer #1 is acknowledged first.

---

## Reviewer #1

> *"This is a highly accomplished and polished paper... very interesting new piece of evidence... excellent piece of work."*

**Status:** Acknowledged, no change requested.

I am grateful for Reviewer #1's encouragement. No specific changes were requested, and the framing and editorial choices that the reviewer commended (descriptive measurement, pre-specified inference protocol, robustness-first reporting) have been preserved. The revisions made in response to Reviewer #2 are non-destructive: the new benchmark test, the small-cluster diagnostics, and the reproducibility upgrade strengthen the inference and verification layer without altering the core narrative.

---

## Reviewer #2

### Comment 1. Frictionless-arbitrage benchmark for β₁ (β₁ = 100)

> *"Derive a theoretical benchmark (β₁ = 100 bps under frictionless arbitrage) and formally test whether your estimate departs from it or not."*

**Status:** Agree, revised.

I agree that the natural reference under frictionless arbitrage is one-for-one transmission of the weekend log return into the ETF opening gap, which in the manuscript's units is β₁ = 100 bps per 1% |r^Wkend|. This benchmark is now motivated in §4.1 and tested formally in the body of Table 3, both with a closed-form Wald test using the cluster-robust standard error and with a null-imposed wild cluster bootstrap-*t* (Rademacher cluster signs, *B* = 2000, the same procedure used elsewhere in the paper but centered at the non-zero null value of 100 rather than at zero).

Results for the parsimonious M1 specification:

| Test of *H*₀: β₁ = 100 | Statistic | Two-sided *p* |
|---|---:|---:|
| Cluster-robust Wald: (76.73 − 100) / 7.72 | *t* = −3.01 | 0.003 |
| Wild cluster bootstrap-*t* (*B* = 2000) | *t* = −3.01 | < 0.001 |

The benchmark is rejected at the 1% level. The implied **friction wedge** is 23 bps per 1% weekend BTC move; roughly a quarter of the underlying weekend return does not pass through to the open. The expanded specification yields a quantitatively similar wedge of 22.4 bps; the rejection holds in both. The new test rows appear at the bottom of Table 3, and the wedge is referenced in the abstract, in the highlights, and in §6.1.

### Comment 2. Economic interpretation of the intercept

> *"Table 4 reports an intercept of ~82 bps as statistically significant, implying large opening gaps even in weeks where Bitcoin barely moved. The paper never discusses this."*

**Status:** Agree, revised.

The intercept warrants explicit interpretation rather than being treated as a regression nuisance. In the revised parsimonious specification the intercept is approximately 98 bps (cluster-robust SE ≈ 57; two-sided cluster *p* ≈ 0.09). Its magnitude is too large to be dismissed as estimation noise. §4.1 now contains a dedicated paragraph interpreting this **baseline opening dispersion** as the sum of three structural components inherent to listing a continuously priced asset on a closed venue:

1. **Inventory premium**: overnight inventory-rebalancing premia that designated market makers charge for warehousing weekend exposure (Stoll 2000; Amihud and Mendelson 1980).
2. **Opening-auction price-discovery noise**: inherent to the call-auction mechanism that absorbs the entire backlog of overnight order imbalance at 09:30 ET (Madhavan 1992; Hasbrouck 1995; Barclay, Litzenberger, and Warner 1990).
3. **Residual NAV-parity dispersion**: the eight included ETFs reference closely correlated but distinct BTC spot indices via their creation/redemption baskets, so the average absolute gap across ETFs is nonzero even on a calm Monday.

The intercept is therefore a structural feature of the asset-venue mismatch, not an anomaly to be explained away. The policy implication, made explicit in §6.2, is that opening-auction design choices, such as extended pre-open price-discovery windows or expanded NAV transparency at the open, could plausibly reduce this baseline component independently of any moderation in weekend BTC volatility. Two bibliography entries (Madhavan 1992; Barclay 1990) support the auction-mechanism citations.

### Comment 3. Honest framing of the premium and TE results

> *"Bootstrap p-values for premium/discount (0.436) and tracking error (0.357) fail to reject the null under the authors' own preferred inference criterion. Yet the paper describes these as 'modest but consistent evidence.'"*

**Status:** Agree, revised.

The framing was over-strong. The revision separates the M2 findings into two categories and reports each honestly.

The **volume** response is genuinely significant; its 95% wild-cluster percentile bootstrap CI excludes zero, and it remains the headline M2 finding. The **premium and tracking-error** responses are directionally consistent with the friction mechanism but statistically inconclusive at conventional thresholds:

| M2 coefficient | Point | Cluster *p* | Bootstrap *p* | 95% percentile CI |
|---|---:|---:|---:|---|
| δ₁ (volume) | 0.000775 | 0.014 | 0.087 | **[0.000266, 0.001286]**, excludes 0 |
| φ₁ (premium) | 0.009798 | 0.269 | 0.436 | [−0.006840, 0.025989], straddles 0 |
| θ₁ (TE) | 0.005307 | 0.171 | 0.357 | [−0.001408, 0.012072], straddles 0 |

The conclusion-section phrase "modest but persistent price dislocations" has been removed and replaced with explicit acknowledgement that the volume response is unambiguous while the price-based responses are inconclusive at the present sample resolution (*n* = 571 ETF-day observations across 73 ISO-week clusters). The abstract and the fourth research highlight are updated correspondingly. The percentile bootstrap CIs for φ₁ and θ₁, previously not computed, are now produced and persisted alongside the raw bootstrap β\* arrays.

### Comment 4. Small-cluster robustness for M3 (G = 13)

> *"Asymptotic properties of the wild cluster bootstrap break down well below 30 clusters. Run a leave-one-cluster-out analysis and consider permutation-based inference to validate this result."*

**Status:** Agree, revised.

With only 13 ISO-week clusters the asymptotic guarantees of the wild cluster bootstrap are suspect, and §5.2 now reports two complementary non-asymptotic diagnostics.

**Leave-one-cluster-out (LOCO).** M3 is refit 13 times, each time dropping one ISO-week cluster, and the coefficient on |r^Holiday| is recorded for each drop. The 13 per-drop β values span **[98.86, 121.44]** with median 114.98 (baseline 114.98) and a maximum absolute drop from baseline of 16.13 bps. No single cluster drives the result and the range stays comfortably above zero.

**Exact 2¹³ cluster sign-flip permutation.** With *G* = 13, the full Rademacher sign-vector space has 2¹³ = 8,192 elements, which is tractable enough to enumerate exhaustively rather than sample. For each sign vector, signs are applied to the null-imposed (restricted) residuals to form a pseudo-outcome y\*, M3 is refit, and the cluster-robust *t*-statistic on |r^Holiday| is recorded. The observed *t* = 20.62 sits far above the 97.5th percentile of the permutation distribution (≈ 14.22), and the exact two-sided permutation *p* = **0.0062**, which closely tracks the wild cluster bootstrap-*t* *p* of 0.0065 and does not rely on *G* → ∞ asymptotics. Both diagnostics confirm that the M3 finding is robust to the small number of clusters.

### Comment 5. Parsimonious vs fully-controlled specification labeling

> *"The abstract reports β₁ = 80.53 with R² = 0.648, while the robustness table reports β₁ = 77.57 with R² = 0.715 for what is called the same model. These are clearly different specifications being presented as one. Clearly label and separate them throughout the paper."*

**Status:** Agree, revised.

The conflation is eliminated, with the **parsimonious specification** made the consistent headline throughout abstract, highlights, body, and conclusion, and the **expanded specification with post-treatment controls** relegated to Appendix A.1 with an explicit label. Every β₁ reference now carries a tag identifying which specification it comes from:

| Reporting location | Specification | β₁ | R² | Sample |
|---|---|---:|---:|---|
| Abstract | Parsimonious | 76.73 | 0.700 | n=571, 73 clusters |
| Research highlights | Parsimonious | ~77 |  |  |
| §4.1 main M1 table (Table 3) | Parsimonious | 76.73 | 0.700 |  |
| Appendix A.1 (Table A.1) | Expanded (with post-treatment controls) | 77.57 | 0.715 |  |
| Abstract cross-reference | Expanded | 77.57 | 0.715 |  |

**Editorial transparency note.** Rebuilding the pipeline for full reproducibility (Comment 9) produced parsimonious β₁ = 76.73 rather than the original submission's 80.53. The raw CSV inputs are byte-identical to those used in the original submission, as documented by the SHA-256 hashes stored in the reproducibility receipt; however, the M1 script was modified between September 19 and September 22, 2025, and without a version-control system I cannot recover the exact pre-modification state. The current re-run reports the numbers that fully reproduce from the documented pipeline, and every quoted figure in the manuscript has been updated to match. The two estimates differ by less than one cluster-robust standard error (76.73 versus 80.53 against SE ≈ 7.72), and the qualitative inference (high pass-through, frictionless benchmark rejected at the 1% level, friction wedge ≈ 23 bps per 1%) is unchanged.

### Comment 6. Selection bias on missing-opening attrition

> *"435 observations (10.57%) are dropped due to missing Monday opening prices, the largest source of attrition. It is plausible that opening data is most likely missing precisely on high-volatility weekends, inducing selection bias. Test whether the probability of missing opening data correlates with |rWkend| and discuss the direction of any resulting bias."*

**Status:** Agree, test added. The test indicates no significant selection bias on the M1-included sample.

The pre-clean Monday subsample of the variable-construction panel is merged with the missing-opening flag from the daily ETF panel; the weekend BTC return is already constructed at that stage, so the regression can be fit on the population *before* cleaning removes the missing-open rows. The model is a linear probability model of the missing-opening indicator on |r^Wkend|, with ETF and Month fixed effects and standard errors clustered by ISO week. Two samples are reported, since selection on |r^Wkend| within the *M1-included subset* is what would actually bias the headline pass-through estimate:

| Sample | *n* | Missing | β on \|r^Wkend\|_% | Cluster SE | *p* | Implied bias on M1 β₁ |
|---|---:|---:|---:|---:|---:|---|
| Full pre-clean panel (all 11 ETFs) | 785 | 77 (9.8%) | **−0.0051** | 0.0017 | **0.003** | Away-from-zero (overstate) |
| M1-included subset (8 ETFs) | 592 | 14 (2.4%) | −0.0013 | 0.0011 | 0.226 | **Negligible** |

On the full eleven-ETF panel the coefficient is negative and significant, but the effect is mechanically driven by the three ETFs that fail the M1 coverage gate (BTCW, DEFI, HODL) and have sparse opening prints on *calm* Mondays. Within the eight ETFs that actually drive M1, no selection on weekend volatility is detected. The M1 pass-through is therefore plausibly unbiased on the |r^Wkend| dimension, and no adjustment to the headline estimate is warranted. A new footnote in §3.1.2 summarises this directly, and a full regression table with the direction-of-bias interpretation is in Appendix A.5.

### Comment 7. Cost measured at the open, not at EOD

> *"Table 6 computes investor overpay using end-of-day premium/discount multiplied by \$1M. But the clock friction resolves at the open, and the paper's own volume evidence suggests arbitrage corrects the dislocation intraday. So you need to measure the cost at the moment friction hits."*

**Status:** Agree, revised.

Table 6 is restructured into three panels:

- **Panel A**, EOD-resolved costs: the original |Prem_close| × \$1M and TE_close × \$1M. These measure cost surviving intraday arbitrage to EOD.
- **Panel B**, open-time cost: |TE^open| × \$1M, where TE^open is the absolute difference between the ETF's open-to-prior-close log return and the contemporaneous weekend BTC return. On top-decile weekends the median is **\$1,940 per \$1M** (ETF-date level; 95% block-bootstrap CI [\$560, \$4,790]) and **\$1,950 per \$1M** (event level; CI [\$1,270, \$4,240]). This is the cost an opening-auction execution faces.
- **Panel C**, top-5 case studies: unchanged.

The §4.3 discussion explicitly notes that Panel A and Panel B answer different questions and complement rather than substitute for each other (Panel A is the cost a creation/redemption basket settling on NAV faces; Panel B is the cost an opening-auction trade faces). On some rows Panel A is *larger* than Panel B, which is consistent with intraday arbitrage compressing but not fully reversing the morning dislocation rather than with the cost being negligible at the open.

### Comment 8. Acknowledge CME Bitcoin futures as a partial weekend hedge

> *"Section 1 states that no regulated hedging vehicle exists for market makers over the weekend. CME Bitcoin futures trade from Sunday evening through Friday, covering a substantial portion of the non-trading window. Acknowledge this partial hedge and explain why it is insufficient to fully eliminate clock friction."*

**Status:** Agree, revised.

The original statement was overstated. The §1 paragraph that previously claimed "no regulated, 24/7 hedging vehicle for the spot ETF shares exists" is replaced with a passage that (a) acknowledges CME Bitcoin (BTC) and Micro Bitcoin (MBT) futures, which trade nearly continuously from Sunday 18:00 ET through Friday 17:00 ET, and (b) explains the three frictions that prevent CME futures from eliminating clock friction:

1. **Basis risk.** CME futures track the CME CF Bitcoin Reference Rate, not the specific spot reference each ETF's NAV is anchored to. A delta-one futures hedge leaves residual basis risk that itself moves with weekend information flow (Alexander, Heck, and Kaeck 2023, who document non-trivial basis between CME and major spot venues).
2. **Capital and financing costs.** A continuously delta-hedged futures book is costly to maintain on the small inventories that designated market makers hold against ETF flow, particularly at weekend tails when realised basis volatility can spike.
3. **The Friday-evening-to-Sunday-evening close.** CME futures themselves close for approximately 49 hours each weekend (17:00 ET Friday to 18:00 ET Sunday); the structural mismatch is mitigated but not eliminated.

The paragraph also notes that the empirical patterns reported below are *unconditional* on hedging behaviour; they reflect whatever residual exposure market makers were unable or unwilling to lay off through futures. The frictionless-hedging premise is therefore not the claim that no hedging exists; it is the claim that hedging is partial, and the data measure what gets through. Two bibliography entries are added (`CMEGroup2024` for the contract specifications and trading hours; `Alexander2023BTCfutures` for the basis-risk literature).

### Comment 9. Complete reproducible code and data pipeline

> *"Multiple tables explicitly note that values are 'taken from stored artifacts' with bootstrap percentile endpoints 'not stored.' This means key results cannot be independently verified. Provide a complete, documented code and data pipeline that reproduces every reported number from raw inputs."*

**Status:** Agree, fully implemented.

This is the most operationally consequential request. The revision addresses it in four ways.

**(i) A public GitHub repository.** The complete code base, the analysis-ready intermediates, the canonical reproducibility receipt, and the manuscript source are available at https://github.com/namanhz/FINANA-D-25-04060. A single command, `python scripts/reproduce_all.py`, runs the full pipeline in dependency order from raw inputs to final tables, anchors every output under a single timestamped run directory, captures stdout and stderr per step, and emits two reproducibility artifacts:

- **`rulebook.json`**, which records every environment variable used (bootstrap repetitions, seeds, ETF inclusion thresholds, winsorization tails) and SHA-256 hashes of the five canonical raw input CSVs. This is the cryptographic fingerprint of the pipeline state that produced the numbers in the manuscript.
- **`manifest.json`**, which maps every paper-cited statistic to its concrete source artifact (script, output JSON, output CSV). An excerpt:

```json
"paper_numbers": {
  "M1_parsimonious_headline": {
    "beta_1":              76.7322,
    "se_cluster_week":     7.7241,
    "p_cluster":           0.000,
    "p_boot":              0.000,
    "r2":                  0.7003,
    "n":                   571,
    "clusters":            73,
    "benchmark_test_vs_100": {
      "t_wald":             -3.0124,
      "p_wald_two_sided":   0.0026,
      "t_obs_boot":         -3.0124,
      "p_boot_two_sided":   0.0,
      "implied_friction_wedge_bps": 23.27
    }
  },
  "M3_holiday_replication": {
    "beta":                114.9812,
    "p_boot":              0.0065,
    "ci_boot_pct":         {"lower": 105.41, "upper": 124.84},
    "loco":                {"beta_min": 98.86, "beta_max": 121.44,
                            "max_abs_drop_from_baseline": 16.13},
    "exact_signflip":      {"G": 13, "total_enumerations": 8192, "p_perm": 0.0062}
  }
}
```

**(ii) Bootstrap distributions are now persisted.** The previous "percentile endpoints not stored" caveat is closed. For every target coefficient in the manuscript, the full bootstrap distribution is written to CSV alongside the JSON summary:

- M1: the raw *t\** array under both *H*₀: β₁ = 0 and *H*₀: β₁ = 100, for both the parsimonious and the expanded specifications.
- M2: percentile coefficient CIs for δ₁ (volume), φ₁ (premium), and θ₁ (TE), each with its raw β\* array.
- M3: the 13-row LOCO per-drop coefficients and the full 2¹³-element exact-permutation *t\** array.

**(iii) Manuscript caveats removed.** Every previous "values taken from stored artifacts; percentile endpoints not stored" footnote has been replaced with an explicit pointer into the canonical run directory. A new §6.4 *Data and code availability* subsection documents the public repository and the reproducibility artifacts.

**(iv) Headline-number disclosure.** As discussed under Comment 5, rebuilding the pipeline for full reproducibility produced parsimonious β₁ = 76.73 rather than the original submission's 80.53. The CSV inputs are byte-identical (the SHA-256 hashes in `rulebook.json` confirm this); the M1 script was modified between Sep 19 and Sep 22, 2025 in ways unrecoverable without version control. The two estimates differ by less than one cluster-robust standard error, and the qualitative inference is unchanged. Every quoted figure in the manuscript has been updated to match what now reproduces.

---

I am grateful for the depth and specificity of Reviewer #2's comments; addressing them has materially strengthened the paper's transparency, robustness, and reproducibility. I hope the revisions meet the journal's editorial standard and look forward to the editor's and reviewers' assessment.

Sincerely,

Anh Nam Le
National Economics University, Hanoi
