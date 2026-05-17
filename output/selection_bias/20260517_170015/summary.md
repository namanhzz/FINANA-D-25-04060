# Selection-bias test on `open_missing_flag` (M1 attrition)

P(open_missing_flag = 1) ~ |r_wkend|_pct + ETF FE + Month FE (linear probability model, cluster SE by ISO week)

- **full_pre_clean_monday**: n = 785, ISO-week clusters = 74, n_missing = 77 (9.8% unconditional). Coef on |r^Wkend|_% = -0.0051 (cluster SE 0.0017; t = -2.93; p = 0.003). Implied bias direction on M1 β₁: **AWAY_FROM_ZERO**. Negative coef => high-|r_wkend| Mondays are preferentially retained. M1 over-represents the extreme tails, potentially biasing beta_1 away from zero. The true pass-through is likely SMALLER than reported.

- **m1_included_8_etfs**: n = 592, ISO-week clusters = 74, n_missing = 14 (2.4% unconditional). Coef on |r^Wkend|_% = -0.0013 (cluster SE 0.0011; t = -1.21; p = 0.226). Implied bias direction on M1 β₁: **NEGLIGIBLE**. Coefficient is statistically indistinguishable from zero at conventional thresholds (p >= 0.10). Selection on |r_wkend| does not appear to drive M1 attrition; the inferred beta_1 is plausibly unbiased on this dimension.
