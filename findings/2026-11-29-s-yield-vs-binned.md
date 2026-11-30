# 2026-11-29: why S_yield = Σ ln(1+(s/b)·p_s/p_b) loses to the binned fit

Status: current.  

**Puzzle.** By Neyman–Pearson, Σ ln(1+s/b) with the true s/b is the most powerful statistic for SM against background only, at any set size. Yet S_yield (Z0 1.60) lost to the binned fit (2.09) and to a linear combination of the bin counts (2.11). Three agents checked three explanations. Scripts and logs are in the session scratchpad (`inv_calib/`, `inv_norm/`, `inv_setup/`).

**Results.**
- **Not the normalisation.** `s_over_b_norm` = 5.35e-4 matches the measured S/B of SM test sets (5.36e-4 ± 0.02e-4). The k-factor is included, and yields agree across splits to 1e-6. Scanning the prefactor gives at best Z0 ≈ 1.8.
- **Not a bug or setup difference.** The checks:
  - all statistics see identical sets;
  - repeated MC events are counted consistently;
  - `empirical_z` is correct;
  - N adds nothing;
  - there is no train/test leakage;
  - MC weights are uniform per process, with none negative.
- **It is classifier miscalibration in the high-score tail.**
  - The logit is calibrated to about 10–20% in the bulk, and Platt scaling is the identity (0.97·logit + 0.08).
  - Above logit ≈ 7, the true odds are 0.3–0.7 × e^logit, and about 0.01 × in the top bins.
  - Per bin of the binned fit, the template sₖ/bₖ plateaus at about 0.5–1, while the classifier implies up to about 8 on average.
  - The tail events that are overweighted, mostly background, inflate the null's width: std 3.0 against 1.6 for the template statistic, and skew 0.96 against about 0.2.
  - The tail has very little background MC (effective count 1–8 events per logit bin).

**One run, one classifier realisation** (4000 null and 2000 SM sets):

| Statistic | Z0 |
|---|---|
| S_yield, raw logit | 1.36 |
| S_yield, Platt-recalibrated | 1.35 |
| Σₖ nₖ ln(1+sₖ/bₖ), 17-bin templates | 1.76 |
| lin_counts | 1.81 |
| S_yield, isotonic-recalibrated on train_s3 | 1.88–1.93 |
| S_yield, isotonic-recalibrated on val (too little background MC in the tail) | 0.97 |

A smooth, consistent s/b estimate matches or beats the binned statistics, so Neyman–Pearson holds.

**Caveat: classifier-to-classifier spread.** Retraining with the same seed and arguments but a different preceding RNG use moves the absolute Z0 by about 0.25–0.4: S_yield 1.36 against 1.60, and lin_counts 1.71–1.81 against 2.11. The bootstrap error on a median Z0 is only about 0.03. Compare statistics within one run and one classifier. The "binned fit ≈ 2.1" reference is one favourable realisation.

**Implications.**
- The fair target for PAIRS is the recalibrated or binned level, about 1.8–2.1 depending on the classifier, not S_yield.
- The high-score tail is limited by MC statistics, which may also limit what Stage 1 can learn there.
