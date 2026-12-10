# 2026-12-09: Calibrated κλ intervals at μ = 1, PAIRS vs a nominal-only classifier fit

Status: current.  
Run: `mu15_lr3` (legacy inputs, no detector smearing; the smeared `p3_thin_s23` was not used here).  
Code: `audit-fixes` on top of `7a5f3bd`; `run_kl_belt.py`, `run_kl_belt_cmp.py`, `run_kl_belt_shifts.py`, `make_kl_grant_figure.py`, `run_kl_binning_ablation.py`, `run_kl_profiled_forecast.py`, `check_classifier_bin_calibration.py`, `run_kl_examples.py`, `run_kl_posteriors.py` (all added with this finding; script-to-output table in `inference/README.md`). `run_z0_kl_nuis.py` was started and stopped before finishing, so it is untested and not part of any result.

**Question.** What κλ sensitivity does PAIRS give at μ = 1, with calibrated coverage, compared with a binned fit built on a classifier trained at the SM point only? Does it survive ±30% rate shifts in ttbar or Drell-Yan (DYbb)? The earlier κλ coverage tests marginalised over μ and were hard to interpret.

## Method
- Statistic: the conditional posterior p(κλ | μ = 1, data) on a 61-point κλ grid (flat prior, κλ ∈ [−5, 10]). PAIRS gets it from the flow evaluated on the μ = 1 line. The binned fits use the nuisance-marginalised binned likelihood on the same line.
- Per toy, h is the HPD level of the truth (posterior mass at least as dense as at the true κλ). A nominal α HPD set covers P(h ≤ α).
- Neyman belt: for each true κλ, the α-quantile of h over calibration toys on the TEST pool. The calibrated set for data is {κλ : h(κλ) ≤ α_cal(κλ)}. Validation toys come from the independent VAL pool, so pool-to-pool MC noise shows as residual miscoverage.
- Toys: 400–800 calibration and 300–500 validation toys per true κλ, 7–17 true κλ points. Nuisances drawn from their priors, or a single fixed shift (ttbar +30%, DYbb +30%) with the others nominal. Belts are calibrated at the same setting as the data.
- Baseline `binned_marg`: legacy NominalClassifier (seed 321, SM-trained score), 25 requested bins in ln(1 + (S/B) p_s/p_b), merged until each bin has ≥ 0.5 expected events and ≤ 20% background MC error (**8 bins remain**), marginalised over 256 prior draws of the rate nuisances (the earlier `binned_marg` used 32 and its Monte Carlo noise was large). `binned_nom` uses nominal templates, with no nuisance treatment.
- "Interval length" is the median total length of the calibrated set on the 0.25 grid. It can be a union of disjoint pieces.

## Results (μ = 1, true κλ ∈ [−3, 3])
Mean 68% interval length over the 7 points (−3, −2, −1, 0, 1, 2, 3), `run_kl_belt_shifts.py` (800 / 500 toys):

| nuisances | PAIRS | nominal-only classifier | ratio |
|---|---|---|---|
| nominal | 1.75 | 3.57 | 2.0 |
| ttbar +30% | 1.86 | 4.38 | 2.4 |
| DYbb +30% | 1.86 | 6.12 | 3.3 |

Earlier comparison run (`run_kl_belt_cmp.py`, 600 / 400 toys, 8 points including 2.4): with nuisances drawn from their priors, 68% lengths were PAIRS 2.00, `binned_marg` 5.88, `binned_nom` 12.73 (the full prior range is 15). At 95%: 4.23, 11.02, 15.25. The ratios are about 2.6–2.9.

- **Coverage on the independent pool.** PAIRS 68% sets cover 0.64–0.65 on average (worst point 0.52–0.54); 95% sets cover 0.84–0.97. `binned_marg` covers 0.70–0.73 at 68%. So PAIRS is slightly undercovered even after the belt; call it approximately calibrated.
- **Uncalibrated PAIRS at fixed μ = 1.** The HPD sets are already near nominal for −3.75 ≤ κλ ≤ 3.75 (coverage 0.64–0.81), failing mainly at the prior edges (0.21 at κλ = −5, 0.24 at 10) and at κλ = 5 (0.53). The earlier κλ coverage failures (zero coverage at κλ = 8 and −1 with the full 2D posterior) therefore come mainly from marginalising over μ and the yield degeneracy near κλ ≈ 2.4, not from the flow. Belt coverage on the VAL pool is 0.54–0.88 against a 0.68 target at 17 points, with a residual pattern (low at κλ ≈ 0–2.5, high at 5–6) that looks like pool-to-pool MC noise.
- **Robustness.** PAIRS lengths barely move under either +30% shift (1.75 to 1.86). The nominal-template binned fit loses calibration under ttbar +30% (68% coverage 0.45 with the prior-nuisance belt, whole prior range when recalibrated), and the marginalised fit's lengths grow (3.57 to 4.38 to 6.12). With a nuisance-unaware belt, the marginalised binned fit over-covers (0.87 under ttbar +30%).
- **Binning is not the cause** (`run_kl_binning_ablation.py`, prior nuisances, 400 / 300 toys): the baseline's mean 68% length is 4.4–5.6 across requested bin counts 5, 10, 25, 50, with or without MC-error merging (3, 5, 8, 13, 18 and 50 effective bins), against PAIRS 1.9. More bins do not help (50 unmerged bins: 5.59). The same 25-bin configuration gave 5.82 in the comparison run and 4.68 in the ablation, so run-to-run noise (≈ 1 in length) is as large as the binning differences. Best case for the baseline gives a ratio of about 2.3.
- **Examples** (`run_kl_examples.py`, ttbar +30%, three val-pool datasets per true κλ ∈ {−2, 1, 3}): PAIRS posteriors are mostly single-peaked; the baseline's are often two-humped (κλ ≈ 0–1 and ≈ 6–7 give similar yields), so its calibrated sets can be disjoint. One PAIRS dataset at κλ = 3 peaks near 1 and misses the truth, consistent with about 65% coverage.

## Caveats
- **Baseline strength.** The baseline's classifier is trained only at the SM and carries no κλ-shape information. A classifier trained across κλ (or with κλ as an input) could narrow the gap. Untested. Label it "nominal-only classifier", not "the binned analysis".
- **Luminosity equivalent not measured.** A length ratio r corresponds to r² in luminosity only for Gaussian scaling; here the likelihood is far from parabolic (yield degeneracy, plateau of the length for κλ ≳ 0). The naive conversion gives about 4× (nominal), 5.5× (ttbar +30%), 11× (DYbb +30%). At the SM, the earlier Z0 comparison showed no PAIRS gain for discovery (1.88 vs 1.80), so the gain is specific to κλ shape information. Measuring it needs the baseline rerun at scaled luminosity, which is not done.
- **Scope.** μ fixed at 1; one nuisance shifted at a time, +30% only; |κλ| ≤ 3; one trained model and one pair of MC pools; legacy inputs without smearing. With μ free the κλ posterior is much broader (the 20-dataset comparison in `run_kl_posteriors.py` gave 68% widths of 2.6–3.9 for PAIRS and 5–6 for the binned fits, with poor coverage for both).
- Lengths are on a 0.25 grid; per-point coverage has about ±0.03 from the validation toys plus a similar belt noise.

## Added checks (2026-12-10)
- **Profiled binned fit** (`run_kl_profiled_forecast.py`, Asimov, constraints centred on the true shifted values): mean 68% length over |κλ| ≤ 3 is 4.1 / 4.1 / 4.2 for nominal / ttbar +30% / DYbb +30% (stat-only with nuisances fixed at truth: 3.5 / 3.6 / 3.5; 95%: 7.4 / 7.2 / 7.9). The profiled fit does not degrade under the shifts, unlike the marginalised baseline (3.57 / 4.38 / 6.12), so the growth of the ratio from 2.0 to 3.3× is a marginalisation and belt artefact; a profiled baseline gives about 2.2–2.3× against PAIRS in all three settings. The Asimov and the toy-belt lengths are different quantities, so cross-column comparisons are good to roughly 10–15%. A toy-based Neyman belt for the profiled fit has not been run (about 0.06 s per fit, hours without batching).
- **Classifier calibration** (`check_classifier_bin_calibration.py`, train_s3 pool, 8 bins): actual s/(s+b) over the score-implied value is 0.73–1.25 per bin at the SM with nominal backgrounds (the top bin over-predicts signal by 27%), about 0.4× at κλ = 3 (mostly a rescale), and 7.3 falling to 1.2 across bins at κλ = −2 (the score ranks that signal wrongly). It barely changes under ttbar or DYbb +30%. This is about optimality, not validity: the binned fit recomputes its templates under each hypothesis. It explains why an SM-trained score loses information away from the SM.

## Open questions
- A κλ-aware classifier baseline (and, separately, a profiled binned fit); the strongest challenge to the "about 2×" claim.
- A direct luminosity-equivalent measurement (baseline at 2, 4, 8× luminosity).
- Repeat on the smeared thin-embedding run (`p3_thin_s23`), which has worse held-out calibration (ACAUC 0.076 against 0.03 for `mu15_lr3`).
- Whether the belt-calibrated sets hold up on a third MC pool, and why coverage is low at κλ ≈ 0–2.5 on the VAL pool.

Outputs (git-ignored): `inference/outputs/mu15_lr3/{kl_belt, kl_belt_cmp, kl_belt_shifts, kl_binning_ablation, kl_profiled_forecast, classifier_bin_calibration, kl_examples, kl_posteriors}/`. The grant figure is `kl_belt_shifts/kl_sensitivity_grant.{png,pdf}`, made by `make_kl_grant_figure.py` from `kl_belt_shifts.json` (which `run_kl_belt_shifts.py` writes).
