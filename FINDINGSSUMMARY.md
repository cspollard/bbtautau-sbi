# Findings summary

Last updated through: [PAIRSvsClassifier](findings/PAIRSvsClassifier.md) (2026-12-14). Detail, settings and caveats live in the linked files; numbers here are only copied from them. `outputs/` is git-ignored, so run directories exist only on the producing machine. Z0 numbers are median calibrated Z0 at the SM point (μ=1, κλ=1), nominal nuisances, unless stated.

## Current beliefs
- PAIRS (Stage 1 embedder, Stage 2 N·T̄ aggregates, Stage 3 spline flow) now reaches Z0 ≈ 1.9 against ≈ 2.0-2.1 for the binned classifier fit, up from ≈ 1.1 in the production run ([stage3](findings/2026-11-30-stage3-lr-and-tilt.md), [production](findings/2026-11-29-production-z0-robustness.md)).
- Against the multiclass reference ensemble the embedding is the bottleneck again: the binned fit on the reference score reaches 2.68, unbinned S_yield 2.92, the best linear read-out of N·T̄ 2.26 (legacy-input Stage 1); per-event information is in the embedding (MLP R² 0.94 vs the reference) but only partly linear (R² 0.86), and only the linear part survives the sum ([reference-probes](findings/2026-11-30-reference-ensemble-probes.md)).
- p3 inputs + augmentation at the recommended Stage 1 budget are worse than legacy inputs (`lin_emb` 1.76 vs 2.26, same probes) ([reference-probes](findings/2026-11-30-reference-ensemble-probes.md)).
- Reference ensembles: both close at the SM in MC-supported bins (≤ 20% background MC error); the nominal one over-predicts s/b at extreme κλ for a few heavy background events (sum rules 1.2-1.4), the shape-marginal one does not (1.02-1.06) ([reference-probes](findings/2026-11-30-reference-ensemble-probes.md)).
- Detector smearing (fixed visible-momentum response, not a nuisance) fixes the nominal reference ensemble's extreme-κλ over-prediction (sum rules 1.03–1.06 at every κλ; worst member 1.8 vs 10.9) but does not extend the MC-supported range (ln s/b ≤ −1). It costs about 0.15 in S_yield (2.76) and about 0.4 in the binned fit (2.28–2.32) ([stage1-reference-is](findings/2026-11-30-stage1-reference-is.md)).
- Stage 1 with 90% p_s/p_b importance sampling from the reference ensemble, applied to every process, is much worse: `lin_emb` 0.46, linear per-event R² 0.28. The ratio tilt cuts HH to about 100 effective events and the backgrounds to a few thousand. A usable variant needs no signal tilt, a bounded score and a larger flat fraction ([stage1-reference-is](findings/2026-11-30-stage1-reference-is.md)).
- At 50/50 the same sampler recovers to `lin_emb` 1.26 and linear R² 0.76, still below `p3_aug_mu15` (1.76, 0.79). `split` mode (equal thirds: nominal, untilted HH, background reshaped to p_s) keeps all HH events in play but is worse (0.77). Likely cause: unbiased per-set weights give HH-containing sets weight ≈ 3π_HH. Unbiased importance sampling cannot shift the training budget towards informative sets; that needs a biased training distribution ([stage1-is-mix-and-split](findings/2026-11-30-stage1-is-mix-and-split.md)).
- Training Stage 1 without weights on a θ-independent thinning λ(x|θ)·π(x), with π = (1 + r)/(1 + r/r_sat) and r = p_s/p_b, gives the best reference-sampler embedding: `lin_emb` 1.61 and linear R² 0.84 (smeared), against 1.26 / 0.76 at 50/50 IS. The HH slot share rises about 63×. Validation NLL is best at epoch 47 of 105 and rises slowly after it, which suggests possible over-fitting to the thinned pool. Rationale in `inference/STAGE1_THINNING.md` ([stage1-thin](findings/2026-11-30-stage1-thin.md)).
- The full pipeline on the thin embedding (smeared, unthinned Stages 2–3) reaches PAIRS Z0 1.45 (q0 1.43), against `lin_emb` 1.67 and the smeared binned fit 2.28. The head loss (`lin_emb` − PAIRS simple ≈ 0.20) matches `mu15_lr3`, so on smeared p3 inputs the embedding is the bottleneck. Calibration and robustness carry over: false-positive rates 0.9–3.9% at ±1σ; prior-predictive-null Z0 1.23 against 0.74 for `binned_marg`. Whether thin mode helps downstream is untested, because there is no non-thin smeared full-pipeline baseline ([thin-full-pipeline](findings/2026-11-30-thin-full-pipeline.md)).
- PAIRS is calibrated on its own Stage 3 training distribution (`train_s3` with MC bootstrap: ACAUC 0.003). It undercovers on held-out MC (68% coverage 0.575, ACAUC 0.068) because the bootstrap models only the training pool's MC noise, not the difference between two finite pools. The held-out undercoverage is MC-template generalisation, not a flow-fitting failure. Against the smeared reference binned fit, PAIRS q0 reaches about 0.5–0.6 of `binned_nom` across the (μ, κλ) map ([thin-full-pipeline](findings/2026-11-30-thin-full-pipeline.md)).
- (Earlier, vs the legacy classifier) The embedding was no longer the bottleneck: with Stage 1 at μ ≤ 15 and 120 epochs at batch 2048, a linear read-out of N·T̄ reaches Z0 2.26, above the best linear read-out of the 17 bin counts (2.11) and the binned fit (2.09) ([stage1-mu15-long](findings/2026-11-30-stage1-mu15-long.md)).
- The remaining loss (≈ 0.3-0.35 against `lin_emb`) is in Stage 3. Most of it (≈ 0.2) is in the flow's SM-vs-null density ratio before any fitting; fitting μ and marginalising κλ costs a further 0.1-0.18 for PAIRS against 0.03 for the binned fit ([lr-ladder](findings/2026-11-30-lr-ladder.md)).
- Stage 3 was under-trained at lr 4e-4; 3× lr gives +0.18 at nominal and +0.1 to +0.4 under nuisance shifts. A low-μ-tilted training prior changes little ([stage3](findings/2026-11-30-stage3-lr-and-tilt.md)).
- Robustness: PAIRS and the nuisance-marginalised binned fit are the only statistics that survive nuisance shifts. PAIRS keeps false-positive rates P(Z>2) ≤ 3.1% at every shifted point in the mu15 runs; binned_marg reaches 10.8% at DYbb +1σ and loses power at DYbb −1σ ([stage1-mu15-long](findings/2026-11-30-stage1-mu15-long.md), [production](findings/2026-11-29-production-z0-robustness.md)).
- Stage 1 val NLL is a poor guide to embedding quality (gain of 0.003 over the prior, yet the downstream power rose a lot) ([stage1-mu15-long](findings/2026-11-30-stage1-mu15-long.md)).
- The "binned fit ≈ 2.1" reference is one classifier realisation; retraining the classifier moves absolute Z0 by 0.25-0.4. Compare statistics only within one run ([s-yield-vs-binned](findings/2026-11-29-s-yield-vs-binned.md)).
- S_yield underperforms the binned fit because of classifier miscalibration in the high-score tail (little background MC), not a bug or normalisation; a smooth, consistent s/b estimate matches or beats the binned statistics ([s-yield-vs-binned](findings/2026-11-29-s-yield-vs-binned.md)).
- Away from the SM, PAIRS gains much more significance than the binned fit at most points (κλ = 8: 4.76 against 3.63; κλ = 0: 3.65 against 2.84; μ = 2: 4.43 against 3.59). The binned fit's single SM-trained score loses the κλ-dependent shape ([z0-map](findings/2026-11-30-z0-map.md)).
- Under a calibration an analysis could use (null with nuisances drawn from their prior), PAIRS keeps its power (1.88 to 1.74 at the SM) and the binned baselines lose it (`binned_marg` 0.43, `binned_nom` −0.13). PAIRS false-positive rates stay at 0.3–5.3% under ±2σ and coherent ±1σ background shifts; its limits and μ intervals move in the right direction and keep their coverage ([z0-map](findings/2026-11-30-z0-map.md)). The binned_marg baseline samples templates rather than profiling, so a profiled binned fit is still owed.
- PAIRS weak spots: κλ intervals undercover away from the SM (95% coverage 0.78–0.84 at κλ = −3, −1, 8); (largely the μ-marginalised yield degeneracy: at fixed μ = 1 the uncalibrated HPD sets are near nominal for |κλ| ≤ 3.75, [kl-belt-intervals](findings/2026-12-09-kl-belt-intervals.md)); q0 saturates near 20 (≈ 4.5σ) because the flow's density at μ = 0 has a floor ([z0-map](findings/2026-11-30-z0-map.md)).
- κλ intervals at μ = 1 (|κλ| ≤ 3), PAIRS against a nuisance-profiled binned fit on an SM-trained S-vs-B classifier (the standard analysis): about 1.5× shorter at 68% (1.4–1.6× at 95%) at equal coverage (PAIRS head-to-head spread over 5 flow heads on one embedder ≈ 2% in length, so the ratio is dominated by baseline-classifier noise), 1.5× with nominal-rate calibration and 1.5–1.7× prior-predictive; up to 2.5× under a supremum-over-rates calibration. Two PAIRS trainings and pool splits, 5 baseline classifiers on the replicate (per-classifier ratios 1.3–1.7×). The earlier "about 2×" (and 2.4–3.3× under shifts) used a marginalised baseline and uncorrected PAIRS lengths and is superseded. Attribution: with κλ removed from the model (μ-only PAIRS) the advantage disappears (SM Z0 1.40 vs 1.54; 10–30% below the baseline at μ ≥ 2; μ95 1.9 vs 1.45), so the gain is the κλ information from training over κλ; training over the rate nuisances buys robustness (a PAIRS trained without nuisances is 3× worse than the baseline under prior-predictive rates). No gain for SM discovery (Z0 1.9 vs 1.8). Not yet included: shape nuisances, template MC-stat term, a stronger SM-only classifier, measured luminosity equivalent ([PAIRSvsClassifier](findings/PAIRSvsClassifier.md)).

## Best numbers and which run produced them
| Quantity | Value | Run | Finding |
|---|---|---|---|
| PAIRS Z0, nominal (naive calibration) | 1.93 | `mu15_lr3` | [stage3](findings/2026-11-30-stage3-lr-and-tilt.md) |
| PAIRS Z0 at the SM, prior-predictive null | 1.74 (binned_marg 0.43, binned_nom −0.13 in the same run) | `mu15_lr3` | [z0-map](findings/2026-11-30-z0-map.md) |
| PAIRS expected μ95, nominal | 2.90 (binned_nom 3.05, binned_marg 3.62 in the same run) | `mu15_lr3` | [z0-map](findings/2026-11-30-z0-map.md) |
| PAIRS 68% width of μ given κλ = 1, at the SM | 1.25, coverage 0.82 (binned 1.31, coverage 0.63–0.69) | `mu15_lr3` | [z0-map](findings/2026-11-30-z0-map.md) |
| PAIRS q0 (ladder, κλ marginalised, μ maximised) | 1.94 (lr3), 1.89 (tilt) | `mu15_lr3`, `mu15_tilt` | [ladder](findings/2026-11-30-lr-ladder.md) |
| PAIRS Z0, worst nuisance point (top +1σ) | 1.72 | `mu15_tilt` (lr3: 1.60) | [stage3](findings/2026-11-30-stage3-lr-and-tilt.md) |
| Binned fit on the reference ensemble score (7 MC-supported bins), simple / q0 | 2.69 / 2.68 | `reference_ratio_p3_nominal` | [reference-probes](findings/2026-11-30-reference-ensemble-probes.md) |
| S_yield on the reference ensemble (unbinned) | 2.92 | `reference_ratio_p3_nominal` | [reference-probes](findings/2026-11-30-reference-ensemble-probes.md) |
| Linear read-out of reference-binned counts (`lin_counts`) | 2.71 | `reference_ratio_p3_nominal` | [reference-probes](findings/2026-11-30-reference-ensemble-probes.md) |
| Linear read-out of N·T̄ (`lin_emb`) | 2.26 | `mu15_long` | [stage1-mu15-long](findings/2026-11-30-stage1-mu15-long.md) |
| Linear read-out of binned counts (`lin_counts`) | 2.11 | all (classifier retrained identically) | [stage1-mu15-long](findings/2026-11-30-stage1-mu15-long.md) |
| Binned fit, nominal / marginalised | 2.09 / 2.01 | `run_z0_comparison.py` | [stage1-mu15-long](findings/2026-11-30-stage1-mu15-long.md) |
| Binned ladder: simple / q0 | 2.13 / 2.10 | 17-bin classifier histogram | [ladder](findings/2026-11-30-lr-ladder.md) |
| PAIRS test NLL (prior 5.011) | 2.253 (tilt), 2.257 (lr3), 2.323 (mu15_long) | as listed | [stage3](findings/2026-11-30-stage3-lr-and-tilt.md) |
| PAIRS RMAE μ / κλ | 0.151 / 0.072 | `mu15_long` | [stage1-mu15-long](findings/2026-11-30-stage1-mu15-long.md) |
| Best ACAUC 2D / μ / κλ | 0.009 / 0.010 / 0.017 | `mu30` (mu15 runs: 0.030-0.034 / ~0.018 / 0.041-0.047) | [stage1-mu30](findings/2026-11-29-stage1-mu30.md) |
| μ95 on null sets, PAIRS vs binned | 2.87 (`mu15_long`), 2.70 (`mu15_tilt`) vs 2.39 | `run_binned_classifier.py` | [stage3](findings/2026-11-30-stage3-lr-and-tilt.md) |
| Estimated exact-posterior reach on this embedding | ≈ 2.15 | estimate from `lin_emb` minus binned composite cost | [stage3](findings/2026-11-30-stage3-lr-and-tilt.md) |

## Recommended settings (current best)
Stage 1 `--stage1-mu-max 15 --stage1-epochs 120 --stage1-batch-size 2048 --stage1-patience 120` (plus the production flags: `--nuisances norm`, k-factor 3, ℓ=256, `--no-stage1-iw`, `--stage1-clf-is`, `--stage1-n2-frac 0.95`); Stage 3 `--stage3-lr 1.2e-3`. Defaults are not representative ([default-vs-binned](findings/2026-11-29-default-vs-binned.md), [embedding-matches-classifier](findings/2026-11-29-embedding-matches-classifier.md)). Note that μ range and training length were changed together, so which is needed is not established. Stage 1 with p3 inputs + augmentation is not yet better than legacy inputs at this budget ([reference-probes](findings/2026-11-30-reference-ensemble-probes.md)).

## Status of all findings
| Date / file | Topic | Status |
|---|---|---|
| [PAIRSvsClassifier](findings/PAIRSvsClassifier.md) | PAIRS vs SM-trained S-vs-B classifier: matched κλ intervals, profiled baseline, attribution (κλ vs nuisance training) | current; supersedes the κλ-interval numbers of 2026-12-09 kl-belt-intervals |
| [2026-12-09 kl-belt-intervals](findings/2026-12-09-kl-belt-intervals.md) | Calibrated κλ intervals at μ = 1: PAIRS vs nominal-only classifier fit, ttbar / DYbb +30%, binning ablation | current |
| [2026-11-30 thin-full-pipeline](findings/2026-11-30-thin-full-pipeline.md) | Stages 2–3 and all checks on the thin-mode embedding (smeared) | current |
| [reference-probes](findings/2026-11-30-reference-ensemble-probes.md) | Reference ensembles; Stage 1 (p3+aug vs legacy) per-event and per-dataset probes vs the reference | current |
| [2026-11-30 z0-map](findings/2026-11-30-z0-map.md) | Z0, limits and intervals over (μ, κλ), nuisance shifts, prior-predictive null | current |
| [2026-11-30 lr-ladder](findings/2026-11-30-lr-ladder.md) | Where PAIRS loses Z0 against the embedding | current |
| [2026-11-30 stage3-lr-and-tilt](findings/2026-11-30-stage3-lr-and-tilt.md) | Head lr ×3, tilted prior | current (capacity conclusion refined by ladder) |
| [2026-11-30 stage1-mu15-long](findings/2026-11-30-stage1-mu15-long.md) | Longer Stage 1 at μ ≤ 15 | partly superseded ("flow head loses 0.5" now ≈ 0.3) |
| [2026-11-29 s-yield-vs-binned](findings/2026-11-29-s-yield-vs-binned.md) | Why S_yield < binned | current |
| [2026-11-29 linear-probes](findings/2026-11-29-linear-probes.md) | Embedding vs head loss | partly superseded (numbers are for mu30 / prod_s23) |
| [2026-11-29 stage1-mu30](findings/2026-11-29-stage1-mu30.md) | μ range 30 vs 150 | current (negative for μ range at 60 epochs); better calibration |
| [2026-11-29 production-z0-robustness](findings/2026-11-29-production-z0-robustness.md) | Production run Z0 and nuisances | partly superseded (hypothesis untested there; PAIRS now 1.9) |
| [2026-11-29 embedding-matches-classifier](findings/2026-11-29-embedding-matches-classifier.md) | Probe of T̄ vs classifier S | partly superseded (not the binned fit's information) |
| [2026-11-29 default-vs-binned](findings/2026-11-29-default-vs-binned.md) | Default-settings PAIRS vs binned | superseded (baseline only) |
| [2026-11-29 sample-level-checks](findings/2026-11-29-sample-level-checks.md) | κλ weights, header reading | current |
| [archive-earlier-results](findings/archive-earlier-results.md) | Old README numbers | archive, not reproducible |

## Superseded conclusions
| We used to think | Now | See |
|---|---|---|
| The wide Stage 1 μ range (≤150) costs discovery power (untested hypothesis, production run) | Not supported by μ ≤ 30 at 60 epochs (PAIRS 1.11 vs 1.08); the embedding gap closed with longer training and larger batch (`lin_emb` 1.56 to 2.26) | [mu30](findings/2026-11-29-stage1-mu30.md), [mu15-long](findings/2026-11-30-stage1-mu15-long.md) |
| Power gap is split about equally between embedding (≈ 0.55) and head (≈ 0.45) | Embedding gap closed; head loss ≈ 0.5, then ≈ 0.3 after lr 3× (1.75 to 1.93) | [probes](findings/2026-11-29-linear-probes.md), [mu15-long](findings/2026-11-30-stage1-mu15-long.md), [stage3](findings/2026-11-30-stage3-lr-and-tilt.md) |
| Stage 3 head needs a low-μ tilt for capacity at low μ | Under-training was the issue; tilt changes little | [stage3](findings/2026-11-30-stage3-lr-and-tilt.md) |
| Embedder learns the optimal per-event statistic | True for the classifier statistic; the binned fit's information was missing until the longer Stage 1 | [embedding-matches](findings/2026-11-29-embedding-matches-classifier.md), [probes](findings/2026-11-29-linear-probes.md) |
| "Use production settings for comparisons" | Use mu15_long + lr 1.2e-3 | [default-vs-binned](findings/2026-11-29-default-vs-binned.md), [stage3](findings/2026-11-30-stage3-lr-and-tilt.md) |

## Open questions
- Stage 1 with p3 inputs: longer training, or a distillation term toward the reference per-event ln(1+s/b), or reference-based importance sampling, to put the ratio linearly into the embedding ([reference-probes](findings/2026-11-30-reference-ensemble-probes.md)).
- Nominal reference ensemble at extreme κλ: is the s/b excess on a few heavy background events fixed by shape smearing alone (marginal ensemble) or by more regularisation ([reference-probes](findings/2026-11-30-reference-ensemble-probes.md))?
- A profiled binned fit (rate nuisances fitted, not sampled) as the fair robustness baseline for the prior-predictive comparison ([z0-map](findings/2026-11-30-z0-map.md)).
- PAIRS q0 saturation near 20: is it the spline flow's tail bound or the μ = 0 boundary? Matters for any 5σ claim ([z0-map](findings/2026-11-30-z0-map.md)).
- κλ interval coverage away from the SM, and the high shift of the κλ-marginalised μ posterior at large μ ([z0-map](findings/2026-11-30-z0-map.md)).
- Does the μ ≤ 15 range or the longer/larger-batch training deliver the embedding gain? Planned test: μ ≤ 30 at 120 epochs, batch 2048 ([mu15-long](findings/2026-11-30-stage1-mu15-long.md)).
- Calibration (ACAUC, esp. κλ 0.04-0.05 vs 0.017 at mu30; cached vs fresh sets) regressed with the longer Stage 1; run-to-run variation in Stage 3 vs embedding effect is unchecked ([mu15-long](findings/2026-11-30-stage1-mu15-long.md), [production](findings/2026-11-29-production-z0-robustness.md)). A candidate cause: Stage 3 trains on MC-bootstrapped sets, test sets are not. Update: on `p3_thin_s23` the head is calibrated on its training pool, and the cached-test undercoverage is MC-pool generalisation ([thin-full-pipeline](findings/2026-11-30-thin-full-pipeline.md)).
- Resolved: the per-event MC bootstrap does not cost PAIRS Z0. Without it Z0 falls (1.45 → 1.38), Stage 3 overfits its MC pool more and held-out coverage worsens (cov68 0.575 → 0.527). Open: whether an inflated-variance bootstrap fixes held-out coverage ([thin-full-pipeline](findings/2026-11-30-thin-full-pipeline.md)).
- How to close the head's ≈ 0.2 simple-ratio gap and the 0.1-0.18 fit/marginalisation cost (architecture, longer training, more on-the-fly sets) ([ladder](findings/2026-11-30-lr-ladder.md)).
- κλ case: ~3-dimensional sufficient statistic, probes against Σ f_j/b, κλ coverage (TODO.md).
- Does the binned Z0 collapse at DYbb −1σ depend on using only 32 nuisance draws? ([production](findings/2026-11-29-production-z0-robustness.md)).
- Is the high-score tail MC-limited for Stage 1 as well? ([s-yield-vs-binned](findings/2026-11-29-s-yield-vs-binned.md)).

## Adding a finding
1. Create `findings/YYYY-MM-DD-slug.md` with the header `# <date>: <title>`, then `Status: current.` and `Runs: ...; Code: ...`.
2. Write Question / Settings / Results / Conclusions. Negative results get a file too.
3. End with `Summary impact:`, one line saying which rows of this summary change.
4. Update this summary: Last updated through, Current beliefs, Best numbers, Status table, Open questions. Every number here links to the finding it comes from.
5. If the new finding contradicts an older one, change that file's `Status:` line and add a dated `> Update (YYYY-MM-DD):` note under its header. Never rewrite an old body.
6. Commit the finding and the summary edit together.
