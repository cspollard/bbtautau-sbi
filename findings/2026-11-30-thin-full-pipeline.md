# 2026-11-30: Full pipeline (Stages 2–3) on the thin-mode Stage 1 embedding

Status: current.  
Run: `p3_thin_s23`. Stage 1 is the final-epoch (105) checkpoint of `p3_thin_sm_mu15_r2` ([stage1-thin](2026-11-30-stage1-thin.md)).  
References: `reference_ratio_p3_smeared_nominal` (S_yield, binned baselines, probes).  
Code: `main` at `914e0f8`; `run_pipeline.py --stage from_stage2`, `run_z0_comparison.py`, `run_probe_sufficiency.py`, `run_binned_classifier.py`, `run_z0_map.py`; `run_coverage_pools.py` (added with this finding).

**Question.** Does the thin-mode embedding, the best smeared embedding by the probes, give a calibrated, competitive PAIRS posterior once Stages 2–3 are trained on the unthinned model?

## Setup
| setting | value |
|---|---|
| command | `run_pipeline.py --stage from_stage2 --nuisances norm --k-factor 3.0 --embed-dim 256 --detector-smearing --no-stage1-iw --stage1-mu-max 15 --stage1-n2-frac 0.95 --stage2-mc-bootstrap --stage3-lr 1.2e-3 --stage3-epochs 250 --stage3-patience 250 --device mps` |
| Stage 1 | `stage1_last.pt` from `p3_thin_sm_mu15_r2`, copied to `checkpoints/stage1_best.pt` |
| Stage 2 | 20000 train / 4000 val / 2000 test cached sets, mean N 77 646. The 20k train sets only fit the T̄ / ln N standardisation |
| Stage 3 | on the fly (default): each step draws 256 fresh sets from the `train_s3` event embeddings with the Poisson(1) MC-weight bootstrap; 80 steps per epoch × 250 epochs ≈ 5.1M sets. 3374 s (56 min), best-val checkpoint, peak RSS 6.2 GB |
| flow head | default `ModelConfig`, 78k parameters (embedder 175k): context MLP 257 → 64 → 64, 4 rational-quadratic coupling transforms with 10 bins, each with a 64-wide MLP and 1 residual block |
| checks | reference: `reference_ratio_p3_smeared_nominal`; peak RSS 6.3–8.8 GB |

Baseline: `mu15_lr3` ([stage3](2026-11-30-stage3-lr-and-tilt.md), [z0-map](2026-11-30-z0-map.md), [ladder](2026-11-30-lr-ladder.md)). **It is not like-for-like:** legacy inputs, no smearing, classifier baselines. No smeared full-pipeline run existed before this one. Compare each run against its own bars.

## Results

### Per-dataset ladder (`run_probe_sufficiency.py`, SM sets, nominal nuisances)
| statistic | `p3_thin_s23` (smeared) | `mu15_lr3` (unsmeared, legacy) |
|---|---|---|
| S_yield (reference, unbinned) | 2.76 | — |
| binned simple / q0 | 2.32 / 2.28 | 2.13 / 2.10 (classifier) |
| `lin_counts` | 2.27 | 2.11 (classifier) |
| `lin_emb` | **1.67** | 2.26 |
| PAIRS simple / prof μ / marg κλ / q0 | **1.47 / 1.47 / 1.47 / 1.43** | 2.05 / 2.05 / 2.00 / 1.94 |
| `lin_emb` − PAIRS simple | 0.20 | 0.21 |

### Stage 3 and posterior quality (2000 prior sets)
| | `p3_thin_s23` | `mu15_lr3` |
|---|---|---|
| test NLL, cached aggregates (prior 5.011) | 2.616 | 2.257 |
| test NLL, fresh sets (`run_binned_classifier.py`) | 2.369 (binned 2.556) | — |
| RMAE μ / κλ | 0.160 / 0.091 | — |
| ACAUC 2D / μ / κλ | 0.076 / 0.044 / 0.077 (fresh: 0.022 / 0.032 / 0.063) | 0.030–0.034 / ~0.018 / 0.041–0.047 |
| μ95 on null sets, PAIRS vs binned | 3.56 vs 2.09 | 2.87 vs 2.39 |

Stage 3 training:
- val NLL reached about 2.6 by epoch 20, then fell only slowly and noisily (2.45–2.60) while train NLL fell to 2.33.
- Best val is about 2.45, near epoch 195. The 2000 cached test sets give 2.62; the fresh test sets give 2.37.
- The fresh sets in `run_binned_classifier.py` are drawn at nominal nuisances (the script warns), so they measure something different from the prior-averaged cached test sets. The train–val gap is explained below under "Coverage by event pool".

### Robustness (`run_z0_comparison.py`, ±1σ rate shifts)
| point | PAIRS naive | PAIRS oracle | PAIRS FPR P(Z>2) | `binned_marg` naive / FPR |
|---|---|---|---|---|
| nominal | 1.45 | 1.45 | 2.2% | 2.20 / 2.3% |
| top +1σ | 0.95 | 1.42 | 1.1% | 1.88 / 0.9% |
| top −1σ | 1.70 | 1.45 | 3.9% | 2.66 / 3.6% |
| DYbb +1σ | 1.18 | 1.27 | 2.9% | 2.82 / 15.7% |
| DYbb −1σ | 1.54 | 1.61 | 2.2% | −0.18 / 0.0% |
| top +1σ, DYbb −1σ | 0.84 | 1.34 | 0.9% | 0.12 / 0.0% |

### Z0 map (`run_z0_map.py`)
- SM, nominal null: PAIRS 1.41, `binned_marg` 2.06, `binned_nom` 2.33, S_yield 2.78.
- SM, prior-predictive null: PAIRS **1.23**, `binned_marg` 0.74, `binned_nom` −0.13, S_yield 0.44. For `mu15_lr3`: 1.74 against 0.43.
- PAIRS false-positive rates under ±2σ shifts stay near nominal. The binned fits break at ±2σ, as before.
- μ given κλ = 1 at the SM: PAIRS 68% width 1.52, coverage 0.77, against `binned_nom` 1.11 / 0.74. For `mu15_lr3`: 1.25 / 0.82.
- κλ intervals still undercover away from the SM: at κλ = 8 PAIRS 68% coverage is 0.19.

#### q0 Z0 away from the SM (nominal nuisances, nominal null; * = median from a tail fit, rough above about 3.5)
| true point | PAIRS | `binned_marg` | `binned_nom` | PAIRS / `binned_nom` | `mu15_lr3`: PAIRS / `binned_nom` |
|---|---|---|---|---|---|
| μ=1, κλ=−3 | 4.81* | 7.84* | 11.30* | 0.43 | 0.70 |
| μ=1, κλ=−1 | 3.55* | 4.46* | 6.01* | 0.59 | 1.11 |
| μ=1, κλ=0 | 2.39 | 3.34* | 4.21* | 0.57 | 1.29 |
| μ=1, κλ=1 | 1.41 | 2.06 | 2.33 | 0.61 | 1.04 |
| μ=1, κλ=2.4 | 0.68 | 1.18 | 1.34 | 0.51 | 1.05 |
| μ=1, κλ=5 | 0.67 | 0.78 | 1.27 | 0.53 | 1.36 |
| μ=1, κλ=8 | 3.92* | 2.81* | 5.16* | 0.76 | 1.31 |
| μ=1.5, κλ=1 | 2.20 | 3.38* | 4.00* | 0.55 | 1.07 |
| μ=2, κλ=1 | 2.82* | 4.11* | 5.26* | 0.54 | 1.23 |
| μ=3, κλ=1 | 4.07* | 5.58* | 7.68* | 0.53 | 0.97 |

- PAIRS reaches about 0.5–0.6 of `binned_nom` across the map. It does relatively best at κλ = 8, where it also beats `binned_marg`.
- In `mu15_lr3` PAIRS matched or beat `binned_nom` at most points. That reflected a weak classifier binning there, not a strong PAIRS.
- Under the prior-predictive null PAIRS still wins at every point (for example κλ = −1: 3.32, against 1.10 for `binned_marg` and −0.06 for `binned_nom`).

#### κλ intervals (68% HPD width / coverage)
| true point | PAIRS | `binned_nom` | `binned_marg` |
|---|---|---|---|
| κλ=−3 | 3.0 / 0.20 | 5.0 / 0.11 | 5.0 / 0.00 |
| κλ=−1 | 3.0 / 0.16 | 5.5 / 0.06 | 5.25 / 0.00 |
| κλ=0 | 3.0 / 0.21 | 5.5 / 0.11 | 5.5 / 0.00 |
| κλ=1 | 3.0 / 0.40 | 5.0 / 0.34 | 5.5 / 0.02 |
| κλ=2.4 | 3.0 / 0.94 | 5.0 / 0.96 | 5.0 / 0.75 |
| κλ=5 | 3.5 / 0.39 | 5.0 / 1.00 | 5.5 / 1.00 |
| κλ=8 | 4.5 / 0.19 | 5.0 / 0.23 | 5.0 / 0.38 |

- PAIRS κλ intervals are 30–50% narrower, but they undercover pointwise. The binned fit's κλ information is mostly the total yield, because its 6 s/b bins are built at κλ = 1.
- Pointwise frequentist coverage need not be nominal for a Bayesian interval, so narrower intervals here are not evidence of more κλ information. A calibrated κλ test (toy-calibrated exclusion of κλ = X) has not been run.

### Coverage by event pool (`run_coverage_pools.py`, 4000 prior sets per row)
Prior-averaged coverage is in `metrics.py` (`compute_empirical_coverage_2d_hpd`, `compute_empirical_coverage_1d`); ACAUC is the area between the coverage curve and the diagonal. The same θ and ψ stream is used in every row.

| sets drawn from | NLL | ACAUC 2D / μ / κλ | cov 68% (2D / κλ) | cov 95% (2D) |
|---|---|---|---|---|
| `train_s3` + bootstrap (= Stage 3 training) | 2.364 | **0.003 / 0.004 / 0.003** | 0.674 / 0.672 | 0.952 |
| `train_s3`, no bootstrap | 2.303 | 0.018 / 0.008 / 0.009 | 0.706 / 0.694 | 0.964 |
| `test`, no bootstrap (= cached test) | 2.586 | 0.068 / 0.046 / 0.077 | 0.575 / 0.565 | 0.924 |
| `test` + bootstrap | 2.709 | 0.094 / 0.044 / 0.082 | 0.530 / 0.545 | 0.893 |

- **The flow head is calibrated on its own training distribution.** ACAUC is 0.003, within the binomial error of about ±0.007.
- **On the same pool without bootstrap it slightly overcovers.** The posterior carries MC-stat width these sets do not have, as intended.
- **On the held-out pool it undercovers and the NLL is 0.28 worse.**
  - The bootstrap models only the training pool's MC noise, about σ_train². The difference between two finite pools is about σ_train² + σ_test², and the test pool is the smaller one.
  - Rare heavy events that the bootstrap cannot create may add to it.
  - So the undercoverage on held-out MC (and the train–val gap) is MC-template generalisation, not a flow-fitting failure. Real data has no MC noise of its own, so it should sit nearer the no-bootstrap row. That is not tested.
- The binned fit's templates also come from `train_s3` and only account for its MC noise, so it should be affected similarly. Not checked with this script.

### MC-stat treatment across methods
| | templates / training pool | MC-stat treatment | evaluated on |
|---|---|---|---|
| PAIRS | `train_s3` | exact per-event Poisson(1) bootstrap of the weights during Stage 3 training; moves both N and T̄ | `test` pool, no bootstrap |
| `binned_nom`, `binned_marg` | `train_s3` | per-bin Gamma-Poisson likelihood moment-matched to Σw² (`benchmarks.py`, `log_likelihood_grid`); on in every script | same `test` sets |
| S_yield, probes, `lin_*` | — | none (no likelihood) | same `test` sets |
| reference score, Stage 1 embedder | `train_s1` / `val` | not propagated; they define the statistic only | — |

- Every Z0 is calibrated with μ=0 toys from the same test pool, so the MC-stat treatment cannot bias Z0. It can only cost power.
- **Possible handicap for PAIRS (raised in discussion, untested).**
  - PAIRS's per-event bootstrap is largest relative to the data noise where MC is thinnest: the signal-like tail (20k HH events, few high-s/b background events). The head may learn to discount exactly the most informative events.
  - The binned fit's MC-stat term is negligible over 6 coarse bins, and S_yield and `lin_*` have none.
  - Toys from a fixed pool never reward that caution.
  - Retraining Stage 3 without the bootstrap would measure the cost in Z0.

## Interpretation
- **PAIRS tracks the embedding.** The loss from `lin_emb` to PAIRS `simple` is 0.20, the same as in `mu15_lr3` (0.21). Stage 3 behaves as it did before; the downstream deficit is inherited from Stage 1.
- **The embedding is the bottleneck on smeared p3 inputs.** PAIRS q0 is 1.43, against 2.28 for the binned fit on the smeared reference. `lin_emb` (1.67) is already 0.6 below `lin_counts` (2.27).
- **Calibration and robustness carry over.**
  - False-positive rates stay at 0.9–3.9% under ±1σ shifts. `binned_marg` reaches 15.7% at DYbb +1σ.
  - Under the prior-predictive null PAIRS beats both binned fits (1.23 against 0.74).
  - Thin mode biases Stage 1 only, and Stage 3 shows no sign of that bias leaking through.
- **Coverage on held-out MC is worse than in `mu15_lr3`, but the flow fit itself is fine.**
  - ACAUC on the cached test sets is about 2× higher, and the train–val gap is wider (0.12–0.15 against about 0.05).
  - On its own training distribution the head is calibrated (ACAUC 0.003). The loss is in generalising from the `train_s3` templates to another MC pool (see "Coverage by event pool").
  - An earlier draft blamed too few cached sets. That was wrong: Stage 3 trains on fresh on-the-fly sets.
- **Did thin mode help downstream?** This run cannot say. There is no smeared full-pipeline baseline from a non-thin Stage 1. The probe ordering (thin > 50/50 > split) plus the constant 0.2 head loss predicts PAIRS of about 1.1 for 50/50, but that run was not done.

## Stage 3 without the MC-weight bootstrap (`p3_thin_s23_noboot`, 2026-12-01)
Same Stage 1 embedding and Stage 3 settings as above, plus `--no-stage2-mc-bootstrap`. Code unchanged (`9938b26`).

| | bootstrap (`p3_thin_s23`) | no bootstrap |
|---|---|---|
| final train / val NLL | 2.33 / 2.49 | 2.24 / 2.60 |
| test NLL (cached sets) | 2.616 | 2.785 |
| ACAUC 2D / μ / κλ (cached sets) | 0.076 / 0.044 / 0.077 | 0.107 / 0.073 / 0.101 |
| PAIRS simple / prof / marg / q0 | 1.47 / 1.47 / 1.47 / 1.43 | 1.39 / 1.39 / 1.31 / 1.36 |
| PAIRS Z0 nominal, `z0_comparison` | 1.45 [0.16, 2.57] | 1.38 [0.31, 2.41] |
| PAIRS Z0 under ±1σ shifts, naive calibration | 0.84–1.70 | 1.16–1.42 |
| false-positive P(Z>2) under ±1σ shifts | 0.9–3.9% | 0.8–3.6% |
| `test` pool: cov68 2D / ACAUC 2D | 0.575 / 0.068 | 0.527 / 0.100 |
| `train_s3` pool: cov68 2D / ACAUC 2D | 0.706 / 0.018 | 0.669 / 0.011 |
| `train_s3`+boot pool: cov68 2D / ACAUC 2D | 0.674 / 0.003 | 0.631 / 0.030 |

- **The bootstrap does not cost PAIRS power; removing it costs about 0.07–0.16 in Z0.** The hypothesis that the per-event bootstrap handicaps PAIRS in the thin-MC signal tail is not supported. The differences are within the per-set bands, but every ladder entry moves the same way.
- **Without the bootstrap Stage 3 overfits the `train_s3` templates more.** The train–val gap grows from 0.15 to 0.36, and held-out NLL and coverage both get worse. The bootstrap acts as a regulariser against memorising the finite training pool.
- Without the bootstrap the head is calibrated on its own pool without bootstrap (ACAUC 0.011), as expected, and overconfident on the bootstrapped one.
- Nuisance robustness is similar; the no-bootstrap Z0 spread across shifts is a little narrower. One seed per setting.
- **Conclusion:** keep the bootstrap. The held-out undercoverage needs a model of pool-to-pool MC variation, not less MC-stat modelling. A candidate is a bootstrap with variance 2 (approximating σ_train² + σ_test²), or resampling the event pool per epoch.

## Next steps (not run)
- A smeared full-pipeline baseline from a non-thin Stage 1 (for example `p3_refis50_sm_mu15`) to measure the downstream gain directly.
- Improve the embedding: unsmeared thin run (like-for-like with `p3_aug_mu15`), μ₀ scan, longer Stage 1 or legacy inputs with thin mode.
- Done: Stage 3 without the bootstrap (section above). Possible follow-up: an inflated-variance bootstrap aimed at held-out coverage.
- Run the event-pool coverage check for the binned fit.
- A toy-calibrated κλ exclusion test for PAIRS against the binned fit.

Summary impact:
- Current beliefs: add that PAIRS on the thin embedding reaches 1.45 (smeared), 0.2 below its `lin_emb`, so the head loss is unchanged and the smeared-input embedding is the bottleneck; calibration and nuisance robustness carry over.
- Current beliefs: add that PAIRS is calibrated on its training distribution, and that the held-out undercoverage is MC-template generalisation across pools.
- Open questions: the calibration item is narrowed to MC-pool generalisation. Add the cost of the bootstrap in Z0.
- Best numbers: no change. This run is smeared and not comparable with the unsmeared best numbers.
- Status table: add this file.
