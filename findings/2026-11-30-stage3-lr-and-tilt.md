# 2026-11-30: Stage 3 head: 3× learning rate, then a low-μ-tilted training prior

Status: current. The capacity conclusion is refined by [the ladder](2026-11-30-lr-ladder.md): most of the remaining loss is the head's SM-vs-null density ratio.  
Runs: `mu15_long` (Stage 1), `mu15_lr3`, `mu15_tilt`; Code: `run_pipeline.py --stage from_stage2`, `run_z0_comparison.py`, `run_binned_classifier.py`.

**Question.** With the `mu15_long` embedding, a linear read-out of N·T̄ reaches Z0 2.26 but PAIRS only 1.75. Is the Stage 3 head under-trained, or does the uniform-prior NLL put too little capacity at low μ, where q0 is decided?

**Runs.** All reuse the `mu15_long` Stage 1 checkpoint and rerun `--stage from_stage2`:
- `mu15_lr3`: `--stage3-lr 1.2e-3`, against 4e-4.
- `mu15_tilt`: `--stage3-lr 1.2e-3 --stage3-mu-tilt-frac 0.5 --stage3-mu-tilt-scale 1.5`. Stage 3 trains under π_train(μ) = ½ U(0,10) + ½ Exp(1.5) truncated to [0, 10], with κλ uniform. About 47% of sets then have μ < 2, against 20%.
  - The model stores the tilt and multiplies by π_target/π_train wherever the posterior is read. That covers the q0 and limit grids, samples (resampled with these weights, which are at most 2) and the eval NLL, normalised by the mean weight.
  - Validation and cached sets are weighted by π_train/π_target, so early stopping sees the training objective.
  - Code: `TiltedMuPrior` and `mu_tilt_log_weight` in `physics.py`, plus `PairsModel.set_mu_tilt`, `log_prob_theta` and `sample_from_aggregates`. Tests are in `test_pairs.py`.

**Results** (calibrated Z0 at the SM point, naive calibration; binned_marg is 2.01 at nominal and binned_nom 2.09):

| | mu15_long | mu15_lr3 | mu15_tilt |
|---|---|---|---|
| Test NLL (cached test sets, prior 5.011) | 2.323 | 2.257 | **2.253** |
| ACAUC 2D / μ / κλ | 0.034 / 0.018 / 0.047 | 0.030 / 0.019 / 0.044 | 0.031 / 0.017 / 0.041 |
| PAIRS Z0, nominal | 1.75 | **1.93** | 1.89 |
| top +1σ | 1.21 | 1.60 | **1.72** |
| top −1σ | 2.00 | 2.08 | 2.04 |
| DYbb +1σ | 1.55 | **1.80** | 1.71 |
| DYbb −1σ | 1.81 | 1.91 | 1.89 |
| top +1σ, DYbb −1σ | 1.26 | 1.65 | **1.76** |
| Highest false-positive rate P(Z>2) at a shifted point | 3.1% | 2.9% | 2.6% |
| `run_binned_classifier.py` Z0cal(SM) / μ95 on null sets | 1.77 / 2.87 | not run | 1.91 / 2.70 (binned: 2.01 / 2.39) |

**Conclusions.**
- **The 3× learning rate is a real gain:** +0.18 at nominal and +0.1 to +0.4 under nuisance shifts. The head was under-trained at 4e-4 over 80 epochs.
- **The tilted prior changes little.** Nominal is the same within noise (1.89 against 1.93). The worst nuisance point improves (1.60 to 1.71, and 1.65 to 1.76 for the combined shift), so the spread over nuisance points narrows. The correction is consistent: test NLL and calibration match the untilted run.
- **Capacity at low μ is not the main bottleneck.** PAIRS now sits at 1.9, about 0.1 below `binned_marg` and about 0.25 below what an exact posterior on this embedding should reach (≈ 2.15, from `lin_emb` minus the binned chain's ≈ 0.1 composite and nuisance cost). Under nuisance shifts PAIRS matches or beats `binned_marg` at 3 of 5 points (top +1σ, DYbb −1σ, top +1σ & DYbb −1σ). It is below at top −1σ (2.08 against 2.12) and at DYbb +1σ (1.80 against 2.67), where `binned_marg`'s Z0 is inflated by its 10.8% false-positive rate.

Results are in `inference/outputs/{mu15_lr3,mu15_tilt}/` (local only).
