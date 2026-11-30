# Findings

This file collects what we have learned from runs, with the settings behind each number. Add new results at the top. `outputs/` is git-ignored, so the run directories named here exist only on the machine that produced them.

## 2026-11-30: Likelihood-ratio ladder: where PAIRS loses Z0 against the embedding's reach

**Question.** PAIRS q0 reaches Z0 ≈ 1.9, while a linear read-out of N·T̄ (`lin_emb`) reaches 2.26 on the same embedding. Is the gap in the flow's density ratio itself, or in fitting μ and marginalising over κλ?

**Method.** `run_probe_sufficiency.py` now evaluates the PAIRS posterior and the binned likelihood on the same 41×31 (μ, κλ) grid and builds four statistics from each. Every statistic is calibrated against the same μ = 0 sets (4000) and evaluated on the same SM sets (2000), all at nominal nuisances:
- `simple`: log p(μ=1, κλ=1) − log p(μ=0). This is the simple-vs-simple ratio and is directly comparable to `lin_emb`.
- `prof_mu`: κλ fixed at 1, maximised over μ.
- `marg_kl`: κλ marginalised, μ fixed at 1.
- `q0`: κλ marginalised and μ maximised. This is the analysis statistic.

The binned rows use the 17-bin classifier histogram with the MC-stat term at nominal nuisances. The median-Z statistical error is about 0.03, and differences between rungs are smaller because the sets are shared.

**Results** (median calibrated Z0 at the SM):

| | simple | prof_mu | marg_kl | q0 | ceiling |
|---|---|---|---|---|---|
| PAIRS, `mu15_lr3` | 2.05 | 2.05 | 2.00 | 1.94 | `lin_emb` 2.26 |
| PAIRS, `mu15_tilt` | 2.07 | 1.98 | 1.98 | 1.89 | `lin_emb` 2.26 |
| Binned | 2.13 | 2.13 | 2.11 | 2.10 | `lin_counts` 2.11 |

**Conclusions.**
- **Most of the gap is in the head's density ratio, before any fitting.** PAIRS `simple` is about 0.2 below `lin_emb`. The flow's log p(SM)/p(μ=0) is a weaker test than a linear function of the same N·T̄, so the head does not extract all the information that T̄ carries. Better Stage 3 training (architecture, longer training, more on-the-fly sets) is the lever, not Stage 1.
- **Fitting μ and marginalising over κλ costs PAIRS about 0.1–0.18, against 0.03 for the binned fit.** The binned likelihood is exact, so its composite cost is close to the true one. The extra cost for PAIRS suggests that the learned posterior's shape in μ and κλ is noisier than the true likelihood away from the SM point.
- **The binned chain sits at its ceiling.** `binned_simple` (2.13) matches `lin_counts` (2.11), so the binned likelihood uses its histogram fully.
- **The tilted prior does not help.** It matches lr3 on `simple`, but loses slightly more along the ladder.
- **Caveat:** these Z0 values hold at the SM point with nominal nuisances only. See the TODO on Z0 maps over (μ, κλ) and a prior-predictive null.

Results are in `inference/outputs/{mu15_lr3,mu15_tilt}/probe_sufficiency/` (local only).

## 2026-11-30: Stage 3 head: 3× learning rate, then a low-μ-tilted training prior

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
- **Capacity at low μ is not the main bottleneck.** PAIRS now sits at 1.9, about 0.1 below `binned_marg` and about 0.25 below what an exact posterior on this embedding should reach (≈ 2.15, from `lin_emb` minus the binned chain's ≈ 0.1 composite and nuisance cost). Under nuisance shifts PAIRS matches or beats `binned_marg` at 4 of 5 points.

Results are in `inference/outputs/{mu15_lr3,mu15_tilt}/` (local only).

## 2026-11-30: Stage 1 at μ ≤ 15, trained longer with a larger batch

**Question.** Is the embedding's power gap a Stage 1 training problem, meaning too few steps or too noisy a gradient, rather than a μ-range or architecture problem?

**Settings.** Same as the mu30 run except:
- `--stage1-mu-max 15`;
- `--stage1-epochs 120 --stage1-batch-size 2048 --stage1-patience 120`, against 60 epochs at batch size 512.

Full `--stage all` rerun into `inference/outputs/mu15_long`. Stage 1 took about 45 minutes (21 s per epoch). The peak RSS was 7.6 GB.

Two settings changed at once, the μ range and the training length and batch size, so this run does not separate their effects.

**Stage 1 loss.** Val NLL ends at 5.4130 against a prior of 5.4161, a gain of only 0.003. It was above the prior until about epoch 80 and was still drifting down when the cosine schedule ended (`figs/stage1_loss.png`). Val NLL is a poor guide to embedding quality here: the gain is tiny, yet the downstream power improves a lot.

**Pipeline metrics, on cached test sets with nuisances drawn from the prior:**

| | mu15_long | mu30 | prod_s23 (μ ≤ 150) |
|---|---|---|---|
| Test NLL (prior 5.011) | **2.323** | 2.567 | 2.608 |
| RMAE μ / κλ | **0.151 / 0.072** | 0.175 / 0.089 | 0.168 / 0.079 |
| ACAUC 2D / μ / κλ | 0.034 / 0.018 / 0.047 | **0.009 / 0.010 / 0.017** | 0.050 / 0.018 / 0.047 |
| LLR check AUC: oracle / linear / MLP | 0.966 / 0.962 / 0.970 | 0.966 / 0.950 / 0.964 | 0.966 / 0.968 / 0.972 |

**Calibrated Z0 at the SM point, nominal nuisances.** The classifier, binned and S rows are identical across runs because `run_z0_comparison.py` retrains the classifier the same way each time.

| | mu15_long | mu30 | prod_s23 |
|---|---|---|---|
| `lin_emb`, best linear read-out of N·T̄ | **2.26** | 1.56 | 1.54 |
| `probe_yield_local`, N·T̄ → S_yield | 2.22 | 1.62 | 1.53 |
| `lin_counts`, best linear read-out of the binned counts | 2.11 | 2.11 | 2.11 |
| binned_nom | 2.09 | 2.09 | 2.09 |
| binned_marg | 2.01 | 2.01 | 2.01 |
| **PAIRS** | **1.75** | 1.11 | 1.08 |
| S_yield | 1.56 | 1.56 | 1.56 |
| S_raw | 0.92 | 0.92 | 0.92 |

**PAIRS Z0 at each nuisance point, naive calibration:**

| Point | mu15_long | mu30 | prod_s23 | binned_marg |
|---|---|---|---|---|
| nominal | 1.75 | 1.11 | 1.08 | 2.01 |
| top +1σ | 1.21 | 0.92 | 0.43 | 1.57 |
| top −1σ | 2.00 | 1.08 | 1.39 | 2.12 |
| DYbb +1σ | 1.55 | 1.23 | 1.26 | 2.67 |
| DYbb −1σ | 1.81 | 1.05 | 1.01 | −0.56 |
| top +1σ, DYbb −1σ | 1.26 | 0.92 | 0.33 | 0.04 |

PAIRS false-positive rates P(Z>2) under naive calibration stay at or below 3.1% at every shifted point. binned_marg, by contrast, reaches 10.8% at DYbb +1σ and loses its power at DYbb −1σ.

**`run_binned_classifier.py` (2000 fresh prior sets at nominal nuisances) and `run_benchmarks.py`:**

| | mu15_long | prod_s23 | binned classifier |
|---|---|---|---|
| NLL (fresh sets) | **2.087** | 2.434 | 2.585 |
| RMAE μ / κλ | **0.147 / 0.069** | 0.164 / 0.076 | 0.170 / 0.095 |
| ACAUC 2D / μ / κλ | 0.035 / 0.019 / 0.045 | 0.010 / 0.016 / 0.043 | 0.053 / 0.009 / 0.009 |
| Z0cal(SM) | 1.77 | 1.16 | 2.01 |
| Median μ95, SM sets | 5.47 | 6.50 | 5.26 |
| Median μ95, null sets | 2.87 | 4.56 | 2.39 |
| Benchmark NLL (pairs / binned_2d / rate_only) | 2.19 / 3.08 / 3.84 | 2.51 / 3.08 / 3.84 | |

The PAIRS μ95 upper limit on null sets improves from 4.56 to 2.87, against 2.39 for the binned classifier.

**Conclusions.**
- **The embedding gap was a Stage 1 training problem.** The linear read-out of N·T̄ now reaches 2.26, above both the best linear read-out of the 17 bin counts (2.11) and the binned fit (2.09). The embedding now carries at least the binned fit's discovery information.
- **PAIRS rises from 1.1 to 1.75**, which is 84% of the binned fit at nominal. Under nuisance shifts with naive calibration, PAIRS is more robust than binned_marg.
- **The flow head still loses about 0.5** (2.26 to 1.75). This gap is about the same size as before and is now the main loss.
- **Calibration regressed** from mu30, back to roughly prod_s23 levels, while the test NLL improved by 0.24. The Stage 3 settings were unchanged, so this may be run-to-run variation in Stage 3 rather than an effect of the embedding. It needs a check.
- Possible next steps:
  - separate the μ range from the training length with μ ≤ 30 at 120 epochs and batch size 2048;
  - check Stage 3 calibration across seeds;
  - work on the flow head's 0.5 loss.

Results are in `inference/outputs/mu15_long/{metrics.json, probe_sufficiency/, z0_comparison/, figs/}` (local only).

## 2026-11-29: why S_yield = Σ ln(1+(s/b)·p_s/p_b) loses to the binned fit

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

## 2026-11-29: does N·T̄ contain the binned fit's information? (linear probes)

**Question.** Is the PAIRS power gap (Z0 ≈ 1.1 against ≈ 2.1 for the binned fit) caused by the embedding or by the Stage 3 flow head?

**Method.** `inference/run_probe_sufficiency.py`:
- Ridge probes are fitted on [N·T̄, N, 1] using `train_s3` sets.
- They are evaluated on the test split with an empirical null, at nominal nuisances, using 4000 null sets and 2000 SM sets.
- The binned fit's per-event score is ln(1+(s/b)·p_s/p_b). It is summed over the set as S_yield, or histogrammed into its 17 bin counts.
- `lin_emb` and `lin_counts` are the best linear discriminants, from a ridge regression of the label μ ∈ {0,1} on discovery-regime sets, built from N·T̄ and from the binned counts respectively.

**Held-out Pearson r with S_yield:**

| Probe | mu30 | prod_s23 |
|---|---|---|
| Fitted on θ ~ prior | 0.993 | 0.994 |
| Same probe, on discovery-regime sets | 0.64 | 0.66 |
| Fitted on discovery-regime sets (μ = 0 or SM) | 0.74 | 0.72 |

The r ≈ 0.99 over the prior is inflated by the spread of μ and N across the prior.

**Calibrated Z0, SM point, nominal nuisances:**

| | mu30 | prod_s23 |
|---|---|---|
| `lin_counts`, best linear read-out of the binned counts | 2.11 | 2.11 |
| binned fit (from `run_z0_comparison.py`) | 2.09 | 2.09 |
| S_yield | 1.60 | 1.60 |
| `probe_yield_local`, N·T̄ → S_yield | 1.62 | 1.53 |
| `lin_emb`, best linear read-out of N·T̄ | 1.56 | 1.54 |
| PAIRS posterior (from `run_z0_comparison.py`) | 1.11 | 1.08 |
| S_raw | 0.93 | 0.93 |

**Conclusions.** Information is lost in two places, about equally:
- **The flow head loses ≈ 0.45 in Z0.** A linear read-out of N·T̄ reaches 1.55, but the posterior on μ reaches only 1.1.
- **The embedding loses ≈ 0.55 against the binned counts** (1.55 against 2.11). It roughly matches S_yield but not the full histogram.
- **S_yield is not the best linear summary of the counts** (1.60 against 2.11), so ln(1+(s/b)r) is not the most powerful per-event weight at μ = 1.
- The Stage 1 μ range does not change any of this.

Results are in `inference/outputs/{mu30,prod_s23}/probe_sufficiency/probe_sufficiency.json` (local only).

## 2026-11-29: Stage 1 μ range 0–30 instead of 0–150

**Question.** Does the wide Stage 1 μ range (`--stage1-mu-max 150`) explain why PAIRS discovery power matches S_raw rather than the binned fit?

**Settings.** Same as the production command, except `--stage1-mu-max 30`. Full `--stage all` rerun into `inference/outputs/mu30`, after the speed-ups in 632d88b and 7a99e04. Stage 1 took about 6 minutes and the peak RSS was 6.9 GB.

**Pipeline metrics, on cached test sets with nuisances drawn from the prior:**

| | mu30 | prod_s23 (μ ≤ 150) |
|---|---|---|
| Test NLL (prior 5.011) | 2.567 | 2.608 |
| RMAE μ / κλ | 0.175 / 0.089 | 0.168 / 0.079 |
| ACAUC 2D / μ / κλ | **0.009 / 0.010 / 0.017** | 0.050 / 0.018 / 0.047 |
| LLR check AUC: oracle / linear / MLP | 0.966 / 0.950 / 0.964 | 0.966 / 0.968 / 0.972 |

**Calibrated Z0 at the SM point, nominal nuisances:**

| | mu30 | prod_s23 |
|---|---|---|
| probe | 1.04 | 0.94 |
| S_raw | 0.92 | 0.92 |
| S_yield | 1.56 | 1.56 |
| binned_nom | 2.09 | 2.09 |
| binned_marg | 2.01 | 2.01 |
| PAIRS | 1.11 | 1.08 |

PAIRS false-positive rates P(Z>2) at the shifted points stay at or below 3.0% (prod_s23: at most 5.3%). The oracle-calibrated PAIRS Z0 stays between 0.95 and 1.22 at every point.

**Conclusions.**
- The hypothesis is not supported. Narrowing the Stage 1 μ range does not move PAIRS discovery power, which stays at about the S_raw level, near half the binned fit's Z0.
- Calibration improves a lot, especially for κλ (ACAUC 0.047 to 0.017). So μ ≤ 30 is the better Stage 1 setting regardless.
- Caveat on the probe: it is a ridge fit of S_raw on [N·T̄, N, 1], so "probe ≈ S_raw" shows only that T̄ linearly contains S_raw. It does not show whether T̄ also contains the yield-weighted direction Σ (s/b) p_s/p_b that S_yield and the binned fit use. That is the next diagnostic.

Results are in `inference/outputs/mu30/{metrics.json, z0_comparison/z0_vs_nuisance.png, figs/llr_oracle_vs_embedding.png}` (local only).

## 2026-11-29: full production run, calibrated Z0 and nuisance robustness

**Settings.** Stage 1 is the production checkpoint (settings in the next section). Stage 2, Stage 3 and eval were retrained in a copy, `inference/outputs/prod_s23`, using `run_pipeline.py --stage from_stage2` with the production flags:
- Stage 3 drew fresh aggregates on the fly during training, as `--stage all` does;
- the run stopped at the maximum of 80 epochs, taking 45 min;
- `prod_s23` is not bit-identical to any earlier Stage 3.

The commands, logs and figures are under `outputs/prod_s23/`. The `*.log` files are next to it, and plots are in `figs/`, `binned_classifier/figs/` and `z0_comparison/`.

**Posterior quality.** All methods were evaluated on 2000 prior-sampled test sets; the prior NLL is 5.011.

| Method | NLL | RMAE μ / κλ | ACAUC 2D / μ / κλ |
|---|---|---|---|
| PAIRS, cached `agg_test` (nuisances drawn from the prior) | 2.608 | 0.168 / 0.079 | 0.050 / 0.018 / 0.047 |
| PAIRS, fresh sets at the nominal nuisances | 2.434 | 0.164 / 0.076 | 0.010 / 0.016 / 0.043 |
| Binned classifier (17 bins, nominal) | 2.585 | 0.170 / 0.095 | 0.053 / 0.009 / 0.009 |
| Binned 2D (m_bbττ, m_bb), from `run_benchmarks.py` | 3.082 | 0.196 / 0.098 | 0.048 |

The PAIRS row from `run_benchmarks.py` is NLL 2.514, ACAUC 2D 0.011.

PAIRS has the best NLL and κλ point estimates. Its κλ marginal coverage (ACAUC about 0.045) is clearly worse than the binned fit's (0.009). Its 2D coverage is worse on the cached test sets than on fresh nominal sets. Neither problem is understood yet. One candidate: Stage 3 trains on MC-bootstrapped sets, while the test sets are not bootstrapped.

**Embedding check** (`check_llr_embedding.py`). AUC is 0.966 for the raw classifier, 0.968 for a linear probe and 0.972 for an MLP probe. Pearson r is 0.936 for the linear probe and 0.963 for the MLP probe. These are the same as in the next section, since the Stage 1 checkpoint is the same.

**Calibrated discovery significance** (`run_z0_comparison.py`). The SM sets have μ=1, κλ=1. Each point uses 1000 SM sets and 2000–4000 null sets, and the full study took 24 min. The table gives the median Z0, with 16th–84th percentiles in the JSON. "Oracle" calibrates on null sets at the same nuisance point.

| Statistic | Z0, nominal | Z0, oracle calibration at shifted points | FPR at Z>2, naive calibration, shifted points |
|---|---|---|---|
| Linear probe of T̄ | 0.94 | 0.76–1.05 | 0% or 100% |
| S_raw = Σ ln(1+p_s/p_b) | 0.92 | 0.74–1.05 | 0% or 100% |
| S_yield (includes s_tot/b_tot) | 1.56 | 1.40–1.80 | 0–97% |
| Binned fit, nominal templates | 2.09 | −0.07–1.00 | 0% or 100% |
| Binned fit, nuisances marginalised (32 draws) | 2.01 | 0.21–2.18 | 0–10.8% |
| PAIRS Stage 3 posterior | 1.08 | 0.90–1.16 | 0.5–5.3% |

The shifted points are top ±1σ, DYbb ±1σ, and top +1σ with DYbb −1σ, with σ = 0.5 on the log normalisation. The nominal FPR is 2.3%.

- **Robustness.** Only PAIRS and the marginalised binned fit hold up when the true nuisances move. Every statistic that ignores nuisances is fully fooled: its false-positive rate is 100% for upward background shifts. PAIRS keeps a near-nominal false-positive rate (at most 5.3%) and a stable Z0 of about 1 at every point. The marginalised binned fit does slightly worse on DYbb +1σ (10.8%), and its power collapses at DYbb −1σ (oracle Z0 0.21). That collapse may be an artefact of using only 32 nuisance draws.
- **Power: PAIRS gives about half the binned fit's Z0** at the nominal point (1.08 against 2.0), and μ95(SM) is 6.5 against 5.3. PAIRS's power matches the linear probe and S_raw (about 0.93), not the better-weighted S_yield (1.56) or the binned fit.
  - This fits the probe result in the next section: the embedding learned ln(1+p_s/p_b) with the classifier's class-balanced weighting. That function is the right one when s/b is large. Stage 1 sees large s/b, because it samples μ up to 150.
  - At μ≈1 the optimal per-event function is ln(1 + μ·(s/b)·r), whose curvature is different. A mean-pooled embedding cannot re-weight events after the fact.
  - **Hypothesis (untested):** Stage 1's widened μ range makes the learned statistic suboptimal near μ=1. A Stage 1 μ range closer to the target prior, or ℓ large enough to span ln(1+c·r) for several c, should close the gap.
**Plots** (local only, because `outputs/` is git-ignored):
- [Z0 against nuisance point](inference/outputs/prod_s23/z0_comparison/z0_vs_nuisance.png)
- [PAIRS vs binned classifier](inference/outputs/prod_s23/binned_classifier/figs/pairs_vs_binned.png)
- [benchmark comparison](inference/outputs/prod_s23/figs/benchmark_comparison.png)
- [ACAUC calibration](inference/outputs/prod_s23/figs/calibration_acauc.png)
- [SM posterior](inference/outputs/prod_s23/figs/posterior_sm.png)
- [posterior contours](inference/outputs/prod_s23/figs/posterior_contours_grid.png)
- [predicted vs true](inference/outputs/prod_s23/figs/predicted_vs_true.png)
- [Stage 1 loss](inference/outputs/prod_s23/figs/stage1_loss.png)
- [Stage 3 loss](inference/outputs/prod_s23/figs/stage3_loss.png)
- [LLR oracle vs embedding](inference/outputs/prod_s23/figs/llr_oracle_vs_embedding.png)
- [yields vs κλ](inference/outputs/prod_s23/figs/yields_vs_kl.png)

- **PAIRS q0 at μ=0** does not look like the boundary leak suspected for the default run: the null false-positive rate is nominal (2.2% at Z>2).

## 2026-11-29: the Stage 1 embedding matches the classifier statistic

**Settings.** The production command in [`inference/README.md`](inference/README.md) was used, with output in `inference/outputs/norm_k3_l256_mu150_clf_is_n2_95`:

| Setting | Value |
|---|---|
| Nuisances | `--nuisances norm` |
| K-factor | `--k-factor 3` |
| Embedding size ℓ | 256 |
| Stage 1 μ range | `--no-stage1-iw --stage1-mu-max 150` |
| Stage 1 importance sampling | `--stage1-clf-is` |
| Fraction of N=2 sets | `--stage1-n2-frac 0.95` |

Stage 1 validation NLL was 7.660, against 7.719 for the prior.

**Result.** We fitted a linear probe of the per-set mean embedding T̄ (with N) and compared it with the classifier estimate S = Σᵢ ln(1 + p_s/p_b)(xᵢ) on 4000 held-out sets:

| Target S | Probe on N·T̄ | Probe on T̄ + N | Probe on T̄ only | Residual after removing the N trend |
|---|---|---|---|---|
| Σ ln(1 + e^logit) (raw) | **0.9997** | 0.9995 | 0.9990 | 0.866 |
| With the s_tot/b_tot yield factor | 0.993 | 0.993 | 0.993 | 0.907 |

- **How to read it.** Most of the correlation comes from both quantities growing with N. Within sets of fixed N, the correlation is about 0.87–0.91.
- **Default settings fall short.** ℓ=16, M=2, n2-frac 0.5 and no classifier IS give only r ≈ 0.83–0.92.
- **Per event** (`check_llr_embedding.py`), against the raw classifier's AUC of 0.966:
  - a linear probe of t_ω reaches AUC 0.968;
  - an MLP probe reaches AUC 0.972;
  - the linear probe's Pearson correlation with the classifier logit is 0.936.

**Plot** (local only): [LLR oracle vs embedding](inference/outputs/norm_k3_l256_mu150_clf_is_n2_95/figs/llr_oracle_vs_embedding.png).

**Conclusion.** With classifier importance sampling and almost all Stage 1 sets at N=2, the embedder learns (up to an affine map) the optimal per-event signal-vs-background statistic at the nominal point. The default Stage 1 settings do not.

## 2026-11-29: PAIRS vs a binned classifier fit, default settings

**Settings.** `run_pipeline.py --stage all` with all defaults (k=1, `stat_only`, ℓ=16), output in `inference/outputs/default`. The comparison was run with `run_binned_classifier.py` on 2000 identical test sets, using a binned ln(1+s/b) fit at the nominal nuisance point. The fit used 17 bins, which is what was left of the 25 requested after merging bins to keep S+B ≥ 0.5 per bin.

| Method | Test NLL | RMAE μ / κλ | ACAUC 2D | Calibrated Z0 (SM) | μ95 (SM) |
|---|---|---|---|---|---|
| PAIRS | 4.158 | 0.211 / 0.192 | 0.0106 | −0.07 | 9.16 |
| Binned classifier | 3.445 | 0.192 / 0.162 | 0.0225 | 0.72 | 7.90 |

The prior NLL is 5.011.

- **Stage 1 barely trained.** Its validation NLL was 5.018 against 5.011 for the prior. So the default PAIRS run is a weak baseline, and the binned fit beating it is expected.
- **PAIRS Z0 ≈ 0.** The leading hypothesis is that the flow's density spills over the μ=0 boundary, giving q0 ≈ 1.5 for both null and SM sets. This has not been tested.
- **Binned Z0 tails.** The binned fit's lower Z0 tail is odd: its 16th percentile is −3.29, because many sets tie at q0 = 0.

**Plots** (local only): [PAIRS vs binned classifier](inference/outputs/default/binned_classifier/figs/pairs_vs_binned.png), [ACAUC calibration](inference/outputs/default/figs/calibration_acauc.png), [SM posterior](inference/outputs/default/figs/posterior_sm.png), [Stage 1 loss](inference/outputs/default/figs/stage1_loss.png), [Stage 3 loss](inference/outputs/default/figs/stage3_loss.png).

**Takeaway.** Use the production settings above for any PAIRS comparison. The defaults are not representative.

## Sample-level checks

- **κλ weights are non-negative.** The combined HH κλ weights are never negative for κλ ∈ [−5, 10], so clamping makes no difference.
- **Weight columns are read by name.** `data.py` picks HH weight columns by their header name (`weight_kl<x>`), and any three κλ points fix the quadratic. Positional reads were a latent bug for the κλ=5 sample.

## Earlier results (from inference/README.md)

Numbers moved out of `inference/README.md` when it was slimmed down. They come from past runs, are not regenerated by the code, and some predate later changes (see the notes on each).

**Baseline PAIRS run `outputs/norm_k3_l256_mu150_info`** (`norm` nuisances, k-factor 3.0, ℓ=256, Stage 1 with `--no-stage1-iw --stage1-mu-max 150`, Gaussian Stage 3 base). `outputs/` is git-ignored. The `_info` suffix refers to an informativeness-weighting option that has since been removed from the code, so this run cannot be reproduced exactly.

| Quantity | Value |
|---|---|
| Test NLL (physical units) | 2.4638 (uniform prior: 5.0106) |
| MAE / RMAE μ_HH | 1.6788 / 0.1679 |
| MAE / RMAE κλ | 1.1314 / 0.0754 |
| ACAUC 2D HPD / μ marginal / κλ marginal | 0.0049 / 0.0043 / 0.0138 |

Calibrated discovery significance for that run, from 1000 prior-sampled null (μ=0) toys: Z0_cal = 1.04 [0.27, 2.20] for PAIRS on prior-sampled SM (μ=1, κλ=1) sets, against 2.27 [1.08, 2.75] for a binned (≤25 bins) fit with MC-stat terms.

**Embedding sufficiency check** (`check_llr_embedding.py`, same past baseline run): probe AUC 0.941 against 0.950 for the raw-event oracle, Pearson r = 0.954. The check takes about 20 s on MPS.

**Expected limit with LO normalisation.** An earlier note reported μ_HH^95% = 9.35 at κλ = 1 with the LO HH normalisation. It was not re-verified. The ATLAS (139 fb⁻¹) and CMS (138 fb⁻¹) observed limits are 3.9 and 5.2, so treat the comparison as indicative only.

**Sample sizes at the time.** `n_gen` was top 4,000,000, DYbb 4,000,000, HH and HH-kl5 500,000, higgs 500,000, ZH 100,000 (from the untracked `rivet/*.csv.meta`). The L_eff figures in `MCPlan.md` were computed for an earlier, smaller cache (2.5M top, 500k DYbb) and have not been recomputed.

**Test-run configuration from `inference/TEST_SUMMARY.md`** (run `norm_k3_l256_mu150_info`): the MC cache held 1,262,857 top, 857,521 DYbb, 79,113 HH, 28,024 higgs and 14,157 ZH selected events. Stage 1 ran 20 epochs × 400 batches × 512 sets (about 11.8 min on MPS). Stage 2 cached 20,000 train / 4,000 val / 2,000 test sets. Stage 3 ran at most 80 epochs (batch 256, lr 4e-4, patience 15). Two uniform-base variants were also trained: the 4×10 head and an 8×16 head (128 hidden, 2 residual blocks).
