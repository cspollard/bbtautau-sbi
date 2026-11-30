# 2026-11-30: Stage 1 reference importance sampling, 50/50 `within` mode and equal-thirds `split` mode

Status: current.  
Runs: `p3_refis50_sm_mu15` and `p3_split67_sm_mu15` (Stage 1 only). Compared with `p3_refis90_sm_mu15` ([stage1-reference-is](2026-11-30-stage1-reference-is.md)) and `p3_aug_mu15`.  
References: `reference_ratio_p3_smeared_marginal` (sampler) and `reference_ratio_p3_smeared_nominal` (probes).  
Code: `main` at `bc0f9dd` for the 50/50 run and `624fc6f` for the split run. The commands were `run_pipeline.py --stage stage1`, `check_llr_embedding.py --reference`, and `run_probe_sufficiency.py --checkpoint stage1_best.pt --reference`.

**Questions.**
1. Does a 50% flat fraction fix the collapse seen at 90/10?
2. Does `split` mode do better? Split mode changes the process composition of the draws: a third nominal, a third untilted HH at the set's κλ, and a third background reshaped to p_s.

## Setup

The two runs differ only in the importance-sampling settings. The configs differ only in `stage1_is_mix`, `stage1_is_mode` and `output_dir`.

| group | setting | `p3_refis50_sm_mu15` | `p3_split67_sm_mu15` |
|---|---|---|---|
| command | | `run_pipeline.py --stage stage1 --nuisances norm --k-factor 3.0 --embed-dim 256 --no-stage1-iw --stage1-reference-is outputs/reference_ratio_p3_smeared_marginal/reference_ratio.pt --stage1-is-score ratio --stage1-is-mix 0.5 --detector-smearing --stage1-n2-frac 0.95 --stage1-mu-max 15 --stage1-epochs 105 --stage1-batch-size 2048 --stage1-patience 105 --device mps` | the same, with `--stage1-is-mode split --stage1-is-mix 0.6667` |
| importance sampling | per-event sampler | `ReferenceRatioImportanceSampler`, smeared shape-marginal ensemble | same |
| | score | p_s/p_b (`ratio`); s averaged over κλ ~ U(−5, 10), b over the rate prior | same, on one global scale across processes |
| | mode | `within`: every process, HH included, tilted within itself; HH slot share at the true yields | `split`: per slot, q = (1 − a) p + (a/2) HH(κλ, untilted) + (a/2) T, with T ∝ w·score over all backgrounds |
| | mixture a | 0.5 | 0.6667 (equal thirds) |
| | per-slot weight bound p/q | 2 | 3 |
| | per-set weight | product of the slot weights | same |
| | set-level importance weighting (`stage1_importance_weighted`) | off | off |
| | classifier sampler (`stage1_clf_is`) | off | off |
| set sizes | M (`m_max`) | 2 | 2 |
| | fraction of sets with N = 2 | 0.95 | 0.95 |
| θ prior in Stage 1 | μ | U(0, 15) | same |
| | κλ | U(−5, 10) | same |
| nuisances | mode | `norm` | same |
| | log σ | top 0.5, DYbb 0.5, ZH 0.5, higgs 0.2, HH 0.06 | same |
| | rates | drawn from the prior per set | same |
| optimiser | | AdamW | same |
| | learning rate | 5e-4 peak, 5% warmup, cosine over 105 × 150 steps | same |
| | weight decay | 5e-4 | same |
| | gradient clip | 1.0 | same |
| budget | | 105 epochs × 150 batches × 2048 sets | same |
| | patience | 105 (no early stop) | same |
| | validation | 8192 fixed, unweighted sets | same |
| | seed | 123 | same |
| inputs | | p3 (whitened jet px, py, pz and tags; masses only as event features), flip and rotation augmentation, max 12 jets | same |
| | detector response | `--detector-smearing` (see [stage1-reference-is](2026-11-30-stage1-reference-is.md)) | same |
| model | embedding size ℓ | 256 | same |
| | jet encoder | hidden 64, 4 heads, 2 layers | same |
| | event MLP | hidden 128, 2 blocks | same |
| | flow | 4 transforms, hidden 64, 1 block, 10 bins, tail bound 3.5 | same |
| | context MLP | hidden 64 | same |
| data | luminosity | 100 fb⁻¹ | same |
| | HH K-factor | 3 | same |
| | split fractions s1 / s3 / val / test | 0.35 / 0.25 / 0.2 / 0.2 | same |
| | split seed | 42 | same |
| resources | wall time | 1702 s | 1725 s |
| | peak RSS | 6.4 GB | 6.5 GB |

The probes are the same as in [stage1-reference-is](2026-11-30-stage1-reference-is.md). Both use the smeared nominal ensemble's ln p_s/p_b at κλ = 1 as the reference.

### What the proposals draw
The table gives the effective number of distinct events in the proposal, 1/Σq², per process on `train_s1`. This counts how spread out the draws are. It is not the Kish ESS of the weights, which is at least 1 − a of the draws because every weight is ≤ 1/(1 − a). For split mode the numbers come from the `[stage1 IS]` lines. For the 50/50 run they come from `scratchpad/is_ess.py`.

| process | flat | 50/50 `within` | split (equal thirds) | share of the split T component |
|---|---|---|---|---|
| HH | 27 690 (19 243 in the IS check) | 313 | **27 690** | — |
| top | 442 000 | 7 061 | 7 870 | 0.646 |
| DYbb | 300 132 | 19 882 | 16 850 | 0.335 |
| ZH | 4 955 | 711 | 253 | 0.019 |
| higgs | 9 808 | 1 380 | 750 | 0.0006 |

Split mode removes the HH concentration as designed. The background spread is about the same as in 50/50 `within` mode.

## Results

| | `lin_emb` | `mlp_emb` | `probe_yield_local` | linear / MLP reg R² | linear / MLP clf AUC | best val NLL − prior NLL (epoch) |
|---|---|---|---|---|---|---|
| `p3_refis90_sm_mu15` (`within`, 0.1/0.9) | 0.46 | 0.33 | 0.48 | 0.28 / 0.84 | 0.83 / 0.95 | +0.0065 (96) |
| **`p3_refis50_sm_mu15`** (`within`, 0.5/0.5) | **1.26** [0.15, 2.27] | 1.01 | 1.30 | **0.76 / 0.92** | 0.95 / 0.96 | +0.0005 (105) |
| **`p3_split67_sm_mu15`** (`split`, thirds) | **0.77** [−0.26, 1.79] | 0.66 | 0.79 | 0.66 / 0.84 | 0.94 / 0.95 | +0.0028 (104) |
| `p3_aug_mu15` (unsmeared, classifier IS 0.5) | 1.76 | 1.52 | 1.82 | 0.79 / 0.94 | 0.96 / 0.97 | −0.0022 (111) |

- Z0 values are the median calibrated Z0 on SM sets with nominal nuisances, with the 16–84% band in brackets.
- The smeared reference columns are identical for all smeared runs: S_yield 2.76, `lin_counts` 2.27, binned simple / q0 2.32 / 2.28, S_raw 0.98.

## Interpretation

- **50/50 `within` is the best of the reference-IS variants.**
  - Per event it is close to `p3_aug_mu15`: linear R² 0.76 against 0.79.
  - Per dataset it is 0.5 below `p3_aug_mu15` and 1.0 below the binned fit on the same smeared data.
  - Validation NLL never gets below the prior.
- **Split mode is worse than 50/50, although its proposal looks healthier.** The likely cause is the per-set weight, the product of the slot weights:
  - an HH slot has weight π_HH/((1 − a)π_HH + a/2) ≈ 3π_HH, which is ≪ 1;
  - with a third of slots HH, about 56% of N = 2 sets contain an HH slot, so those sets enter the loss with weight close to zero;
  - unbiased importance sampling keeps the objective fixed. Oversampling HH only helps if HH-containing sets have proportionally larger gradients, which this result suggests they do not;
  - the budget left for background-only sets, which carry the weight, falls to about 44% of sets, with weights up to 9 (3²).

  This is an inference from the weight formula. The set-level Kish ESS was not measured.
- **What this says about the sampler rationale** ([REFERENCE_RATIO.md](../inference/REFERENCE_RATIO.md), "What the sampler approximates"):
  - the per-event score proxy ignores the fact that the weight applies to the whole set;
  - with unbiased weights, no reshuffling of the draws changes what Stage 1 is asked to learn. It only changes the gradient noise.

  The user's concern was the backprop budget spent on pure-background sets. Answering it needs a change to the training distribution (an enriched μ prior or unweighted enrichment), not unbiased importance sampling. Stage 1 only supplies the embedding, so a biased training distribution may be acceptable there.
- **Not established.** Each configuration is one seed at a 30-minute budget. The `lin_emb` bands are about ±1 wide, so the medians are informative but the 50/50 against split difference of 0.5 is not decisive by itself. The direction agrees with R² and validation NLL.

## Next steps (not run)
- Log the set-level Kish ESS, (Σw)²/Σw² per batch, at Stage 1 start. Without it these comparisons are partly blind.
- Test split mode without per-set weights, or with weights only on the background slots, as a deliberately biased embedding-training distribution. Then check that the downstream calibration is unaffected.

Summary impact:
- Current beliefs:
  - with the reference sampler, 50/50 `within` gives `lin_emb` 1.26 and linear R² 0.76, still below `p3_aug_mu15`;
  - split mode with unbiased per-set weights is worse (0.77), likely because HH-containing sets get near-zero weight.
- Recommended settings: unchanged (`--stage1-clf-is`, mixture 0.5).
