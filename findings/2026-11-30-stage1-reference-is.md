# 2026-11-30: Stage 1 with 90% p_s/p_b importance sampling from the smeared shape-marginal reference ensemble

Status: current. Follow-up runs (50/50 and split mode): [stage1-is-mix-and-split](2026-11-30-stage1-is-mix-and-split.md).  
Runs: `p3_refis90_sm_mu15` (Stage 1 only), compared with `p3_aug_mu15`. References: `reference_ratio_p3_smeared_marginal` (sampler) and `reference_ratio_p3_smeared_nominal` (probes).  
Code: `main` at `bc0f9dd`; `run_pipeline.py --stage stage1`, `check_llr_embedding.py --reference`, `run_probe_sufficiency.py --checkpoint stage1_best.pt --reference`.

**Question.** Does Stage 1 learn a better embedding when 90% of every draw is tilted towards p_s/p_b, using the shape-marginal reference ensemble, and 10% is flat? The training budget is about 30 minutes, with N = 2 sets 95% of the time.

## Setup

### Detector smearing
Every run and reference here uses `--detector-smearing`. `features.DetectorResponse` applies one fixed Gaussian scaling to the visible momenta of each event, before splitting.

| object | N | S | C |
|---|---|---|---|
| jets | 3 GeV | 0.8 | 0.05 |
| tau jets | 0 | 0.6 | 0.04 |

- The resolution is σ/pT = N/pT ⊕ S/√pT ⊕ C.
- The response seed is 20261130, combined with the CRC32 of the process name.
- Directions and tags are unchanged.
- This is not a nuisance parameter.

### Smeared reference ensembles
Both use the `run_reference_ratio.py` defaults: 5 members, 60 epochs × 200 batches, matrix calibration. Each took 22–27 minutes and peaked at 6.4 GB. The plot is in `outputs/reference_calibration_smeared/`.

| | smeared nominal | smeared marginal | unsmeared nominal | unsmeared marginal |
|---|---|---|---|---|
| SM closure χ²/ndf, MC-supported bins | 36/16 | 37/16 | 38/15 | 43/16 |
| top of MC-supported ln s/b | −1.0 | −1.0 | −1.5 | −1.0 |
| sum rule at κλ = −3, 1, 5 | 1.04, 1.06, 1.04 | 1.02, 1.02, 1.03 | 1.22, 1.10, 1.38 | 1.03, 1.06, 1.02 |
| worst single-member sum rule | 1.77 | 2.2 | 10.9 | 5.1 |
| κλ-prior closure χ²/ndf, N/P | 15/17, 1.05 | 16/17, 1.07 | 3 bins after merging, 0.86 | — |
| calibrated test cross-entropy | 1.218 | 1.224 | 1.181 | 1.193 |
| Z_lin at the SM | 3.40 | 3.25 | 3.47 | 3.71 |

### Stage 1 hyperparameters
Copied from `outputs/p3_refis90_sm_mu15/checkpoints/config.json`.

| group | setting | value |
|---|---|---|
| command | | `run_pipeline.py --stage stage1 --nuisances norm --k-factor 3.0 --embed-dim 256 --no-stage1-iw --stage1-reference-is outputs/reference_ratio_p3_smeared_marginal/reference_ratio.pt --stage1-is-score ratio --stage1-is-mix 0.9 --detector-smearing --stage1-n2-frac 0.95 --stage1-mu-max 15 --stage1-epochs 105 --stage1-batch-size 2048 --stage1-patience 105 --device mps` |
| importance sampling | per-event sampler | `ReferenceRatioImportanceSampler` on the smeared shape-marginal ensemble |
| | score | p_s/p_b (`ratio`), with s averaged over the κλ prior U(−5, 10) and b over the rate prior |
| | mixture | q = 0.1 p + 0.9 p·score, applied to every process, HH included |
| | event weights | p/q ≤ 10 |
| | set-level importance weighting (`stage1_importance_weighted`) | off |
| | classifier sampler (`stage1_clf_is`) | off |
| set sizes | M (`m_max`) | 2 |
| | fraction of sets with N = 2 | 0.95 |
| θ prior in Stage 1 | μ | U(0, 15) |
| | κλ | U(−5, 10) |
| nuisances | mode | `norm` |
| | log σ | top 0.5, DYbb 0.5, ZH 0.5, higgs 0.2, HH 0.06 |
| | rates | drawn from the prior per set |
| optimiser | | AdamW |
| | learning rate | 5e-4 peak, 5% warmup, then cosine over 105 × 150 steps |
| | weight decay | 5e-4 |
| | gradient clip | 1.0 |
| budget | | 105 epochs × 150 batches × 2048 sets |
| | patience | 105 (no early stop) |
| | validation | 8192 fixed, unweighted sets |
| | seed | 123 |
| inputs | | p3 (whitened jet px, py, pz and tags; masses only as event features) |
| | augmentation | flip and rotation |
| | max jets | 12 |
| model | embedding size ℓ | 256 |
| | jet encoder | hidden 64, 4 heads, 2 layers |
| | event MLP | hidden 128, 2 blocks |
| | flow | 4 transforms, hidden 64, 1 block, 10 bins, tail bound 3.5 |
| | context MLP | hidden 64 |
| data | luminosity | 100 fb⁻¹ |
| | HH K-factor | 3 |
| | split fractions s1 / s3 / val / test | 0.35 / 0.25 / 0.2 / 0.2 |
| | split seed | 42 |
| resources | wall time | 1698 s (28 min) |
| | peak RSS | 6.4 GB |

`p3_aug_mu15` is identical except for:
- `--stage1-clf-is`: `NominalClassifier` sigmoid score, mixture 0.5/0.5;
- no detector smearing;
- 120 epochs, patience 120.

### Probes
- **Per-event:** 5000 test events per class, HH at the SM against the background mixture.
- **Per-dataset:** `run_probe_sufficiency.py` defaults, MC-stat bin rule ≤ 20%.
- Both use the smeared nominal ensemble's ln p_s/p_b at κλ = 1 as the reference.

## Results

### Training

| | best epoch | val NLL − prior NLL | epoch-to-epoch train NLL scatter |
|---|---|---|---|
| `p3_refis90_sm_mu15` | 96 / 105 | **+0.0065** (still falling) | about ±0.1 |
| `p3_aug_mu15` | 111 / 120 | −0.0022 | about ±0.01 |

The plot is in `outputs/p3_refis90_sm_mu15/figs/stage1_loss_vs_p3_aug.png`.

### Per-event probes, against each run's own reference

| | linear clf r | MLP clf r | linear reg R² | MLP reg R² | linear-probe AUC | MLP-probe AUC | raw oracle AUC | reference AUC |
|---|---|---|---|---|---|---|---|---|
| `p3_refis90_sm_mu15` | 0.55 | 0.89 | **0.28** | 0.84 | 0.83 | 0.95 | 0.955 | 0.973 |
| `p3_aug_mu15` | 0.82 | 0.96 | 0.79 | 0.94 | 0.96 | 0.97 | 0.960 | 0.978 |

### Per-dataset probes: median calibrated Z0, SM sets, nominal nuisances

| | `lin_emb` | `mlp_emb` | `probe_yield_local` | local S_yield r | S_yield (ref) | `lin_counts` | binned simple / q0 | S_raw |
|---|---|---|---|---|---|---|---|---|
| `p3_refis90_sm_mu15` (smeared) | **0.46** | 0.33 | 0.48 | 0.27 | 2.76 | 2.27 | 2.32 / 2.28 | 0.98 |
| `p3_aug_mu15` (unsmeared) | 1.76 | 1.52 | 1.82 | 0.77 | 2.92 | 2.71 | 2.69 / 2.68 | 1.11 |

The embedding-independent reference columns (S_yield, `lin_counts`, binned) show the cost of smearing: about 0.15 for S_yield and about 0.4 for the binned fit.

### Why: the ratio tilt collapses the effective sample
The table gives the effective number of distinct events drawn, 1/Σq², where q is each event's normalised drawing probability. It was computed on `train_s1` with the same ensemble (`scratchpad/is_ess.py`). Earlier versions of this file called it "ESS".

It measures how concentrated the draws are, not how spread out the weights are. The Kish ESS of the per-slot weights is bounded by E_q[w²] ≤ 1/(1 − a), so it is at least 1 − a of the draws: 10% here, 50% at 0.5/0.5.

| process | events | 1/Σq², flat | 1/Σq², ratio 0.1/0.9 (this run) | 1/Σq², ratio 0.5/0.5 | top-100 share of the tilted part | 1/Σq², posterior 0.1/0.9 |
|---|---|---|---|---|---|---|
| HH | 27 690 | 19 243 | **98** | 313 | 0.43 | 19 688 |
| top | 442 000 | 441 995 | 2 204 | 7 061 | 0.09 | 194 452 |
| DYbb | 300 132 | 300 132 | 6 431 | 19 882 | 0.10 | 182 190 |
| ZH | 4 955 | 4 955 | 244 | 711 | 0.48 | 4 367 |
| higgs | 9 808 | 9 808 | 472 | 1 380 | 0.37 | 6 358 |

The ratio score spans many orders of magnitude, and the tilt is applied to every process, including HH. So 90% of the HH draws come from about 100 effective events, the most signal-like ones. The backgrounds keep only 0.5–2% of their effective size.

The posterior score p_s/(p_s + p_b) is nearly flat for most events, so it barely tilts anything.

## Conclusions

- **This configuration is much worse.**
  - `lin_emb` falls from 1.76 to 0.46, and linear per-event R² from 0.79 to 0.28.
  - At this budget Stage 1 has not yet beaten the prior on unweighted validation sets.
  - The smearing explains only a small part of the drop: the reference's own S_yield moves by 0.15.
- **The cause is the sampler, not the idea of tilting.**
  - The p_s/p_b tilt reduces HH to about 100 effective events and the backgrounds to a few thousand.
  - Training gradients become noisy (weights up to 10), and the embedding is fitted to a tiny subset.
  - Background-like events get about 10% of the training they would get under flat sampling. But in N·T̄ there are about 67k of them per dataset, so their uncontrolled t(x) is noise in the sum. That explains why the local S_yield correlation falls to 0.27.
- **What a usable variant needs:**
  - no tilt on the signal process: HH already enters through μ, and its own p_s/p_b tilt only concentrates it;
  - a score with bounded dynamic range: the capped informativeness g = E[s/(μs + b)], ln-tempering of the ratio, or the posterior score;
  - a flat fraction of at least 50% until ESS is checked;
  - ESS per process logged at sampler construction, so a collapse is visible before training.
  - The rationale, a score-weighted proposal q ∝ p·|u_μ| and the approximations it makes, is in `inference/REFERENCE_RATIO.md`, under "What the sampler approximates".
- **Not established:** whether a longer run would recover. The validation curve was still falling, but the ESS collapse caps what it can learn from the tilted part.

Summary impact:
- Current beliefs: p_s/p_b importance sampling at 0.1/0.9, applied to all processes, degrades Stage 1 badly. The smeared reference bar is S_yield 2.76, binned 2.28–2.32.
- Recommended settings: unchanged (`--stage1-clf-is`, mixture 0.5).
