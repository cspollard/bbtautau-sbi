# Findings

This file collects what we have learned from runs, with the settings behind each number. Add new results at the top. `outputs/` is git-ignored, so the run directories named here exist only on the machine that produced them.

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
