# Findings

This file collects what we have learned from runs, with the settings behind each number. Add new results at the top. `outputs/` is git-ignored, so the run directories named here exist only on the machine that produced them.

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

**Takeaway.** Use the production settings above for any PAIRS comparison. The defaults are not representative.

## Sample-level checks

- **κλ weights are non-negative.** The combined HH κλ weights are never negative for κλ ∈ [−5, 10], so clamping makes no difference.
- **Weight columns are read by name.** `data.py` picks HH weight columns by their header name (`weight_kl<x>`), and any three κλ points fix the quadratic. Positional reads were a latent bug for the κλ=5 sample.
