# 2026-11-29: the Stage 1 embedding matches the classifier statistic

Status: partly superseded. True for the classifier statistic, but that is not the binned fit's information ([probes](2026-11-29-linear-probes.md)).  
Runs: `norm_k3_l256_mu150_clf_is_n2_95`; Code: `check_llr_embedding.py`.

**Settings.** The production command in [`inference/README.md`](../inference/README.md) was used, with output in `inference/outputs/norm_k3_l256_mu150_clf_is_n2_95`:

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

**Plot** (local only): [LLR oracle vs embedding](../inference/outputs/norm_k3_l256_mu150_clf_is_n2_95/figs/llr_oracle_vs_embedding.png).

**Conclusion.** With classifier importance sampling and almost all Stage 1 sets at N=2, the embedder learns (up to an affine map) the optimal per-event signal-vs-background statistic at the nominal point. The default Stage 1 settings do not.
